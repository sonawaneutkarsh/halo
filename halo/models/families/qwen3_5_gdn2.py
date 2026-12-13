"""Config-gated Qwen3.5/3.8 Gated DeltaNet-2 family patch replacing scalar in_proj_a/b gates with dense
three-gate linear projections (in_proj_decay, in_proj_erase, in_proj_write) under linear_attn_type='gdn2'."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen3_5_modeling

from halo.kernels.gdn2 import chunk_gdn2, fused_recurrent_gdn2, reference_gdn2, warm_gdn2_kernels
from halo.models.introspection.config_access import get_config_field, model_type_matches
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import document_boundaries
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

GDN2_LINEAR_ATTN_TYPE = "gdn2"
LINEAR_ATTN_TYPE_FIELD = "linear_attn_type"
_GDN2_PATCH_MARKER = "_halo_qwen3_5_gdn2_patched"

_UNUSED_PACKED_KWARGS = (
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "position_ids",
    "cache_position",
)


def is_qwen3_5_gdn2_config(model_config) -> bool:
    """Return True only when ``model_config`` is a Qwen3.5/3.8 checkpoint stamped ``linear_attn_type='gdn2'``."""
    return (
        model_type_matches(model_config, "qwen3_5", "qwen3_5_text")
        and get_config_field(model_config, LINEAR_ATTN_TYPE_FIELD) == GDN2_LINEAR_ATTN_TYPE
    )


def _apply_activation(x: torch.Tensor, activation: str | None) -> torch.Tensor:
    if activation in ("silu", "swish"):
        return F.silu(x)
    if activation is None:
        return x
    raise ValueError(f"Unsupported conv activation {activation!r} in Qwen3_5GDN2Mixer.")


def _torch_causal_conv1d(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    activation: str | None,
    seq_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Depthwise causal conv1d in PyTorch for CPU parity and packed ``seq_idx`` isolation."""
    batch, channels, length = mixed_qkv.shape
    width = weight.shape[-1]
    if seq_idx is None:
        padded = F.pad(mixed_qkv, (width - 1, 0))
        out = F.conv1d(padded, weight.unsqueeze(1), bias=bias, groups=channels)
        return _apply_activation(out, activation)

    bounds = document_boundaries(seq_idx, batch, length, mixed_qkv.device)
    outputs = []
    for row in range(batch):
        starts = bounds[row].nonzero(as_tuple=True)[0].tolist()
        ends = [*starts[1:], length]
        row_chunks = []
        for start, stop in zip(starts, ends, strict=True):
            seg = mixed_qkv[row : row + 1, :, start:stop]
            seg_out = F.conv1d(F.pad(seg, (width - 1, 0)), weight.unsqueeze(1), bias=bias, groups=channels)
            row_chunks.append(seg_out)
        outputs.append(torch.cat(row_chunks, dim=-1))
    return _apply_activation(torch.cat(outputs, dim=0), activation)


def _torch_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
) -> torch.Tensor:
    """Single-step cached causal conv1d update matching ``causal_conv1d_update`` on CPU."""
    hidden = x.squeeze(-1)
    updated = torch.cat((conv_state[:, :, 1:], hidden.unsqueeze(-1)), dim=-1)
    conv_state.copy_(updated)
    out = (updated * weight.unsqueeze(0)).sum(dim=-1)
    if bias is not None:
        out = out + bias
    return _apply_activation(out, activation).unsqueeze(-1)


def _compute_step_stats(
    erase: torch.Tensor,
    write: torch.Tensor,
    log_decay: torch.Tensor,
    final_state: torch.Tensor | None,
) -> dict[str, float]:
    with torch.no_grad():
        min_dim = min(erase.shape[-1], write.shape[-1])
        var_b = erase.float().var(dim=-1, unbiased=False).mean()
        b_w_l2 = torch.linalg.vector_norm(erase[..., :min_dim].float() - write[..., :min_dim].float(), dim=-1).mean()
        mean_decay = log_decay.float().exp().mean()
        if final_state is not None:
            max_state = torch.linalg.matrix_norm(final_state.float(), ord="fro", dim=(-2, -1)).max()
        else:
            max_state = torch.zeros((), device=erase.device, dtype=torch.float32)
        values = torch.stack((var_b, b_w_l2, mean_decay, max_state)).tolist()
    return {
        "var_b": values[0],
        "b_w_l2": values[1],
        "mean_decay": values[2],
        "max_state_norm": values[3],
    }


class Qwen3_5GDN2Mixer(qwen3_5_modeling.Qwen3_5GatedDeltaNet):
    """Dense three-gate GDN-2 linear-attention mixer for Qwen3.5/3.8 checkpoints."""

    def __init__(self, config, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.in_proj_a
        del self.in_proj_b
        self.in_proj_erase = nn.Linear(self.hidden_size, self.num_v_heads * self.head_k_dim, bias=False)
        self.in_proj_write = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_decay = nn.Linear(self.hidden_size, self.num_v_heads * self.head_k_dim, bias=False)
        self._record_gdn2_stats = False
        self._last_gdn2_stats: dict[str, float] | None = None

    @qwen3_5_modeling.force_accelerate_hooks("conv1d")
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        hidden_states = qwen3_5_modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        if cache is not None:
            conv_state = cache.get_conv_state(self.layer_idx, state_idx=0)
            recurrent_state = cache.get_recurrent_state(self.layer_idx, state_idx=0)
        else:
            conv_state, recurrent_state = None, None

        seq_idx = kwargs.pop("seq_idx", None)
        cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
        if cu_seqlens is None:
            cu_seqlens = kwargs.pop("cu_seqlens", None)
        else:
            kwargs.pop("cu_seqlens", None)
        for key in _UNUSED_PACKED_KWARGS:
            kwargs.pop(key, None)

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        erase = torch.sigmoid(self.in_proj_erase(hidden_states)).reshape(
            batch_size, seq_len, self.num_v_heads, self.head_k_dim
        )
        write = torch.sigmoid(self.in_proj_write(hidden_states)).reshape(
            batch_size, seq_len, self.num_v_heads, self.head_v_dim
        )
        decay_logits = self.in_proj_decay(hidden_states).reshape(
            batch_size, seq_len, self.num_v_heads, self.head_k_dim
        )
        log_decay = -self.A_log.float().exp().view(1, 1, self.num_v_heads, 1) * F.softplus(
            decay_logits.float() + self.dt_bias.float().view(1, 1, self.num_v_heads, 1)
        )

        conv_weight = self.conv1d.weight.squeeze(1)
        is_cuda = mixed_qkv.device.type == "cuda"
        if conv_state is not None and seq_len == 1 and not cache.is_recording_past(self.layer_idx):
            if is_cuda and qwen3_5_modeling.causal_conv1d_update is not None:
                mixed_qkv = qwen3_5_modeling.causal_conv1d_update(
                    mixed_qkv, conv_state, conv_weight, self.conv1d.bias, self.activation
                )
            else:
                mixed_qkv = _torch_causal_conv1d_update(
                    mixed_qkv, conv_state, conv_weight, self.conv1d.bias, self.activation
                )
        else:
            if cache is not None:
                mixed_qkv = cache.update_conv_state(mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
            if is_cuda and qwen3_5_modeling.causal_conv1d_fn is not None:
                # causal_conv1d CUDA requires channel-last strides whenever seq_idx is supplied.
                if seq_idx is not None and mixed_qkv.stride(1) != 1:
                    mixed_qkv = mixed_qkv.transpose(1, 2).contiguous().transpose(1, 2)
                mixed_qkv = qwen3_5_modeling.causal_conv1d_fn(
                    mixed_qkv,
                    conv_weight,
                    self.conv1d.bias,
                    seq_idx=seq_idx,
                    activation=self.activation,
                )
            else:
                mixed_qkv = _torch_causal_conv1d(
                    mixed_qkv, conv_weight, self.conv1d.bias, activation=self.activation, seq_idx=seq_idx
                )
            if cache is not None:
                mixed_qkv = mixed_qkv[:, :, -seq_len:]

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        need_state = (cache is not None) or self._record_gdn2_stats
        if not is_cuda:
            core_attn_out, last_recurrent_state = reference_gdn2(
                query,
                key,
                value,
                log_decay,
                erase,
                write,
                initial_state=recurrent_state,
                output_final_state=need_state,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
                dtype=torch.float32,
            )
            core_attn_out = core_attn_out.to(value.dtype)
        elif recurrent_state is not None and seq_len == 1 and not torch.is_grad_enabled():
            core_attn_out, last_recurrent_state = fused_recurrent_gdn2(
                query,
                key,
                value,
                log_decay,
                erase,
                write,
                initial_state=recurrent_state,
                output_final_state=need_state,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, last_recurrent_state = chunk_gdn2(
                query,
                key,
                value,
                log_decay,
                erase,
                write,
                initial_state=recurrent_state,
                output_final_state=need_state,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
            )

        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)
        if self._record_gdn2_stats:
            self._last_gdn2_stats = _compute_step_stats(erase, write, log_decay, last_recurrent_state)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z.reshape(-1, self.head_v_dim))
        return self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))


def warm_qwen3_5_gdn2_kernels(model: nn.Module) -> None:
    """Precompile GDN-2 forward, backward, and recurrent kernels on each CUDA device holding Qwen3_5GDN2Mixer."""
    layouts: set[tuple[torch.device, torch.dtype, int, int, int, int]] = set()
    for module in model.modules():
        if isinstance(module, Qwen3_5GDN2Mixer):
            param = next(module.parameters(), None)
            if param is not None and param.device.type == "cuda":
                layouts.add(
                    (
                        param.device,
                        param.dtype,
                        module.num_k_heads,
                        module.num_v_heads,
                        module.head_k_dim,
                        module.head_v_dim,
                    )
                )
    for device, dtype, num_k_heads, num_v_heads, head_k_dim, head_v_dim in sorted(layouts, key=str):
        warm_gdn2_kernels(device, dtype, num_k_heads, num_v_heads, head_k_dim, head_v_dim)


def apply_qwen3_5_gdn2_patches() -> None:
    """Idempotently replace Qwen3.5 linear_attn layers with Qwen3_5GDN2Mixer when config sets linear_attn_type='gdn2'."""
    decoder_cls = qwen3_5_modeling.Qwen3_5DecoderLayer
    mixer_cls = qwen3_5_modeling.Qwen3_5GatedDeltaNet
    if getattr(decoder_cls.__init__, _GDN2_PATCH_MARKER, False):
        return
    patch = "apply_qwen3_5_gdn2_patches"
    verify_upstream_parameters(decoder_cls.__init__, ("self", "config", "layer_idx"), patch)
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    original_init = decoder_cls.__init__

    @functools.wraps(original_init)
    def wrapped_init(self, config, layer_idx: int):
        original_init(self, config, layer_idx)
        if (
            getattr(config, LINEAR_ATTN_TYPE_FIELD, None) == GDN2_LINEAR_ATTN_TYPE
            and getattr(self, "block_type", None) == "linear_attention"
        ):
            self.linear_attn = Qwen3_5GDN2Mixer(config, layer_idx)

    setattr(wrapped_init, _GDN2_PATCH_MARKER, True)
    decoder_cls.__init__ = wrapped_init
    register_kernel_warmup(warm_qwen3_5_gdn2_kernels)
    if is_global_main_process():
        logger.info("Registered Qwen3_5GDN2Mixer patch gated on linear_attn_type='gdn2'")
