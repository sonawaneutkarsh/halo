#!/usr/bin/env python
"""Convert a pinned Qwen3.5/3.8 HF checkpoint into an inductive-bias GDN-2 HF checkpoint.

Replaces linear-attention scalar projections ``in_proj_a`` / ``in_proj_b`` with dense ``bias=False``
``in_proj_decay``, ``in_proj_erase``, and ``in_proj_write`` weights using three independent gate rules,
stamps ``linear_attn_type='gdn2'`` in ``config.json``, and calibrates perturbation scales against a
workable-basin guard (step-0 PPL delta and bounded long-context state norms).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer

from halo.log import configure_cli_logging
from halo.model_loading.model_preparation import resolve_auto_model_class
from halo.models.families.qwen3_5_gdn2 import (
    GDN2_LINEAR_ATTN_TYPE,
    LINEAR_ATTN_TYPE_FIELD,
    Qwen3_5GDN2Mixer,
    apply_qwen3_5_gdn2_patches,
)
from halo.models.introspection.config_access import text_config

logger = logging.getLogger(__name__)

_EPS = 1e-6


@dataclass(frozen=True)
class LayerCalibrationStats:
    """Empirical per-layer statistics for independent three-gate GDN-2 initialization."""

    v_star: torch.Tensor
    v_star_cv: float
    key_persistence: torch.Tensor
    corr_k: torch.Tensor
    corr_v: torch.Tensor
    x_rms: float


def compute_ridge_constant_vector(
    sum_x: torch.Tensor,
    sum_xx: torch.Tensor,
    count: int,
    ridge_lambda: float = 1e-2,
) -> tuple[torch.Tensor, float]:
    """Solve ``v* = (E[xx^T] + lambda I)^{-1} E[x]`` in fp64 and estimate ``CV(v*^T x)``."""
    hidden = sum_x.numel()
    if count <= 0:
        return torch.zeros(hidden, dtype=torch.float64), 1.0
    ex = sum_x.double() / count
    exx = sum_xx.double() / count
    reg = exx + ridge_lambda * torch.eye(hidden, dtype=torch.float64, device=exx.device)
    v_star = torch.linalg.solve(reg, ex)
    mean_val = float(torch.dot(v_star, ex).item())
    if abs(mean_val) > _EPS:
        v_star = v_star / mean_val
    var_est = float((v_star @ exx @ v_star - 1.0).clamp_min(0.0).item())
    cv = math.sqrt(var_est)
    return v_star.cpu(), cv


def dami_depth_weight(layer_index: int, num_linear_layers: int) -> float:
    """Low-high-low DAMI depth scaling peaking in middle linear-attention layers."""
    if num_linear_layers <= 1:
        return 1.0
    phase = math.pi * (layer_index + 0.5) / num_linear_layers
    return 0.25 + 0.75 * math.sin(phase)


def _row_unit_normalize(mat: torch.Tensor) -> torch.Tensor:
    norms = mat.float().norm(dim=-1, keepdim=True).clamp_min(_EPS)
    return mat.float() / norms


def build_gdn2_gate_weights(
    *,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    conv_weight_k: torch.Tensor,
    conv_weight_v: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    layer_index: int,
    num_linear_layers: int,
    init_mode: Literal["inductive_bias", "tiled"],
    stats: LayerCalibrationStats | None = None,
    lambda_d: float = 0.35,
    lambda_b: float = 0.25,
    lambda_w: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute independent ``(W_decay, W_erase, W_write)`` matrices matching dense Qwen3.5 GDN-2 layouts."""
    if num_v_heads % num_k_heads:
        raise ValueError(f"num_v_heads ({num_v_heads}) must divide evenly by num_k_heads ({num_k_heads}).")
    repeats_kv = num_v_heads // num_k_heads

    w_tiled_decay = w_a.float().repeat_interleave(key_head_dim, dim=0)
    w_tiled_erase = w_b.float().repeat_interleave(key_head_dim, dim=0)
    w_tiled_write = w_b.float().repeat_interleave(value_head_dim, dim=0)
    if init_mode == "tiled":
        return (
            w_tiled_decay.to(w_a.dtype),
            w_tiled_erase.to(w_b.dtype),
            w_tiled_write.to(w_b.dtype),
        )

    hidden_size = w_a.shape[1]
    if stats is None:
        v_star = torch.zeros(hidden_size, dtype=torch.float32)
        v_star_cv = 1.0
        key_persistence = torch.linspace(0.0, 1.0, key_head_dim, dtype=torch.float32)[None, :].expand(
            num_k_heads, key_head_dim
        )
        corr_k = torch.ones(num_k_heads, key_head_dim, dtype=torch.float32)
        corr_v = torch.ones(num_v_heads, value_head_dim, dtype=torch.float32)
        x_rms = 1.0
    else:
        v_star = stats.v_star.float()
        v_star_cv = float(stats.v_star_cv)
        key_persistence = stats.key_persistence.float()
        corr_k = stats.corr_k.float().clamp(0.0, 1.0)
        corr_v = stats.corr_v.float().clamp(0.0, 1.0)
        x_rms = max(float(stats.x_rms), _EPS)

    # 1. Independent W_decay: persistence-sorted multi-timescale spread via ridge vector v* on DAMI depth curve.
    ranks = key_persistence.argsort(dim=-1).argsort(dim=-1).float()
    centered_ranks = (ranks / max(key_head_dim - 1, 1)) * 2.0 - 1.0
    # More negative decay logits yield softer decay steps (higher persistence).
    delta_decay_k = -centered_ranks
    delta_decay_v = delta_decay_k.repeat_interleave(repeats_kv, dim=0).reshape(-1, 1)
    cv_attenuation = 1.0 / max(1.0, v_star_cv)
    depth_scale = dami_depth_weight(layer_index, num_linear_layers)
    w_decay = w_tiled_decay + (lambda_d * depth_scale * cv_attenuation) * (delta_decay_v * v_star.unsqueeze(0))

    # 2. Independent W_erase: conv-sign-aligned, correlation-weighted key coupling (no decay coupling).
    tap_sign_k = torch.where(conv_weight_k[:, -1].float() >= 0, 1.0, -1.0).reshape(num_k_heads, key_head_dim)
    w_k_hat = _row_unit_normalize(w_k).reshape(num_k_heads, key_head_dim, hidden_size) / x_rms
    erase_delta_k = (corr_k * tap_sign_k).unsqueeze(-1) * w_k_hat
    erase_delta = erase_delta_k.repeat_interleave(repeats_kv, dim=0).reshape(num_v_heads * key_head_dim, hidden_size)
    w_erase = w_tiled_erase + lambda_b * erase_delta

    # 3. Independent W_write: conv-sign-aligned, correlation-weighted value coupling (no decay coupling).
    tap_sign_v = torch.where(conv_weight_v[:, -1].float() >= 0, 1.0, -1.0).reshape(num_v_heads, value_head_dim)
    w_v_hat = _row_unit_normalize(w_v).reshape(num_v_heads, value_head_dim, hidden_size) / x_rms
    write_delta = ((corr_v * tap_sign_v).unsqueeze(-1) * w_v_hat).reshape(num_v_heads * value_head_dim, hidden_size)
    w_write = w_tiled_write + lambda_w * write_delta

    return (
        w_decay.to(w_a.dtype),
        w_erase.to(w_b.dtype),
        w_write.to(w_b.dtype),
    )


def _channel_correlation(pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
    """Pearson correlation along token axis ``[N, H, D]`` clamped to ``[0, 1]``."""
    pre_c = pre.float() - pre.float().mean(dim=0, keepdim=True)
    post_c = post.float() - post.float().mean(dim=0, keepdim=True)
    num = (pre_c * post_c).sum(dim=0)
    den = (pre_c.square().sum(dim=0).sqrt() * post_c.square().sum(dim=0).sqrt()).clamp_min(_EPS)
    return (num / den).clamp(0.0, 1.0)


def _key_persistence_from_batch(k_post: torch.Tensor) -> torch.Tensor:
    """Compute lag-16 / lag-1 normalized autocorrelation persistence per key channel ``[B, T, HK, K]``."""
    seq = k_post.shape[1]
    if seq <= 2:
        return torch.zeros(k_post.shape[2:], dtype=torch.float32)
    lag_short = min(1, seq - 1)
    lag_long = min(16, max(2, seq // 2))
    k_f = k_post.float()
    c1 = (k_f[:, lag_short:] * k_f[:, :-lag_short]).mean(dim=(0, 1)).clamp_min(_EPS)
    c_long = (k_f[:, lag_long:] * k_f[:, :-lag_long]).mean(dim=(0, 1))
    return (c_long / c1).clamp(-1.0, 2.0).cpu()


@torch.no_grad()
def _collect_calibration_stats(
    stock_model: nn.Module,
    calib_batches: list[torch.Tensor],
) -> tuple[dict[int, LayerCalibrationStats], float]:
    """Capture stock perplexity and per-linear-layer ridge + conv statistics in one pass."""
    linear_layers: list[tuple[int, nn.Module]] = []
    for name, mod in stock_model.named_modules():
        if name.endswith(".linear_attn"):
            linear_layers.append((int(mod.layer_idx), mod))

    accumulators: dict[int, dict[str, object]] = {}
    hooks = []

    def _make_hook(idx: int, mod: nn.Module):
        def _hook(_module, args, kwargs):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            flat_x = hidden_states.detach().reshape(-1, hidden_states.shape[-1]).float()
            bsz, seqlen, _ = hidden_states.shape
            pre_qkv = mod.in_proj_qkv(hidden_states).detach()
            _, pre_k, pre_v = torch.split(pre_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
            conv_w = mod.conv1d.weight.squeeze(1).detach()
            conv_in = pre_qkv.transpose(1, 2)
            conv_raw = F.conv1d(
                F.pad(conv_in, (mod.conv_kernel_size - 1, 0)),
                conv_w.unsqueeze(1),
                bias=mod.conv1d.bias,
                groups=mod.conv_dim,
            )[..., :seqlen]
            if mod.activation in ("silu", "swish"):
                conv_raw = F.silu(conv_raw)
            _, post_k, post_v = torch.split(
                conv_raw.transpose(1, 2), [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1
            )
            post_k = post_k.reshape(bsz, seqlen, mod.num_k_heads, mod.head_k_dim)
            post_k_norm = F.normalize(post_k.float(), dim=-1, eps=_EPS)
            pre_k_r = pre_k.reshape(-1, mod.num_k_heads, mod.head_k_dim)
            post_k_r = post_k_norm.reshape(-1, mod.num_k_heads, mod.head_k_dim)
            pre_v_r = pre_v.reshape(-1, mod.num_v_heads, mod.head_v_dim)
            post_v_r = post_v.reshape(-1, mod.num_v_heads, mod.head_v_dim)

            acc = accumulators.setdefault(
                idx,
                {
                    "sum_x": torch.zeros(hidden_states.shape[-1], dtype=torch.float64),
                    "sum_xx": torch.zeros(hidden_states.shape[-1], hidden_states.shape[-1], dtype=torch.float64),
                    "sum_x_sq": 0.0,
                    "count": 0,
                    "pers_sum": torch.zeros(mod.num_k_heads, mod.head_k_dim, dtype=torch.float32),
                    "corr_k_sum": torch.zeros(mod.num_k_heads, mod.head_k_dim, dtype=torch.float32),
                    "corr_v_sum": torch.zeros(mod.num_v_heads, mod.head_v_dim, dtype=torch.float32),
                    "batches": 0,
                },
            )
            acc["sum_x"] += flat_x.sum(dim=0, dtype=torch.float64).cpu()
            acc["sum_xx"] += (flat_x.double().T @ flat_x.double()).cpu()
            acc["sum_x_sq"] += float(flat_x.square().mean(dim=-1).sum().item())
            acc["count"] += flat_x.shape[0]
            acc["pers_sum"] += _key_persistence_from_batch(post_k_norm)
            acc["corr_k_sum"] += _channel_correlation(pre_k_r, post_k_r).cpu()
            acc["corr_v_sum"] += _channel_correlation(pre_v_r, post_v_r).cpu()
            acc["batches"] += 1

        return _hook

    for idx, mod in linear_layers:
        hooks.append(mod.register_forward_pre_hook(_make_hook(idx, mod), with_kwargs=True))

    total_nll = 0.0
    total_tokens = 0
    try:
        for batch_ids in calib_batches:
            outputs = stock_model(input_ids=batch_ids, use_cache=False)
            shift_logits = outputs.logits[:, :-1, :].float()
            shift_labels = batch_ids[:, 1:]
            nll = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), reduction="sum"
            )
            total_nll += float(nll.item())
            total_tokens += shift_labels.numel()
    finally:
        for h in hooks:
            h.remove()

    stock_ppl = math.exp(total_nll / max(total_tokens, 1))
    stats_by_layer: dict[int, LayerCalibrationStats] = {}
    for idx, acc in accumulators.items():
        cnt = int(acc["count"])
        nb = max(int(acc["batches"]), 1)
        v_star, cv = compute_ridge_constant_vector(acc["sum_x"], acc["sum_xx"], cnt)
        x_rms = math.sqrt(float(acc["sum_x_sq"]) / max(cnt, 1))
        stats_by_layer[idx] = LayerCalibrationStats(
            v_star=v_star,
            v_star_cv=cv,
            key_persistence=acc["pers_sum"] / nb,
            corr_k=acc["corr_k_sum"] / nb,
            corr_v=acc["corr_v_sum"] / nb,
            x_rms=x_rms,
        )
    return stats_by_layer, stock_ppl


def _load_calibration_batches(
    tokenizer,
    dataset_spec: str,
    num_samples: int,
    seq_len: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    ds_name, _, split_part = dataset_spec.partition("@")
    split = split_part or "train"
    if ":" in ds_name:
        repo, config_name = ds_name.split(":", 1)
        dataset = load_dataset(repo, config_name, split=split, streaming=True)
    else:
        dataset = load_dataset(ds_name, split=split, streaming=True)

    token_buffer: list[int] = []
    target_tokens = (num_samples + 2) * seq_len
    for row in dataset:
        text = row.get("text") or row.get("content") or ""
        if not text and "messages" in row:
            text = "\n".join(str(m.get("content", "")) for m in row["messages"])
        if not text:
            continue
        token_buffer.extend(tokenizer.encode(text, add_special_tokens=False))
        if len(token_buffer) >= target_tokens:
            break
    if len(token_buffer) < seq_len * 2:
        raise RuntimeError(f"Insufficient calibration tokens ({len(token_buffer)}) from {dataset_spec!r}.")
    batches = []
    for i in range(0, min(num_samples * seq_len, len(token_buffer) - seq_len), seq_len):
        batches.append(torch.tensor(token_buffer[i : i + seq_len], dtype=torch.long, device=device).unsqueeze(0))
    long_start = max(0, len(token_buffer) - min(len(token_buffer), seq_len * 4))
    long_slice = torch.tensor(token_buffer[long_start:], dtype=torch.long, device=device).unsqueeze(0)
    return batches, long_slice


@torch.no_grad()
def _measure_gdn2_health(
    gdn2_model: nn.Module,
    calib_batches: list[torch.Tensor],
    long_ids: torch.Tensor,
) -> tuple[float, float, float, float]:
    mixers = [m for m in gdn2_model.modules() if isinstance(m, Qwen3_5GDN2Mixer)]
    total_nll = 0.0
    total_tokens = 0
    for batch_ids in calib_batches:
        outputs = gdn2_model(input_ids=batch_ids, use_cache=False)
        shift_logits = outputs.logits[:, :-1, :].float()
        shift_labels = batch_ids[:, 1:]
        total_nll += float(
            F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), reduction="sum"
            ).item()
        )
        total_tokens += shift_labels.numel()
    ppl = math.exp(total_nll / max(total_tokens, 1))

    probe_mixers = mixers[:: max(1, len(mixers) // 4)] if mixers else []
    for m in probe_mixers:
        m._record_gdn2_stats = True
    try:
        _ = gdn2_model(input_ids=long_ids, use_cache=False)
    finally:
        for m in probe_mixers:
            m._record_gdn2_stats = False
    stats_list = [m._last_gdn2_stats for m in probe_mixers if m._last_gdn2_stats is not None]
    var_b = sum(s["var_b"] for s in stats_list) / max(len(stats_list), 1)
    b_w_l2 = sum(s["b_w_l2"] for s in stats_list) / max(len(stats_list), 1)
    max_state = max((s["max_state_norm"] for s in stats_list), default=0.0)
    return ppl, var_b, b_w_l2, max_state


def convert_checkpoint(args: argparse.Namespace) -> Path:
    """Run offline GDN-2 conversion, calibrate gate scales, and write Safetensors + manifest."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = AutoConfig.from_pretrained(args.model_id, revision=args.revision)
    auto_cls = resolve_auto_model_class(config)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)

    logger.info("Loading stock checkpoint %s@%s (%s) on %s", args.model_id, args.revision, auto_cls.__name__, device)
    stock_model = auto_cls.from_pretrained(
        args.model_id,
        revision=args.revision,
        dtype=torch.bfloat16,
    ).to(device)
    stock_model.eval()

    calib_batches, long_ids = _load_calibration_batches(
        tokenizer, args.calib_dataset, args.calib_samples, args.calib_seq_len, device
    )
    stats_by_layer, stock_ppl = _collect_calibration_stats(stock_model, calib_batches)
    logger.info("Collected stock calibration PPL=%.4f across %d linear layers", stock_ppl, len(stats_by_layer))

    raw_gates: dict[
        int,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int],
    ] = {}
    for name, mod in stock_model.named_modules():
        if name.endswith(".linear_attn"):
            idx = int(mod.layer_idx)
            qkv = mod.in_proj_qkv.weight.detach().cpu()
            w_k = qkv[mod.key_dim : 2 * mod.key_dim]
            w_v = qkv[2 * mod.key_dim : 2 * mod.key_dim + mod.value_dim]
            conv_w = mod.conv1d.weight.squeeze(1).detach().cpu()
            conv_k = conv_w[mod.key_dim : 2 * mod.key_dim]
            conv_v = conv_w[2 * mod.key_dim : 2 * mod.key_dim + mod.value_dim]
            raw_gates[idx] = (
                mod.in_proj_a.weight.detach().cpu(),
                mod.in_proj_b.weight.detach().cpu(),
                w_k,
                w_v,
                conv_k,
                conv_v,
                mod.num_k_heads,
                mod.num_v_heads,
                mod.head_k_dim,
                mod.head_v_dim,
            )

    apply_qwen3_5_gdn2_patches()
    gdn2_cfg = copy.deepcopy(config)
    setattr(gdn2_cfg, LINEAR_ATTN_TYPE_FIELD, GDN2_LINEAR_ATTN_TYPE)
    gdn2_text_cfg = text_config(gdn2_cfg)
    if gdn2_text_cfg is not gdn2_cfg:
        setattr(gdn2_text_cfg, LINEAR_ATTN_TYPE_FIELD, GDN2_LINEAR_ATTN_TYPE)

    gdn2_model = auto_cls.from_config(gdn2_cfg).to(device=device, dtype=torch.bfloat16)
    incompatible = gdn2_model.load_state_dict(stock_model.state_dict(), strict=False)
    bad_missing = [
        k
        for k in incompatible.missing_keys
        if not k.endswith((".in_proj_decay.weight", ".in_proj_erase.weight", ".in_proj_write.weight"))
    ]
    bad_unexpected = [
        k for k in incompatible.unexpected_keys if not k.endswith((".in_proj_a.weight", ".in_proj_b.weight"))
    ]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"Unexpected state_dict mismatch: missing={bad_missing}, unexpected={bad_unexpected}")
    del stock_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    linear_indices = sorted(raw_gates)
    num_linear = len(linear_indices)
    multipliers = (0.0,) if args.init_mode == "tiled" else (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0)

    chosen: dict[str, float] | None = None
    for mult in multipliers:
        mode = "tiled" if mult == 0.0 else "inductive_bias"
        lambda_d = args.lambda_d * mult
        lambda_b = args.lambda_b * mult
        lambda_w = args.lambda_w * mult
        for pos, idx in enumerate(linear_indices):
            w_a, w_b, w_k, w_v, conv_k, conv_v, hk, hv, kd, vd = raw_gates[idx]
            w_decay, w_erase, w_write = build_gdn2_gate_weights(
                w_a=w_a,
                w_b=w_b,
                w_k=w_k,
                w_v=w_v,
                conv_weight_k=conv_k,
                conv_weight_v=conv_v,
                num_k_heads=hk,
                num_v_heads=hv,
                key_head_dim=kd,
                value_head_dim=vd,
                layer_index=pos,
                num_linear_layers=num_linear,
                init_mode=mode,
                stats=stats_by_layer.get(idx),
                lambda_d=lambda_d,
                lambda_b=lambda_b,
                lambda_w=lambda_w,
            )
            for mod in gdn2_model.modules():
                if isinstance(mod, Qwen3_5GDN2Mixer) and int(mod.layer_idx) == idx:
                    mod.in_proj_decay.weight.data.copy_(
                        w_decay.to(device=device, dtype=mod.in_proj_decay.weight.dtype)
                    )
                    mod.in_proj_erase.weight.data.copy_(
                        w_erase.to(device=device, dtype=mod.in_proj_erase.weight.dtype)
                    )
                    mod.in_proj_write.weight.data.copy_(
                        w_write.to(device=device, dtype=mod.in_proj_write.weight.dtype)
                    )

        gdn2_ppl, var_b, b_w_l2, max_state = _measure_gdn2_health(gdn2_model, calib_batches, long_ids)
        ppl_delta = (gdn2_ppl - stock_ppl) / max(stock_ppl, _EPS)
        logger.info(
            "Scale mult=%.4f (%s): ppl=%.4f (delta=%+.2f%%), var_b=%.4e, b_w_l2=%.4e, max_state=%.2f",
            mult,
            mode,
            gdn2_ppl,
            ppl_delta * 100.0,
            var_b,
            b_w_l2,
            max_state,
        )
        state_ok = math.isfinite(max_state) and max_state < 1e4
        if (
            ppl_delta <= args.max_ppl_delta
            and state_ok
            and (args.init_mode == "tiled" or mult == 0.0 or (var_b > 0.0 and b_w_l2 > 0.0))
        ):
            chosen = {
                "multiplier": mult,
                "lambda_d": lambda_d,
                "lambda_b": lambda_b,
                "lambda_w": lambda_w,
                "gdn2_ppl": gdn2_ppl,
                "ppl_delta": ppl_delta,
                "var_b": var_b,
                "b_w_l2": b_w_l2,
                "max_state_norm": max_state,
            }
            break

    if chosen is None:
        raise RuntimeError(
            f"Workable-basin calibration failed to keep PPL delta <= {args.max_ppl_delta:.1%} with finite state norms."
        )

    gdn2_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    cfg_path = output_dir / "config.json"
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved_cfg[LINEAR_ATTN_TYPE_FIELD] = GDN2_LINEAR_ATTN_TYPE
    if isinstance(saved_cfg.get("text_config"), dict):
        saved_cfg["text_config"][LINEAR_ATTN_TYPE_FIELD] = GDN2_LINEAR_ATTN_TYPE
    cfg_path.write_text(json.dumps(saved_cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "source_model_id": args.model_id,
        "source_revision": args.revision,
        "init_mode": args.init_mode,
        "stock_ppl": stock_ppl,
        "num_linear_layers": num_linear,
        "v_star_cv_mean": sum(s.v_star_cv for s in stats_by_layer.values()) / max(len(stats_by_layer), 1),
        **chosen,
    }
    (output_dir / "gdn2_conversion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote converted GDN-2 checkpoint to %s", output_dir)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision", default="2fc06364715b967f1860aea9cf38778875588b17")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--init_mode", choices=("inductive_bias", "tiled"), default="inductive_bias")
    parser.add_argument("--calib_dataset", default="HuggingFaceH4/ultrachat_200k@train_sft")
    parser.add_argument("--calib_samples", type=int, default=16)
    parser.add_argument("--calib_seq_len", type=int, default=512)
    parser.add_argument("--max_ppl_delta", type=float, default=0.10)
    parser.add_argument("--lambda_d", type=float, default=0.35)
    parser.add_argument("--lambda_b", type=float, default=0.25)
    parser.add_argument("--lambda_w", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    configure_cli_logging()
    convert_checkpoint(parse_args())


if __name__ == "__main__":
    main()
