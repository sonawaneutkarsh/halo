"""Opt-in SFT launcher adding rank-128 SVD-initialized low-rank decay projections,
a gate-only AdamWBF16 learning-rate multiplier, and an extra mid-run checkpoint save.

Activated via env vars so unmodified ``scripts/training/sft.py`` and checkpoints stay untouched:
  - ``HALO_GDN2_LOWRANK_DECAY_RANK`` (int > 0): replace ``Qwen3_5GDN2Mixer.in_proj_decay`` with
    two-layer linear bottleneck ``down(H->R) -> up(R->H_v*K)`` initialized from exact SVD.
  - ``HALO_GDN2_GATE_LR_MULT`` (float > 0 != 1): scale AdamWBF16 LR on GDN-2 gate parameters.
  - ``HALO_EXTRA_SAVE_STEP`` (int > 0): trigger an extra PEFT checkpoint save at that step.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

GATE_PARAM_MARKERS = (
    ".in_proj_decay.",
    ".in_proj_erase.",
    ".in_proj_write.",
    ".A_log",
    ".dt_bias",
)


class LowRankDecayProj(nn.Module):
    """Linear low-rank bottleneck ``up(down(x))`` foldable back into dense ``in_proj_decay``."""

    def __init__(
        self, hidden_size: int, rank: int, out_features: int, *, dtype, device
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.out_features = int(out_features)
        self.down = nn.Linear(
            self.hidden_size, self.rank, bias=False, dtype=dtype, device=device
        )
        self.up = nn.Linear(
            self.rank, self.out_features, bias=False, dtype=dtype, device=device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


def convert_gdn2_to_lowrank_decay(model: nn.Module, rank: int) -> dict[str, Any]:
    """Factor every ``Qwen3_5GDN2Mixer.in_proj_decay`` into exact SVD ``LowRankDecayProj``."""
    from halo.models.families.qwen3_5_gdn2 import Qwen3_5GDN2Mixer

    converted = 0
    max_recon_err = 0.0
    effective_ranks: list[int] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, Qwen3_5GDN2Mixer):
            continue
        if isinstance(mod.in_proj_decay, LowRankDecayProj):
            continue
        orig = mod.in_proj_decay
        orig_w = orig.weight.detach()
        out_features, hidden_size = orig_w.shape
        if rank <= 0 or rank > min(out_features, hidden_size):
            raise ValueError(
                f"Invalid low-rank decay rank={rank} for {name} shape {tuple(orig_w.shape)}"
            )

        u, s, vh = torch.linalg.svd(orig_w.float(), full_matrices=False)
        k = min(rank, int((s > 1e-6).sum().item()))
        effective_ranks.append(k)

        w_down = torch.zeros(
            rank, hidden_size, dtype=torch.float32, device=orig_w.device
        )
        w_up = torch.zeros(
            out_features, rank, dtype=torch.float32, device=orig_w.device
        )
        if k > 0:
            s_sqrt = s[:k].sqrt()
            w_down[:k] = s_sqrt.unsqueeze(1) * vh[:k]
            w_up[:, :k] = u[:, :k] * s_sqrt.unsqueeze(0)
        if k < rank:
            # Orthogonal tail slots start with zero up-proj so step-0 forward is unchanged
            # while full rank receives non-zero gradients from step 1 onward.
            gen = torch.Generator(device="cpu").manual_seed(42 + int(mod.layer_idx))
            tail = torch.randn(
                rank - k, hidden_size, generator=gen, dtype=torch.float32
            ) * (1.0 / math.sqrt(hidden_size))
            w_down[k:] = tail.to(device=orig_w.device)

        recon_err = float((w_up @ w_down - orig_w.float()).abs().max().item())
        max_recon_err = max(max_recon_err, recon_err)
        if recon_err >= 2e-3:
            raise AssertionError(
                f"SVD low-rank decay reconstruction error {recon_err:.3e} >= 2e-3 at {name}"
            )

        proj = LowRankDecayProj(
            hidden_size,
            rank,
            out_features,
            dtype=orig_w.dtype,
            device=orig_w.device,
        )
        with torch.no_grad():
            proj.down.weight.copy_(w_down.to(dtype=orig_w.dtype, device=orig_w.device))
            proj.up.weight.copy_(w_up.to(dtype=orig_w.dtype, device=orig_w.device))
        proj.down.weight.requires_grad_(orig_w.requires_grad)
        proj.up.weight.requires_grad_(orig_w.requires_grad)
        mod.in_proj_decay = proj
        converted += 1

    if converted == 0:
        raise RuntimeError(
            "convert_gdn2_to_lowrank_decay found no Qwen3_5GDN2Mixer modules"
        )
    stats = {
        "layers_converted": converted,
        "rank": int(rank),
        "max_svd_recon_err": max_recon_err,
        "min_eff_rank": min(effective_ranks),
        "max_eff_rank": max(effective_ranks),
    }
    print("GDN2_LOWRANK_DECAY_INIT:", json.dumps(stats), flush=True)
    return stats


def fold_lowrank_decay_adapter(
    src_adapter_dir: Path, dst_adapter_dir: Path
) -> dict[str, Any]:
    """Copy a PEFT adapter dir and fold ``in_proj_decay.up @ down`` back into dense ``in_proj_decay.weight``."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    shutil.rmtree(dst_adapter_dir, ignore_errors=True)
    shutil.copytree(src_adapter_dir, dst_adapter_dir)

    weights_path = dst_adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {weights_path}")

    state: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for key in list(f.keys()):
            state[key] = f.get_tensor(key)

    folded = 0
    down_keys = sorted(k for k in state if k.endswith(".in_proj_decay.down.weight"))
    for down_key in down_keys:
        prefix = down_key.removesuffix(".down.weight")
        up_key = f"{prefix}.up.weight"
        if up_key not in state:
            raise KeyError(f"Missing matching up weight {up_key} for {down_key}")
        down_t = state.pop(down_key)
        up_t = state.pop(up_key)
        dense_t = (up_t.float() @ down_t.float()).to(up_t.dtype).contiguous()
        state[f"{prefix}.weight"] = dense_t
        folded += 1

    if folded != 18:
        raise AssertionError(
            f"Expected 18 folded .in_proj_decay pairs in {src_adapter_dir}, got {folded}"
        )
    leftover = [
        k for k in state if ".in_proj_decay.down" in k or ".in_proj_decay.up" in k
    ]
    if leftover:
        raise AssertionError(f"Unfolded low-rank decay keys remained: {leftover}")

    save_file(state, str(weights_path), metadata=metadata or {})
    report = {
        "src": str(src_adapter_dir),
        "dst": str(dst_adapter_dir),
        "folded_layers": folded,
        "total_keys": len(state),
    }
    print("GDN2_LOWRANK_DECAY_FOLD:", json.dumps(report), flush=True)
    return report


def _is_gate_param(name: str) -> bool:
    return any(marker in name for marker in GATE_PARAM_MARKERS)


def _install_patches() -> None:
    lowrank_raw = os.environ.get("HALO_GDN2_LOWRANK_DECAY_RANK", "").strip()
    lowrank_rank = int(lowrank_raw) if lowrank_raw else 0
    lr_mult_raw = os.environ.get("HALO_GDN2_GATE_LR_MULT", "").strip()
    gate_lr_mult = float(lr_mult_raw) if lr_mult_raw else 1.0
    extra_save_raw = os.environ.get("HALO_EXTRA_SAVE_STEP", "").strip()
    extra_save_step = int(extra_save_raw) if extra_save_raw else 0

    if lowrank_rank > 0:
        import scripts.training.sft as sft_mod

        orig_load_policy_model = sft_mod.load_policy_model

        def wrapped_load_policy_model(*args, **kwargs):
            policy = orig_load_policy_model(*args, **kwargs)
            convert_gdn2_to_lowrank_decay(policy.model, lowrank_rank)
            return policy

        sft_mod.load_policy_model = wrapped_load_policy_model

    if gate_lr_mult != 1.0:
        import halo.trainers.construction.optimizer_selection as opt_sel
        from halo.optimizers.adamw_bf16 import AdamWBF16, _tensors_per_launch
        from halo.runtime.ranks import is_global_main_process

        def gated_adamw_bf16_from_args(model, args, decay_parameters):
            decay_names = set(decay_parameters)
            buckets: dict[tuple[bool, bool], list[tuple[str, torch.nn.Parameter]]] = {
                (False, True): [],
                (False, False): [],
                (True, True): [],
                (True, False): [],
            }
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                is_gate = _is_gate_param(name)
                is_decay = name in decay_names
                buckets[(is_gate, is_decay)].append((name, param))

            gate_param_count = sum(
                p.numel()
                for key in ((True, True), (True, False))
                for _, p in buckets[key]
            )
            if gate_param_count == 0:
                raise RuntimeError(
                    "HALO_GDN2_GATE_LR_MULT is set, but 0 trainable gate parameters matched."
                )

            grouped = []
            for (is_gate, is_decay), named in buckets.items():
                if not named:
                    continue
                grouped.append(
                    {
                        "params": [p for _, p in named],
                        "param_names": [n for n, _ in named],
                        "weight_decay": args.weight_decay if is_decay else 0.0,
                        "lr": args.learning_rate * (gate_lr_mult if is_gate else 1.0),
                    }
                )

            optimizer = AdamWBF16(
                grouped,
                lr=args.learning_rate,
                betas=(args.adam_beta1, args.adam_beta2),
                eps=args.adam_epsilon,
                weight_decay=args.weight_decay,
            )
            if is_global_main_process():
                base_params = sum(
                    p.numel()
                    for key in ((False, True), (False, False))
                    for _, p in buckets[key]
                )
                bf16_params = [
                    p
                    for named in buckets.values()
                    for _, p in named
                    if p.dtype == torch.bfloat16
                ]
                launch_dev = next((p.device for p in bf16_params if p.is_cuda), None)
                info = {
                    "base_lr": args.learning_rate,
                    "gate_lr": args.learning_rate * gate_lr_mult,
                    "gate_lr_mult": gate_lr_mult,
                    "base_trainable_params": base_params,
                    "gate_trainable_params": gate_param_count,
                    "num_param_groups": len(grouped),
                    "bf16_launch": (
                        "eager"
                        if launch_dev is None
                        else f"triton_per_launch={_tensors_per_launch(launch_dev)}"
                    ),
                }
                print("GDN2_GATE_LR_GROUPS:", json.dumps(info), flush=True)
            return optimizer

        opt_sel.adamw_bf16_optimizer_from_args = gated_adamw_bf16_from_args

    if extra_save_step > 0:
        import scripts.training.sft as sft_mod
        from transformers import TrainerCallback

        class ExtraSaveCallback(TrainerCallback):
            def __init__(self, target_step: int):
                self.target_step = int(target_step)

            def on_step_end(self, args, state, control, **kwargs):
                if int(getattr(state, "global_step", 0)) == self.target_step:
                    control.should_save = True
                return control

        orig_build = sft_mod.configure_balancing_and_build_callbacks

        def wrapped_build(*args, **kwargs):
            callbacks = orig_build(*args, **kwargs)
            callbacks.append(ExtraSaveCallback(extra_save_step))
            return callbacks

        sft_mod.configure_balancing_and_build_callbacks = wrapped_build


def main() -> None:
    _install_patches()
    import scripts.training.sft as sft_mod

    sft_mod.with_distributed_teardown(sft_mod.main)()


if __name__ == "__main__":
    main()
