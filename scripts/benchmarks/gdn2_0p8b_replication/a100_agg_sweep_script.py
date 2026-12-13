from __future__ import annotations

import copy
import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

OUT_ROOT = Path("/outputs/gdn2-0.8b-aggressive")
WORK_ROOT = Path("/tmp/agg-sweep")
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
EVAL_CHUNK_SIZE = 2048
_EPS = 1e-6

CANDIDATES: tuple[
    tuple[str, float, float, float, Literal["uniform", "innovation"], str], ...
] = (
    ("baseline_m1", 0.35, 0.25, 0.25, "uniform", "dami"),
    ("invsens_s1", 0.65, 0.40, 0.40, "innovation", "inv_sens"),
    ("invsens_s2", 0.85, 0.50, 0.50, "innovation", "inv_sens"),
    ("invsens_s3", 1.05, 0.60, 0.60, "innovation", "inv_sens"),
    ("invsens_s4", 1.20, 0.65, 0.65, "innovation", "inv_sens"),
    ("invsens_ew1", 0.60, 0.55, 0.55, "innovation", "inv_sens"),
    ("invsens_ew2", 0.75, 0.70, 0.70, "innovation", "inv_sens"),
    ("invsens_ew3", 0.90, 0.80, 0.80, "innovation", "inv_sens"),
    ("invsens_unif", 0.85, 0.55, 0.55, "uniform", "inv_sens"),
)

_FILLER_SENTENCES = (
    "Distributed training runs persist periodic checkpoints alongside optimizer metadata onto fast local NVMe volumes.",
    "Telemetry collectors sample step latency, token throughput, and buffer allocations across active worker ranks.",
    "Static configuration validators verify that sequence bounds, precision flags, and rotary sections agree before launch.",
    "Asynchronous prefetch pipelines stream compressed records into contiguous memory pools ahead of compute kernels.",
    "Layer-wise diagnostic callbacks monitor state norm envelopes and gradient scaling without blocking collective barriers.",
    "Determinism audits replay fixed random seeds over identical token windows to isolate numerical variance across builds.",
)


def _row_unit_normalize(mat: torch.Tensor) -> torch.Tensor:
    norms = mat.float().norm(dim=-1, keepdim=True).clamp_min(_EPS)
    return mat.float() / norms


def _build_aggressive_gates(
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
    stats,
    lambda_d: float,
    lambda_b: float,
    lambda_w: float,
    erase_mode: Literal["uniform", "innovation"],
    layer_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    repeats_kv = num_v_heads // num_k_heads
    w_tiled_decay = w_a.float().repeat_interleave(key_head_dim, dim=0)
    w_tiled_erase = w_b.float().repeat_interleave(key_head_dim, dim=0)
    w_tiled_write = w_b.float().repeat_interleave(value_head_dim, dim=0)
    if lambda_d == 0.0 and lambda_b == 0.0 and lambda_w == 0.0:
        return (
            w_tiled_decay.to(w_a.dtype),
            w_tiled_erase.to(w_b.dtype),
            w_tiled_write.to(w_b.dtype),
        )

    hidden_size = w_a.shape[1]
    v_star = stats.v_star.float()
    cv_attenuation = 1.0 / max(1.0, float(stats.v_star_cv))
    key_persistence = stats.key_persistence.float()
    corr_k = stats.corr_k.float().clamp(0.0, 1.0)
    corr_v = stats.corr_v.float().clamp(0.0, 1.0)
    x_rms = max(float(stats.x_rms), _EPS)

    ranks = key_persistence.argsort(dim=-1).argsort(dim=-1).float()
    rank_norm = ranks / max(key_head_dim - 1, 1)
    centered_ranks = rank_norm * 2.0 - 1.0
    delta_decay_k = -centered_ranks
    delta_decay_v = delta_decay_k.repeat_interleave(repeats_kv, dim=0).reshape(-1, 1)
    w_decay = w_tiled_decay + (lambda_d * layer_weight * cv_attenuation) * (
        delta_decay_v * v_star.unsqueeze(0)
    )

    tap_sign_k = torch.where(conv_weight_k[:, -1].float() >= 0, 1.0, -1.0).reshape(
        num_k_heads, key_head_dim
    )
    w_k_hat = (
        _row_unit_normalize(w_k).reshape(num_k_heads, key_head_dim, hidden_size) / x_rms
    )
    if erase_mode == "innovation":
        # Volatile (low-persistence) channels get 1.5x erase boost; persistent get 0.5x (mean 1.0).
        erase_scale = (1.5 - rank_norm) * corr_k * tap_sign_k
    else:
        erase_scale = corr_k * tap_sign_k
    erase_delta_k = erase_scale.unsqueeze(-1) * w_k_hat
    erase_delta = erase_delta_k.repeat_interleave(repeats_kv, dim=0).reshape(
        num_v_heads * key_head_dim, hidden_size
    )
    w_erase = w_tiled_erase + (lambda_b * layer_weight) * erase_delta

    tap_sign_v = torch.where(conv_weight_v[:, -1].float() >= 0, 1.0, -1.0).reshape(
        num_v_heads, value_head_dim
    )
    w_v_hat = (
        _row_unit_normalize(w_v).reshape(num_v_heads, value_head_dim, hidden_size)
        / x_rms
    )
    write_delta = ((corr_v * tap_sign_v).unsqueeze(-1) * w_v_hat).reshape(
        num_v_heads * value_head_dim, hidden_size
    )
    w_write = w_tiled_write + (lambda_w * layer_weight) * write_delta

    return (
        w_decay.to(w_a.dtype),
        w_erase.to(w_b.dtype),
        w_write.to(w_b.dtype),
    )


@torch.no_grad()
def _chunked_nll_sum(model: nn.Module, seq: torch.Tensor) -> tuple[float, int]:
    out = model(input_ids=seq, use_cache=False)
    logits_bf16 = out.logits
    labels = seq[:, 1:]
    total = labels.shape[1]
    loss_sum = 0.0
    tok_count = 0
    for start in range(0, total, EVAL_CHUNK_SIZE):
        end = min(start + EVAL_CHUNK_SIZE, total)
        chunk = logits_bf16[:, start:end, :].float()
        target = labels[:, start:end].reshape(-1)
        nll = F.cross_entropy(
            chunk.reshape(-1, chunk.shape[-1]), target, reduction="sum"
        )
        loss_sum += float(nll.item())
        tok_count += int(target.numel())
    del out, logits_bf16
    return loss_sum, tok_count


@torch.no_grad()
def _eval_nll_ppl(model: nn.Module, seqs: list[torch.Tensor]) -> tuple[float, float]:
    loss_sum = 0.0
    tok_count = 0
    for seq in seqs:
        ls, tc = _chunked_nll_sum(model, seq)
        loss_sum += ls
        tok_count += tc
    avg = loss_sum / max(tok_count, 1)
    return avg, math.exp(avg)


def _apply_weights_for_layer(
    mod: nn.Module,
    raw_entry: tuple,
    stats,
    *,
    lambda_d: float,
    lambda_b: float,
    lambda_w: float,
    erase_mode: Literal["uniform", "innovation"],
    layer_weight: float,
) -> None:
    w_a, w_b, w_k, w_v, conv_k, conv_v, hk, hv, kd, vd = raw_entry
    wd, wb, ww = _build_aggressive_gates(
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
        stats=stats,
        lambda_d=lambda_d,
        lambda_b=lambda_b,
        lambda_w=lambda_w,
        erase_mode=erase_mode,
        layer_weight=layer_weight,
    )
    device = mod.in_proj_decay.weight.device
    mod.in_proj_decay.weight.data.copy_(
        wd.to(device=device, dtype=mod.in_proj_decay.weight.dtype)
    )
    mod.in_proj_erase.weight.data.copy_(
        wb.to(device=device, dtype=mod.in_proj_erase.weight.dtype)
    )
    mod.in_proj_write.weight.data.copy_(
        ww.to(device=device, dtype=mod.in_proj_write.weight.dtype)
    )


@torch.no_grad()
def _measure_pg19_and_gate_stats(
    gdn2_model: nn.Module,
    mixers_by_idx: dict[int, nn.Module],
    pg19_seqs: list[torch.Tensor],
) -> dict[str, float]:
    mixers = [mixers_by_idx[idx] for idx in sorted(mixers_by_idx)]
    decay_channel_stds: list[float] = []

    def _decay_hook(module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        logits = module.in_proj_decay(x).reshape(
            x.shape[0], x.shape[1], module.num_v_heads, module.head_k_dim
        )
        log_d = -module.A_log.float().exp().view(
            1, 1, module.num_v_heads, 1
        ) * F.softplus(
            logits.float() + module.dt_bias.float().view(1, 1, module.num_v_heads, 1)
        )
        decay_channel_stds.append(float(log_d.exp().std(dim=-1).mean().item()))

    for m in mixers:
        m._record_gdn2_stats = True
        m._last_gdn2_stats = None

    loss_sum = 0.0
    tok_count = 0
    stats_accum: list[dict[str, float]] = []
    # Capture channel decay std on a 2K slice of the first book (memory cheap),
    # and track max_state_norm / var_b / b_w_l2 across all 18 layers over full 32K sequences.
    hook_handles = [
        m.register_forward_pre_hook(_decay_hook, with_kwargs=True) for m in mixers[::4]
    ]
    try:
        _ = gdn2_model(input_ids=pg19_seqs[0][:, :2048], use_cache=False)
    finally:
        for h in hook_handles:
            h.remove()

    try:
        for seq in pg19_seqs:
            ls, tc = _chunked_nll_sum(gdn2_model, seq)
            loss_sum += ls
            tok_count += tc
            for m in mixers:
                if m._last_gdn2_stats is not None:
                    stats_accum.append(m._last_gdn2_stats)
                    m._last_gdn2_stats = None
    finally:
        for m in mixers:
            m._record_gdn2_stats = False

    avg_nll = loss_sum / max(tok_count, 1)
    n_stats = max(len(stats_accum), 1)
    return {
        "pg19_32k_ppl": math.exp(avg_nll),
        "var_b": sum(s["var_b"] for s in stats_accum) / n_stats,
        "b_w_l2": sum(s["b_w_l2"] for s in stats_accum) / n_stats,
        "mean_decay": sum(s["mean_decay"] for s in stats_accum) / n_stats,
        "decay_channel_std": sum(decay_channel_stds) / max(len(decay_channel_stds), 1),
        "max_state_norm_32k": max(
            (s["max_state_norm"] for s in stats_accum), default=0.0
        ),
    }


def _make_filler_block(rng: random.Random, approx_tokens: int) -> str:
    count = max(1, approx_tokens // 18)
    return " ".join(rng.choice(_FILLER_SENTENCES) for _ in range(count))


def _format_chat_prompt(
    tokenizer, body: str, suffix: str, target_tokens: int, *, enable_thinking: bool
) -> list[int]:
    overhead = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    )
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    body_budget = max(256, target_tokens - len(suffix_ids) - overhead)
    body_ids = tokenizer.encode(body, add_special_tokens=False)
    if len(body_ids) > body_budget:
        body_ids = body_ids[-body_budget:]
    content = tokenizer.decode(body_ids + suffix_ids, skip_special_tokens=False)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def _make_cot_probe_cases(
    tokenizer,
) -> list[tuple[str, int, list[int], list[str], int]]:
    cases: list[tuple[str, int, list[int], list[str], int]] = []
    for length in (8192, 16384, 32768):
        target_tokens = max(512, length - 128)
        for sample_idx in range(3):
            rng = random.Random(20000 + length * 19 + sample_idx)

            # Shared multi-hop VT problem rendered two ways (CoT no-think vs native think)
            vals = [str(rng.randint(1000, 9999)) for _ in range(4)]
            seg_toks = target_tokens // 5
            body_vt = (
                f"Track all variable assignments carefully.\nV0 = {vals[0]}.\n"
                + _make_filler_block(rng, seg_toks)
                + f"\nD1 = {vals[1]}.\nV1 = V0.\n"
                + _make_filler_block(rng, seg_toks)
                + f"\nD2 = {vals[2]}.\nV2 = V1.\n"
                + _make_filler_block(rng, seg_toks)
                + f"\nD3 = {vals[3]}.\nV3 = V2.\n"
                + _make_filler_block(rng, seg_toks)
            )
            suffix_cot = (
                "\nQuestion: Trace the variable chain step by step (for example, V3 = V2 = ...) "
                "and finish with 'Final answer: <4-digit number>'."
            )
            cases.append(
                (
                    "vt_multihop_cot",
                    length,
                    _format_chat_prompt(
                        tokenizer,
                        body_vt,
                        suffix_cot,
                        target_tokens,
                        enable_thinking=False,
                    ),
                    [vals[0]],
                    160,
                )
            )

            # KV overwrite (updated vs retained)
            key_names = [f"REG-{k:02d}" for k in range(10)]
            key_vals = {k: str(rng.randint(10000, 99999)) for k in key_names}
            updated_keys, retained_keys = key_names[:5], key_names[5:]
            init_lines = [f"SET {k} = {key_vals[k]}" for k in key_names]
            rng.shuffle(init_lines)
            parts = ["Initial state table:\n" + "\n".join(init_lines) + "\n"]
            for round_idx in range(2):
                parts.append(_make_filler_block(rng, target_tokens // 4))
                upd_lines = []
                for k in updated_keys:
                    nv = str(rng.randint(10000, 99999))
                    while nv == key_vals[k]:
                        nv = str(rng.randint(10000, 99999))
                    key_vals[k] = nv
                    upd_lines.append(f"UPDATE {k} = {nv} (revision {round_idx + 2})")
                rng.shuffle(upd_lines)
                parts.append("\n" + "\n".join(upd_lines) + "\n")
            parts.append(_make_filler_block(rng, target_tokens // 4))
            query_updated = (sample_idx + (length // 8192)) % 2 == 0
            target_key = rng.choice(updated_keys if query_updated else retained_keys)
            subtask_kv = (
                "kv_overwrite_updated" if query_updated else "kv_overwrite_retained"
            )
            suffix_kv = f"\nQuestion: What is the latest value assigned to {target_key}? Reply with only the 5-digit number:"
            cases.append(
                (
                    subtask_kv,
                    length,
                    _format_chat_prompt(
                        tokenizer,
                        "".join(parts),
                        suffix_kv,
                        target_tokens,
                        enable_thinking=False,
                    ),
                    [key_vals[target_key]],
                    64,
                )
            )

            # NIAH multikey
            niah_keys = [f"KTAG-{k:02d}" for k in range(16)]
            niah_codes = {k: str(rng.randint(100000, 999999)) for k in niah_keys}
            target_niah = rng.choice(niah_keys)
            chunk_toks = max(64, target_tokens // 18)
            niah_parts = ["Record log:\n"]
            for k in niah_keys:
                niah_parts.append(_make_filler_block(rng, chunk_toks))
                niah_parts.append(f"\nENTRY {k} => {niah_codes[k]}\n")
            niah_parts.append(_make_filler_block(rng, chunk_toks))
            suffix_niah = f"\nQuestion: What 6-digit number is stored for ENTRY {target_niah}? Reply with only the 6-digit number:"
            cases.append(
                (
                    "niah_multikey",
                    length,
                    _format_chat_prompt(
                        tokenizer,
                        "".join(niah_parts),
                        suffix_niah,
                        target_tokens,
                        enable_thinking=False,
                    ),
                    [niah_codes[target_niah]],
                    64,
                )
            )
    return cases


def _extract_strict_4digit(decoded: str) -> str | None:
    final_matches = list(
        re.finditer(r"final\s*answer\s*[:=]\s*([^\n]+)", decoded, flags=re.IGNORECASE)
    )
    if final_matches:
        nums = re.findall(r"\b\d{4}\b", final_matches[-1].group(1))
        if nums:
            return nums[-1]
    tail = decoded.split("</think>")[-1]
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    for line in reversed(lines):
        nums = re.findall(r"\b\d{4}\b", line)
        if nums:
            return nums[-1]
    return None


@torch.no_grad()
def _run_probe(model: nn.Module, tokenizer, cases) -> dict:
    strict_hits: dict[str, list[bool]] = {
        "vt_multihop_cot": [],
        "kv_overwrite_updated": [],
        "kv_overwrite_retained": [],
        "niah_multikey": [],
    }
    substr_hits: dict[str, list[bool]] = {k: [] for k in strict_hits}
    samples: dict[str, list[dict]] = {"vt_multihop_cot": []}

    for task, length, prompt_ids, expected, max_new in cases:
        inp = torch.tensor(prompt_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        attn = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        decoded = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True)
        sub_ok = all(ans in decoded for ans in expected)
        substr_hits[task].append(sub_ok)
        if task.startswith("vt_multihop_"):
            extracted = _extract_strict_4digit(decoded)
            strict_ok = extracted == expected[0]
            strict_hits[task].append(strict_ok)
            if len(samples[task]) < 3:
                samples[task].append(
                    {
                        "length": length,
                        "expected": expected[0],
                        "extracted": extracted,
                        "strict_ok": strict_ok,
                        "substr_ok": sub_ok,
                        "decoded": decoded[:280],
                    }
                )
        else:
            strict_hits[task].append(sub_ok)
        del inp, attn, gen

    kv_all = strict_hits["kv_overwrite_updated"] + strict_hits["kv_overwrite_retained"]
    return {
        "vt_cot_strict": round(
            sum(strict_hits["vt_multihop_cot"]) / len(strict_hits["vt_multihop_cot"]), 3
        ),
        "vt_cot_substr": round(
            sum(substr_hits["vt_multihop_cot"]) / len(substr_hits["vt_multihop_cot"]), 3
        ),
        "kv_overwrite": round(sum(kv_all) / len(kv_all), 3),
        "kv_overwrite_updated": round(
            sum(strict_hits["kv_overwrite_updated"])
            / len(strict_hits["kv_overwrite_updated"]),
            3,
        ),
        "kv_overwrite_retained": round(
            sum(strict_hits["kv_overwrite_retained"])
            / len(strict_hits["kv_overwrite_retained"]),
            3,
        ),
        "niah_multikey": round(
            sum(strict_hits["niah_multikey"]) / len(strict_hits["niah_multikey"]), 3
        ),
        "samples": samples,
    }


def main() -> None:
    from datasets import load_dataset
    from halo.model_loading.buffer_repair import apply_buffer_repairs
    from halo.model_loading.model_preparation import (
        apply_family_patches,
        resolve_auto_model_class,
    )
    from halo.models.families.qwen3_5_gdn2 import (
        GDN2_LINEAR_ATTN_TYPE,
        LINEAR_ATTN_TYPE_FIELD,
        Qwen3_5GDN2Mixer,
        apply_qwen3_5_gdn2_patches,
    )
    from halo.models.introspection.config_access import text_config
    from scripts.before_training.convert_qwen3_5_gdn2 import (
        _collect_calibration_stats,
        _load_calibration_batches,
        dami_depth_weight,
    )
    from transformers import AutoConfig, AutoTokenizer

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    config = AutoConfig.from_pretrained(MODEL_ID, revision=REVISION)
    apply_family_patches(config, "flash_attention_2")
    auto_cls = resolve_auto_model_class(config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)

    print("=== LOADING CALIBRATION & PG19 DATA ===", flush=True)
    calib_batches, _ = _load_calibration_batches(
        tokenizer, "HuggingFaceFW/fineweb-edu:sample-10BT@train", 16, 1024, device
    )
    raw_pg19 = load_dataset("emozilla/pg19-test", split="test")
    pg19_32k_seqs: list[torch.Tensor] = []
    for row in raw_pg19:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(ids) >= 32768:
            pg19_32k_seqs.append(
                torch.tensor(ids[:32768], dtype=torch.long, device=device).unsqueeze(0)
            )
        if len(pg19_32k_seqs) >= 4:
            break
    assert len(pg19_32k_seqs) == 4
    pg19_fast = pg19_32k_seqs[:2]

    print("\n=== STEP 1: STOCK BASELINE STATS & 32K PG19 ===", flush=True)
    stock_model = auto_cls.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)
    stock_model.eval()
    stats_by_layer, stock_calib_ppl = _collect_calibration_stats(
        stock_model, calib_batches
    )
    _, stock_pg19_ppl = _eval_nll_ppl(stock_model, pg19_fast)
    print(
        f"STOCK_BASELINES: calib_ppl={stock_calib_ppl:.4f}, pg19_32k_ppl={stock_pg19_ppl:.4f}",
        flush=True,
    )

    raw_gates: dict[int, tuple] = {}
    for name, mod in stock_model.named_modules():
        if name.endswith(".linear_attn"):
            idx = int(mod.layer_idx)
            qkv = mod.in_proj_qkv.weight.detach().cpu()
            w_k = qkv[mod.key_dim : 2 * mod.key_dim]
            w_v = qkv[2 * mod.key_dim : 2 * mod.key_dim + mod.value_dim]
            conv_w = mod.conv1d.weight.squeeze(1).detach().cpu()
            raw_gates[idx] = (
                mod.in_proj_a.weight.detach().cpu(),
                mod.in_proj_b.weight.detach().cpu(),
                w_k,
                w_v,
                conv_w[mod.key_dim : 2 * mod.key_dim],
                conv_w[2 * mod.key_dim : 2 * mod.key_dim + mod.value_dim],
                mod.num_k_heads,
                mod.num_v_heads,
                mod.head_k_dim,
                mod.head_v_dim,
            )

    probe_cases = _make_cot_probe_cases(tokenizer)
    # Recorded from identical revision in job 6b142834dccc34da9453a53a
    stock_probe = {
        "vt_cot_strict": 0.778,
        "vt_cot_substr": 1.0,
        "kv_overwrite": 0.778,
        "kv_overwrite_updated": 0.6,
        "kv_overwrite_retained": 1.0,
        "niah_multikey": 1.0,
        "source_job": "6b142834dccc34da9453a53a",
    }

    stock_sd = stock_model.state_dict()
    del stock_model
    torch.cuda.empty_cache()

    apply_qwen3_5_gdn2_patches()
    gdn2_cfg = copy.deepcopy(config)
    setattr(gdn2_cfg, LINEAR_ATTN_TYPE_FIELD, GDN2_LINEAR_ATTN_TYPE)
    gdn2_text_cfg = text_config(gdn2_cfg)
    if gdn2_text_cfg is not gdn2_cfg:
        setattr(gdn2_text_cfg, LINEAR_ATTN_TYPE_FIELD, GDN2_LINEAR_ATTN_TYPE)

    gdn2_model = auto_cls.from_config(
        gdn2_cfg, attn_implementation="flash_attention_2"
    ).to(device=device, dtype=torch.bfloat16)
    gdn2_model.eval()
    gdn2_model.load_state_dict(stock_sd, strict=False)
    apply_buffer_repairs(gdn2_model)
    del stock_sd
    torch.cuda.empty_cache()

    mixers_by_idx = {
        int(m.layer_idx): m
        for m in gdn2_model.modules()
        if isinstance(m, Qwen3_5GDN2Mixer)
    }
    linear_indices = sorted(raw_gates)
    num_linear = len(linear_indices)
    dami_weights = {
        idx: dami_depth_weight(pos, num_linear)
        for pos, idx in enumerate(linear_indices)
    }

    print("\n=== STEP 3: PER-LAYER SENSITIVITY PROBE ===", flush=True)
    for idx in linear_indices:
        _apply_weights_for_layer(
            mixers_by_idx[idx],
            raw_gates[idx],
            stats_by_layer[idx],
            lambda_d=0.0,
            lambda_b=0.0,
            lambda_w=0.0,
            erase_mode="uniform",
            layer_weight=1.0,
        )
    tiled_2b_nll, _ = _eval_nll_ppl(gdn2_model, calib_batches[:2])
    raw_sens: dict[int, float] = {}
    for idx in linear_indices:
        _apply_weights_for_layer(
            mixers_by_idx[idx],
            raw_gates[idx],
            stats_by_layer[idx],
            lambda_d=1.0,
            lambda_b=0.5,
            lambda_w=0.5,
            erase_mode="uniform",
            layer_weight=1.0,
        )
        nll_l, _ = _eval_nll_ppl(gdn2_model, calib_batches[:2])
        _apply_weights_for_layer(
            mixers_by_idx[idx],
            raw_gates[idx],
            stats_by_layer[idx],
            lambda_d=0.0,
            lambda_b=0.0,
            lambda_w=0.0,
            erase_mode="uniform",
            layer_weight=1.0,
        )
        delta_nll = max(nll_l - tiled_2b_nll, 1e-4)
        raw_sens[idx] = 1.0 / math.sqrt(delta_nll)
    mean_inv = sum(raw_sens.values()) / len(raw_sens)
    inv_sens_weights = {
        idx: round(min(max(val / mean_inv, 0.35), 2.5), 4)
        for idx, val in raw_sens.items()
    }
    renorm = sum(inv_sens_weights.values()) / len(inv_sens_weights)
    inv_sens_weights = {
        idx: round(val / renorm, 4) for idx, val in inv_sens_weights.items()
    }
    print("LAYER_INVSENS_WEIGHTS:", json.dumps(inv_sens_weights), flush=True)

    print("\n=== STEP 4: 10-CANDIDATE AGGRESSIVE INIT SWEEP ===", flush=True)
    sweep_rows: list[dict] = []
    for cand_name, ld, lb, lw, erase_mode, scale_mode in CANDIDATES:
        weights_map = inv_sens_weights if scale_mode == "inv_sens" else dami_weights
        for idx in linear_indices:
            _apply_weights_for_layer(
                mixers_by_idx[idx],
                raw_gates[idx],
                stats_by_layer[idx],
                lambda_d=ld,
                lambda_b=lb,
                lambda_w=lw,
                erase_mode=erase_mode,
                layer_weight=weights_map[idx],
            )
        _, calib_ppl = _eval_nll_ppl(gdn2_model, calib_batches)
        calib_delta = (calib_ppl - stock_calib_ppl) / max(stock_calib_ppl, _EPS)
        pg19_stats = _measure_pg19_and_gate_stats(gdn2_model, mixers_by_idx, pg19_fast)
        pg19_delta = (pg19_stats["pg19_32k_ppl"] - stock_pg19_ppl) / max(
            stock_pg19_ppl, _EPS
        )
        row = {
            "name": cand_name,
            "lambda_d": ld,
            "lambda_b": lb,
            "lambda_w": lw,
            "erase_mode": erase_mode,
            "layer_scale": scale_mode,
            "calib_ppl": round(calib_ppl, 4),
            "calib_ppl_delta": round(calib_delta, 4),
            "pg19_32k_ppl": round(pg19_stats["pg19_32k_ppl"], 4),
            "pg19_32k_ppl_delta": round(pg19_delta, 4),
            "var_b": round(pg19_stats["var_b"], 6),
            "b_w_l2": round(pg19_stats["b_w_l2"], 4),
            "mean_decay": round(pg19_stats["mean_decay"], 4),
            "decay_channel_std": round(pg19_stats["decay_channel_std"], 5),
            "max_state_norm_32k": round(pg19_stats["max_state_norm_32k"], 2),
        }
        row["diversity_score"] = (
            row["var_b"] * row["b_w_l2"] * max(row["decay_channel_std"], 1e-4)
        )
        sweep_rows.append(row)
        print("SWEEP_CANDIDATE:", json.dumps(row), flush=True)

    passing = [
        r
        for r in sweep_rows
        if r["name"] != "baseline_m1"
        and r["calib_ppl_delta"] <= 0.15
        and r["pg19_32k_ppl_delta"] <= 0.45
        and math.isfinite(r["max_state_norm_32k"])
        and r["max_state_norm_32k"] < 150.0
        and r["var_b"] >= 0.0012
        and r["b_w_l2"] >= 0.45
    ]
    if not passing:
        raise RuntimeError(
            "No aggressive candidate met workable-basin + gate-diversity guardrails: "
            + json.dumps(sweep_rows)
        )
    tier1 = [
        r
        for r in passing
        if r["calib_ppl_delta"] <= 0.10 and r["pg19_32k_ppl_delta"] <= 0.35
    ]
    tier2 = [r for r in passing if r["calib_ppl_delta"] <= 0.12]
    pool = tier1 or tier2 or passing
    winner = max(pool, key=lambda r: r["diversity_score"])
    print("WINNING_CANDIDATE:", json.dumps(winner), flush=True)

    weights_map = (
        inv_sens_weights if winner["layer_scale"] == "inv_sens" else dami_weights
    )
    for idx in linear_indices:
        _apply_weights_for_layer(
            mixers_by_idx[idx],
            raw_gates[idx],
            stats_by_layer[idx],
            lambda_d=winner["lambda_d"],
            lambda_b=winner["lambda_b"],
            lambda_w=winner["lambda_w"],
            erase_mode=winner["erase_mode"],
            layer_weight=weights_map[idx],
        )

    print(
        "\n=== STEP 5: SAVE WINNING AGGRESSIVE CHECKPOINT & STEP-0 COT PROBE ===",
        flush=True,
    )
    work_conv = WORK_ROOT / "converted-0.8b-agg"
    shutil.rmtree(work_conv, ignore_errors=True)
    gdn2_model.save_pretrained(work_conv, safe_serialization=True)
    tokenizer.save_pretrained(work_conv)
    cfg_path = work_conv / "config.json"
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved_cfg[LINEAR_ATTN_TYPE_FIELD] = GDN2_LINEAR_ATTN_TYPE
    if isinstance(saved_cfg.get("text_config"), dict):
        saved_cfg["text_config"][LINEAR_ATTN_TYPE_FIELD] = GDN2_LINEAR_ATTN_TYPE
    cfg_path.write_text(json.dumps(saved_cfg, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "source_model_id": MODEL_ID,
        "source_revision": REVISION,
        "init_mode": "aggressive_inductive_bias",
        "stock_calib_ppl": stock_calib_ppl,
        "stock_pg19_32k_ppl": stock_pg19_ppl,
        "winner": winner,
        "layer_weights": {str(k): v for k, v in weights_map.items()},
        "inv_sens_weights": {str(k): v for k, v in inv_sens_weights.items()},
    }
    (work_conv / "gdn2_conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    bucket_conv = OUT_ROOT / "converted-0.8b-agg"
    shutil.rmtree(bucket_conv, ignore_errors=True)
    shutil.copytree(work_conv, bucket_conv)

    gdn2_probe = _run_probe(gdn2_model, tokenizer, probe_cases)
    print("PROBE_GDN2_AGG_STEP0:", json.dumps(gdn2_probe), flush=True)

    probe_gate_ok = (
        gdn2_probe["niah_multikey"] >= 0.70
        and gdn2_probe["kv_overwrite"] >= 0.50
        and (
            gdn2_probe["vt_cot_strict"] >= 0.333 or gdn2_probe["vt_cot_substr"] >= 0.50
        )
    )

    summary = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "stock_calib_ppl": round(stock_calib_ppl, 4),
        "stock_pg19_32k_ppl": round(stock_pg19_ppl, 4),
        "inv_sens_weights": {str(k): v for k, v in inv_sens_weights.items()},
        "sweep": sweep_rows,
        "winner": winner,
        "recommended_vt_mode": "vt_multihop_cot",
        "probe_gate_ok": probe_gate_ok,
        "probe_stock_step0": stock_probe,
        "probe_gdn2_agg_step0": gdn2_probe,
        "bucket_converted_dir": str(bucket_conv),
    }
    summary_text = json.dumps(summary, indent=2) + "\n"
    (WORK_ROOT / "sweep_summary.json").write_text(summary_text)
    (OUT_ROOT / "sweep_summary.json").write_text(summary_text)
    print("AGG_SWEEP_JSON:", summary_text, flush=True)
    if not probe_gate_ok:
        raise RuntimeError(
            f"Winning aggressive init failed Step-0 RULER gate: {json.dumps(gdn2_probe)}"
        )


if __name__ == "__main__":
    main()
