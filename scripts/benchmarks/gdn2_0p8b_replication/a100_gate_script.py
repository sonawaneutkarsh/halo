from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

OUT_ROOT = Path("/outputs/gdn2-0.8b-gate")
WORK_ROOT = Path("/tmp/gdn2-work")
GGUF_PKG = Path("/tmp/gguf_pkg")
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
CONFIG_YAML = "examples/sft/qwen3_5/qwen3.5-0.8b-gdn2-proof.yaml"
TIME_BUDGET_SEC = 600.0
PRIOR_CALIBRATION = {
    "source_job": "6b138fac5f905d980058b7c3",
    "stock": {
        "wall_init_1_sec": 435.2,
        "wall_5_sec": 47.69,
        "wall_25_sec": 80.85,
        "steady_sec_per_step": 1.658,
        "matched_steps": 361,
        "warmup_steps": 36,
    },
    "gdn2": {
        "wall_init_1_sec": 140.43,
        "wall_5_sec": 49.5,
        "wall_25_sec": 87.92,
        "steady_sec_per_step": 1.921,
        "matched_steps": 312,
        "warmup_steps": 31,
    },
}


def run_cmd(
    cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, env=merged_env, check=check)


def _ensure_gguf_pkg() -> Path:
    if not (GGUF_PKG / "gguf").is_dir():
        run_cmd(
            ["pip", "install", "-q", "--no-deps", "--target", str(GGUF_PKG), "gguf"]
        )
    return GGUF_PKG


def stage0_cpu_regression() -> dict:
    print("\n=== STAGE 0: IN-CONTAINER CPU REGRESSION TESTS ===", flush=True)
    gguf_pkg = _ensure_gguf_pkg()
    cmd = [
        "pytest",
        "-m",
        "cpu",
        "tests/cpu/models/test_qwen3_5_gdn2.py",
        "tests/cpu/checkpoint/test_after_training_load_gates.py",
        "tests/cpu/checkpoint/test_merge_adapter_gates.py",
        "-q",
        "--tb=short",
    ]
    print("+", " ".join(cmd), flush=True)
    merged_env = os.environ.copy()
    merged_env["PYTHONPATH"] = f"/workspace:{gguf_pkg}"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=merged_env,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line.rstrip())
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    summary_line = next((line for line in reversed(lines) if "passed" in line), "")
    assert summary_line and "skipped" not in summary_line.lower(), (
        f"Unexpected Stage 0 pytest summary: {summary_line!r}"
    )
    print("STAGE0_CPU_SUMMARY:", summary_line, flush=True)
    return {"summary": summary_line}


def stage1_sm80_checks() -> dict:
    print("\n=== STAGE 1: SM80 KERNEL CHECKS ===", flush=True)
    import causal_conv1d
    import fla
    import flash_attn
    import transformers
    import triton
    from halo.kernels.gdn2 import chunk_gdn2, fused_recurrent_gdn2, resolve_gdn2_backend

    info = {
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "fla": getattr(fla, "__version__", "?"),
        "causal_conv1d": getattr(causal_conv1d, "__version__", "?"),
        "flash_attn": getattr(flash_attn, "__version__", "?"),
        "resolved_backend": resolve_gdn2_backend(torch.device("cuda")),
    }
    print("ENV_INFO:", json.dumps(info), flush=True)
    assert info["resolved_backend"] == "fla_gva", (
        f"Expected fla_gva on SM80, got {info['resolved_backend']}"
    )

    try:
        # Channel-last stride(1)==1 layout required whenever seq_idx is supplied.
        x = torch.randn(
            1, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        x_cl = x.transpose(1, 2)
        assert x_cl.stride(1) == 1
        w = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        bias = torch.randn(64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        seq_idx = torch.cat(
            [
                torch.zeros(1, 64, device="cuda", dtype=torch.int32),
                torch.ones(1, 64, device="cuda", dtype=torch.int32),
            ],
            dim=1,
        )
        out = causal_conv1d.causal_conv1d_fn(
            x_cl, w, bias, seq_idx=seq_idx, activation="silu"
        )
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert w.grad is not None and torch.isfinite(w.grad).all()

        x_step = torch.randn(1, 64, 1, device="cuda", dtype=torch.bfloat16)
        conv_state = torch.zeros(1, 64, 4, device="cuda", dtype=torch.bfloat16)
        upd_2d = causal_conv1d.causal_conv1d_update(
            x_step.squeeze(-1), conv_state, w.detach(), bias.detach(), "silu"
        )
        upd_3d = causal_conv1d.causal_conv1d_update(
            x_step, conv_state, w.detach(), bias.detach(), "silu"
        )
        torch.cuda.synchronize()
        assert torch.isfinite(upd_2d).all() and torch.isfinite(upd_3d).all()
        print(
            "SM80_CAUSAL_CONV1D_OK:", out.shape, upd_2d.shape, upd_3d.shape, flush=True
        )
    except Exception as exc:
        msg = str(exc).lower()
        if any(
            tok in msg
            for tok in (
                "no kernel image",
                "cuda error",
                "arch",
                "invalid device function",
            )
        ):
            print("SM80_CAUSAL_CONV1D_MISSING_ARCH", flush=True)
            traceback.print_exc()
            sys.exit(2)
        raise

    gdn2_checks = {}
    for packed in (False, True):
        bsz, seqlen, hk, hv, kd, vd = 1, 131, 16, 16, 128, 128
        q = torch.randn(
            bsz, seqlen, hk, kd, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        k = torch.randn(
            bsz, seqlen, hk, kd, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        v = torch.randn(
            bsz, seqlen, hv, vd, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        g = (
            torch.empty(bsz, seqlen, hv, kd, device="cuda", dtype=torch.float32)
            .uniform_(-1.0, -0.01)
            .requires_grad_(True)
        )
        b = (
            torch.empty(bsz, seqlen, hv, kd, device="cuda", dtype=torch.bfloat16)
            .uniform_(0.05, 0.95)
            .requires_grad_(True)
        )
        w = (
            torch.empty(bsz, seqlen, hv, vd, device="cuda", dtype=torch.bfloat16)
            .uniform_(0.05, 0.95)
            .requires_grad_(True)
        )
        cu = (
            torch.tensor([0, 64, 131], device="cuda", dtype=torch.int64)
            if packed
            else None
        )
        out_c, st_c = chunk_gdn2(
            q,
            k,
            v,
            g,
            b,
            w,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
        )
        (out_c.float().sum() + st_c.float().sum()).backward()
        assert all(
            t.grad is not None and torch.isfinite(t.grad).all()
            for t in (q, k, v, g, b, w)
        )
        with torch.no_grad():
            out_r, st_r = fused_recurrent_gdn2(
                q.detach(),
                k.detach(),
                v.detach(),
                g.detach(),
                b.detach(),
                w.detach(),
                output_final_state=True,
                cu_seqlens=cu,
                use_qk_l2norm_in_kernel=True,
            )
        diff_out = float((out_c.detach().float() - out_r.float()).abs().max().item())
        diff_st = float((st_c.detach().float() - st_r.float()).abs().max().item())
        gdn2_checks[f"packed_{packed}"] = {
            "max_out_diff": diff_out,
            "max_state_diff": diff_st,
        }
        print(
            f"SM80_GDN2_PARITY packed={packed}: diff_out={diff_out:.4e}, diff_st={diff_st:.4e}",
            flush=True,
        )
        assert diff_out < 5e-2 and diff_st < 5e-2

    # Single-token T=1 recurrent step with non-None initial_state matching cached decode.
    with torch.no_grad():
        q1 = torch.randn(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
        k1 = torch.randn(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
        v1 = torch.randn(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
        g1 = torch.empty(1, 1, 16, 128, device="cuda", dtype=torch.float32).uniform_(
            -1.0, -0.01
        )
        b1 = torch.empty(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16).uniform_(
            0.05, 0.95
        )
        w1 = torch.empty(1, 1, 16, 128, device="cuda", dtype=torch.bfloat16).uniform_(
            0.05, 0.95
        )
        init1 = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.float32) * 0.1
        out1, st1 = fused_recurrent_gdn2(
            q1,
            k1,
            v1,
            g1,
            b1,
            w1,
            initial_state=init1,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert (
            torch.isfinite(out1).all() and st1 is not None and torch.isfinite(st1).all()
        )
        gdn2_checks["t1_recurrent_decode_ok"] = True
        print(
            "SM80_T1_RECURRENT_DECODE_OK:",
            tuple(out1.shape),
            tuple(st1.shape),
            flush=True,
        )
    return {**info, "gdn2_checks": gdn2_checks}


def _valid_converted_dir(path: Path) -> dict | None:
    manifest_path = path / "gdn2_conversion_manifest.json"
    cfg_path = path / "config.json"
    if not manifest_path.is_file() or not cfg_path.is_file():
        return None
    if not any(path.glob("*.safetensors")):
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        cfg = json.loads(cfg_path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    text_cfg = cfg.get("text_config", cfg)
    if text_cfg.get("linear_attn_type") != "gdn2":
        return None
    if manifest.get("ppl_delta", 1.0) > 0.10:
        return None
    max_norm = manifest.get("max_state_norm", float("nan"))
    if not math.isfinite(max_norm) or max_norm >= 1e4:
        return None
    if manifest.get("var_b", 0.0) <= 0.0 or manifest.get("b_w_l2", 0.0) <= 0.0:
        return None
    return manifest


def stage2_convert() -> tuple[Path, dict]:
    print("\n=== STAGE 2: OFFLINE 3-GATE CONVERSION ===", flush=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    work_conv = WORK_ROOT / "converted-0.8b"
    bucket_conv = OUT_ROOT / "converted-0.8b"
    shutil.rmtree(work_conv, ignore_errors=True)

    reused_manifest = _valid_converted_dir(bucket_conv)
    if reused_manifest is not None:
        print(f"Reusing verified converted checkpoint from {bucket_conv}", flush=True)
        shutil.copytree(bucket_conv, work_conv)
        print("GDN2_MANIFEST:", json.dumps(reused_manifest), flush=True)
        return work_conv, {
            "reused_from_bucket": True,
            "inductive_bias": reused_manifest,
        }

    tiled_dir = WORK_ROOT / "gdn2-tiled-check"
    shutil.rmtree(tiled_dir, ignore_errors=True)
    run_cmd(
        [
            "python3",
            "scripts/before_training/convert_qwen3_5_gdn2.py",
            "--model_id",
            MODEL_ID,
            "--revision",
            REVISION,
            "--init_mode",
            "tiled",
            "--calib_samples",
            "8",
            "--calib_seq_len",
            "512",
            "--max_ppl_delta",
            "0.05",
            "--output_dir",
            str(tiled_dir),
        ]
    )
    tiled_manifest = json.loads(
        (tiled_dir / "gdn2_conversion_manifest.json").read_text()
    )
    shutil.rmtree(tiled_dir, ignore_errors=True)
    print("TILED_MANIFEST:", json.dumps(tiled_manifest), flush=True)
    assert abs(tiled_manifest["ppl_delta"]) <= 0.02, (
        f"Tiled PPL delta too large: {tiled_manifest}"
    )

    run_cmd(
        [
            "python3",
            "scripts/before_training/convert_qwen3_5_gdn2.py",
            "--model_id",
            MODEL_ID,
            "--revision",
            REVISION,
            "--init_mode",
            "inductive_bias",
            "--calib_samples",
            "16",
            "--calib_seq_len",
            "1024",
            "--max_ppl_delta",
            "0.10",
            "--output_dir",
            str(work_conv),
        ]
    )
    manifest = json.loads((work_conv / "gdn2_conversion_manifest.json").read_text())
    print("GDN2_MANIFEST:", json.dumps(manifest), flush=True)
    assert manifest["ppl_delta"] <= 0.10
    assert (
        math.isfinite(manifest["max_state_norm"]) and manifest["max_state_norm"] < 1e4
    )
    assert manifest["var_b"] > 0.0 and manifest["b_w_l2"] > 0.0
    shutil.rmtree(bucket_conv, ignore_errors=True)
    shutil.copytree(work_conv, bucket_conv)
    return work_conv, {"tiled": tiled_manifest, "inductive_bias": manifest}


def _inspect_gguf(gguf_path: Path) -> dict:
    gguf_pkg = _ensure_gguf_pkg()
    if str(gguf_pkg) not in sys.path:
        sys.path.insert(0, str(gguf_pkg))
    import gguf

    reader = gguf.GGUFReader(str(gguf_path))
    arch_field = reader.get_field("general.architecture")
    arch_val = (
        bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8")
        if arch_field
        else None
    )
    tensor_names = [t.name for t in reader.tensors]
    dtype_counts: dict[str, int] = {}
    for tensor in reader.tensors:
        dtype_name = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
    gate_tensors = [
        n
        for n in tensor_names
        if n.endswith(
            ("in_proj_decay.weight", "in_proj_erase.weight", "in_proj_write.weight")
        )
    ]
    assert arch_val == "qwen3_5_gdn2", f"Bad GGUF arch: {arch_val}"
    assert len(gate_tensors) == 54, (
        f"Expected 54 gate tensors on 0.8B, got {len(gate_tensors)}"
    )
    return {
        "path": str(gguf_path),
        "architecture": arch_val,
        "total_tensors": len(tensor_names),
        "gate_tensors": len(gate_tensors),
        "tensor_dtypes": dtype_counts,
        "size_gib": round(gguf_path.stat().st_size / (1024**3), 3),
    }


def stage2_5_preflight(conv_dir: Path) -> dict:
    print(
        "\n=== STAGE 2.5: CONVERTED CHECKPOINT GENERATE + GGUF PREFLIGHT ===",
        flush=True,
    )
    from halo.model_loading.model_preparation import auto_load_model
    from halo.models.families.qwen3_5_gdn2 import Qwen3_5GDN2Mixer

    model = (
        auto_load_model(
            str(conv_dir), dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
        .cuda()
        .eval()
    )
    assert any(isinstance(m, Qwen3_5GDN2Mixer) for m in model.modules())
    with torch.no_grad():
        inp = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.long)
        attn = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
        )
    gen_shape = list(gen.shape)
    assert gen_shape == [1, 8], f"Unexpected generate output shape: {gen_shape}"
    del model
    torch.cuda.empty_cache()

    preflight_gguf = WORK_ROOT / "preflight-conv.gguf"
    if preflight_gguf.exists():
        preflight_gguf.unlink()
    gguf_pkg = _ensure_gguf_pkg()
    run_cmd(
        [
            "python3",
            "scripts/after_training/export_qwen3_5_gdn2_gguf.py",
            str(conv_dir),
            str(preflight_gguf),
        ],
        env={"PYTHONPATH": f"/workspace:{gguf_pkg}"},
    )
    gguf_info = _inspect_gguf(preflight_gguf)
    preflight_gguf.unlink(missing_ok=True)
    result = {"generate_shape": gen_shape, "gguf_preflight": gguf_info}
    print("PREFLIGHT_OK:", json.dumps(result), flush=True)
    return result


def _run_sft_logged(
    model_path: str,
    output_dir: Path,
    max_steps: int,
    warmup_steps: int,
    *,
    save_steps: int,
    save_strategy: str = "steps",
    log_path: Path,
) -> tuple[float, list[str]]:
    shutil.rmtree(output_dir, ignore_errors=True)
    cmd = [
        "python3",
        "scripts/training/sft.py",
        CONFIG_YAML,
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        f"--max_steps={max_steps}",
        f"--warmup_steps={warmup_steps}",
        f"--save_steps={save_steps}",
        f"--save_strategy={save_strategy}",
        "--logging_steps=5",
        "--report_to=none",
    ]
    print("+", " ".join(cmd), flush=True)
    merged_env = os.environ.copy()
    t0 = time.perf_counter()
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=merged_env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            lines.append(line.rstrip())
        rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return time.perf_counter() - t0, lines


def _parse_sft_log(lines: list[str]) -> dict:
    dict_pattern = re.compile(r"\{.*\}")
    gdn2_logs: list[dict] = []
    train_summary: dict = {}
    for line in lines:
        if "'gdn2/" not in line and "'train_runtime'" not in line:
            continue
        match = dict_pattern.search(line)
        if not match:
            continue
        try:
            parsed = ast.literal_eval(match.group(0))
        except (SyntaxError, ValueError):
            continue
        if not isinstance(parsed, dict):
            continue
        if "gdn2/var_b" in parsed:
            gdn2_logs.append(
                {k: parsed[k] for k in parsed if k.startswith("gdn2/") or k == "epoch"}
            )
        if "train_runtime" in parsed:
            train_summary = parsed
    return {"gdn2_logs": gdn2_logs, "train_summary": train_summary}


def _read_trainer_state(output_dir: Path) -> dict:
    candidates = sorted(output_dir.glob("checkpoint-*/trainer_state.json"))
    if (output_dir / "trainer_state.json").is_file():
        candidates.append(output_dir / "trainer_state.json")
    if not candidates:
        return {}
    return json.loads(candidates[-1].read_text())


def stage3_calibrate() -> dict:
    print(
        "\n=== STAGE 3: COMPUTE-TIME CALIBRATION (FROM VERIFIED A100 JOB) ===",
        flush=True,
    )
    cal = {
        k: (dict(v) if isinstance(v, dict) else v) for k, v in PRIOR_CALIBRATION.items()
    }
    print("CALIBRATION:", json.dumps(cal), flush=True)
    return cal


def stage4_train(conv_dir: Path, cal: dict) -> dict:
    print("\n=== STAGE 4: COMPUTE-TIME-MATCHED SFT ===", flush=True)
    results = {}
    for label, model_path in (("stock", MODEL_ID), ("gdn2", str(conv_dir))):
        lora_dir = WORK_ROOT / f"{label}-lora"
        bucket_lora = OUT_ROOT / f"{label}-lora"
        log_path = WORK_ROOT / f"{label}-sft.log"
        steps = cal[label]["matched_steps"]
        warmup = cal[label]["warmup_steps"]
        expected_ckpt = f"checkpoint-{steps}"

        if (bucket_lora / expected_ckpt / "adapter_model.safetensors").is_file() and (
            bucket_lora / expected_ckpt / "trainer_state.json"
        ).is_file():
            print(f"Reusing completed {label} adapter from {bucket_lora}", flush=True)
            shutil.rmtree(lora_dir, ignore_errors=True)
            shutil.copytree(bucket_lora, lora_dir)
            saved_log = bucket_lora / log_path.name
            log_lines = (
                saved_log.read_text().splitlines() if saved_log.is_file() else []
            )
            wall_sec = None
        else:
            torch.cuda.reset_peak_memory_stats()
            wall_sec, log_lines = _run_sft_logged(
                model_path,
                lora_dir,
                max_steps=steps,
                warmup_steps=warmup,
                save_steps=steps,
                save_strategy="steps",
                log_path=log_path,
            )
            if log_path.is_file():
                shutil.copy2(log_path, lora_dir / log_path.name)
            shutil.rmtree(bucket_lora, ignore_errors=True)
            shutil.copytree(lora_dir, bucket_lora)

        state = _read_trainer_state(lora_dir)
        logs = state.get("log_history", [])
        train_losses = [entry["loss"] for entry in logs if "loss" in entry]
        parsed = _parse_sft_log(log_lines)
        gdn2_logs = parsed["gdn2_logs"]
        train_summary = parsed["train_summary"]
        results[label] = {
            "lora_dir": str(lora_dir),
            "bucket_lora_dir": str(bucket_lora),
            "max_steps": steps,
            "wall_sec": round(wall_sec, 2) if wall_sec is not None else None,
            "train_runtime": train_summary.get("train_runtime"),
            "train_loss": train_summary.get("train_loss"),
            "mean_token_accuracy": train_summary.get("mean_token_accuracy"),
            "num_unmasked_output_tokens_seen": train_summary.get(
                "num_unmasked_output_tokens_seen"
            ),
            "initial_loss": train_losses[0] if train_losses else None,
            "final_loss": train_losses[-1] if train_losses else None,
            "gdn2_metrics_samples": len(gdn2_logs),
            "gdn2_first": gdn2_logs[0] if gdn2_logs else None,
            "gdn2_last": gdn2_logs[-1] if gdn2_logs else None,
        }
        print(f"TRAIN_{label.upper()}:", json.dumps(results[label]), flush=True)
    return results


def _find_adapter_dir(lora_dir: Path) -> Path:
    if (lora_dir / "adapter_model.safetensors").is_file():
        return lora_dir
    ckpts = sorted(
        lora_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])
    )
    if not ckpts:
        raise FileNotFoundError(f"No PEFT adapter checkpoint saved inside {lora_dir}")
    return ckpts[-1]


def _load_eval_model(model_path: str, revision: str | None = None):
    from halo.model_loading.model_preparation import (
        apply_family_patches,
        resolve_auto_model_class,
    )
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_path, revision=revision)
    apply_family_patches(cfg, "flash_attention_2")
    cls = resolve_auto_model_class(cfg)
    model = cls.from_pretrained(
        model_path,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).cuda()
    model.eval()
    return model


def _build_eval_corpus(tokenizer):
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
    short_seqs: list[torch.Tensor] = []
    long_buffer: list[int] = []
    for row in ds.select(range(min(300, len(ds)))):
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        if 256 <= len(ids) <= 4096 and len(short_seqs) < 24:
            short_seqs.append(torch.tensor(ids, dtype=torch.long).unsqueeze(0))
        long_buffer.extend(ids)
        long_buffer.append(tokenizer.eos_token_id)
        if len(short_seqs) >= 24 and len(long_buffer) >= 8 * 6144:
            break
    long_seqs = []
    for i in range(0, min(6 * 6144, len(long_buffer) - 6144), 6144):
        long_seqs.append(
            torch.tensor(long_buffer[i : i + 6144], dtype=torch.long).unsqueeze(0)
        )
    return short_seqs, long_seqs


def _make_ruler_cases(tokenizer):
    rng = random.Random(42)
    filler_unit = "The distributed system logs checkpoint metadata to immutable object storage every interval. "
    cases = []
    for length in (2048, 4096, 8192):
        target_tokens = max(256, length - 128)
        for sample_idx in range(4):
            # Variable tracking
            v1 = str(rng.randint(1000, 9999))
            v2 = str(rng.randint(1000, 9999))
            filler = filler_unit * max(1, target_tokens // 18)
            mid = len(filler) // 2
            prompt_vt = (
                f"Memorize the assignments.\nX1 = {v1}.\n"
                + filler[:mid]
                + f"\nY1 = {v2}.\nZ1 = X1.\n"
                + filler[mid:]
                + "\nQuestion: What single 4-digit number equals Z1? Reply with only the number:"
            )
            ids_vt = tokenizer.encode(prompt_vt, add_special_tokens=False)[
                -target_tokens:
            ]
            cases.append(("vt", length, ids_vt, [v1]))

            # NIAH multivalue
            k_tag = f"ALPHA-{length}-{sample_idx}"
            a1 = str(rng.randint(100, 999))
            a2 = str(rng.randint(100, 999))
            prompt_niah = (
                filler[: mid // 2]
                + f"\nFor key {k_tag}, the first magic code is {a1}.\n"
                + filler[mid // 2 :]
                + f"\nFor key {k_tag}, the second magic code is {a2}.\n"
                + f"\nQuestion: List both magic codes for {k_tag}:"
            )
            ids_niah = tokenizer.encode(prompt_niah, add_special_tokens=False)[
                -target_tokens:
            ]
            cases.append(("niah_multivalue", length, ids_niah, [a1, a2]))
    return cases


@torch.no_grad()
def _avg_nll(model, seqs) -> float:
    nll_sum = 0.0
    tok_sum = 0
    for seq in seqs:
        seq_gpu = seq.cuda()
        out = model(input_ids=seq_gpu, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        labels = seq_gpu[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        nll_sum += float(loss.item())
        tok_sum += labels.numel()
    return nll_sum / max(tok_sum, 1)


@torch.no_grad()
def _eval_model(
    model_path: str,
    revision: str | None,
    short_seqs,
    long_seqs,
    ruler_cases,
    pad_token_id: int | None,
) -> dict:
    model = _load_eval_model(model_path, revision=revision)
    short_nll = _avg_nll(model, short_seqs)
    long_nll = _avg_nll(model, long_seqs)

    ruler_raw: dict[str, list[tuple[list[int], list[str], int, str]]] = {}
    for task, length, prompt_ids, expected in ruler_cases:
        inp = torch.tensor(prompt_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        attn_mask = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn_mask,
            max_new_tokens=28,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_token_id,
        )
        ruler_raw.setdefault(f"{task}_raw", []).append(
            (gen[0, inp.shape[1] :].tolist(), expected, length, task)
        )

    del model
    torch.cuda.empty_cache()
    return {
        "loss_overall": round(short_nll, 4),
        "ppl_overall": round(math.exp(short_nll), 3),
        "loss_gt4k": round(long_nll, 4),
        "ppl_gt4k": round(math.exp(long_nll), 3),
        "ruler_raw": ruler_raw,
    }


def _score_ruler(raw_map: dict, tokenizer) -> dict:
    by_task: dict[str, list[bool]] = {"vt": [], "niah_multivalue": []}
    by_len: dict[str, list[bool]] = {}
    for key in ("vt_raw", "niah_multivalue_raw"):
        for tok_ids, expected, length, task in raw_map.get(key, []):
            decoded = tokenizer.decode(tok_ids, skip_special_tokens=True)
            ok = all(ans in decoded for ans in expected)
            by_task[task].append(ok)
            by_len.setdefault(str(length), []).append(ok)
    all_hits = [x for vals in by_task.values() for x in vals]
    return {
        "overall_acc": round(sum(all_hits) / max(len(all_hits), 1), 3),
        "vt_acc": round(sum(by_task["vt"]) / max(len(by_task["vt"]), 1), 3),
        "niah_multivalue_acc": round(
            sum(by_task["niah_multivalue"]) / max(len(by_task["niah_multivalue"]), 1), 3
        ),
        "by_len": {
            k: round(sum(v) / max(len(v), 1), 3) for k, v in sorted(by_len.items())
        },
    }


def stage5_merge_eval_export(conv_dir: Path) -> dict:
    print("\n=== STAGE 5: MERGE, EVAL & GGUF EXPORT ===", flush=True)
    from transformers import AutoTokenizer

    merged_paths = {}
    for label in ("stock", "gdn2"):
        adapter_dir = _find_adapter_dir(WORK_ROOT / f"{label}-lora")
        merged_dir = WORK_ROOT / f"{label}-merged"
        shutil.rmtree(merged_dir, ignore_errors=True)
        run_cmd(
            [
                "python3",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(adapter_dir),
                "--output_dir",
                str(merged_dir),
                "--dtype",
                "bf16",
            ]
        )
        merged_paths[label] = str(merged_dir)

    gdn2_merged_cfg = json.loads(
        (Path(merged_paths["gdn2"]) / "config.json").read_text()
    )
    merged_attn_type = gdn2_merged_cfg.get("text_config", gdn2_merged_cfg).get(
        "linear_attn_type", gdn2_merged_cfg.get("linear_attn_type")
    )
    assert merged_attn_type == "gdn2", (
        f"Expected linear_attn_type='gdn2' in merged config, got {merged_attn_type!r}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    short_seqs, long_seqs = _build_eval_corpus(tokenizer)
    ruler_cases = _make_ruler_cases(tokenizer)

    evals = {}
    for name, mpath, rev in (
        ("stock_step0", MODEL_ID, REVISION),
        ("gdn2_step0", str(conv_dir), None),
        ("stock_sft", merged_paths["stock"], None),
        ("gdn2_sft", merged_paths["gdn2"], None),
    ):
        res = _eval_model(
            mpath, rev, short_seqs, long_seqs, ruler_cases, tokenizer.eos_token_id
        )
        res["ruler"] = _score_ruler(res.pop("ruler_raw"), tokenizer)
        evals[name] = res
        print(f"EVAL_{name.upper()}:", json.dumps(res), flush=True)

    # GGUF export & verification
    gguf_pkg = _ensure_gguf_pkg()
    gguf_path = WORK_ROOT / "qwen35-0.8b-gdn2-bf16.gguf"
    if gguf_path.exists():
        gguf_path.unlink()
    run_cmd(
        [
            "python3",
            "scripts/after_training/export_qwen3_5_gdn2_gguf.py",
            merged_paths["gdn2"],
            str(gguf_path),
        ],
        env={"PYTHONPATH": f"/workspace:{gguf_pkg}"},
    )
    gguf_info = _inspect_gguf(gguf_path)
    print("GGUF_INFO:", json.dumps(gguf_info), flush=True)
    return {"merged_paths": merged_paths, "evals": evals, "gguf": gguf_info}


def _persist_outputs(summary: dict) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_text = json.dumps(summary, indent=2) + "\n"
    (WORK_ROOT / "summary.json").write_text(summary_text)
    (OUT_ROOT / "summary.json").write_text(summary_text)

    gguf_src = WORK_ROOT / "qwen35-0.8b-gdn2-bf16.gguf"
    if gguf_src.is_file():
        shutil.copy2(gguf_src, OUT_ROOT / gguf_src.name)

    for rel in ("gdn2-merged", "stock-merged"):
        src = WORK_ROOT / rel
        if src.is_dir():
            dst = OUT_ROOT / rel
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)


def main() -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {"model_id": MODEL_ID, "revision": REVISION}
    summary["stage0_cpu"] = stage0_cpu_regression()
    summary["stage1_sm80"] = stage1_sm80_checks()
    conv_dir, conv_info = stage2_convert()
    summary["stage2_convert"] = conv_info
    summary["stage2_5_preflight"] = stage2_5_preflight(conv_dir)
    summary["stage3_calibrate"] = stage3_calibrate()
    summary["stage4_train"] = stage4_train(conv_dir, summary["stage3_calibrate"])
    summary["stage5_eval_export"] = stage5_merge_eval_export(conv_dir)
    summary["stage5_eval_export"]["gguf"]["bucket_path"] = str(
        OUT_ROOT / "qwen35-0.8b-gdn2-bf16.gguf"
    )
    _persist_outputs(summary)
    print("SUMMARY_JSON:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Stage 0-5 SM80 gate for 0.8B GDN-2."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print plan config and exit."
    )
    args, _ = parser.parse_known_args()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "work_root": str(WORK_ROOT),
                    "out_root": str(OUT_ROOT),
                    "cal": PRIOR_CALIBRATION,
                }
            )
        )
    else:
        main()
