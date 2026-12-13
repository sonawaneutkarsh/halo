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
import tempfile
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Literal

import torch

PHASE1_DIR = Path(__file__).resolve().parent
if str(PHASE1_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE1_DIR))

OUT_ROOT = Path("/outputs/gdn2-0.8b-kl0")
BUGFIX_BUCKET = Path("/outputs/gdn2-0.8b-bugfix16k")
WORK_ROOT = Path("/tmp/gdn2-kl0")
GGUF_PKG = Path("/tmp/gguf_pkg")
GGUF_FILENAME = "qwen35-0.8b-gdn2-kl0-bf16.gguf"
SFT_ENTRY = str(PHASE1_DIR / "a100_bugfix_sft_entry.py")

MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TIME_BUDGET_SEC = 900.0
LEARNING_RATE = 4.0e-5
GATE_LR_MULT = 5.0
EVAL_CHUNK_SIZE = 2048

_PYTEST_RUNNER_SRC = """
import inspect
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import solution
import test_solution

failures = []
run_count = 0
for name, obj in inspect.getmembers(test_solution, inspect.isfunction):
    if name.startswith("test_") and not inspect.signature(obj).parameters:
        run_count += 1
        try:
            obj()
        except Exception:
            failures.append(f"FAILED {name}:\\n" + traceback.format_exc())

if run_count == 0:
    print("No parameterless test_* functions found", file=sys.stderr)
    sys.exit(2)
if failures:
    print("\\n".join(failures[:2]), file=sys.stderr)
    sys.exit(1)
"""

_FILLER_SENTENCES = (
    "Distributed training runs persist periodic checkpoints alongside optimizer metadata onto fast local NVMe volumes.",
    "Telemetry collectors sample step latency, token throughput, and buffer allocations across active worker ranks.",
    "Static configuration validators verify that sequence bounds, precision flags, and rotary sections agree before launch.",
    "Asynchronous prefetch pipelines stream compressed records into contiguous memory pools ahead of compute kernels.",
    "Layer-wise diagnostic callbacks monitor state norm envelopes and gradient scaling without blocking collective barriers.",
    "Determinism audits replay fixed random seeds over identical token windows to isolate numerical variance across builds.",
)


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
    assert dtype_counts.get("BF16", 0) == len(reader.tensors), dtype_counts
    return {
        "path": str(gguf_path),
        "architecture": arch_val,
        "total_tensors": len(reader.tensors),
        "gate_tensors": len(gate_tensors),
        "tensor_dtypes": dtype_counts,
        "size_gib": round(gguf_path.stat().st_size / (1024**3), 3),
    }


def _ast_canonical(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
    return ast.dump(tree, annotate_fields=True, include_attributes=False)


def _trim_traceback(tb: str, max_chars: int = 750) -> str:
    tb = tb.strip()
    if len(tb) <= max_chars:
        return tb
    return "...\n" + tb[-(max_chars - 4) :]


def _run_python_tests(
    code: str,
    test_code: str,
    *,
    mode: Literal["pytest", "asserts"],
    timeout: float = 2.5,
) -> tuple[bool, str]:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    with tempfile.TemporaryDirectory(prefix="eval_py_") as tmpdir:
        tmp = Path(tmpdir)
        if mode == "pytest":
            (tmp / "solution.py").write_text(code, encoding="utf-8")
            (tmp / "test_solution.py").write_text(test_code, encoding="utf-8")
            (tmp / "_runner.py").write_text(_PYTEST_RUNNER_SRC, encoding="utf-8")
            cmd = [sys.executable, "-I", str(tmp / "_runner.py")]
        else:
            combined = f"{code}\n\n{test_code}\n"
            script_path = tmp / "_run_check.py"
            script_path.write_text(combined, encoding="utf-8")
            cmd = [sys.executable, "-I", str(script_path)]

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            res = subprocess.run(
                cmd,
                check=False,
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError: execution exceeded {timeout:.1f}s"

    if res.returncode == 0:
        return True, ""
    err = (res.stderr or res.stdout or f"ExitCode {res.returncode}").strip()
    return False, _trim_traceback(err)


def _extract_python_code(
    decoded: str, *, fn_name: str, prompt_raw: str | None = None
) -> str:
    # Stop before any packed-training turn spillover so a trailing hallucinated turn cannot corrupt extraction.
    cut_positions = [
        pos
        for marker in ("<|im_end|>", "<|im_start|>", "\nassistant\n", "\nuser\n")
        if (pos := decoded.find(marker)) != -1
    ]
    text = decoded[: min(cut_positions)] if cut_positions else decoded
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()

    blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    if blocks:
        for blk in blocks:
            if f"def {fn_name}" in blk:
                candidate = blk.strip()
                break
        else:
            candidate = blocks[0].strip()
    else:
        candidate = re.sub(r"^\s*```(?:python|py)?\s*\n", "", text, flags=re.IGNORECASE)
        candidate = re.sub(r"\n?```\s*$", "", candidate).strip()

    if prompt_raw:
        if f"def {fn_name}" not in candidate:
            indented = (
                textwrap.indent(candidate, "    ")
                if not candidate.startswith("    ")
                else candidate
            )
            return f"{prompt_raw}\n{indented}"
        import_lines = [
            ln
            for ln in prompt_raw.splitlines()
            if ln.startswith(("import ", "from ")) and ln not in candidate
        ]
        if import_lines:
            candidate = "\n".join(import_lines) + "\n\n" + candidate
    return candidate


def _grade_code_task(
    args: tuple[str, str, str, list[str | None]],
) -> tuple[bool, bool, bool]:
    code, test_code, _, stale_asts = args
    try:
        ast.parse(code)
        syntax_ok = True
    except SyntaxError:
        return False, False, False
    passed, _ = _run_python_tests(code, test_code, mode="asserts", timeout=2.5)
    stale_hit = False
    if not passed and stale_asts:
        canon = _ast_canonical(code)
        stale_hit = canon is not None and canon in stale_asts
    return passed, syntax_ok, stale_hit


def _make_filler_block(rng: random.Random, approx_tokens: int) -> str:
    count = max(1, approx_tokens // 18)
    return " ".join(rng.choice(_FILLER_SENTENCES) for _ in range(count))


def _format_chat_prompt(
    tokenizer,
    body: str,
    suffix: str,
    target_tokens: int,
    *,
    enable_thinking: bool = False,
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


def _make_cot_ruler_cases(
    tokenizer,
) -> list[tuple[str, int, list[int], list[str], int]]:
    cases: list[tuple[str, int, list[int], list[str], int]] = []
    for length in (8192, 16384, 32768):
        target_tokens = max(512, length - 128)
        for sample_idx in range(3):
            rng = random.Random(10000 + length * 17 + sample_idx)

            # 1. Multi-hop 3-hop variable tracking with explicit step-by-step CoT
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
            suffix_vt = (
                "\nQuestion: Trace the variable chain step by step (for example, V3 = V2 = ...) "
                "and finish with 'Final answer: <4-digit number>'."
            )
            cases.append(
                (
                    "vt_multihop_cot",
                    length,
                    _format_chat_prompt(tokenizer, body_vt, suffix_vt, target_tokens),
                    [vals[0]],
                    160,
                )
            )

            # 2. KV overwrite vs early retained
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
                    new_val = str(rng.randint(10000, 99999))
                    while new_val == key_vals[k]:
                        new_val = str(rng.randint(10000, 99999))
                    key_vals[k] = new_val
                    upd_lines.append(
                        f"UPDATE {k} = {new_val} (revision {round_idx + 2})"
                    )
                rng.shuffle(upd_lines)
                parts.append("\n" + "\n".join(upd_lines) + "\n")
            parts.append(_make_filler_block(rng, target_tokens // 4))
            query_updated = (sample_idx + (length // 8192)) % 2 == 0
            target_key = rng.choice(updated_keys if query_updated else retained_keys)
            subtask_kv = (
                "kv_overwrite_updated" if query_updated else "kv_overwrite_retained"
            )
            suffix_kv = (
                f"\nQuestion: What is the latest value assigned to {target_key}? "
                "Reply with only the 5-digit number:"
            )
            cases.append(
                (
                    subtask_kv,
                    length,
                    _format_chat_prompt(
                        tokenizer, "".join(parts), suffix_kv, target_tokens
                    ),
                    [key_vals[target_key]],
                    64,
                )
            )

            # 3. Multi-key NIAH (16 keys)
            niah_keys = [f"KTAG-{k:02d}" for k in range(16)]
            niah_codes = {k: str(rng.randint(100000, 999999)) for k in niah_keys}
            target_niah = rng.choice(niah_keys)
            chunk_toks = max(64, target_tokens // 18)
            niah_parts = ["Record log:\n"]
            for k in niah_keys:
                niah_parts.append(_make_filler_block(rng, chunk_toks))
                niah_parts.append(f"\nENTRY {k} => {niah_codes[k]}\n")
            niah_parts.append(_make_filler_block(rng, chunk_toks))
            suffix_niah = (
                f"\nQuestion: What 6-digit number is stored for ENTRY {target_niah}? "
                "Reply with only the 6-digit number:"
            )
            cases.append(
                (
                    "niah_multikey",
                    length,
                    _format_chat_prompt(
                        tokenizer, "".join(niah_parts), suffix_niah, target_tokens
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


def _score_cot_ruler(
    raw_items: list[tuple[list[int], list[str], int, str]], tokenizer
) -> dict:
    strict_task: dict[str, list[bool]] = {
        "vt_multihop_cot": [],
        "kv_overwrite_updated": [],
        "kv_overwrite_retained": [],
        "niah_multikey": [],
    }
    substr_task: dict[str, list[bool]] = {k: [] for k in strict_task}
    strict_len: dict[str, list[bool]] = {}
    substr_len: dict[str, list[bool]] = {}
    samples: dict[str, list[dict]] = {"vt_multihop_cot": [], "kv_overwrite": []}

    for tok_ids, expected, length, task in raw_items:
        decoded = tokenizer.decode(tok_ids, skip_special_tokens=True)
        sub_ok = all(ans in decoded for ans in expected)
        if task == "vt_multihop_cot":
            extracted = _extract_strict_4digit(decoded)
            str_ok = extracted == expected[0]
            if len(samples["vt_multihop_cot"]) < 3:
                samples["vt_multihop_cot"].append(
                    {
                        "length": length,
                        "expected": expected[0],
                        "extracted": extracted,
                        "strict_ok": str_ok,
                        "substr_ok": sub_ok,
                        "decoded": decoded[:240],
                    }
                )
        else:
            str_ok = sub_ok
            if len(samples["kv_overwrite"]) < 2 and task.startswith("kv_overwrite_"):
                samples["kv_overwrite"].append(
                    {
                        "task": task,
                        "length": length,
                        "expected": expected[0],
                        "ok": str_ok,
                        "decoded": decoded[:120],
                    }
                )
        strict_task[task].append(str_ok)
        substr_task[task].append(sub_ok)
        strict_len.setdefault(str(length), []).append(str_ok)
        substr_len.setdefault(str(length), []).append(sub_ok)

    all_strict = [x for vals in strict_task.values() for x in vals]
    all_substr = [x for vals in substr_task.values() for x in vals]
    kv_all = strict_task["kv_overwrite_updated"] + strict_task["kv_overwrite_retained"]
    return {
        "count": len(all_strict),
        "overall_strict_acc": round(sum(all_strict) / max(len(all_strict), 1), 3),
        "overall_substr_acc": round(sum(all_substr) / max(len(all_substr), 1), 3),
        "vt_cot_strict_acc": round(
            sum(strict_task["vt_multihop_cot"])
            / max(len(strict_task["vt_multihop_cot"]), 1),
            3,
        ),
        "vt_cot_substr_acc": round(
            sum(substr_task["vt_multihop_cot"])
            / max(len(substr_task["vt_multihop_cot"]), 1),
            3,
        ),
        "kv_overwrite_acc": round(sum(kv_all) / max(len(kv_all), 1), 3),
        "kv_overwrite_updated_acc": round(
            sum(strict_task["kv_overwrite_updated"])
            / max(len(strict_task["kv_overwrite_updated"]), 1),
            3,
        ),
        "kv_overwrite_retained_acc": round(
            sum(strict_task["kv_overwrite_retained"])
            / max(len(strict_task["kv_overwrite_retained"]), 1),
            3,
        ),
        "niah_multikey_acc": round(
            sum(strict_task["niah_multikey"])
            / max(len(strict_task["niah_multikey"]), 1),
            3,
        ),
        "by_len_strict": {
            k: round(sum(v) / max(len(v), 1), 3)
            for k, v in sorted(strict_len.items(), key=lambda item: int(item[0]))
        },
        "by_len_substr": {
            k: round(sum(v) / max(len(v), 1), 3)
            for k, v in sorted(substr_len.items(), key=lambda item: int(item[0]))
        },
        "samples": samples,
    }


def _write_sft_yaml(train_jsonl: Path) -> Path:
    yaml_path = WORK_ROOT / "kl0-16k.yaml"
    yaml_text = f"""# Qwen3.5-0.8B 16K Multi-Turn Python Bug-Fix + Codebase/FineWeb Continuation SFT (KL=0 Tiled).
model_name_or_path: {MODEL_ID}
text_only_model: true
attn_implementation: flash_attention_2

dataset:
- {train_jsonl}
conversation_field: messages
assistant_message_template: "<|im_start|>assistant\\n"
test_size: 0.02

use_peft: true
lora_r: 32
lora_alpha: 64
lora_target_modules:
- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj
lora_modules_to_save:
- linear_attn

bf16: true
bf16_optimizer: true
seed: 42
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
num_train_epochs: 1.0
max_steps: 100
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {LEARNING_RATE}
lr_scheduler_type: cosine
warmup_steps: 10

max_length: 16384
packing: true

output_dir: checkpoints/qwen3.5-0.8b-kl0-16k
eval_strategy: "no"
save_steps: 1000
save_total_limit: 3
save_only_model: true

logging_steps: 5
logging_first_step: true
report_to: none

dataloader_num_workers: 2

pad_token: <|endoftext|>
eos_token: <|im_end|>
"""
    yaml_path.write_text(yaml_text)
    return yaml_path


def _ensure_kl0_tiled_checkpoint() -> Path:
    bucket_conv = OUT_ROOT / "converted-0.8b-tiled"
    work_conv = WORK_ROOT / "converted-0.8b-tiled"
    shutil.rmtree(work_conv, ignore_errors=True)
    if (bucket_conv / "config.json").is_file() and any(
        bucket_conv.glob("*.safetensors")
    ):
        print(f"Reusing KL=0 tiled checkpoint from {bucket_conv}", flush=True)
        shutil.copytree(bucket_conv, work_conv)
    else:
        run_cmd(
            [
                "python3",
                "scripts/before_training/convert_qwen3_5_gdn2.py",
                "--model_id",
                MODEL_ID,
                "--revision",
                REVISION,
                "--output_dir",
                str(work_conv),
                "--init_mode",
                "tiled",
            ]
        )
        shutil.rmtree(bucket_conv, ignore_errors=True)
        shutil.copytree(work_conv, bucket_conv)
    cfg = json.loads((work_conv / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    assert text_cfg.get("linear_attn_type") == "gdn2", cfg
    return work_conv


def stage1_prepare_data() -> dict:
    print(
        "\n=== STAGE 1: REUSE BUGFIX DATA & GENERATE EXACT KL=0 TILED CKPT ===",
        flush=True,
    )
    from transformers import AutoTokenizer

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    req_files = ("mixed_bugfix_16k_train.jsonl", "eval_suite.json", "stage1_stats.json")
    for fname in req_files:
        src = BUGFIX_BUCKET / fname
        assert src.is_file(), f"Missing required bugfix artifact in bucket: {src}"
        shutil.copy2(src, WORK_ROOT / fname)

    conv_dir = _ensure_kl0_tiled_checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    train_jsonl = WORK_ROOT / "mixed_bugfix_16k_train.jsonl"
    yaml_path = _write_sft_yaml(train_jsonl)

    suite = json.loads((WORK_ROOT / "eval_suite.json").read_text())
    suite["pg19_32k_seqs"] = [
        torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        for seq in suite["pg19_32k_seqs"]
    ]
    stats = json.loads((WORK_ROOT / "stage1_stats.json").read_text())
    ruler_cases = _make_cot_ruler_cases(tokenizer)
    stats["ruler_cot_count"] = len(ruler_cases)
    stats["conv_dir"] = str(conv_dir)
    stats["yaml_path"] = str(yaml_path)
    stats["train_jsonl"] = str(train_jsonl)
    print("STAGE1_KL0_STATS:", json.dumps(stats), flush=True)

    return {
        "stats": stats,
        "conv_dir": conv_dir,
        "yaml_path": yaml_path,
        "tokenizer": tokenizer,
        "ruler_cases": ruler_cases,
        **suite,
    }


def _load_eval_model(model_path: str, revision: str | None = None):
    from halo.model_loading.buffer_repair import apply_buffer_repairs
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
    apply_buffer_repairs(model)
    model.eval()
    return model


@torch.no_grad()
def _chunked_seq_nll(model, seq: torch.Tensor) -> tuple[float, int]:
    seq_gpu = seq.cuda()
    out = model(input_ids=seq_gpu, use_cache=False)
    logits_bf16 = out.logits
    labels = seq_gpu[:, 1:]
    total_target = labels.shape[1]
    loss_sum = 0.0
    tok_count = 0
    for start in range(0, total_target, EVAL_CHUNK_SIZE):
        end = min(start + EVAL_CHUNK_SIZE, total_target)
        chunk_logits = logits_bf16[:, start:end, :].float()
        chunk_labels = labels[:, start:end].reshape(-1)
        nll = torch.nn.functional.cross_entropy(
            chunk_logits.reshape(-1, chunk_logits.shape[-1]),
            chunk_labels,
            reduction="sum",
        )
        loss_sum += float(nll.item())
        tok_count += int(chunk_labels.numel())
    del out, logits_bf16, labels, seq_gpu
    return loss_sum, tok_count


@torch.no_grad()
def _probe_32k_gdn2_health(model, seq_32k: torch.Tensor) -> dict | None:
    mixers = [m for m in model.modules() if hasattr(m, "in_proj_decay")]
    if not mixers:
        return None
    stats_accum: list[dict[str, float]] = []
    for m in mixers:
        m._record_gdn2_stats = True
        m._last_gdn2_stats = None
    try:
        out = model(input_ids=seq_32k.cuda(), use_cache=False)
        del out
        for m in mixers:
            if m._last_gdn2_stats is not None:
                stats_accum.append(m._last_gdn2_stats)
                m._last_gdn2_stats = None
    finally:
        for m in mixers:
            m._record_gdn2_stats = False
    n = max(len(stats_accum), 1)
    return {
        "var_b": round(sum(s["var_b"] for s in stats_accum) / n, 6),
        "b_w_l2": round(sum(s["b_w_l2"] for s in stats_accum) / n, 4),
        "mean_decay": round(sum(s["mean_decay"] for s in stats_accum) / n, 4),
        "max_state_norm_32k": round(
            max((s["max_state_norm"] for s in stats_accum), default=0.0), 2
        ),
    }


def _resolve_stop_ids(tokenizer) -> tuple[int, int, list[int]]:
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eot_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(im_end_id, int) and im_end_id > 0, (
        f"Bad <|im_end|> id: {im_end_id}"
    )
    assert isinstance(eot_id, int) and eot_id > 0, f"Bad <|endoftext|> id: {eot_id}"
    assert im_end_id != eot_id, f"Expected distinct stop ids, got {im_end_id}"
    return im_end_id, eot_id, [im_end_id, eot_id]


def stage1_5_preflight(prep: dict) -> dict:
    print(
        "\n=== STAGE 1.5: EXACT KL=0 PARITY, EOS STOP IDS & EXTRACTOR SELF-CHECK ===",
        flush=True,
    )
    tokenizer = prep["tokenizer"]
    im_end_id, eot_id, eos_ids = _resolve_stop_ids(tokenizer)

    # 1. Execution grader sanity check
    ok_true, _ = _run_python_tests(
        "def f(x): return x + 1", "assert f(2) == 3", mode="asserts"
    )
    ok_false, tb = _run_python_tests(
        "def f(x): return x", "assert f(2) == 3", mode="asserts"
    )
    assert ok_true and (not ok_false) and "AssertionError" in tb

    # 2. Extractor sanity check on simulated packed-turn spillover & unclosed fence
    spill = (
        "```python\ndef check_distinct(x):\n    return len(set(x)) == len(x)\n```\n"
        "assistant\n<think>\n\n</think>\n\n```python\ndef check_distinc"
    )
    ex1 = _extract_python_code(spill, fn_name="check_distinct")
    ast.parse(ex1)
    assert ex1 == "def check_distinct(x):\n    return len(set(x)) == len(x)", repr(ex1)

    unclosed = "```python\ndef add1(x):\n    return x + 1\n"
    ex2 = _extract_python_code(unclosed, fn_name="add1")
    ast.parse(ex2)
    assert "return x + 1" in ex2

    # 3. Exact KL=0 tiled vs stock logit parity on 2K and 32K health
    seq = prep["pg19_32k_seqs"][0]
    seq_2k = seq[:, :2048]
    stock = _load_eval_model(MODEL_ID, revision=REVISION)
    with torch.no_grad():
        stock_logits = stock(input_ids=seq_2k.cuda(), use_cache=False).logits.detach()
        stock_loss, stock_tok = _chunked_seq_nll(stock, seq_2k)
        stock_nll = stock_loss / max(stock_tok, 1)
    del stock
    torch.cuda.empty_cache()

    tiled = _load_eval_model(str(prep["conv_dir"]))
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        tiled_logits = tiled(input_ids=seq_2k.cuda(), use_cache=False).logits.detach()
        diff = (tiled_logits.float() - stock_logits.float()).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        del stock_logits, tiled_logits, diff
        tiled_loss, tiled_tok = _chunked_seq_nll(tiled, seq_2k)
        tiled_nll = tiled_loss / max(tiled_tok, 1)
        nll_diff = abs(tiled_nll - stock_nll)
        health_32k = _probe_32k_gdn2_health(tiled, seq)
    del tiled
    torch.cuda.empty_cache()

    assert mean_diff < 5e-2 and nll_diff < 1e-2 and max_diff < 1.5, (
        f"KL=0 tiled parity check failed: mean={mean_diff}, nll_diff={nll_diff}, max={max_diff}"
    )
    assert health_32k is not None
    assert health_32k["var_b"] < 1e-6 and health_32k["b_w_l2"] < 1e-6, health_32k
    assert math.isfinite(health_32k["max_state_norm_32k"])
    assert health_32k["max_state_norm_32k"] < 1e3, health_32k

    info = {
        "im_end_id": im_end_id,
        "eot_id": eot_id,
        "eos_ids": eos_ids,
        "parity_2k": {
            "stock_nll_2k": round(stock_nll, 5),
            "tiled_nll_2k": round(tiled_nll, 5),
            "nll_diff": round(nll_diff, 6),
            "mean_logit_diff": round(mean_diff, 6),
            "max_logit_diff": round(max_diff, 5),
        },
        "health_32k": health_32k,
    }
    print("KL0_STEP0_PARITY:", json.dumps(info), flush=True)
    return info


def _run_sft_logged(
    yaml_path: Path,
    model_path: str,
    output_dir: Path,
    max_steps: int,
    warmup_steps: int,
    *,
    save_steps: int,
    save_strategy: str,
    log_path: Path,
    extra_env: dict[str, str] | None = None,
) -> tuple[float, list[str]]:
    shutil.rmtree(output_dir, ignore_errors=True)
    cmd = [
        "python3",
        SFT_ENTRY,
        str(yaml_path),
        f"--model_name_or_path={model_path}",
        f"--output_dir={output_dir}",
        f"--max_steps={max_steps}",
        f"--warmup_steps={warmup_steps}",
        f"--save_steps={save_steps}",
        f"--save_strategy={save_strategy}",
        "--logging_steps=5",
        "--report_to=none",
    ]
    print("+", " ".join(cmd), "EXTRA_ENV:", extra_env or {}, flush=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    t0 = time.perf_counter()
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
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
    lr_groups_log: dict | None = None
    for line in lines:
        if "GDN2_GATE_LR_GROUPS:" in line:
            m = dict_pattern.search(line)
            if m:
                try:
                    lr_groups_log = json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
        if "'gdn2/" not in line and "'train_runtime'" not in line:
            continue
        m = dict_pattern.search(line)
        if not m:
            continue
        try:
            parsed = ast.literal_eval(m.group(0))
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
    return {
        "gdn2_logs": gdn2_logs,
        "train_summary": train_summary,
        "lr_groups": lr_groups_log,
    }


def stage2_calibrate(yaml_path: Path, conv_dir: Path) -> dict:
    cal_file = OUT_ROOT / "calibration.json"
    if cal_file.is_file():
        print("\n=== STAGE 2: REUSING CALIBRATION FROM OUT_ROOT ===", flush=True)
        cal = json.loads(cal_file.read_text())
        print("CALIBRATION_KL0_16K:", json.dumps(cal), flush=True)
        return cal

    bugfix_cal_file = BUGFIX_BUCKET / "calibration.json"
    assert bugfix_cal_file.is_file(), f"Missing {bugfix_cal_file}"
    bugfix_cal = json.loads(bugfix_cal_file.read_text())
    stock_cal = bugfix_cal["stock"]
    assert int(bugfix_cal["stock_steps"]) == 538, bugfix_cal

    print(
        "\n=== STAGE 2: COMPUTE-TIME CALIBRATION (DENSE KL=0 GDN2 + 5x GATE LR) ===",
        flush=True,
    )
    gdn2_env = {
        "HALO_GDN2_LOWRANK_DECAY_RANK": "0",
        "HALO_GDN2_GATE_LR_MULT": str(GATE_LR_MULT),
    }
    t_init, t_3, t_13 = 0.0, 0.0, 0.0
    for tag, steps, warmup in (("init", 1, 0), ("cal3", 3, 1), ("cal13", 13, 2)):
        out_dir = WORK_ROOT / f"{tag}-gdn2"
        log_path = WORK_ROOT / f"{tag}-gdn2.log"
        wall, _ = _run_sft_logged(
            yaml_path,
            str(conv_dir),
            out_dir,
            max_steps=steps,
            warmup_steps=warmup,
            save_steps=500,
            save_strategy="no",
            log_path=log_path,
            extra_env=gdn2_env,
        )
        shutil.rmtree(out_dir, ignore_errors=True)
        if tag == "init":
            t_init = wall
        elif tag == "cal3":
            t_3 = wall
        else:
            t_13 = wall

    sec_per_step = max((t_13 - t_3) / 10.0, 0.5)
    matched_steps = max(40, int(TIME_BUDGET_SEC // sec_per_step))
    warmup_steps = max(5, matched_steps // 10)
    cal = {
        "stock_source": str(bugfix_cal_file),
        "stock": stock_cal,
        "gdn2": {
            "wall_init_1_sec": round(t_init, 2),
            "wall_3_sec": round(t_3, 2),
            "wall_13_sec": round(t_13, 2),
            "steady_sec_per_step": round(sec_per_step, 3),
            "matched_steps": matched_steps,
            "warmup_steps": warmup_steps,
        },
        "stock_steps": int(stock_cal["matched_steps"]),
        "gdn2_time_steps": matched_steps,
        "equal_step_steps": max(int(stock_cal["matched_steps"]), matched_steps),
    }
    cal_file.write_text(json.dumps(cal, indent=2) + "\n")
    print("CALIBRATION_KL0_16K:", json.dumps(cal), flush=True)
    return cal


def stage3_train(yaml_path: Path, conv_dir: Path, cal: dict) -> dict:
    gdn2_time_steps = int(cal["gdn2_time_steps"])
    gdn2_full_steps = int(cal["equal_step_steps"])
    warmup = int(cal["gdn2"]["warmup_steps"])
    print(
        f"\n=== STAGE 3: TRAINING DENSE KL=0 GDN2 + 5x GATE LR "
        f"(TIME={gdn2_time_steps}, EQUAL-STEP={gdn2_full_steps}) ===",
        flush=True,
    )

    lora_dir = WORK_ROOT / "gdn2-lora"
    bucket_lora = OUT_ROOT / "gdn2-lora"
    log_path = WORK_ROOT / "gdn2-sft.log"
    req_ckpts = [f"checkpoint-{gdn2_full_steps}"]
    if gdn2_time_steps < gdn2_full_steps:
        req_ckpts.append(f"checkpoint-{gdn2_time_steps}")

    if all(
        (bucket_lora / c / "adapter_model.safetensors").is_file() for c in req_ckpts
    ):
        print(f"Reusing completed gdn2 adapter from {bucket_lora}", flush=True)
        shutil.rmtree(lora_dir, ignore_errors=True)
        shutil.copytree(bucket_lora, lora_dir)
        saved_log = bucket_lora / log_path.name
        log_lines = saved_log.read_text().splitlines() if saved_log.is_file() else []
        wall_sec = None
    else:
        extra_env = {
            "HALO_GDN2_LOWRANK_DECAY_RANK": "0",
            "HALO_GDN2_GATE_LR_MULT": str(GATE_LR_MULT),
            **(
                {"HALO_EXTRA_SAVE_STEP": str(gdn2_time_steps)}
                if gdn2_time_steps < gdn2_full_steps
                else {}
            ),
        }
        wall_sec, log_lines = _run_sft_logged(
            yaml_path,
            str(conv_dir),
            lora_dir,
            max_steps=gdn2_full_steps,
            warmup_steps=warmup,
            save_steps=gdn2_full_steps,
            save_strategy="steps",
            log_path=log_path,
            extra_env=extra_env,
        )
        if log_path.is_file():
            shutil.copy2(log_path, lora_dir / log_path.name)
        shutil.rmtree(bucket_lora, ignore_errors=True)
        shutil.copytree(lora_dir, bucket_lora)

    for req in req_ckpts:
        assert (lora_dir / req / "adapter_model.safetensors").is_file(), (
            f"Missing expected adapter {lora_dir / req}"
        )

    parsed = _parse_sft_log(log_lines)
    lr_groups = parsed["lr_groups"] or {}
    if lr_groups:
        assert float(lr_groups.get("gate_lr_mult", 0.0)) == GATE_LR_MULT, lr_groups
        assert int(lr_groups.get("gate_trainable_params", 0)) > 80_000_000, lr_groups

    state_file = lora_dir / f"checkpoint-{gdn2_full_steps}" / "trainer_state.json"
    logs = (
        json.loads(state_file.read_text()).get("log_history", [])
        if state_file.is_file()
        else []
    )
    losses = [entry["loss"] for entry in logs if "loss" in entry]
    train_summary = parsed["train_summary"]
    gdn2_logs = parsed["gdn2_logs"]
    result = {
        "max_steps": gdn2_full_steps,
        "time_matched_steps": gdn2_time_steps,
        "wall_sec": round(wall_sec, 2) if wall_sec is not None else None,
        "train_runtime": train_summary.get("train_runtime"),
        "train_loss": train_summary.get("train_loss"),
        "mean_token_accuracy": train_summary.get("mean_token_accuracy"),
        "num_unmasked_output_tokens_seen": train_summary.get(
            "num_unmasked_output_tokens_seen"
        ),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "lr_groups": lr_groups,
        "gdn2_metrics_samples": len(gdn2_logs),
        "gdn2_first": gdn2_logs[0] if gdn2_logs else None,
        "gdn2_mid": gdn2_logs[len(gdn2_logs) // 2] if gdn2_logs else None,
        "gdn2_last": gdn2_logs[-1] if gdn2_logs else None,
    }
    print("TRAIN_KL0_GDN2:", json.dumps(result), flush=True)
    return result


def _load_linear_attn_tensors(snapshot_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(snapshot_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in list(f.keys()):
                if ".linear_attn." in key:
                    norm_key = key.removeprefix("model.language_model.").removeprefix(
                        "model."
                    )
                    tensors[norm_key] = f.get_tensor(key)
    return tensors


def _layer_sort_key(key: str) -> int:
    m = re.search(r"layers\.(\d+)\.", key)
    return int(m.group(1)) if m else 0


def _audit_gate_deltas(
    base_dir: Path, merged_dir: Path, suffixes: tuple[str, ...]
) -> dict[str, dict]:
    before = _load_linear_attn_tensors(base_dir)
    after = _load_linear_attn_tensors(merged_dir)
    report: dict[str, dict] = {}
    for suffix in suffixes:
        rel_diffs: list[float] = []
        abs_diffs: list[float] = []
        channel_stds: list[float] = []
        matched = sorted((k for k in after if k.endswith(suffix)), key=_layer_sort_key)
        for key in matched:
            assert key in before, f"Missing {key} in {base_dir}"
            w0, w1 = before[key].float(), after[key].float()
            delta = float(torch.linalg.vector_norm(w1 - w0).item())
            denom = max(float(torch.linalg.vector_norm(w0).item()), 1e-8)
            rel_diffs.append(delta / denom)
            abs_diffs.append(delta)
            if (
                suffix
                in (
                    "in_proj_decay.weight",
                    "in_proj_erase.weight",
                    "in_proj_write.weight",
                )
                and w1.ndim == 2
                and w1.shape[0] % 16 == 0
            ):
                # Mean within-head std across the 128 tiled channels quantifies symmetry breaking from zero.
                channel_stds.append(
                    float(w1.view(16, -1, w1.shape[1]).std(dim=1).mean().item())
                )
        if rel_diffs:
            entry = {
                "layers": len(rel_diffs),
                "mean_rel_frob": round(sum(rel_diffs) / len(rel_diffs), 6),
                "max_rel_frob": round(max(rel_diffs), 6),
                "mean_abs_frob": round(sum(abs_diffs) / len(abs_diffs), 4),
            }
            if channel_stds:
                entry["mean_per_head_channel_std"] = round(
                    sum(channel_stds) / len(channel_stds), 6
                )
                entry["max_per_head_channel_std"] = round(max(channel_stds), 6)
            report[suffix] = entry
    return report


@torch.no_grad()
def _evaluate_checkpoint(
    name: str,
    model_path: str,
    revision: str | None,
    prep: dict,
    *,
    eos_ids: list[int],
    eot_id: int,
) -> dict:
    cache_dir = OUT_ROOT / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{name}.json"
    if cache_file.is_file():
        print(f"Reusing cached eval {cache_file}", flush=True)
        return json.loads(cache_file.read_text())

    model = _load_eval_model(model_path, revision=revision)
    tokenizer = prep["tokenizer"]
    gdn2_health_32k = _probe_32k_gdn2_health(model, prep["pg19_32k_seqs"][0])

    # 1. PG19 8K / 16K / 32K PPL
    pg19_loss = {"8k": 0.0, "16k": 0.0, "32k": 0.0}
    pg19_tok = {"8k": 0, "16k": 0, "32k": 0}
    for seq in prep["pg19_32k_seqs"]:
        for k, sl in (("8k", 8192), ("16k", 16384), ("32k", 32768)):
            ls, tc = _chunked_seq_nll(model, seq[:, :sl])
            pg19_loss[k] += ls
            pg19_tok[k] += tc
    pg19 = {
        k: {
            "loss": round(pg19_loss[k] / max(pg19_tok[k], 1), 4),
            "ppl": round(math.exp(pg19_loss[k] / max(pg19_tok[k], 1)), 3),
        }
        for k in pg19_loss
    }

    # 2. 60 Multi-turn Long-Context Bug-Fix prompts (fixed EOS + fixed extractor)
    long_jobs: list[tuple[str, str, str, list[str | None]]] = []
    long_decoded_samples: list[dict] = []
    for case in prep["long_eval_cases"]:
        inp = torch.tensor(
            case["prompt_ids"], dtype=torch.long, device="cuda"
        ).unsqueeze(0)
        attn = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=384,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=eot_id,
        )
        raw_out = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=False)
        decoded = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True)
        extracted = _extract_python_code(
            raw_out, fn_name=case["fn_name"], prompt_raw=case.get("prompt_raw")
        )
        long_jobs.append(
            (extracted, case["test_code"], case["fn_name"], case["stale_asts"])
        )
        if len(long_decoded_samples) < 3:
            long_decoded_samples.append(
                {
                    "id": case["id"],
                    "subtask": case["subtask"],
                    "length": case["length"],
                    "gen_tokens": int(gen.shape[1] - inp.shape[1]),
                    "decoded_head": decoded[:260],
                }
            )
        del inp, attn, gen

    # 3. 40 Short-Context HumanEval prompts (max_new_tokens=384 + fixed EOS)
    short_jobs: list[tuple[str, str, str, list[str | None]]] = []
    short_decoded_samples: list[dict] = []
    for case in prep["short_he_cases"]:
        inp = torch.tensor(
            case["prompt_ids"], dtype=torch.long, device="cuda"
        ).unsqueeze(0)
        attn = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=384,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=eot_id,
        )
        raw_out = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=False)
        decoded = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True)
        extracted = _extract_python_code(
            raw_out, fn_name=case["fn_name"], prompt_raw=case["prompt_raw"]
        )
        short_jobs.append((extracted, case["test_code"], case["fn_name"], []))
        if len(short_decoded_samples) < 2:
            short_decoded_samples.append(
                {
                    "id": case["id"],
                    "gen_tokens": int(gen.shape[1] - inp.shape[1]),
                    "decoded_head": decoded[:260],
                }
            )
        del inp, attn, gen

    # 4. 27 CoT RULER prompts
    ruler_raw: list[tuple[list[int], list[str], int, str]] = []
    for task, length, prompt_ids, expected, max_new in prep["ruler_cases"]:
        inp = torch.tensor(prompt_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        attn = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=eot_id,
        )
        ruler_raw.append((gen[0, inp.shape[1] :].tolist(), expected, length, task))
        del inp, attn, gen

    del model
    torch.cuda.empty_cache()

    with ProcessPoolExecutor(max_workers=6) as pool:
        long_res = list(pool.map(_grade_code_task, long_jobs))
        short_res = list(pool.map(_grade_code_task, short_jobs))

    by_len: dict[str, list[bool]] = {}
    by_subtask: dict[str, list[bool]] = {"bugfix_traceback": [], "spec_overwrite": []}
    for case, (passed, _, _) in zip(prep["long_eval_cases"], long_res, strict=True):
        by_len.setdefault(str(case["length"]), []).append(passed)
        by_subtask[case["subtask"]].append(passed)

    long_pass = [r[0] for r in long_res]
    long_syn = [r[1] for r in long_res]
    long_stale = [r[2] for r in long_res]
    short_pass = [r[0] for r in short_res]
    short_syn = [r[1] for r in short_res]

    for idx_s, srec in enumerate(long_decoded_samples):
        srec["passed"] = long_res[idx_s][0]
        srec["syntax_ok"] = long_res[idx_s][1]
    for idx_s, srec in enumerate(short_decoded_samples):
        srec["passed"] = short_res[idx_s][0]
        srec["syntax_ok"] = short_res[idx_s][1]

    ruler_cot = _score_cot_ruler(ruler_raw, tokenizer)

    result = {
        "gdn2_health_32k": gdn2_health_32k,
        "pg19": pg19,
        "bugfix_long": {
            "count": len(long_res),
            "pass_at_1": round(sum(long_pass) / max(len(long_pass), 1), 3),
            "syntax_valid_rate": round(sum(long_syn) / max(len(long_syn), 1), 3),
            "stale_copy_rate": round(sum(long_stale) / max(len(long_stale), 1), 3),
            "bugfix_traceback_pass": round(
                sum(by_subtask["bugfix_traceback"])
                / max(len(by_subtask["bugfix_traceback"]), 1),
                3,
            ),
            "spec_overwrite_pass": round(
                sum(by_subtask["spec_overwrite"])
                / max(len(by_subtask["spec_overwrite"]), 1),
                3,
            ),
            "by_len": {
                k: round(sum(v) / max(len(v), 1), 3)
                for k, v in sorted(by_len.items(), key=lambda x: int(x[0]))
            },
            "samples": long_decoded_samples,
        },
        "humaneval_short": {
            "count": len(short_res),
            "pass_at_1": round(sum(short_pass) / max(len(short_pass), 1), 3),
            "syntax_valid_rate": round(sum(short_syn) / max(len(short_syn), 1), 3),
            "samples": short_decoded_samples,
        },
        "ruler_cot": ruler_cot,
    }
    cache_file.write_text(json.dumps(result, indent=2) + "\n")
    return result


def stage4_merge_eval_gguf(prep: dict, cal: dict, preflight: dict) -> dict:
    print(
        "\n=== STAGE 4: MERGE, SYMMETRY AUDIT, FIXED-EOS 5-CKPT EVAL & GGUF ===",
        flush=True,
    )
    conv_dir: Path = prep["conv_dir"]
    gdn2_time_steps = int(cal["gdn2_time_steps"])
    gdn2_full_steps = int(cal["equal_step_steps"])

    # Reuse stock_sft-merged directly from BUGFIX_BUCKET (fallback to merging stock-lora)
    stock_merged = WORK_ROOT / "stock_sft-merged"
    shutil.rmtree(stock_merged, ignore_errors=True)
    bucket_stock_merged = BUGFIX_BUCKET / "stock_sft-merged"
    if (bucket_stock_merged / "config.json").is_file():
        print(f"Reusing stock_sft-merged from {bucket_stock_merged}", flush=True)
        shutil.copytree(bucket_stock_merged, stock_merged)
    else:
        stock_adapter = (
            BUGFIX_BUCKET / "stock-lora" / f"checkpoint-{cal['stock_steps']}"
        )
        assert (stock_adapter / "adapter_model.safetensors").is_file(), stock_adapter
        run_cmd(
            [
                "python3",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(stock_adapter),
                "--output_dir",
                str(stock_merged),
                "--dtype",
                "bf16",
            ]
        )

    merged_paths: dict[str, Path] = {"stock_sft": stock_merged}
    for label, step in (
        ("gdn2_kl0_sft_time", gdn2_time_steps),
        ("gdn2_kl0_sft_step", gdn2_full_steps),
    ):
        adir = WORK_ROOT / "gdn2-lora" / f"checkpoint-{step}"
        assert (adir / "adapter_model.safetensors").is_file(), adir
        mdir = WORK_ROOT / f"{label}-merged"
        shutil.rmtree(mdir, ignore_errors=True)
        run_cmd(
            [
                "python3",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(adir),
                "--output_dir",
                str(mdir),
                "--dtype",
                "bf16",
            ]
        )
        cfg = json.loads((mdir / "config.json").read_text())
        attn_t = cfg.get("text_config", cfg).get(
            "linear_attn_type", cfg.get("linear_attn_type")
        )
        assert attn_t == "gdn2", f"Lost linear_attn_type='gdn2' on {label}: {attn_t!r}"
        merged_paths[label] = mdir

    gdn2_suffixes = (
        "in_proj_decay.weight",
        "in_proj_erase.weight",
        "in_proj_write.weight",
        "conv1d.weight",
        "out_proj.weight",
        "A_log",
        "dt_bias",
    )
    weight_deltas = {
        "gdn2_kl0_step0": _audit_gate_deltas(conv_dir, conv_dir, gdn2_suffixes),
        "gdn2_kl0_sft_time": _audit_gate_deltas(
            conv_dir, merged_paths["gdn2_kl0_sft_time"], gdn2_suffixes
        ),
        "gdn2_kl0_sft_step": _audit_gate_deltas(
            conv_dir, merged_paths["gdn2_kl0_sft_step"], gdn2_suffixes
        ),
    }
    print("GATE_WEIGHT_DELTAS_KL0:", json.dumps(weight_deltas), flush=True)

    eos_ids = list(preflight["eos_ids"])
    eot_id = int(preflight["eot_id"])
    evals = {}
    for name, mpath, rev in (
        ("stock_step0", MODEL_ID, REVISION),
        ("gdn2_kl0_step0", str(conv_dir), None),
        ("stock_sft", str(merged_paths["stock_sft"]), None),
        ("gdn2_kl0_sft_time", str(merged_paths["gdn2_kl0_sft_time"]), None),
        ("gdn2_kl0_sft_step", str(merged_paths["gdn2_kl0_sft_step"]), None),
    ):
        evals[name] = _evaluate_checkpoint(
            name, mpath, rev, prep, eos_ids=eos_ids, eot_id=eot_id
        )
        print(f"EVAL_KL0_{name.upper()}:", json.dumps(evals[name]), flush=True)

    gguf_pkg = _ensure_gguf_pkg()
    gguf_path = WORK_ROOT / GGUF_FILENAME
    if gguf_path.exists():
        gguf_path.unlink()
    run_cmd(
        [
            "python3",
            "scripts/after_training/export_qwen3_5_gdn2_gguf.py",
            str(merged_paths["gdn2_kl0_sft_step"]),
            str(gguf_path),
        ],
        env={"PYTHONPATH": f"/workspace:{gguf_pkg}"},
    )
    gguf_info = _inspect_gguf(gguf_path)
    print("GGUF_KL0_INFO:", json.dumps(gguf_info), flush=True)

    return {
        "merged_paths": {k: str(v) for k, v in merged_paths.items()},
        "weight_deltas": weight_deltas,
        "evals": evals,
        "gguf": gguf_info,
    }


def _persist_outputs(summary: dict) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2) + "\n"
    (WORK_ROOT / "summary.json").write_text(text)
    (OUT_ROOT / "summary.json").write_text(text)

    gguf_src = WORK_ROOT / GGUF_FILENAME
    if gguf_src.is_file():
        shutil.copy2(gguf_src, OUT_ROOT / GGUF_FILENAME)

    for rel in ("gdn2_kl0_sft_time-merged", "gdn2_kl0_sft_step-merged"):
        src = WORK_ROOT / rel
        if src.is_dir():
            dst = OUT_ROOT / rel
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)


def main() -> None:
    prep = stage1_prepare_data()
    preflight = stage1_5_preflight(prep)
    cal = stage2_calibrate(prep["yaml_path"], prep["conv_dir"])
    train_res = stage3_train(prep["yaml_path"], prep["conv_dir"], cal)
    stage4 = stage4_merge_eval_gguf(prep, cal, preflight)
    stage4["gguf"]["bucket_path"] = str(OUT_ROOT / GGUF_FILENAME)
    summary = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "init_mode": "tiled (exact KL=0)",
        "learning_rate": LEARNING_RATE,
        "gate_lr_mult": GATE_LR_MULT,
        "lowrank_decay_rank": 0,
        "time_budget_sec": TIME_BUDGET_SEC,
        "stage1_data": prep["stats"],
        "stage1_5_preflight": preflight,
        "stage2_calibrate": cal,
        "stage3_train": train_res,
        "stage4_eval": stage4,
    }
    _persist_outputs(summary)
    print("SUMMARY_KL0_JSON:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exact KL=0 tiled dense GDN-2 + 5x gate LR sanity check with fixed EOS eval."
    )
    parser.add_argument("--dry-run", action="store_true")
    args, _ = parser.parse_known_args()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "init_mode": "tiled",
                    "gate_lr_mult": GATE_LR_MULT,
                    "lowrank_decay_rank": 0,
                    "lr": LEARNING_RATE,
                    "out_root": str(OUT_ROOT),
                }
            )
        )
    else:
        main()
