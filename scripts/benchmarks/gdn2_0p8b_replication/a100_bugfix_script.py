from __future__ import annotations

import argparse
import ast
import copy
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

OUT_ROOT = Path("/outputs/gdn2-0.8b-bugfix16k")
CONV_BUCKET_DIR = Path("/outputs/gdn2-0.8b-gate/converted-0.8b")
WORK_ROOT = Path("/tmp/gdn2-bugfix16k")
GGUF_PKG = Path("/tmp/gguf_pkg")
GGUF_FILENAME = "qwen35-0.8b-gdn2-bugfix16k-bf16.gguf"
SFT_ENTRY = str(PHASE1_DIR / "a100_bugfix_sft_entry.py")

MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TIME_BUDGET_SEC = 900.0
LEARNING_RATE = 4.0e-5
GATE_LR_MULT = 5.0
LOWRANK_DECAY_RANK = 128
EVAL_CHUNK_SIZE = 2048

LONG_EVAL_LENGTHS = (4096, 8192, 16384, 32768)
LONG_EVAL_PROBLEMS = 15
SHORT_HE_COUNT = 40
PG19_BOOKS = 4

TRAIN_BUGFIX_ROWS = 2200
TRAIN_CODE_CONT_ROWS = 1200
TRAIN_FW_CONT_ROWS = 400
TRAIN_KODCODE_POOL_TARGET = 3200

_UNSAFE_CODE_MARKERS = (
    "subprocess",
    "os.system",
    "socket",
    "urllib",
    "requests",
    "shutil.rmtree",
    "while True",
    "<|im_",
    "<|endoftext|>",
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


def _ensure_converted_checkpoint() -> Path:
    work_conv = WORK_ROOT / "converted-0.8b"
    shutil.rmtree(work_conv, ignore_errors=True)
    cfg_path = CONV_BUCKET_DIR / "config.json"
    if not cfg_path.is_file() or not any(CONV_BUCKET_DIR.glob("*.safetensors")):
        raise FileNotFoundError(
            f"Missing gentler converted checkpoint at {CONV_BUCKET_DIR}"
        )
    shutil.copytree(CONV_BUCKET_DIR, work_conv)
    cfg = json.loads((work_conv / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    assert text_cfg.get("linear_attn_type") == "gdn2", cfg
    return work_conv


def _extract_top_func_name(code: str) -> tuple[str | None, str | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, None
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not funcs:
        return None, None
    fn = funcs[-1]
    lines = code.splitlines()
    sig_line = f"def {fn.name}(" + ", ".join(a.arg for a in fn.args.args) + "):"
    if fn.lineno - 1 < len(lines) and lines[fn.lineno - 1].lstrip().startswith("def "):
        sig_line = lines[fn.lineno - 1].strip()
    return fn.name, sig_line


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


class _SingleNodeMutator(ast.NodeTransformer):
    def __init__(self, target_idx: int, transform_fn):
        self.target_idx = target_idx
        self.transform_fn = transform_fn
        self.seen = 0
        self.applied = False

    def visit(self, node):
        node = super().visit(node)
        replaced = self.transform_fn(node, self)
        return replaced if replaced is not None else node


def _generate_buggy_variants(code: str, rng: random.Random) -> list[tuple[str, str]]:
    try:
        base_tree = ast.parse(code)
    except SyntaxError:
        return []

    cmp_swap = {
        ast.Lt: ast.LtE,
        ast.LtE: ast.Lt,
        ast.Gt: ast.GtE,
        ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq,
        ast.NotEq: ast.Eq,
        ast.In: ast.NotIn,
    }
    bin_swap = {
        ast.Add: ast.Sub,
        ast.Sub: ast.Add,
        ast.Mult: ast.Add,
        ast.FloorDiv: ast.Mod,
    }

    def _mutate_cmp(node, state):
        if isinstance(node, ast.Compare) and node.ops and type(node.ops[0]) in cmp_swap:
            if state.seen == state.target_idx:
                node.ops[0] = cmp_swap[type(node.ops[0])]()
                state.applied = True
            state.seen += 1

    def _mutate_binop(node, state):
        if isinstance(node, ast.BinOp) and type(node.op) in bin_swap:
            if state.seen == state.target_idx:
                node.op = bin_swap[type(node.op)]()
                state.applied = True
            state.seen += 1

    def _mutate_const(node, state):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                if state.seen == state.target_idx:
                    state.applied = True
                    return ast.Constant(value=not node.value)
                state.seen += 1
            elif isinstance(node.value, int) and node.value in (0, 1, 2):
                if state.seen == state.target_idx:
                    state.applied = True
                    new_v = 1 if node.value == 0 else node.value - 1
                    return ast.Constant(value=new_v)
                state.seen += 1
        return None

    def _mutate_boolop(node, state):
        if isinstance(node, ast.BoolOp):
            if state.seen == state.target_idx:
                node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                state.applied = True
            state.seen += 1

    def _mutate_unary_return(node, state):
        if (
            isinstance(node, ast.Return)
            and node.value is not None
            and isinstance(node.value, ast.BinOp)
        ):
            if state.seen == state.target_idx:
                state.applied = True
                node.value = ast.BinOp(
                    left=node.value, op=ast.Add(), right=ast.Constant(value=1)
                )
                return node
            state.seen += 1
        return None

    strategies = [
        ("comparison boundary inverted", _mutate_cmp),
        ("arithmetic operator swapped", _mutate_binop),
        ("off-by-one / inverted constant", _mutate_const),
        ("boolean conjunction swapped", _mutate_boolop),
        ("return value shifted by +1", _mutate_unary_return),
    ]
    rng.shuffle(strategies)

    variants: list[tuple[str, str]] = []
    seen_srcs: set[str] = {code.strip()}
    for label, fn in strategies:
        for idx in range(3):
            tree_copy = copy.deepcopy(base_tree)
            mutator = _SingleNodeMutator(idx, fn)
            mutated = mutator.visit(tree_copy)
            if not mutator.applied:
                break
            ast.fix_missing_locations(mutated)
            src = ast.unparse(mutated)
            if src.strip() not in seen_srcs:
                seen_srcs.add(src.strip())
                variants.append((label, src))
            if len(variants) >= 8:
                return variants
    return variants


def _verify_eval_item(item: dict) -> dict | None:
    code = item["code"]
    test_code = item["test_code"]
    ok, _ = _run_python_tests(code, test_code, mode="asserts", timeout=2.5)
    if not ok:
        return None
    rng = random.Random(item["seed"])
    verified_bugs: list[tuple[str, str, str]] = []
    for bug_desc, mutated_src in _generate_buggy_variants(code, rng):
        if len(mutated_src) > 2000:
            continue
        passed, tb = _run_python_tests(
            mutated_src, test_code, mode="asserts", timeout=2.5
        )
        if not passed and tb and "TimeoutError" not in tb:
            verified_bugs.append((bug_desc, mutated_src, tb))
        if len(verified_bugs) >= 2:
            break
    if len(verified_bugs) < 2:
        return None
    item["bugs"] = verified_bugs
    return item


def _verify_kodcode_item(item: dict) -> dict | None:
    sol = item["solution"]
    test_code = item["test"]
    ok, _ = _run_python_tests(sol, test_code, mode="pytest", timeout=2.0)
    if not ok:
        return None

    rng = random.Random(item["seed"])
    verified_bugs: list[tuple[str, str, str]] = []
    for label, trial_code in item.get("failed_trials", []):
        if any(m in trial_code for m in _UNSAFE_CODE_MARKERS):
            continue
        passed, tb = _run_python_tests(
            trial_code, test_code, mode="pytest", timeout=2.0
        )
        if not passed and tb and "TimeoutError" not in tb:
            verified_bugs.append((label, trial_code.strip(), tb))
        if len(verified_bugs) >= 2:
            break

    if len(verified_bugs) < 2:
        for bug_desc, mutated_src in _generate_buggy_variants(sol, rng):
            passed, tb = _run_python_tests(
                mutated_src, test_code, mode="pytest", timeout=2.0
            )
            if not passed and tb and "TimeoutError" not in tb:
                verified_bugs.append((bug_desc, mutated_src, tb))
            if len(verified_bugs) >= 2:
                break

    if not verified_bugs:
        return None
    return {
        "id": item["id"],
        "fn_name": item["fn_name"],
        "sig_line": item["sig_line"],
        "spec": item["spec"],
        "solution": sol.strip(),
        "test": test_code,
        "bugs": verified_bugs,
    }


def _clean_prompt_str(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()[:80]


def _render_bugfix_chat_prompt(
    tokenizer,
    *,
    prefix: str,
    modules: list[tuple[str, str]],
    suffix: str,
    target_tokens: int,
) -> list[int]:
    overhead = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    mid_budget = max(128, target_tokens - len(prefix_ids) - len(suffix_ids) - overhead)

    mid_chunks: list[str] = []
    used = 0
    for mod_path, mod_code in modules:
        block = f"\n# --- file: {mod_path} ---\n```python\n{mod_code.strip()}\n```\n"
        btoks = len(tokenizer.encode(block, add_special_tokens=False))
        if used + btoks > mid_budget:
            rem_chars = max(0, (mid_budget - used) * 3)
            if rem_chars > 120:
                mid_chunks.append(block[:rem_chars] + "\n# [truncated module]\n```\n")
            break
        mid_chunks.append(block)
        used += btoks

    content = prefix + "".join(mid_chunks) + suffix
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if len(ids) > target_tokens + 64:
        # Fallback safeguard in case BPE merges differ slightly
        excess = len(ids) - target_tokens
        trimmed_mid = "".join(mid_chunks)
        if trimmed_mid:
            cut = max(0, len(trimmed_mid) - excess * 4)
            content = prefix + trimmed_mid[:cut] + suffix
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(rendered, add_special_tokens=False)
    return ids


def _build_bugfix_texts(
    *,
    mode: Literal["bugfix_traceback", "spec_overwrite"],
    spec: str,
    attempt1_code: str,
    tb1: str,
    attempt1_desc: str,
    attempt2_code: str,
    tb2: str,
    fn_name: str,
) -> tuple[str, str]:
    if mode == "spec_overwrite":
        prefix = (
            "[Version 1 — Initial Spec Draft (Superseded)]\n"
            f"Function: `{fn_name}`\n"
            f"Legacy behavior note: earlier draft with {attempt1_desc}.\n"
            f"```python\n{attempt1_code}\n```\n\n"
            "Below are unrelated sibling modules in the same Python workspace:\n"
        )
        suffix = (
            "\n[Spec Revision 2 — Patch Attempt Failing Authoritative Unit Tests]\n"
            f"```python\n{attempt2_code}\n```\n"
            f"Test Output (Attempt 2):\n```\n{tb2}\n```\n\n"
            "[Final Spec Revision — Authoritative Requirements]\n"
            f"{spec}\n\n"
            "Ignore the superseded Version 1 code and fix Attempt 2 to pass all authoritative tests.\n"
            "Return ONLY the complete corrected Python code inside a single ```python ... ``` block."
        )
    else:
        prefix = (
            "[Problem Specification]\n"
            f"{spec}\n\n"
            "[Attempt 1 — Failing Implementation]\n"
            f"```python\n{attempt1_code}\n```\n"
            "[Test Output 1]\n"
            f"```\n{tb1}\n```\n\n"
            "Here are sibling utility modules in the repository:\n"
        )
        suffix = (
            "\n[Attempt 2 — Revised Implementation Still Failing Tests]\n"
            f"```python\n{attempt2_code}\n```\n"
            "[Test Output 2]\n"
            f"```\n{tb2}\n```\n\n"
            f"Fix `{fn_name}` so it resolves all test failures cleanly.\n"
            "Return ONLY the complete corrected Python code inside a single ```python ... ``` block."
        )
    return prefix, suffix


def _format_long_training_messages(
    tokenizer,
    item: dict,
    modules: list[tuple[str, str]],
    *,
    mode: Literal["bugfix_traceback", "spec_overwrite"],
    target_tokens: int,
) -> list[dict[str, str]] | None:
    bugs = item["bugs"]
    b1_desc, b1_code, tb1 = bugs[0]
    if len(bugs) >= 2:
        _, b2_code, tb2 = bugs[1]
    else:
        b2_code, tb2 = b1_code, tb1
    spec_text = f"{item['sig_line']}\n{item['spec']}"
    prefix, suffix = _build_bugfix_texts(
        mode=mode,
        spec=spec_text,
        attempt1_code=b1_code,
        tb1=tb1,
        attempt1_desc=b1_desc,
        attempt2_code=b2_code,
        tb2=tb2,
        fn_name=item["fn_name"],
    )

    overhead = 128 + len(tokenizer.encode(item["solution"], add_special_tokens=False))
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    mid_budget = max(128, target_tokens - overhead - len(prefix_ids) - len(suffix_ids))

    mid_chunks: list[str] = []
    used = 0
    for mod_path, mod_code in modules:
        if mod_code.strip() == item["solution"].strip():
            continue
        block = f"\n# --- file: {mod_path} ---\n```python\n{mod_code}\n```\n"
        btoks = len(tokenizer.encode(block, add_special_tokens=False))
        if used + btoks > mid_budget:
            break
        mid_chunks.append(block)
        used += btoks
    if not mid_chunks:
        return None
    user_content = prefix + "".join(mid_chunks) + suffix
    if "<|im_" in user_content or "<|endoftext|>" in user_content:
        return None
    asst_content = f"```python\n{item['solution']}\n```"
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": asst_content},
    ]


def _collect_fineweb_rows(tokenizer, target_rows: int) -> list[dict]:
    from datasets import load_dataset

    fw_stream = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    t0 = time.perf_counter()
    cand_texts: list[str] = []
    rows: list[dict] = []
    streamed = 0

    def _flush() -> None:
        if not cand_texts:
            return
        enc = tokenizer(
            cand_texts, add_special_tokens=False, truncation=False, padding=False
        )
        for ids in enc["input_ids"]:
            if len(rows) >= target_rows:
                break
            if len(ids) < 6000:
                continue
            clipped = ids[:14000]
            split_idx = max(512, min(len(clipped) // 5, 2800))
            p_txt = tokenizer.decode(
                clipped[:split_idx], skip_special_tokens=True
            ).strip()
            c_txt = tokenizer.decode(
                clipped[split_idx:], skip_special_tokens=True
            ).strip()
            if (
                not p_txt
                or not c_txt
                or "<|im_" in p_txt
                or "<|endoftext|>" in p_txt
                or "<|im_" in c_txt
                or "<|endoftext|>" in c_txt
            ):
                continue
            rows.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Continue the following text naturally in the same style and topic:\n\n"
                            + p_txt,
                        },
                        {"role": "assistant", "content": c_txt},
                    ],
                    "tok_len": len(clipped) + 40,
                    "asst_len": len(clipped) - split_idx,
                }
            )
        cand_texts.clear()

    for row in fw_stream:
        streamed += 1
        txt = row.get("text")
        if (
            isinstance(txt, str)
            and len(txt) >= 18000
            and "<|im_" not in txt
            and "<|endoftext|>" not in txt
        ):
            cand_texts.append(txt)
            if len(cand_texts) >= 64:
                _flush()
        if (
            len(rows) >= target_rows
            or streamed >= 250_000
            or (time.perf_counter() - t0) > 180.0
        ):
            break
    if len(rows) < target_rows:
        _flush()
    print(
        f"FINEWEB_COLLECTED: rows={len(rows)}, streamed={streamed}, sec={time.perf_counter() - t0:.1f}",
        flush=True,
    )
    return rows


def _render_conversation_asst_tokens(
    messages: list[dict[str, str]], tokenizer
) -> tuple[int, int]:
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    marker = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"
    tot = 0
    asst = 0
    pos = 0
    while pos < len(full_text):
        start = full_text.find(marker, pos)
        if start == -1:
            tot += len(tokenizer.encode(full_text[pos:], add_special_tokens=False))
            break
        prefix_end = start + len(marker)
        tot += len(
            tokenizer.encode(full_text[pos:prefix_end], add_special_tokens=False)
        )
        end = full_text.find(end_marker, prefix_end)
        end = len(full_text) if end == -1 else end + len(end_marker)
        ans_len = len(
            tokenizer.encode(full_text[prefix_end:end], add_special_tokens=False)
        )
        tot += ans_len
        asst += ans_len
        pos = end
    return tot, asst


def _write_sft_yaml(train_jsonl: Path) -> Path:
    yaml_path = WORK_ROOT / "bugfix-16k.yaml"
    yaml_text = f"""# Qwen3.5-0.8B 16K Multi-Turn Python Bug-Fix + Codebase/FineWeb Continuation SFT.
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

output_dir: checkpoints/qwen3.5-0.8b-bugfix-16k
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


def stage1_prepare_data() -> dict:
    print(
        "\n=== STAGE 1: MULTI-TURN PYTHON BUG-FIX DATA & DISJOINT EVAL ===", flush=True
    )
    from datasets import load_dataset
    from transformers import AutoTokenizer

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    conv_dir = _ensure_converted_checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)

    eval_suite_cache = OUT_ROOT / "eval_suite.json"
    stats_cache = OUT_ROOT / "stage1_stats.json"
    bucket_train_jsonl = OUT_ROOT / "mixed_bugfix_16k_train.jsonl"
    train_jsonl = WORK_ROOT / "mixed_bugfix_16k_train.jsonl"
    yaml_path = _write_sft_yaml(train_jsonl)

    if (
        eval_suite_cache.is_file()
        and stats_cache.is_file()
        and bucket_train_jsonl.is_file()
    ):
        print(
            "Reusing saved eval_suite.json, stage1_stats.json & mixed_bugfix_16k_train.jsonl from OUT_ROOT.",
            flush=True,
        )
        shutil.copy2(bucket_train_jsonl, train_jsonl)
        suite = json.loads(eval_suite_cache.read_text())
        suite["pg19_32k_seqs"] = [
            torch.tensor(seq, dtype=torch.long).unsqueeze(0)
            for seq in suite["pg19_32k_seqs"]
        ]
        stats = json.loads(stats_cache.read_text())
        return {
            "stats": stats,
            "conv_dir": conv_dir,
            "yaml_path": yaml_path,
            "tokenizer": tokenizer,
            **suite,
        }

    # 1. Held-out Eval Problems FIRST (MBPP test/validation/prompt + HumanEval test)
    mbpp_test = list(
        load_dataset("google-research-datasets/mbpp", "full", split="test")
    )
    mbpp_val = list(
        load_dataset("google-research-datasets/mbpp", "full", split="validation")
    )
    mbpp_prompt = list(
        load_dataset("google-research-datasets/mbpp", "full", split="prompt")
    )
    he_test = list(
        load_dataset("openai/openai_humaneval", "openai_humaneval", split="test")
    )

    eval_blocklist_names: set[str] = set()
    eval_blocklist_prompts: set[str] = set()
    sibling_pool: list[tuple[str, str, str]] = []

    raw_mbpp_cands: list[dict] = []
    for row in mbpp_test:
        fn_name, sig = _extract_top_func_name(row["code"])
        if fn_name and sig:
            eval_blocklist_names.add(fn_name)
            eval_blocklist_prompts.add(_clean_prompt_str(row["text"]))
            tests = list(row["test_list"])
            setup = (row.get("test_setup_code") or "").strip()
            test_code = (setup + "\n" if setup else "") + "\n".join(tests)
            raw_mbpp_cands.append(
                {
                    "id": f"mbpp_{row['task_id']}",
                    "source": "mbpp_test",
                    "fn_name": fn_name,
                    "sig_line": sig,
                    "spec": (
                        f"{row['text'].strip()}\nRequired signature:\n`{sig}`\n"
                        f"Example check: `{tests[0]}`"
                    ),
                    "code": row["code"].strip(),
                    "test_code": test_code,
                    "seed": 5000 + int(row["task_id"]),
                }
            )

    for row in mbpp_val + mbpp_prompt:
        fn_name, _ = _extract_top_func_name(row["code"])
        if fn_name and "<|im_" not in row["code"]:
            eval_blocklist_names.add(fn_name)
            sibling_pool.append((fn_name, f"utils/{fn_name}.py", row["code"].strip()))

    raw_he_cands: list[dict] = []
    for idx, row in enumerate(he_test):
        fn_name = row["entry_point"]
        eval_blocklist_names.add(fn_name)
        eval_blocklist_prompts.add(_clean_prompt_str(row["prompt"]))
        full_code = (row["prompt"] + row["canonical_solution"]).strip()
        test_code = row["test"] + f"\ncheck({fn_name})\n"
        raw_he_cands.append(
            {
                "id": row["task_id"],
                "source": "humaneval",
                "fn_name": fn_name,
                "sig_line": f"def {fn_name}(...)",
                "spec": row["prompt"].strip(),
                "prompt_raw": row["prompt"],
                "code": full_code,
                "test_code": test_code,
                "seed": 9000 + idx,
            }
        )

    rng_eval = random.Random(42)
    rng_eval.shuffle(raw_mbpp_cands)
    rng_eval.shuffle(raw_he_cands)

    with ProcessPoolExecutor(max_workers=8) as pool:
        verified_mbpp = [
            x for x in pool.map(_verify_eval_item, raw_mbpp_cands[:40]) if x
        ]
        verified_he = [x for x in pool.map(_verify_eval_item, raw_he_cands[:80]) if x]

    long_mbpp = verified_mbpp[:8]
    long_he = verified_he[:7]
    long_probs = long_mbpp + long_he
    assert len(long_probs) >= 12, (
        f"Too few verified long eval problems: {len(long_probs)}"
    )
    long_probs = long_probs[:LONG_EVAL_PROBLEMS]
    long_he_ids = {p["id"] for p in long_he}

    short_he_pool = [p for p in verified_he[7:] if p["id"] not in long_he_ids]
    assert len(short_he_pool) >= SHORT_HE_COUNT, (
        f"Too few disjoint HumanEval short problems: {len(short_he_pool)}"
    )
    short_he_pool = short_he_pool[:SHORT_HE_COUNT]
    assert not ({p["id"] for p in short_he_pool} & long_he_ids)

    # Extra clean eval siblings from unused mbpp_test items (never overlap target)
    used_long_fns = {p["fn_name"] for p in long_probs}
    for cand in raw_mbpp_cands[40:]:
        if cand["fn_name"] not in used_long_fns and "<|im_" not in cand["code"]:
            sibling_pool.append(
                (cand["fn_name"], f"helpers/{cand['fn_name']}.py", cand["code"])
            )

    long_eval_cases: list[dict] = []
    for len_idx, length in enumerate(LONG_EVAL_LENGTHS):
        target_tokens = length - 512
        for prob_idx, prob in enumerate(long_probs):
            subtask: Literal["bugfix_traceback", "spec_overwrite"] = (
                "bugfix_traceback"
                if (prob_idx + len_idx) % 2 == 0
                else "spec_overwrite"
            )
            b1_desc, b1_code, tb1 = prob["bugs"][0]
            _, b2_code, tb2 = prob["bugs"][1]
            prefix, suffix = _build_bugfix_texts(
                mode=subtask,
                spec=prob["spec"],
                attempt1_code=b1_code,
                tb1=tb1,
                attempt1_desc=b1_desc,
                attempt2_code=b2_code,
                tb2=tb2,
                fn_name=prob["fn_name"],
            )
            mod_rng = random.Random(30000 + length * 13 + prob_idx)
            sibs = [
                m
                for fn, mp, mc in sibling_pool
                if fn != prob["fn_name"]
                for m in [(mp, mc)]
            ]
            mod_rng.shuffle(sibs)
            # Repeat deterministic renamed views if needed so 32K is always filled cleanly
            expanded_sibs: list[tuple[str, str]] = []
            round_id = 0
            approx_chars = 0
            while approx_chars < length * 5 and sibs:
                for mp, mc in sibs:
                    tag_path = mp if round_id == 0 else f"pkg_v{round_id}/{mp}"
                    expanded_sibs.append((tag_path, mc))
                    approx_chars += len(mc) + 40
                    if approx_chars >= length * 5:
                        break
                round_id += 1
            prompt_ids = _render_bugfix_chat_prompt(
                tokenizer,
                prefix=prefix,
                modules=expanded_sibs,
                suffix=suffix,
                target_tokens=target_tokens,
            )
            long_eval_cases.append(
                {
                    "id": prob["id"],
                    "source": prob["source"],
                    "subtask": subtask,
                    "length": length,
                    "fn_name": prob["fn_name"],
                    "prompt_ids": prompt_ids,
                    "prompt_raw": prob.get("prompt_raw"),
                    "test_code": prob["test_code"],
                    "stale_asts": [
                        _ast_canonical(b1_code),
                        _ast_canonical(b2_code),
                    ],
                }
            )

    short_he_cases: list[dict] = []
    for prob in short_he_pool:
        user_msg = (
            "Complete the following Python function so all edge cases and docstring tests pass.\n"
            f"```python\n{prob['spec']}\n```\n"
            "Return ONLY the complete Python code inside a single ```python ... ``` block."
        )
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        short_he_cases.append(
            {
                "id": prob["id"],
                "fn_name": prob["fn_name"],
                "prompt_raw": prob["prompt_raw"],
                "prompt_ids": tokenizer.encode(rendered, add_special_tokens=False),
                "test_code": prob["test_code"],
            }
        )

    # 2. PG19 4-book 32K raw LM check
    raw_pg19 = load_dataset("emozilla/pg19-test", split="test")
    pg19_32k_seqs: list[list[int]] = []
    for row in raw_pg19:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(ids) >= 32768:
            pg19_32k_seqs.append(ids[:32768])
        if len(pg19_32k_seqs) >= PG19_BOOKS:
            break
    assert len(pg19_32k_seqs) == PG19_BOOKS

    # 3. Stream & verify DISJOINT KodCode-V1 training pool
    kc_stream = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
    kc_candidates: list[dict] = []
    streamed_kc = 0
    seen_train_fns: set[str] = set()
    t0_kc = time.perf_counter()
    for row in kc_stream:
        streamed_kc += 1
        subset = str(row.get("subset", "")).lower()
        if "mbpp" in subset or "humaneval" in subset:
            continue
        if row.get("gpt_difficulty") not in ("easy", "medium"):
            continue
        sol = row.get("solution") or ""
        test_code = row.get("test") or ""
        q = row.get("question") or ""
        if not (120 <= len(sol) <= 1400) or "pytest.mark." in test_code:
            continue
        if any(m in sol or m in test_code or m in q for m in _UNSAFE_CODE_MARKERS):
            continue
        fn_name, sig_line = _extract_top_func_name(sol)
        if not fn_name or not sig_line:
            continue
        if fn_name in eval_blocklist_names or fn_name in seen_train_fns:
            continue
        if _clean_prompt_str(q) in eval_blocklist_prompts:
            continue
        seen_train_fns.add(fn_name)
        failed_trials = []
        trials = row.get("trials") or {}
        if isinstance(trials, dict):
            for tval in trials.values():
                if (
                    isinstance(tval, dict)
                    and tval.get("test_result") != "Pass"
                    and isinstance(tval.get("solution_code"), str)
                    and len(tval["solution_code"]) <= 1800
                ):
                    failed_trials.append(
                        ("previous failing attempt", tval["solution_code"])
                    )
                    if len(failed_trials) >= 3:
                        break
        kc_candidates.append(
            {
                "id": str(row.get("question_id") or f"kc-{streamed_kc}"),
                "fn_name": fn_name,
                "sig_line": sig_line,
                "spec": q.strip(),
                "solution": sol,
                "test": test_code,
                "failed_trials": failed_trials,
                "seed": 40000 + len(kc_candidates),
            }
        )
        if (
            len(kc_candidates) >= TRAIN_KODCODE_POOL_TARGET
            or streamed_kc >= 40_000
            or (time.perf_counter() - t0_kc) > 180.0
        ):
            break

    with ProcessPoolExecutor(max_workers=10) as pool:
        verified_kc = [x for x in pool.map(_verify_kodcode_item, kc_candidates) if x]

    print(
        f"KODCODE_VERIFIED: {len(verified_kc)}/{len(kc_candidates)} candidates "
        f"(streamed={streamed_kc}) in {time.perf_counter() - t0_kc:.1f}s",
        flush=True,
    )
    assert len(verified_kc) >= 1000, (
        f"Too few verified KodCode problems: {len(verified_kc)}"
    )
    train_fn_names = {x["fn_name"] for x in verified_kc}
    assert not (train_fn_names & eval_blocklist_names), "Train/eval fn_name leakage!"

    # Build ~2,200 multi-turn bug-fix training rows across 4K, 8K, 14K
    rng_train = random.Random(42)
    shuffled_kc = list(verified_kc)
    rng_train.shuffle(shuffled_kc)
    mod_entries = [(f"src/{x['fn_name']}.py", x["solution"]) for x in verified_kc]

    bugfix_rows: list[dict] = []
    train_lengths = (4096, 8192, 14336)
    for row_i in range(TRAIN_BUGFIX_ROWS):
        item = shuffled_kc[row_i % len(shuffled_kc)]
        t_len = train_lengths[row_i % len(train_lengths)]
        mode: Literal["bugfix_traceback", "spec_overwrite"] = (
            "bugfix_traceback" if (row_i % 10) < 7 else "spec_overwrite"
        )
        sample_sibs = rng_train.sample(mod_entries, min(65, len(mod_entries)))
        msgs = _format_long_training_messages(
            tokenizer, item, sample_sibs, mode=mode, target_tokens=t_len
        )
        if msgs is not None:
            bugfix_rows.append({"messages": msgs, "kind": f"bugfix_{mode}"})

    # Build ~1,200 clean 6K-14K Python codebase continuation rows
    code_cont_rows: list[dict] = []
    for row_i in range(TRAIN_CODE_CONT_ROWS):
        chunk_mods = rng_train.sample(mod_entries, min(36, len(mod_entries)))
        parts = [f"# === module: {mp} ===\n{mc}\n" for mp, mc in chunk_mods]
        full_src = "\n".join(parts)
        ids = tokenizer.encode(full_src, add_special_tokens=False)
        if len(ids) < 6000:
            # Top up if modules happened to be short
            extra_mods = rng_train.sample(mod_entries, min(36, len(mod_entries)))
            full_src += "\n" + "\n".join(
                f"# === module_extra: {mp} ===\n{mc}\n" for mp, mc in extra_mods
            )
            ids = tokenizer.encode(full_src, add_special_tokens=False)
        if len(ids) < 5000:
            continue
        clipped = ids[:14000]
        split_idx = max(512, min(len(clipped) // 5, 2800))
        p_txt = tokenizer.decode(clipped[:split_idx], skip_special_tokens=True).strip()
        c_txt = tokenizer.decode(clipped[split_idx:], skip_special_tokens=True).strip()
        if p_txt and c_txt and "<|im_" not in p_txt and "<|im_" not in c_txt:
            code_cont_rows.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Continue implementing the remaining Python modules cleanly in the same style:\n\n```python\n"
                            + p_txt
                            + "\n```",
                        },
                        {"role": "assistant", "content": f"```python\n{c_txt}\n```"},
                    ],
                    "kind": "code_cont",
                }
            )

    fw_rows = _collect_fineweb_rows(tokenizer, TRAIN_FW_CONT_ROWS)
    all_train = bugfix_rows + code_cont_rows + fw_rows
    rng_train.shuffle(all_train)

    # Measure empirical supervised token ratio on a deterministic 400-row sample
    samp = rng_train.sample(all_train, min(400, len(all_train)))
    samp_tot, samp_asst = 0, 0
    for r in samp:
        t, a = _render_conversation_asst_tokens(r["messages"], tokenizer)
        samp_tot += t
        samp_asst += a
    est_sup_ratio = samp_asst / max(samp_tot, 1)

    with train_jsonl.open("w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    shutil.copy2(train_jsonl, bucket_train_jsonl)

    suite = {
        "long_eval_cases": long_eval_cases,
        "short_he_cases": short_he_cases,
        "pg19_32k_seqs": pg19_32k_seqs,
    }
    eval_suite_cache.write_text(json.dumps(suite))
    stats = {
        "conv_dir": str(conv_dir),
        "yaml_path": str(yaml_path),
        "train_jsonl": str(train_jsonl),
        "kodcode_verified": len(verified_kc),
        "bugfix_rows": len(bugfix_rows),
        "code_cont_rows": len(code_cont_rows),
        "fineweb_rows": len(fw_rows),
        "mixed_total_rows": len(all_train),
        "est_sup_ratio": round(est_sup_ratio, 4),
        "eval_long_count": len(long_eval_cases),
        "eval_short_he_count": len(short_he_cases),
        "pg19_books": len(pg19_32k_seqs),
    }
    stats_cache.write_text(json.dumps(stats, indent=2) + "\n")
    print("STAGE1_BUGFIX_DATA_STATS:", json.dumps(stats), flush=True)

    suite["pg19_32k_seqs"] = [
        torch.tensor(seq, dtype=torch.long).unsqueeze(0) for seq in pg19_32k_seqs
    ]
    return {
        "stats": stats,
        "conv_dir": conv_dir,
        "yaml_path": yaml_path,
        "tokenizer": tokenizer,
        **suite,
    }


def _load_eval_model(
    model_path: str, revision: str | None = None, *, lowrank_decay_rank: int = 0
):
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
    if lowrank_decay_rank > 0:
        from a100_bugfix_sft_entry import convert_gdn2_to_lowrank_decay

        convert_gdn2_to_lowrank_decay(model, lowrank_decay_rank)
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


def _extract_python_code(
    decoded: str, *, fn_name: str, prompt_raw: str | None = None
) -> str:
    text = decoded.split("</think>")[-1].strip()
    blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    if blocks:
        for blk in reversed(blocks):
            if f"def {fn_name}" in blk:
                candidate = blk.strip()
                break
        else:
            candidate = blocks[-1].strip()
    else:
        candidate = text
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


@torch.no_grad()
def _evaluate_checkpoint(
    name: str,
    model_path: str,
    revision: str | None,
    prep: dict,
    *,
    lowrank_decay_rank: int = 0,
) -> dict:
    cache_dir = OUT_ROOT / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{name}.json"
    if cache_file.is_file():
        print(f"Reusing cached eval {cache_file}", flush=True)
        return json.loads(cache_file.read_text())

    model = _load_eval_model(
        model_path, revision=revision, lowrank_decay_rank=lowrank_decay_rank
    )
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

    # 2. 60 Multi-turn Long-Context Bug-Fix prompts (max_new_tokens=384)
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
            pad_token_id=tokenizer.eos_token_id,
        )
        decoded = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True)
        extracted = _extract_python_code(
            decoded, fn_name=case["fn_name"], prompt_raw=case.get("prompt_raw")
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
                    "decoded_head": decoded[:260],
                }
            )
        del inp, attn, gen

    # 3. 40 Short-Context HumanEval prompts (max_new_tokens=256)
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
            max_new_tokens=256,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        decoded = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=True)
        extracted = _extract_python_code(
            decoded, fn_name=case["fn_name"], prompt_raw=case["prompt_raw"]
        )
        short_jobs.append((extracted, case["test_code"], case["fn_name"], []))
        if len(short_decoded_samples) < 2:
            short_decoded_samples.append(
                {
                    "id": case["id"],
                    "decoded_head": decoded[:260],
                }
            )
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
    }
    cache_file.write_text(json.dumps(result, indent=2) + "\n")
    return result


def stage1_5_preflight(prep: dict) -> dict:
    print(
        "\n=== STAGE 1.5: LOW-RANK SVD PARITY, EXECUTION GRADER & STOCK BASELINE ===",
        flush=True,
    )
    # 1. Execution grader sanity check
    ok_true, _ = _run_python_tests(
        "def f(x): return x + 1", "assert f(2) == 3", mode="asserts"
    )
    ok_false, tb = _run_python_tests(
        "def f(x): return x", "assert f(2) == 3", mode="asserts"
    )
    assert ok_true and (not ok_false) and "AssertionError" in tb

    # 2. Low-rank SVD parity check against dense converted-0.8b at 2K & 32K
    dense = _load_eval_model(str(prep["conv_dir"]), lowrank_decay_rank=0)
    seq = prep["pg19_32k_seqs"][0]
    seq_2k = seq[:, :2048]
    with torch.no_grad():
        dense_logits = dense(input_ids=seq_2k.cuda(), use_cache=False).logits.detach()
        dense_loss, dense_tok = _chunked_seq_nll(dense, seq_2k)
        dense_nll = dense_loss / max(dense_tok, 1)
    from a100_bugfix_sft_entry import convert_gdn2_to_lowrank_decay

    svd_stats = convert_gdn2_to_lowrank_decay(dense, LOWRANK_DECAY_RANK)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        lr_logits = dense(input_ids=seq_2k.cuda(), use_cache=False).logits.detach()
        diff = (lr_logits.float() - dense_logits.float()).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())
        del dense_logits, lr_logits, diff
        lr_loss, lr_tok = _chunked_seq_nll(dense, seq_2k)
        lr_nll = lr_loss / max(lr_tok, 1)
        nll_diff = abs(lr_nll - dense_nll)
        parity = {
            "max_diff": round(max_diff, 5),
            "mean_diff": round(mean_diff, 6),
            "dense_nll_2k": round(dense_nll, 5),
            "lr_nll_2k": round(lr_nll, 5),
            "nll_diff": round(nll_diff, 6),
        }
        print("LOWRANK_PARITY:", json.dumps(parity), flush=True)
        assert mean_diff < 5e-2 and nll_diff < 5e-2 and max_diff < 1.5, (
            f"SVD low-rank parity check failed: {parity}"
        )
        ls, tc = _chunked_seq_nll(dense, seq)
        gen = dense.generate(
            input_ids=seq.cuda(),
            attention_mask=torch.ones_like(seq.cuda()),
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
            pad_token_id=prep["tokenizer"].eos_token_id,
        )
    avg_nll = ls / max(tc, 1)
    assert math.isfinite(avg_nll) and list(gen.shape) == [1, 32772]
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    del dense, gen
    torch.cuda.empty_cache()

    # 3. Measure stock_step0 early so we catch non-calibrated benchmark before 50m SFT
    stock_step0 = _evaluate_checkpoint(
        "stock_step0", MODEL_ID, REVISION, prep, lowrank_decay_rank=0
    )
    print("EVAL_BUGFIX_STOCK_STEP0:", json.dumps(stock_step0), flush=True)
    long_p = stock_step0["bugfix_long"]["pass_at_1"]
    assert 0.10 <= long_p <= 0.95, (
        f"stock_step0 long bugfix pass@1={long_p} outside workable [0.10, 0.95] regime"
    )

    info = {
        "svd_stats": svd_stats,
        "parity_2k": parity,
        "preflight_32k_nll": round(avg_nll, 4),
        "peak_gpu_gib": peak_gib,
        "stock_step0_long_pass": long_p,
    }
    print("PREFLIGHT_BUGFIX_OK:", json.dumps(info), flush=True)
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
    if (
        cal_file.is_file()
        and (OUT_ROOT / "stock-lora").is_dir()
        and (OUT_ROOT / "gdn2-lora").is_dir()
    ):
        print("\n=== STAGE 2: REUSING CALIBRATION FROM OUT_ROOT ===", flush=True)
        cal = json.loads(cal_file.read_text())
        print("CALIBRATION_BUGFIX_16K:", json.dumps(cal), flush=True)
        return cal

    print(
        "\n=== STAGE 2: COMPUTE-TIME CALIBRATION (STOCK vs LOW-RANK-DECAY GDN2) ===",
        flush=True,
    )
    cal: dict = {}
    gdn2_env = {
        "HALO_GDN2_LOWRANK_DECAY_RANK": str(LOWRANK_DECAY_RANK),
        "HALO_GDN2_GATE_LR_MULT": str(GATE_LR_MULT),
    }
    for label, mpath, env_extra in (
        ("stock", MODEL_ID, None),
        ("gdn2", str(conv_dir), gdn2_env),
    ):
        t_init, t_3, t_13 = 0.0, 0.0, 0.0
        for tag, steps, warmup in (("init", 1, 0), ("cal3", 3, 1), ("cal13", 13, 2)):
            out_dir = WORK_ROOT / f"{tag}-{label}"
            log_path = WORK_ROOT / f"{tag}-{label}.log"
            wall, _ = _run_sft_logged(
                yaml_path,
                mpath,
                out_dir,
                max_steps=steps,
                warmup_steps=warmup,
                save_steps=500,
                save_strategy="no",
                log_path=log_path,
                extra_env=env_extra,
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
        cal[label] = {
            "wall_init_1_sec": round(t_init, 2),
            "wall_3_sec": round(t_3, 2),
            "wall_13_sec": round(t_13, 2),
            "steady_sec_per_step": round(sec_per_step, 3),
            "matched_steps": matched_steps,
            "warmup_steps": warmup_steps,
        }

    cal["equal_step_steps"] = max(
        cal["stock"]["matched_steps"], cal["gdn2"]["matched_steps"]
    )
    cal["gdn2_time_steps"] = cal["gdn2"]["matched_steps"]
    cal["stock_steps"] = cal["stock"]["matched_steps"]
    cal_file.write_text(json.dumps(cal, indent=2) + "\n")
    print("CALIBRATION_BUGFIX_16K:", json.dumps(cal), flush=True)
    return cal


def stage3_train(yaml_path: Path, conv_dir: Path, cal: dict) -> dict:
    print(
        f"\n=== STAGE 3: TRAINING STOCK ({cal['stock_steps']} STEPS) vs "
        f"GDN-2 LOWRANK+5xLR (TIME={cal['gdn2_time_steps']}, EQUAL-STEP={cal['equal_step_steps']}) ===",
        flush=True,
    )
    results = {}

    stock_steps = cal["stock_steps"]
    gdn2_time_steps = cal["gdn2_time_steps"]
    gdn2_full_steps = cal["equal_step_steps"]

    arms = [
        ("stock", MODEL_ID, stock_steps, cal["stock"]["warmup_steps"], None),
        (
            "gdn2",
            str(conv_dir),
            gdn2_full_steps,
            max(5, gdn2_full_steps // 10),
            {
                "HALO_GDN2_LOWRANK_DECAY_RANK": str(LOWRANK_DECAY_RANK),
                "HALO_GDN2_GATE_LR_MULT": str(GATE_LR_MULT),
                **(
                    {"HALO_EXTRA_SAVE_STEP": str(gdn2_time_steps)}
                    if gdn2_time_steps < gdn2_full_steps
                    else {}
                ),
            },
        ),
    ]

    for label, mpath, steps, warmup, extra_env in arms:
        lora_dir = WORK_ROOT / f"{label}-lora"
        bucket_lora = OUT_ROOT / f"{label}-lora"
        log_path = WORK_ROOT / f"{label}-sft.log"
        req_ckpts = [f"checkpoint-{steps}"]
        if label == "gdn2" and gdn2_time_steps < gdn2_full_steps:
            req_ckpts.append(f"checkpoint-{gdn2_time_steps}")

        if all(
            (bucket_lora / c / "adapter_model.safetensors").is_file() for c in req_ckpts
        ):
            print(f"Reusing completed {label} adapters from {bucket_lora}", flush=True)
            shutil.rmtree(lora_dir, ignore_errors=True)
            shutil.copytree(bucket_lora, lora_dir)
            saved_log = bucket_lora / log_path.name
            log_lines = (
                saved_log.read_text().splitlines() if saved_log.is_file() else []
            )
            wall_sec = None
        else:
            wall_sec, log_lines = _run_sft_logged(
                yaml_path,
                mpath,
                lora_dir,
                max_steps=steps,
                warmup_steps=warmup,
                save_steps=steps,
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
        state_file = lora_dir / f"checkpoint-{steps}" / "trainer_state.json"
        logs = (
            json.loads(state_file.read_text()).get("log_history", [])
            if state_file.is_file()
            else []
        )
        losses = [entry["loss"] for entry in logs if "loss" in entry]
        train_summary = parsed["train_summary"]
        gdn2_logs = parsed["gdn2_logs"]
        results[label] = {
            "max_steps": steps,
            "wall_sec": round(wall_sec, 2) if wall_sec is not None else None,
            "train_runtime": train_summary.get("train_runtime"),
            "train_loss": train_summary.get("train_loss"),
            "mean_token_accuracy": train_summary.get("mean_token_accuracy"),
            "num_unmasked_output_tokens_seen": train_summary.get(
                "num_unmasked_output_tokens_seen"
            ),
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "lr_groups": parsed["lr_groups"],
            "gdn2_metrics_samples": len(gdn2_logs),
            "gdn2_first": gdn2_logs[0] if gdn2_logs else None,
            "gdn2_last": gdn2_logs[-1] if gdn2_logs else None,
        }
        print(
            f"TRAIN_BUGFIX16K_{label.upper()}:", json.dumps(results[label]), flush=True
        )
    return results


def _resolve_snapshot_dir(model_path_or_id: str, revision: str | None = None) -> Path:
    local = Path(model_path_or_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_path_or_id, revision=revision))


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
        per_layer: dict[str, float] = {}
        matched = sorted((k for k in after if k.endswith(suffix)), key=_layer_sort_key)
        for key in matched:
            assert key in before, f"Missing {key} in {base_dir}"
            w0, w1 = before[key].float(), after[key].float()
            delta = float(torch.linalg.vector_norm(w1 - w0).item())
            denom = max(float(torch.linalg.vector_norm(w0).item()), 1e-8)
            rel = delta / denom
            rel_diffs.append(rel)
            abs_diffs.append(delta)
            m = re.search(r"layers\.(\d+)\.", key)
            per_layer[m.group(1) if m else key] = round(rel, 6)
        if rel_diffs:
            report[suffix] = {
                "layers": len(rel_diffs),
                "mean_rel_frob": round(sum(rel_diffs) / len(rel_diffs), 6),
                "max_rel_frob": round(max(rel_diffs), 6),
                "mean_abs_frob": round(sum(abs_diffs) / len(abs_diffs), 4),
                "per_layer_rel_frob": per_layer,
            }
    return report


def stage4_fold_merge_eval_gguf(prep: dict, cal: dict) -> dict:
    print(
        "\n=== STAGE 4: LOW-RANK FOLD, MERGE, GATE AUDIT, 5-CKPT EVAL & GGUF ===",
        flush=True,
    )
    from a100_bugfix_sft_entry import fold_lowrank_decay_adapter

    conv_dir: Path = prep["conv_dir"]
    stock_adapter = WORK_ROOT / "stock-lora" / f"checkpoint-{cal['stock_steps']}"
    gdn2_time_raw = WORK_ROOT / "gdn2-lora" / f"checkpoint-{cal['gdn2_time_steps']}"
    gdn2_step_raw = WORK_ROOT / "gdn2-lora" / f"checkpoint-{cal['equal_step_steps']}"

    gdn2_time_folded = WORK_ROOT / "gdn2-adapter-folded-time"
    gdn2_step_folded = WORK_ROOT / "gdn2-adapter-folded-step"
    fold_reports = {
        "time": fold_lowrank_decay_adapter(gdn2_time_raw, gdn2_time_folded),
        "step": fold_lowrank_decay_adapter(gdn2_step_raw, gdn2_step_folded),
    }

    merged_paths: dict[str, Path] = {}
    for label, adir in (
        ("stock_sft", stock_adapter),
        ("gdn2_sft_time", gdn2_time_folded),
        ("gdn2_sft_step", gdn2_step_folded),
    ):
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
        merged_paths[label] = mdir

    for gname in ("gdn2_sft_time", "gdn2_sft_step"):
        cfg = json.loads((merged_paths[gname] / "config.json").read_text())
        attn_t = cfg.get("text_config", cfg).get(
            "linear_attn_type", cfg.get("linear_attn_type")
        )
        assert attn_t == "gdn2", f"Lost linear_attn_type='gdn2' on {gname}: {attn_t!r}"

    stock_snap = _resolve_snapshot_dir(MODEL_ID, REVISION)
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
        "stock_sft": _audit_gate_deltas(
            stock_snap,
            merged_paths["stock_sft"],
            (
                "in_proj_a.weight",
                "in_proj_b.weight",
                "conv1d.weight",
                "out_proj.weight",
                "A_log",
                "dt_bias",
            ),
        ),
        "gdn2_sft_time": _audit_gate_deltas(
            conv_dir, merged_paths["gdn2_sft_time"], gdn2_suffixes
        ),
        "gdn2_sft_step": _audit_gate_deltas(
            conv_dir, merged_paths["gdn2_sft_step"], gdn2_suffixes
        ),
    }
    print("GATE_WEIGHT_DELTAS_BUGFIX16K:", json.dumps(weight_deltas), flush=True)

    evals = {}
    for name, mpath, rev in (
        ("stock_step0", MODEL_ID, REVISION),
        ("gdn2_step0", str(conv_dir), None),
        ("stock_sft", str(merged_paths["stock_sft"]), None),
        ("gdn2_sft_time", str(merged_paths["gdn2_sft_time"]), None),
        ("gdn2_sft_step", str(merged_paths["gdn2_sft_step"]), None),
    ):
        evals[name] = _evaluate_checkpoint(name, mpath, rev, prep, lowrank_decay_rank=0)
        print(f"EVAL_BUGFIX_{name.upper()}:", json.dumps(evals[name]), flush=True)

    gguf_pkg = _ensure_gguf_pkg()
    gguf_path = WORK_ROOT / GGUF_FILENAME
    if gguf_path.exists():
        gguf_path.unlink()
    run_cmd(
        [
            "python3",
            "scripts/after_training/export_qwen3_5_gdn2_gguf.py",
            str(merged_paths["gdn2_sft_step"]),
            str(gguf_path),
        ],
        env={"PYTHONPATH": f"/workspace:{gguf_pkg}"},
    )
    gguf_info = _inspect_gguf(gguf_path)
    print("GGUF_BUGFIX16K_INFO:", json.dumps(gguf_info), flush=True)

    return {
        "fold_reports": fold_reports,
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

    for rel in ("stock_sft-merged", "gdn2_sft_time-merged", "gdn2_sft_step-merged"):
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
    stage4 = stage4_fold_merge_eval_gguf(prep, cal)
    stage4["gguf"]["bucket_path"] = str(OUT_ROOT / GGUF_FILENAME)
    summary = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "init_checkpoint": str(CONV_BUCKET_DIR),
        "learning_rate": LEARNING_RATE,
        "gate_lr_mult": GATE_LR_MULT,
        "lowrank_decay_rank": LOWRANK_DECAY_RANK,
        "time_budget_sec": TIME_BUDGET_SEC,
        "stage1_data": prep["stats"],
        "stage1_5_preflight": preflight,
        "stage2_calibrate": cal,
        "stage3_train": train_res,
        "stage4_eval": stage4,
    }
    _persist_outputs(summary)
    print("SUMMARY_BUGFIX_16K_JSON:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-turn Python bug-fix SFT comparing stock vs low-rank-decay GDN-2 + 5x gate LR."
    )
    parser.add_argument("--dry-run", action="store_true")
    args, _ = parser.parse_known_args()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "conv_bucket_dir": str(CONV_BUCKET_DIR),
                    "lowrank_decay_rank": LOWRANK_DECAY_RANK,
                    "gate_lr_mult": GATE_LR_MULT,
                    "lr": LEARNING_RATE,
                    "out_root": str(OUT_ROOT),
                }
            )
        )
    else:
        main()
