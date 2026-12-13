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
from pathlib import Path

import torch

OUT_ROOT = Path("/outputs/gdn2-0.8b-mixed16k")
CONV_BUCKET_DIR = Path("/outputs/gdn2-0.8b-aggressive/converted-0.8b-agg")
WORK_ROOT = Path("/tmp/gdn2-mixed16k")
GGUF_PKG = Path("/tmp/gguf_pkg")
GGUF_FILENAME = "qwen35-0.8b-gdn2-mixed16k-bf16.gguf"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
TIME_BUDGET_SEC = 900.0
LEARNING_RATE = 4.0e-5
FW_TARGET_ROWS = 2400
FW_MIN_TOKENS = 6000
FW_MAX_TOKENS = 15000
EVAL_CHUNK_SIZE = 2048
VALID_ROLES = frozenset({"system", "user", "assistant"})
# Verbatim verified stage-1 FineWeb stats & stage-2 calibration from job 6b14b77b5f905d98005dd133
PRIOR_FW_STATS = {
    "target_rows": 2400,
    "collected_rows": 2400,
    "streamed_docs": 142160,
    "char_candidates": 4544,
    "elapsed_sec": 192.23,
    "mean_tokens": 9899.3,
    "tot_tokens": 23758273,
    "asst_tokens": 18930619,
}
PRIOR_CAL = {
    "source_job": "6b14b77b5f905d98005dd133",
    "stock": {
        "wall_init_1_sec": 343.07,
        "wall_3_sec": 41.32,
        "wall_13_sec": 56.89,
        "steady_sec_per_step": 1.557,
        "matched_steps": 578,
        "warmup_steps": 57,
    },
    "gdn2": {
        "wall_init_1_sec": 547.54,
        "wall_3_sec": 42.64,
        "wall_13_sec": 63.66,
        "steady_sec_per_step": 2.103,
        "matched_steps": 428,
        "warmup_steps": 42,
    },
}


def _has_completed_sft_adapters() -> bool:
    return (
        OUT_ROOT / "stock-lora/checkpoint-578/adapter_model.safetensors"
    ).is_file() and (
        OUT_ROOT / "gdn2-lora/checkpoint-428/adapter_model.safetensors"
    ).is_file()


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
    return {
        "path": str(gguf_path),
        "architecture": arch_val,
        "total_tensors": len(reader.tensors),
        "gate_tensors": len(gate_tensors),
        "tensor_dtypes": dtype_counts,
        "size_gib": round(gguf_path.stat().st_size / (1024**3), 3),
    }


def _ensure_converted_checkpoint() -> Path:
    work_conv = WORK_ROOT / "converted-0.8b-agg"
    shutil.rmtree(work_conv, ignore_errors=True)
    cfg_path = CONV_BUCKET_DIR / "config.json"
    if not cfg_path.is_file() or not any(CONV_BUCKET_DIR.glob("*.safetensors")):
        raise FileNotFoundError(
            f"Missing winning aggressive converted checkpoint at {CONV_BUCKET_DIR}"
        )
    shutil.copytree(CONV_BUCKET_DIR, work_conv)
    cfg = json.loads((work_conv / "config.json").read_text())
    text_cfg = cfg.get("text_config", cfg)
    assert text_cfg.get("linear_attn_type") == "gdn2", cfg
    return work_conv


def _is_valid_conversation(messages) -> bool:
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    has_user = False
    for msg in messages:
        if not isinstance(msg, dict):
            return False
        role = msg.get("role")
        content = msg.get("content")
        if (
            role not in VALID_ROLES
            or not isinstance(content, str)
            or not content.strip()
        ):
            return False
        if role == "user":
            has_user = True
    return has_user and messages[-1].get("role") == "assistant"


def _render_conversation_and_mask(messages: list[dict[str, str]], tokenizer):
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    marker = "<|im_start|>assistant\n"
    end_marker = "<|im_end|>"
    full_ids: list[int] = []
    asst_mask: list[bool] = []
    pos = 0
    while pos < len(full_text):
        start = full_text.find(marker, pos)
        if start == -1:
            tail_ids = tokenizer.encode(full_text[pos:], add_special_tokens=False)
            full_ids.extend(tail_ids)
            asst_mask.extend([False] * len(tail_ids))
            break
        prefix_end = start + len(marker)
        if prefix_end > pos:
            pre_ids = tokenizer.encode(
                full_text[pos:prefix_end], add_special_tokens=False
            )
            full_ids.extend(pre_ids)
            asst_mask.extend([False] * len(pre_ids))
        end = full_text.find(end_marker, prefix_end)
        if end == -1:
            end = len(full_text)
        else:
            end += len(end_marker)
        ans_ids = tokenizer.encode(full_text[prefix_end:end], add_special_tokens=False)
        full_ids.extend(ans_ids)
        asst_mask.extend([True] * len(ans_ids))
        pos = end
    return full_text, full_ids, asst_mask


def _collect_fineweb_continuations(tokenizer) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    fw_stream = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    t0 = time.perf_counter()
    max_stream_sec = 420.0
    max_stream_rows = 1_200_000
    streamed = 0
    char_candidates = 0
    cand_texts: list[str] = []
    fw_rows: list[dict] = []
    fw_tot_tokens = 0
    fw_asst_tokens = 0

    def _flush_candidates() -> None:
        nonlocal fw_tot_tokens, fw_asst_tokens
        if not cand_texts:
            return
        enc = tokenizer(
            cand_texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        for ids in enc["input_ids"]:
            if len(fw_rows) >= FW_TARGET_ROWS:
                break
            if len(ids) < FW_MIN_TOKENS:
                continue
            clipped = ids[:FW_MAX_TOKENS]
            split_idx = max(512, min(len(clipped) // 5, 3000))
            prefix_text = tokenizer.decode(
                clipped[:split_idx], skip_special_tokens=True
            ).strip()
            cont_text = tokenizer.decode(
                clipped[split_idx:], skip_special_tokens=True
            ).strip()
            if (
                not prefix_text
                or not cont_text
                or "<|im_" in prefix_text
                or "<|endoftext|>" in prefix_text
                or "<|im_" in cont_text
                or "<|endoftext|>" in cont_text
            ):
                continue
            msgs = [
                {
                    "role": "user",
                    "content": (
                        "Continue the following text naturally in the same style and topic:\n\n"
                        + prefix_text
                    ),
                },
                {"role": "assistant", "content": cont_text},
            ]
            tot_len = len(clipped) + 40
            asst_len = len(clipped) - split_idx
            fw_rows.append(
                {
                    "id": f"fw-{len(fw_rows)}",
                    "messages": msgs,
                    "tok_len": tot_len,
                    "asst_len": asst_len,
                }
            )
            fw_tot_tokens += tot_len
            fw_asst_tokens += asst_len
            if len(fw_rows) % 400 == 0:
                print(
                    f"[FineWeb-Edu] collected {len(fw_rows)}/{FW_TARGET_ROWS} "
                    f"from {streamed} streamed docs in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        cand_texts.clear()

    for row in fw_stream:
        streamed += 1
        text = row.get("text")
        if (
            isinstance(text, str)
            and len(text) >= 18000
            and "<|im_" not in text
            and "<|endoftext|>" not in text
        ):
            char_candidates += 1
            cand_texts.append(text)
            if len(cand_texts) >= 64:
                _flush_candidates()
        if (
            len(fw_rows) >= FW_TARGET_ROWS
            or streamed >= max_stream_rows
            or (time.perf_counter() - t0) >= max_stream_sec
        ):
            break
    if len(fw_rows) < FW_TARGET_ROWS:
        _flush_candidates()

    assert len(fw_rows) >= 1800, (
        f"Collected only {len(fw_rows)} FineWeb-Edu 6K-15K rows (streamed={streamed})"
    )
    stats = {
        "target_rows": FW_TARGET_ROWS,
        "collected_rows": len(fw_rows),
        "streamed_docs": streamed,
        "char_candidates": char_candidates,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_tokens": round(fw_tot_tokens / len(fw_rows), 1),
        "tot_tokens": fw_tot_tokens,
        "asst_tokens": fw_asst_tokens,
    }
    print("FINEWEB_CONTINUATION_STATS:", json.dumps(stats), flush=True)
    return fw_rows, stats


def _write_sft_yaml(train_jsonl: Path) -> Path:
    yaml_path = WORK_ROOT / "mixed-16k.yaml"
    yaml_text = f"""# Qwen3.5-0.8B 16K Mixed FineWeb-Edu + LongAlign LoRA + full linear_attn SFT.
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

output_dir: checkpoints/qwen3.5-0.8b-mixed-16k
eval_strategy: "no"
save_steps: 1000
save_total_limit: 1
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
    print("\n=== STAGE 1: MIXED 16K DATA PREP & CONFIG ===", flush=True)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    conv_dir = _ensure_converted_checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)

    raw_la = load_dataset("zai-org/LongAlign-10k", split="train").shuffle(seed=42)
    buckets = {
        "lt2k": 0,
        "2k_8k": 0,
        "8k_16k": 0,
        "16k_32k": 0,
        "gt32k": 0,
        "invalid": 0,
    }
    eval_8k_16k: list[dict] = []
    eval_16k_32k: list[dict] = []
    eval_ids: set[str] = set()
    la_train_rows: list[dict] = []

    texts: list[str] = []
    rows_valid: list[tuple[int, dict]] = []
    for idx, row in enumerate(raw_la):
        msgs = row.get("messages")
        if not _is_valid_conversation(msgs):
            buckets["invalid"] += 1
            continue
        texts.append(tokenizer.apply_chat_template(msgs, tokenize=False))
        rows_valid.append((idx, row))

    batch_size = 256
    tok_lens: list[int] = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        tok_lens.extend(len(ids) for ids in enc["input_ids"])

    for (idx, row), tok_len in zip(rows_valid, tok_lens, strict=True):
        row_id = str(row.get("id") or f"row-{idx}")
        if tok_len < 2048:
            buckets["lt2k"] += 1
            continue
        if tok_len <= 8192:
            buckets["2k_8k"] += 1
            la_train_rows.append(
                {"id": row_id, "messages": row["messages"], "tok_len": tok_len}
            )
        elif tok_len <= 16384:
            buckets["8k_16k"] += 1
            if len(eval_8k_16k) < 24 and row_id not in eval_ids:
                eval_ids.add(row_id)
                _, full_ids, asst_mask = _render_conversation_and_mask(
                    row["messages"], tokenizer
                )
                eval_8k_16k.append(
                    {
                        "id": row_id,
                        "tok_len": len(full_ids),
                        "ids": full_ids,
                        "asst_mask": asst_mask,
                    }
                )
            else:
                la_train_rows.append(
                    {"id": row_id, "messages": row["messages"], "tok_len": tok_len}
                )
        elif tok_len <= 32768:
            buckets["16k_32k"] += 1
            if len(eval_16k_32k) < 16 and row_id not in eval_ids:
                eval_ids.add(row_id)
                _, full_ids, asst_mask = _render_conversation_and_mask(
                    row["messages"], tokenizer
                )
                eval_16k_32k.append(
                    {
                        "id": row_id,
                        "tok_len": len(full_ids),
                        "ids": full_ids,
                        "asst_mask": asst_mask,
                    }
                )
        else:
            buckets["gt32k"] += 1

    train_ids = {r["id"] for r in la_train_rows}
    assert not (train_ids & eval_ids), "Overlap between LongAlign train and eval IDs"
    assert len(eval_8k_16k) == 24 and len(eval_16k_32k) == 16

    # Empirical supervised ratio on 400 sampled LongAlign rows
    sample_rng = random.Random(42)
    la_sample = sample_rng.sample(la_train_rows, min(400, len(la_train_rows)))
    la_s_tot = 0
    la_s_asst = 0
    for row in la_sample:
        _, fids, amask = _render_conversation_and_mask(row["messages"], tokenizer)
        la_s_tot += len(fids)
        la_s_asst += sum(amask)
    la_asst_frac = la_s_asst / max(la_s_tot, 1)
    la_tot_tokens = sum(r["tok_len"] for r in la_train_rows)
    la_est_asst_tokens = int(la_tot_tokens * la_asst_frac)

    train_jsonl = WORK_ROOT / "mixed_16k_train.jsonl"
    if _has_completed_sft_adapters():
        print(
            "Reusing PRIOR_FW_STATS from job 6b14b77b5f905d98005dd133 "
            "(completed SFT adapters already present in bucket).",
            flush=True,
        )
        fw_stats = PRIOR_FW_STATS
    else:
        fw_rows, fw_stats = _collect_fineweb_continuations(tokenizer)
        all_train_rows = la_train_rows + fw_rows
        random.Random(42).shuffle(all_train_rows)
        with train_jsonl.open("w", encoding="utf-8") as f:
            for r in all_train_rows:
                f.write(
                    json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n"
                )

    tot_tokens_all = la_tot_tokens + fw_stats["tot_tokens"]
    asst_tokens_all = la_est_asst_tokens + fw_stats["asst_tokens"]
    est_sup_ratio = asst_tokens_all / max(tot_tokens_all, 1)
    mixed_total_rows = len(la_train_rows) + int(fw_stats["collected_rows"])

    yaml_path = _write_sft_yaml(train_jsonl)

    raw_pg19 = load_dataset("emozilla/pg19-test", split="test")
    pg19_32k_seqs: list[torch.Tensor] = []
    for row in raw_pg19:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(ids) >= 32768:
            pg19_32k_seqs.append(
                torch.tensor(ids[:32768], dtype=torch.long).unsqueeze(0)
            )
        if len(pg19_32k_seqs) >= 8:
            break
    assert len(pg19_32k_seqs) == 8

    stats = {
        "conv_dir": str(conv_dir),
        "yaml_path": str(yaml_path),
        "train_jsonl": str(train_jsonl),
        "longalign_buckets": buckets,
        "la_train_rows": len(la_train_rows),
        "la_tot_tokens": la_tot_tokens,
        "la_est_sup_ratio": round(la_asst_frac, 4),
        "fineweb": fw_stats,
        "mixed_total_rows": mixed_total_rows,
        "mixed_est_tot_tokens": tot_tokens_all,
        "mixed_est_asst_tokens": asst_tokens_all,
        "mixed_est_sup_ratio": round(est_sup_ratio, 4),
        "eval_8k_16k_count": len(eval_8k_16k),
        "eval_16k_32k_count": len(eval_16k_32k),
        "pg19_books_32k": len(pg19_32k_seqs),
    }
    print("STAGE1_MIXED_DATA_STATS:", json.dumps(stats), flush=True)
    return {
        "stats": stats,
        "conv_dir": conv_dir,
        "yaml_path": yaml_path,
        "tokenizer": tokenizer,
        "eval_8k_16k": eval_8k_16k,
        "eval_16k_32k": eval_16k_32k,
        "pg19_32k_seqs": pg19_32k_seqs,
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
def _chunked_seq_nll(
    model,
    seq: torch.Tensor,
    *,
    mask: list[bool] | None = None,
    window_start: int = 0,
) -> tuple[float, int]:
    seq_gpu = seq.cuda()
    out = model(input_ids=seq_gpu, use_cache=False)
    logits_bf16 = out.logits
    labels = seq_gpu[:, 1:]
    total_target = labels.shape[1]
    if mask is not None:
        mask_tensor = torch.tensor(mask[1:], device=seq_gpu.device, dtype=torch.bool)
    else:
        mask_tensor = None

    loss_sum = 0.0
    tok_count = 0
    for start in range(window_start, total_target, EVAL_CHUNK_SIZE):
        end = min(start + EVAL_CHUNK_SIZE, total_target)
        chunk_logits = logits_bf16[:, start:end, :].float()
        chunk_labels = labels[:, start:end].reshape(-1)
        if mask_tensor is not None:
            chunk_mask = mask_tensor[start:end].reshape(-1)
            if not bool(chunk_mask.any()):
                continue
            chunk_labels = torch.where(chunk_mask, chunk_labels, -100)
            nll = torch.nn.functional.cross_entropy(
                chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                chunk_labels,
                ignore_index=-100,
                reduction="sum",
            )
            tok_count += int(chunk_mask.sum().item())
        else:
            nll = torch.nn.functional.cross_entropy(
                chunk_logits.reshape(-1, chunk_logits.shape[-1]),
                chunk_labels,
                reduction="sum",
            )
            tok_count += int(chunk_labels.numel())
        loss_sum += float(nll.item())

    del out, logits_bf16, labels, seq_gpu
    return loss_sum, tok_count


def stage1_5_preflight_32k(prep: dict) -> dict:
    print("\n=== STAGE 1.5: 32K EVAL MEMORY PREFLIGHT ===", flush=True)
    model = _load_eval_model(str(prep["conv_dir"]))
    seq = prep["pg19_32k_seqs"][0]
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        loss_sum, tok_count = _chunked_seq_nll(model, seq)
        gen_attn = torch.ones_like(seq.cuda())
        gen = model.generate(
            input_ids=seq.cuda(),
            attention_mask=gen_attn,
            max_new_tokens=4,
            do_sample=False,
            use_cache=True,
            pad_token_id=prep["tokenizer"].eos_token_id,
        )
    avg_nll = loss_sum / max(tok_count, 1)
    assert math.isfinite(avg_nll), f"Non-finite 32K preflight NLL: {avg_nll}"
    assert list(gen.shape) == [1, 32772], (
        f"Unexpected 32K generate shape: {list(gen.shape)}"
    )
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    del model, gen_attn, gen
    torch.cuda.empty_cache()
    info = {"preflight_32k_nll": round(avg_nll, 4), "peak_gpu_gib": peak_gib}
    print("PREFLIGHT_32K_OK:", json.dumps(info), flush=True)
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
) -> tuple[float, list[str]]:
    shutil.rmtree(output_dir, ignore_errors=True)
    cmd = [
        "python3",
        "scripts/training/sft.py",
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
    print("+", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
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


def stage2_calibrate(yaml_path: Path, conv_dir: Path) -> dict:
    if _has_completed_sft_adapters():
        print(
            "\n=== STAGE 2: REUSING CALIBRATION FROM COMPLETED SFT RUN ===",
            flush=True,
        )
        print("CALIBRATION_MIXED_16K:", json.dumps(PRIOR_CAL), flush=True)
        return PRIOR_CAL
    print("\n=== STAGE 2: MIXED 16K COMPUTE-TIME CALIBRATION ===", flush=True)
    cal = {}
    for label, model_path in (("stock", MODEL_ID), ("gdn2", str(conv_dir))):
        for tag, steps, warmup in (("init", 1, 0), ("cal3", 3, 1), ("cal13", 13, 2)):
            out_dir = WORK_ROOT / f"{tag}-{label}"
            log_path = WORK_ROOT / f"{tag}-{label}.log"
            wall, _ = _run_sft_logged(
                yaml_path,
                model_path,
                out_dir,
                max_steps=steps,
                warmup_steps=warmup,
                save_steps=500,
                save_strategy="no",
                log_path=log_path,
            )
            shutil.rmtree(out_dir, ignore_errors=True)
            if tag == "init":
                t_init = wall
            elif tag == "cal3":
                t_3 = wall
            else:
                t_13 = wall

        # Pure steady-state delta between 3 and 13 steps (excludes startup + dataset load)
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
    print("CALIBRATION_MIXED_16K:", json.dumps(cal), flush=True)
    return cal


def stage3_train(yaml_path: Path, conv_dir: Path, cal: dict) -> dict:
    print(
        f"\n=== STAGE 3: COMPUTE-TIME-MATCHED MIXED 16K SFT (LR={LEARNING_RATE}) ===",
        flush=True,
    )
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
            print(
                f"Reusing completed {label} mixed-16K adapter from {bucket_lora}",
                flush=True,
            )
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
        print(
            f"TRAIN_MIXED16K_{label.upper()}:",
            json.dumps(results[label]),
            flush=True,
        )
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


def _resolve_snapshot_dir(model_path_or_id: str, revision: str | None = None) -> Path:
    local = Path(model_path_or_id)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_path_or_id, revision=revision))


def _load_normalized_linear_attn_tensors(snapshot_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    shards = sorted(snapshot_dir.glob("*.safetensors"))
    tensors: dict[str, torch.Tensor] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in list(f.keys()):
                if ".linear_attn." not in key:
                    continue
                norm_key = key.removeprefix("model.language_model.").removeprefix(
                    "model."
                )
                tensors[norm_key] = f.get_tensor(key)
    return tensors


def _layer_sort_key(key: str) -> int:
    match = re.search(r"layers\.(\d+)\.", key)
    return int(match.group(1)) if match else 0


def _audit_gate_deltas(
    base_dir: Path,
    merged_dir: Path,
    suffixes: tuple[str, ...],
) -> dict[str, dict]:
    before = _load_normalized_linear_attn_tensors(base_dir)
    after = _load_normalized_linear_attn_tensors(merged_dir)
    report: dict[str, dict] = {}
    for suffix in suffixes:
        rel_diffs: list[float] = []
        abs_diffs: list[float] = []
        per_layer: dict[str, float] = {}
        matched = sorted(
            (k for k in after if k.endswith(suffix)),
            key=_layer_sort_key,
        )
        for key in matched:
            assert key in before, f"Missing {key} in base {base_dir}"
            w0 = before[key].float()
            w1 = after[key].float()
            delta = float(torch.linalg.vector_norm(w1 - w0).item())
            denom = max(float(torch.linalg.vector_norm(w0).item()), 1e-8)
            rel = delta / denom
            rel_diffs.append(rel)
            abs_diffs.append(delta)
            match = re.search(r"layers\.(\d+)\.", key)
            layer_id = match.group(1) if match else key
            per_layer[layer_id] = round(rel, 6)
        if rel_diffs:
            report[suffix] = {
                "layers": len(rel_diffs),
                "mean_rel_frob": round(sum(rel_diffs) / len(rel_diffs), 6),
                "max_rel_frob": round(max(rel_diffs), 6),
                "mean_abs_frob": round(sum(abs_diffs) / len(abs_diffs), 4),
                "per_layer_rel_frob": per_layer,
            }
    return report


_FILLER_SENTENCES = (
    "Distributed training runs persist periodic checkpoints alongside optimizer metadata onto fast local NVMe volumes.",
    "Telemetry collectors sample step latency, token throughput, and buffer allocations across active worker ranks.",
    "Static configuration validators verify that sequence bounds, precision flags, and rotary sections agree before launch.",
    "Asynchronous prefetch pipelines stream compressed records into contiguous memory pools ahead of compute kernels.",
    "Layer-wise diagnostic callbacks monitor state norm envelopes and gradient scaling without blocking collective barriers.",
    "Determinism audits replay fixed random seeds over identical token windows to isolate numerical variance across builds.",
)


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
        for sample_idx in range(6):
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
            query_updated = sample_idx % 2 == 0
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


def _nll_and_ppl(total_loss: float, total_tokens: int) -> dict[str, float]:
    avg = total_loss / max(total_tokens, 1)
    return {
        "loss": round(avg, 4),
        "ppl": round(math.exp(avg), 3),
        "tokens": total_tokens,
    }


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


@torch.no_grad()
def _evaluate_checkpoint(
    model_path: str,
    revision: str | None,
    prep: dict,
    ruler_cases: list[tuple[str, int, list[int], list[str], int]],
) -> dict:
    model = _load_eval_model(model_path, revision=revision)
    tokenizer = prep["tokenizer"]

    gdn2_health_32k = _probe_32k_gdn2_health(model, prep["pg19_32k_seqs"][0])

    # 1. PG19 real-book PPL at 8K, 16K (+ tail 8K..16K), and 32K (+ tail 16K..32K)
    pg19_keys = ("8k", "16k", "16k_tail", "32k", "32k_tail")
    pg19_loss: dict[str, float] = {k: 0.0 for k in pg19_keys}
    pg19_tok: dict[str, int] = {k: 0 for k in pg19_keys}
    for seq in prep["pg19_32k_seqs"]:
        l8, t8 = _chunked_seq_nll(model, seq[:, :8192])
        pg19_loss["8k"] += l8
        pg19_tok["8k"] += t8

        l16, t16 = _chunked_seq_nll(model, seq[:, :16384])
        pg19_loss["16k"] += l16
        pg19_tok["16k"] += t16

        lt16, tt16 = _chunked_seq_nll(model, seq[:, :16384], window_start=8191)
        pg19_loss["16k_tail"] += lt16
        pg19_tok["16k_tail"] += tt16

        l32, t32 = _chunked_seq_nll(model, seq)
        pg19_loss["32k"] += l32
        pg19_tok["32k"] += t32

        lt32, tt32 = _chunked_seq_nll(model, seq, window_start=16383)
        pg19_loss["32k_tail"] += lt32
        pg19_tok["32k_tail"] += tt32

    pg19 = {k: _nll_and_ppl(pg19_loss[k], pg19_tok[k]) for k in pg19_keys}

    # 2. Disjoint held-out LongAlign (8K-16K in-distribution, 16K-32K extrapolated)
    longalign: dict[str, dict] = {}
    for split_name, rows in (
        ("8k_16k", prep["eval_8k_16k"]),
        ("16k_32k", prep["eval_16k_32k"]),
    ):
        asst_loss, asst_tok = 0.0, 0
        full_loss, full_tok = 0.0, 0
        for row in rows:
            seq = torch.tensor(row["ids"], dtype=torch.long).unsqueeze(0)
            fl, ft = _chunked_seq_nll(model, seq)
            al, at = _chunked_seq_nll(model, seq, mask=row["asst_mask"])
            full_loss += fl
            full_tok += ft
            asst_loss += al
            asst_tok += at
        longalign[split_name] = {
            "rows": len(rows),
            "asst": _nll_and_ppl(asst_loss, asst_tok),
            "full": _nll_and_ppl(full_loss, full_tok),
        }

    # 3. Zero-shot Chat CoT RULER at 8K, 16K, 32K (54 prompts)
    ruler_raw: list[tuple[list[int], list[str], int, str]] = []
    for task, length, prompt_ids, expected, max_new in ruler_cases:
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
        ruler_raw.append((gen[0, inp.shape[1] :].tolist(), expected, length, task))
        del inp, attn, gen

    del model
    torch.cuda.empty_cache()
    return {
        "gdn2_health_32k": gdn2_health_32k,
        "pg19": pg19,
        "longalign": longalign,
        "ruler_cot": _score_cot_ruler(ruler_raw, tokenizer),
    }


def stage4_merge_audit_eval_gguf(prep: dict) -> dict:
    print(
        "\n=== STAGE 4: MERGE, PER-LAYER GATE AUDIT, 8K/16K/32K EVAL & GGUF EXPORT ===",
        flush=True,
    )
    conv_dir: Path = prep["conv_dir"]
    merged_paths: dict[str, Path] = {}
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
        merged_paths[label] = merged_dir

    gdn2_cfg = json.loads((merged_paths["gdn2"] / "config.json").read_text())
    merged_attn_type = gdn2_cfg.get("text_config", gdn2_cfg).get(
        "linear_attn_type", gdn2_cfg.get("linear_attn_type")
    )
    assert merged_attn_type == "gdn2", (
        f"Lost linear_attn_type='gdn2': {merged_attn_type!r}"
    )

    stock_snap = _resolve_snapshot_dir(MODEL_ID, REVISION)
    weight_deltas = {
        "stock": _audit_gate_deltas(
            stock_snap,
            merged_paths["stock"],
            (
                "in_proj_a.weight",
                "in_proj_b.weight",
                "conv1d.weight",
                "out_proj.weight",
                "A_log",
                "dt_bias",
            ),
        ),
        "gdn2": _audit_gate_deltas(
            conv_dir,
            merged_paths["gdn2"],
            (
                "in_proj_decay.weight",
                "in_proj_erase.weight",
                "in_proj_write.weight",
                "conv1d.weight",
                "out_proj.weight",
                "A_log",
                "dt_bias",
            ),
        ),
    }
    print("GATE_WEIGHT_DELTAS_MIXED16K:", json.dumps(weight_deltas), flush=True)

    ruler_cases = _make_cot_ruler_cases(prep["tokenizer"])
    evals = {}
    for name, mpath, rev in (
        ("stock_step0", MODEL_ID, REVISION),
        ("gdn2_step0", str(conv_dir), None),
        ("stock_sft_16k", str(merged_paths["stock"]), None),
        ("gdn2_sft_16k", str(merged_paths["gdn2"]), None),
    ):
        evals[name] = _evaluate_checkpoint(mpath, rev, prep, ruler_cases)
        print(f"EVAL_MIXED16K_{name.upper()}:", json.dumps(evals[name]), flush=True)

    gguf_pkg = _ensure_gguf_pkg()
    gguf_path = WORK_ROOT / GGUF_FILENAME
    if gguf_path.exists():
        gguf_path.unlink()
    run_cmd(
        [
            "python3",
            "scripts/after_training/export_qwen3_5_gdn2_gguf.py",
            str(merged_paths["gdn2"]),
            str(gguf_path),
        ],
        env={"PYTHONPATH": f"/workspace:{gguf_pkg}"},
    )
    gguf_info = _inspect_gguf(gguf_path)
    print("GGUF_MIXED16K_INFO:", json.dumps(gguf_info), flush=True)

    return {
        "merged_paths": {k: str(v) for k, v in merged_paths.items()},
        "weight_deltas": weight_deltas,
        "ruler_prompt_count": len(ruler_cases),
        "evals": evals,
        "gguf": gguf_info,
    }


def _persist_outputs(summary: dict) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_text = json.dumps(summary, indent=2) + "\n"
    (WORK_ROOT / "summary.json").write_text(summary_text)
    (OUT_ROOT / "summary.json").write_text(summary_text)

    gguf_src = WORK_ROOT / GGUF_FILENAME
    if gguf_src.is_file():
        shutil.copy2(gguf_src, OUT_ROOT / GGUF_FILENAME)

    for rel in ("gdn2-merged", "stock-merged"):
        src = WORK_ROOT / rel
        if src.is_dir():
            dst = OUT_ROOT / rel
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)


def main() -> None:
    prep = stage1_prepare_data()
    preflight = stage1_5_preflight_32k(prep)
    cal = stage2_calibrate(prep["yaml_path"], prep["conv_dir"])
    train_res = stage3_train(prep["yaml_path"], prep["conv_dir"], cal)
    stage4 = stage4_merge_audit_eval_gguf(prep)
    stage4["gguf"]["bucket_path"] = str(OUT_ROOT / GGUF_FILENAME)
    summary = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "init_checkpoint": str(CONV_BUCKET_DIR),
        "learning_rate": LEARNING_RATE,
        "time_budget_sec": TIME_BUDGET_SEC,
        "stage1_data": prep["stats"],
        "stage1_5_preflight_32k": preflight,
        "stage2_calibrate": cal,
        "stage3_train": train_res,
        "stage4_eval": stage4,
    }
    _persist_outputs(summary)
    print("SUMMARY_16K_MIXED_JSON:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mixed 16K FineWeb-Edu + LongAlign SFT & CoT RULER/PPL gate."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print settings and exit."
    )
    args, _ = parser.parse_known_args()
    if args.dry_run:
        print(
            json.dumps(
                {
                    "conv_bucket_dir": str(CONV_BUCKET_DIR),
                    "work_root": str(WORK_ROOT),
                    "out_root": str(OUT_ROOT),
                    "lr": LEARNING_RATE,
                    "budget_sec": TIME_BUDGET_SEC,
                    "fw_target_rows": FW_TARGET_ROWS,
                }
            )
        )
    else:
        main()
