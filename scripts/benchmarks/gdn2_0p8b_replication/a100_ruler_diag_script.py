from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import torch

WORK_ROOT = Path("/tmp/ruler-diag")
CONV_BUCKET = Path("/outputs/gdn2-0.8b-gate/converted-0.8b")
LONG_OUT_BUCKET = Path("/outputs/gdn2-0.8b-long16k")
MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

_FILLER_SENTENCES = (
    "Distributed training runs persist periodic checkpoints alongside optimizer metadata onto fast local NVMe volumes.",
    "Telemetry collectors sample step latency, token throughput, and buffer allocations across active worker ranks.",
    "Static configuration validators verify that sequence bounds, precision flags, and rotary sections agree before launch.",
    "Asynchronous prefetch pipelines stream compressed records into contiguous memory pools ahead of compute kernels.",
    "Layer-wise diagnostic callbacks monitor state norm envelopes and gradient scaling without blocking collective barriers.",
    "Determinism audits replay fixed random seeds over identical token windows to isolate numerical variance across builds.",
)


def _copy_bucket_ckpt(src: Path, dst: Path) -> Path:
    if not (src / "config.json").is_file() or not any(src.glob("*.safetensors")):
        raise FileNotFoundError(f"Missing required checkpoint in {src}")
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    return dst


def _make_filler_block(rng: random.Random, approx_tokens: int) -> str:
    count = max(1, approx_tokens // 18)
    return " ".join(rng.choice(_FILLER_SENTENCES) for _ in range(count))


def _trim_prompt_preserving_tail(
    tokenizer, body: str, suffix: str, target_tokens: int
) -> tuple[list[int], str]:
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    body_budget = max(256, target_tokens - len(suffix_ids))
    body_ids = tokenizer.encode(body, add_special_tokens=False)
    if len(body_ids) > body_budget:
        body_ids = body_ids[-body_budget:]
    raw_ids = body_ids + suffix_ids
    raw_text = tokenizer.decode(raw_ids, skip_special_tokens=False)
    return raw_ids, raw_text


def _make_cases(tokenizer) -> dict[str, list[tuple[str, int, list[int], list[str]]]]:
    chat_overhead = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    raw_cases: list[tuple[str, int, list[int], list[str]]] = []
    chat_cases: list[tuple[str, int, list[int], list[str]]] = []

    for length in (8192, 16384, 32768):
        target_tokens = max(512, length - 128)
        for sample_idx in range(4):
            rng = random.Random(10000 + length * 17 + sample_idx)

            # 1. Multi-hop 3-hop variable tracking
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
            suffix_vt = "\nQuestion: What single 4-digit number does V3 equal? Reply with only the 4-digit number:"

            # 2. State overwrite vs retained early key
            num_keys = 10
            key_names = [f"REG-{k:02d}" for k in range(num_keys)]
            key_vals = {k: str(rng.randint(10000, 99999)) for k in key_names}
            updated_keys = key_names[:5]
            retained_keys = key_names[5:]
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
            suffix_kv = f"\nQuestion: What is the latest value assigned to {target_key}? Reply with only the 5-digit number:"
            body_kv = "".join(parts)

            # 3. Multi-key NIAH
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
            body_niah = "".join(niah_parts)

            for task, body, suffix, expected in (
                ("vt_multihop", body_vt, suffix_vt, [vals[0]]),
                (subtask_kv, body_kv, suffix_kv, [key_vals[target_key]]),
                ("niah_multikey", body_niah, suffix_niah, [niah_codes[target_niah]]),
            ):
                raw_ids, _ = _trim_prompt_preserving_tail(
                    tokenizer, body, suffix, target_tokens
                )
                raw_cases.append((task, length, raw_ids, expected))

                _, chat_content = _trim_prompt_preserving_tail(
                    tokenizer,
                    body,
                    suffix,
                    max(256, target_tokens - chat_overhead),
                )
                chat_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": chat_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                chat_ids = tokenizer.encode(chat_text, add_special_tokens=False)
                chat_cases.append((task, length, chat_ids, expected))

    return {"raw": raw_cases, "chat": chat_cases}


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


@torch.no_grad()
def _eval_mode(
    model, tokenizer, cases: list[tuple[str, int, list[int], list[str]]]
) -> dict:
    by_task_32: dict[str, list[bool]] = {
        "vt_multihop": [],
        "kv_overwrite_updated": [],
        "kv_overwrite_retained": [],
        "niah_multikey": [],
    }
    by_task_64: dict[str, list[bool]] = {k: [] for k in by_task_32}
    by_len_32: dict[str, list[bool]] = {}
    by_len_64: dict[str, list[bool]] = {}
    vt_samples: list[dict] = []
    other_examples: list[dict] = []
    vt_seen_lens: set[int] = set()
    other_counts = {"kv_overwrite": 0, "niah_multikey": 0}

    for task, length, prompt_ids, expected in cases:
        inp = torch.tensor(prompt_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        attn = torch.ones_like(inp)
        gen = model.generate(
            input_ids=inp,
            attention_mask=attn,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = gen[0, inp.shape[1] :].tolist()
        dec_32 = tokenizer.decode(gen_ids[:32], skip_special_tokens=True)
        dec_64 = tokenizer.decode(gen_ids[:64], skip_special_tokens=True)
        ok_32 = all(ans in dec_32 for ans in expected)
        ok_64 = all(ans in dec_64 for ans in expected)

        by_task_32[task].append(ok_32)
        by_task_64[task].append(ok_64)
        by_len_32.setdefault(str(length), []).append(ok_32)
        by_len_64.setdefault(str(length), []).append(ok_64)

        if task == "vt_multihop" and length not in vt_seen_lens:
            vt_seen_lens.add(length)
            vt_samples.append(
                {
                    "task": task,
                    "length": length,
                    "expected": expected,
                    "ok_32": ok_32,
                    "ok_64": ok_64,
                    "decoded_64": dec_64[:240],
                }
            )
        elif task != "vt_multihop":
            bucket = "niah_multikey" if task == "niah_multikey" else "kv_overwrite"
            if (not ok_64 or len(other_examples) < 4) and other_counts[bucket] < 2:
                other_counts[bucket] += 1
                other_examples.append(
                    {
                        "task": task,
                        "length": length,
                        "expected": expected,
                        "ok_32": ok_32,
                        "ok_64": ok_64,
                        "decoded_64": dec_64[:240],
                    }
                )
        del inp, attn, gen

    def _summarize(
        by_task: dict[str, list[bool]], by_len: dict[str, list[bool]]
    ) -> dict:
        all_hits = [x for vals in by_task.values() for x in vals]
        kv_all = by_task["kv_overwrite_updated"] + by_task["kv_overwrite_retained"]
        return {
            "overall_acc": round(sum(all_hits) / max(len(all_hits), 1), 3),
            "vt_multihop_acc": round(
                sum(by_task["vt_multihop"]) / max(len(by_task["vt_multihop"]), 1), 3
            ),
            "kv_overwrite_acc": round(sum(kv_all) / max(len(kv_all), 1), 3),
            "kv_overwrite_updated_acc": round(
                sum(by_task["kv_overwrite_updated"])
                / max(len(by_task["kv_overwrite_updated"]), 1),
                3,
            ),
            "kv_overwrite_retained_acc": round(
                sum(by_task["kv_overwrite_retained"])
                / max(len(by_task["kv_overwrite_retained"]), 1),
                3,
            ),
            "niah_multikey_acc": round(
                sum(by_task["niah_multikey"]) / max(len(by_task["niah_multikey"]), 1), 3
            ),
            "by_len": {
                k: round(sum(v) / max(len(v), 1), 3)
                for k, v in sorted(by_len.items(), key=lambda item: int(item[0]))
            },
        }

    return {
        "at_32": _summarize(by_task_32, by_len_32),
        "at_64": _summarize(by_task_64, by_len_64),
        "vt_samples": vt_samples,
        "other_examples": other_examples,
    }


def main() -> None:
    from transformers import AutoTokenizer

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    local_conv = _copy_bucket_ckpt(CONV_BUCKET, WORK_ROOT / "converted-0.8b")
    local_stock_merged = _copy_bucket_ckpt(
        LONG_OUT_BUCKET / "stock-merged", WORK_ROOT / "stock-merged"
    )
    local_gdn2_merged = _copy_bucket_ckpt(
        LONG_OUT_BUCKET / "gdn2-merged", WORK_ROOT / "gdn2-merged"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    suites = _make_cases(tokenizer)
    print(
        f"Prepared {len(suites['raw'])} raw and {len(suites['chat'])} chat RULER cases.",
        flush=True,
    )

    results = {}
    for name, mpath, rev in (
        ("stock_step0", MODEL_ID, REVISION),
        ("gdn2_step0", str(local_conv), None),
        ("stock_sft_16k", str(local_stock_merged), None),
        ("gdn2_sft_16k", str(local_gdn2_merged), None),
    ):
        model = _load_eval_model(mpath, revision=rev)
        mode_res = {}
        for mode_name in ("raw", "chat"):
            mode_res[mode_name] = _eval_mode(model, tokenizer, suites[mode_name])
            print(
                f"DIAG_{name.upper()}_{mode_name.upper()}_SCORES:",
                json.dumps(
                    {
                        "at_32": mode_res[mode_name]["at_32"],
                        "at_64": mode_res[mode_name]["at_64"],
                    }
                ),
                flush=True,
            )
            print(
                f"DIAG_{name.upper()}_{mode_name.upper()}_SAMPLES:",
                json.dumps(
                    {
                        "vt": mode_res[mode_name]["vt_samples"],
                        "other": mode_res[mode_name]["other_examples"],
                    }
                ),
                flush=True,
            )
        results[name] = mode_res
        del model
        torch.cuda.empty_cache()

    out_text = json.dumps(results, indent=2) + "\n"
    (WORK_ROOT / "ruler_diag_summary.json").write_text(out_text)
    (LONG_OUT_BUCKET / "ruler_diag_summary.json").write_text(out_text)
    print("RULER_DIAG_JSON:", out_text, flush=True)


if __name__ == "__main__":
    main()
