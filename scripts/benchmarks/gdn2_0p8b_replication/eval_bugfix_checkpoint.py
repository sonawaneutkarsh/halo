"""Standalone eval-only runner for any stock GDN-1 or GDN-2 Qwen3.5 checkpoint.

Builds the exact deterministic 60 long bug-fix prompts (4K-32K, MBPP + HumanEval),
40 disjoint short HumanEval prompts, 4 PG19 32K books, and optional 27 CoT RULER
prompts directly from public Hugging Face datasets (no training or private bucket needed).

Usage:
  python3 scripts/benchmarks/gdn2_0p8b_replication/eval_bugfix_checkpoint.py \
    --model RaameshB/qwen35-0.8b-gdn2-kl0-sft
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

REP_DIR = Path(__file__).resolve().parent
if str(REP_DIR) not in sys.path:
    sys.path.insert(0, str(REP_DIR))

from a100_bugfix_script import (  # noqa: E402
    LONG_EVAL_LENGTHS,
    LONG_EVAL_PROBLEMS,
    PG19_BOOKS,
    SHORT_HE_COUNT,
    _ast_canonical,
    _build_bugfix_texts,
    _extract_top_func_name,
    _render_bugfix_chat_prompt,
    _verify_eval_item,
)
from a100_kl0_script import (  # noqa: E402
    _chunked_seq_nll,
    _extract_python_code,
    _grade_code_task,
    _load_eval_model,
    _make_cot_ruler_cases,
    _probe_32k_gdn2_health,
    _resolve_stop_ids,
    _score_cot_ruler,
)


def build_eval_suite(tokenizer, *, include_ruler: bool = True) -> dict:
    """Deterministically build the held-out MBPP/HumanEval/PG19/(RULER) eval suite."""
    mbpp_test = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
    mbpp_val = list(load_dataset("google-research-datasets/mbpp", "full", split="validation"))
    mbpp_prompt = list(load_dataset("google-research-datasets/mbpp", "full", split="prompt"))
    he_test = list(load_dataset("openai/openai_humaneval", "openai_humaneval", split="test"))

    sibling_pool: list[tuple[str, str, str]] = []
    raw_mbpp_cands: list[dict] = []
    for row in mbpp_test:
        fn_name, sig = _extract_top_func_name(row["code"])
        if fn_name and sig:
            tests = list(row["test_list"])
            setup = (row.get("test_setup_code") or "").strip()
            test_code = (setup + "\n" if setup else "") + "\n".join(tests)
            raw_mbpp_cands.append(
                {
                    "id": f"mbpp_{row['task_id']}",
                    "source": "mbpp_test",
                    "fn_name": fn_name,
                    "sig_line": sig,
                    "spec": f"{row['text'].strip()}\nRequired signature:\n`{sig}`\nExample check: `{tests[0]}`",
                    "code": row["code"].strip(),
                    "test_code": test_code,
                    "seed": 5000 + int(row["task_id"]),
                }
            )

    for row in mbpp_val + mbpp_prompt:
        fn_name, _ = _extract_top_func_name(row["code"])
        if fn_name and "<|im_" not in row["code"]:
            sibling_pool.append((fn_name, f"utils/{fn_name}.py", row["code"].strip()))

    raw_he_cands: list[dict] = []
    for idx, row in enumerate(he_test):
        fn_name = row["entry_point"]
        full_code = (row["prompt"] + row["canonical_solution"]).strip()
        raw_he_cands.append(
            {
                "id": row["task_id"],
                "source": "humaneval",
                "fn_name": fn_name,
                "sig_line": f"def {fn_name}(...)",
                "spec": row["prompt"].strip(),
                "prompt_raw": row["prompt"],
                "code": full_code,
                "test_code": row["test"] + f"\ncheck({fn_name})\n",
                "seed": 9000 + idx,
            }
        )

    rng_eval = random.Random(42)
    rng_eval.shuffle(raw_mbpp_cands)
    rng_eval.shuffle(raw_he_cands)

    with ProcessPoolExecutor(max_workers=8) as pool:
        verified_mbpp = [x for x in pool.map(_verify_eval_item, raw_mbpp_cands[:40]) if x]
        verified_he = [x for x in pool.map(_verify_eval_item, raw_he_cands[:80]) if x]

    long_mbpp = verified_mbpp[:8]
    long_he = verified_he[:7]
    long_probs = (long_mbpp + long_he)[:LONG_EVAL_PROBLEMS]
    long_he_ids = {p["id"] for p in long_he}
    short_he_pool = [p for p in verified_he[7:] if p["id"] not in long_he_ids][:SHORT_HE_COUNT]

    used_long_fns = {p["fn_name"] for p in long_probs}
    for cand in raw_mbpp_cands[40:]:
        if cand["fn_name"] not in used_long_fns and "<|im_" not in cand["code"]:
            sibling_pool.append((cand["fn_name"], f"helpers/{cand['fn_name']}.py", cand["code"]))

    long_eval_cases: list[dict] = []
    for len_idx, length in enumerate(LONG_EVAL_LENGTHS):
        target_tokens = length - 512
        for prob_idx, prob in enumerate(long_probs):
            subtask = "bugfix_traceback" if (prob_idx + len_idx) % 2 == 0 else "spec_overwrite"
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
            sibs = [(mp, mc) for fn, mp, mc in sibling_pool if fn != prob["fn_name"]]
            mod_rng.shuffle(sibs)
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
                tokenizer, prefix=prefix, modules=expanded_sibs, suffix=suffix, target_tokens=target_tokens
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
                    "stale_asts": [_ast_canonical(b1_code), _ast_canonical(b2_code)],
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

    raw_pg19 = load_dataset("emozilla/pg19-test", split="test")
    pg19_32k_seqs: list[torch.Tensor] = []
    for row in raw_pg19:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        if len(ids) >= 32768:
            pg19_32k_seqs.append(torch.tensor(ids[:32768], dtype=torch.long).unsqueeze(0))
        if len(pg19_32k_seqs) >= PG19_BOOKS:
            break

    return {
        "long_eval_cases": long_eval_cases,
        "short_he_cases": short_he_cases,
        "pg19_32k_seqs": pg19_32k_seqs,
        "ruler_cases": _make_cot_ruler_cases(tokenizer) if include_ruler else [],
    }


@torch.no_grad()
def evaluate(model_path: str, revision: str | None, *, include_ruler: bool) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
    _, eot_id, eos_ids = _resolve_stop_ids(tokenizer)
    suite = build_eval_suite(tokenizer, include_ruler=include_ruler)

    model = _load_eval_model(model_path, revision=revision)
    gdn2_health_32k = _probe_32k_gdn2_health(model, suite["pg19_32k_seqs"][0])

    pg19_loss = {"8k": 0.0, "16k": 0.0, "32k": 0.0}
    pg19_tok = {"8k": 0, "16k": 0, "32k": 0}
    for seq in suite["pg19_32k_seqs"]:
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

    long_jobs = []
    for case in suite["long_eval_cases"]:
        inp = torch.tensor(case["prompt_ids"], dtype=torch.long, device="cuda").unsqueeze(0)
        gen = model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=384,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=eot_id,
        )
        raw_out = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=False)
        extracted = _extract_python_code(raw_out, fn_name=case["fn_name"], prompt_raw=case.get("prompt_raw"))
        long_jobs.append((extracted, case["test_code"], case["fn_name"], case["stale_asts"]))
        del inp, gen

    short_jobs = []
    for case in suite["short_he_cases"]:
        inp = torch.tensor(case["prompt_ids"], dtype=torch.long, device="cuda").unsqueeze(0)
        gen = model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=384,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=eot_id,
        )
        raw_out = tokenizer.decode(gen[0, inp.shape[1] :], skip_special_tokens=False)
        extracted = _extract_python_code(raw_out, fn_name=case["fn_name"], prompt_raw=case["prompt_raw"])
        short_jobs.append((extracted, case["test_code"], case["fn_name"], []))
        del inp, gen

    ruler_raw = []
    for task, length, prompt_ids, expected, max_new in suite["ruler_cases"]:
        inp = torch.tensor(prompt_ids, dtype=torch.long, device="cuda").unsqueeze(0)
        gen = model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=eot_id,
        )
        ruler_raw.append((gen[0, inp.shape[1] :].tolist(), expected, length, task))
        del inp, gen

    del model
    torch.cuda.empty_cache()

    with ProcessPoolExecutor(max_workers=6) as pool:
        long_res = list(pool.map(_grade_code_task, long_jobs))
        short_res = list(pool.map(_grade_code_task, short_jobs))

    by_len: dict[str, list[bool]] = {}
    by_subtask: dict[str, list[bool]] = {"bugfix_traceback": [], "spec_overwrite": []}
    for case, (passed, _, _) in zip(suite["long_eval_cases"], long_res, strict=True):
        by_len.setdefault(str(case["length"]), []).append(passed)
        by_subtask[case["subtask"]].append(passed)

    return {
        "model": model_path,
        "revision": revision,
        "gdn2_health_32k": gdn2_health_32k,
        "pg19": pg19,
        "bugfix_long": {
            "count": len(long_res),
            "pass_at_1": round(sum(r[0] for r in long_res) / max(len(long_res), 1), 3),
            "syntax_valid_rate": round(sum(r[1] for r in long_res) / max(len(long_res), 1), 3),
            "stale_copy_rate": round(sum(r[2] for r in long_res) / max(len(long_res), 1), 3),
            "bugfix_traceback_pass": round(
                sum(by_subtask["bugfix_traceback"]) / max(len(by_subtask["bugfix_traceback"]), 1), 3
            ),
            "spec_overwrite_pass": round(
                sum(by_subtask["spec_overwrite"]) / max(len(by_subtask["spec_overwrite"]), 1), 3
            ),
            "by_len": {
                k: round(sum(v) / max(len(v), 1), 3) for k, v in sorted(by_len.items(), key=lambda x: int(x[0]))
            },
        },
        "humaneval_short": {
            "count": len(short_res),
            "pass_at_1": round(sum(r[0] for r in short_res) / max(len(short_res), 1), 3),
            "syntax_valid_rate": round(sum(r[1] for r in short_res) / max(len(short_res), 1), 3),
        },
        "ruler_cot": _score_cot_ruler(ruler_raw, tokenizer) if include_ruler else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model ID or local merged checkpoint path")
    parser.add_argument("--revision", default=None, help="Optional HF revision SHA")
    parser.add_argument("--skip-ruler", action="store_true", help="Skip the 27-prompt CoT RULER check")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    res = evaluate(args.model, args.revision, include_ruler=not args.skip_ruler)
    text = json.dumps(res, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print("EVAL_RESULT_JSON:", text, flush=True)


if __name__ == "__main__":
    main()
