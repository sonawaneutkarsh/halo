# GDN-1 to GDN-2 Upcycling Replication Package (`Qwen/Qwen3.5-0.8B`)

This directory contains the self-contained experiment runners and full plain-English report ([gdn2_experiment_report.md](gdn2_experiment_report.md)) for all six `Qwen/Qwen3.5-0.8B` (`2fc06364715b967f1860aea9cf38778875588b17`) conversion, SFT, and evaluation runs on `1x NVIDIA A100-SXM4-80GB` (`sm80`).

## Public Models, Datasets, and Kernel License

- **Base model:** `https://huggingface.co/Qwen/Qwen3.5-0.8B` (`2fc06364715b967f1860aea9cf38778875588b17`)
- **Published checkpoints:**
  - `https://huggingface.co/RaameshB/qwen35-0.8b-gdn2-kl0-sft` (`Qwen3.5-0.8B` post-trained `538`-step `KL=0` GDN-2 checkpoint + BF16 GGUF)
  - `https://huggingface.co/RaameshB/qwen35-0.8b-gdn2-bf16-gguf` (`Qwen3.5-0.8B` untrained GDN-2 conversion GGUF)
  - `https://huggingface.co/RaameshB/qwen38-27b-gdn2-bf16-gguf` (`Qwen3.8-27B` untrained GDN-2 conversion GGUF)
- **Public training datasets:**
  - `https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k` (Exp 1: 4K SFT)
  - `https://huggingface.co/datasets/zai-org/LongAlign-10k` (Exp 2 & Exp 4: 16K SFT)
  - `https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu` (`sample-10BT`, Exp 4 & Exp 5/6)
  - `https://huggingface.co/datasets/KodCode/KodCode-V1` (Exp 5 & Exp 6: 2,824 verified coding problems)
- **Public evaluation datasets:**
  - `https://huggingface.co/datasets/google-research-datasets/mbpp` (`full`)
  - `https://huggingface.co/datasets/openai/openai_humaneval`
  - `https://huggingface.co/datasets/emozilla/pg19-test`
- **Kernel license:** `scripts/benchmarks/fla_gdn2_gva.LICENSE` (MIT License, Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li, from `fla-org/flash-linear-attention`).

## Quick Replication Inside the Halo Container

1. **CPU tests:**
   ```bash
   pytest -m cpu tests/cpu/kernels/test_gdn2.py tests/cpu/kernels/test_gdn2_backend.py tests/cpu/models/test_qwen3_5_gdn2.py
   ```
2. **Convert `Qwen/Qwen3.5-0.8B` to GDN-2 (`--init_mode tiled` for exact `KL=0` or `inductive_bias`):**
   ```bash
   python3 scripts/before_training/convert_qwen3_5_gdn2.py \
     --model_id Qwen/Qwen3.5-0.8B \
     --revision 2fc06364715b967f1860aea9cf38778875588b17 \
     --output_dir /tmp/converted-0.8b-tiled \
     --init_mode tiled
   ```
3. **Run the clean `KL=0` bug-fix SFT + fixed-EOS evaluation:**
   ```bash
   python3 scripts/benchmarks/gdn2_0p8b_replication/a100_kl0_script.py
   ```
   (Note: the `a100_*.py` scripts expect `OUT_ROOT=/outputs/...` and `/tmp/...` paths from our HF Jobs runner; adjust `OUT_ROOT` / `BUGFIX_BUCKET` if running standalone after `a100_bugfix_script.py` generates `mixed_bugfix_16k_train.jsonl` and `eval_suite.json`.)
4. **Eval-only on any trained or base checkpoint (standalone, builds evals from public HF datasets):**
   ```bash
   python3 scripts/benchmarks/gdn2_0p8b_replication/eval_bugfix_checkpoint.py --model RaameshB/qwen35-0.8b-gdn2-kl0-sft
   ```
