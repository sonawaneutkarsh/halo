# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-0.8B` (post-trained `KL=0` GDN-2 checkpoint at `RaameshB/qwen35-0.8b-gdn2-kl0-sft`; untrained `Qwen/Qwen3.8-27B` GDN-2 conversion artifact at `RaameshB/qwen38-27b-gdn2-bf16-gguf`)
- Best-use tracks: none
Team lead: @RaameshB
- Submitter: @sonawaneutkarsh
- Team: Utkarsh Sonawane, Raamesh B., JamesF
- Branch of the public fork that holds the final code: `work`

## What changed and why

We implemented `Qwen3_5GDN2Mixer` (`halo/models/families/qwen3_5_gdn2.py`), Triton/FLA and Ampere GDN-2 kernels (`halo/kernels/gdn2.py`, `halo/kernels/gdn2_ampere.py`, MIT-licensed `scripts/benchmarks/fla_gdn2_gva.LICENSE`), `inductive_bias` and exact `KL=0` `tiled` checkpoint conversion (`scripts/before_training/convert_qwen3_5_gdn2.py`), BF16 GGUF export (`scripts/after_training/export_qwen3_5_gdn2_gguf.py`), and `gdn2/*` diagnostics (`halo/callbacks/gdn2_metrics.py`) to test whether per-channel decay/erase/write gates improve long-context state tracking over scalar `GDN-1` during post-training upcycling.

## Result

On `Qwen/Qwen3.5-0.8B` (`2fc06364715b967f1860aea9cf38778875588b17`, `1x NVIDIA A100-SXM4-80GB`, `seed=42`, `1` run per condition), exact `KL=0` dense GDN-2 with `5x` gate LR (`2e-4` on `113.2M` gate params, `4e-5` on LoRA) broke symmetry cleanly (`var_b: 0 -> 0.00620`, `b_w_l2: 0 -> 1.104`) and hit `1.000` syntax validity after fixing dual stop tokens (`[248046, 248044]`), but did not consistently outperform stock GDN-1:

- Long multi-turn Python bug-fix `pass@1` (`60` prompts, 4K–32K): `0.367` (`stock_sft`, `538` steps) vs `0.300` (`gdn2_kl0_sft_time`, `364` steps) and `0.317` (`gdn2_kl0_sft_step`, `538` steps).
- `PG19` 32K perplexity: `24.233` (`stock_sft`) vs `28.666` (`gdn2_kl0_sft_time`) and `25.628` (`gdn2_kl0_sft_step`).
- Training step time (16K packing, A100): `1.670 s/step` (stock) vs `2.471 s/step` (`1.48x` slower, dense GDN-2).
- Short `HumanEval` `pass@1` (`40` prompts): `0.000` (`stock_sft`) vs `0.025` (`gdn2_kl0_sft_step`).

## 27B evaluation

Utkarsh evaluated the untrained GDN-2 conversion of `Qwen/Qwen3.8-27B` against stock on RULER (GDN-2 vs stock, BF16, temperature 0, seed 42, one run per side): 8K `0.9707` vs `0.9742`, 32K `0.9408` vs `0.9328`, and 64K `0.9654` vs `0.9650`. These single-run measurements were close and do not establish statistical equivalence or a reliable improvement. The 64K comparison has a hardware confound (GDN-2 on H200, baseline on A100). A custom overwrite diagnostic at 8K and 32K was saturated for both models (lenient `1.0`, strict `0.0`, ambiguous `13/13`). Eval code is on branch `evals/utkarsh-ruler-baseline` at `75e834329b1013aa3162bf41e66e951834023ad0` in the team repository.

## Contributions

- Utkarsh Sonawane: 27B RULER baselines and GDN-2 evaluations, custom overwrite diagnostic and strict scorer, analysis and submission packaging.
- Raamesh B. (https://huggingface.co/RaameshB): GDN-2 implementation, conversion, kernels, 0.8B post-training experiments and report.
- JamesF: early infrastructure and Hindsight setup.

## How to reproduce

```bash
python3 scripts/benchmarks/gdn2_0p8b_replication/a100_kl0_script.py
```

Eval-only on a checkpoint (base or post-trained):

```bash
python3 scripts/benchmarks/gdn2_0p8b_replication/eval_bugfix_checkpoint.py --model RaameshB/qwen35-0.8b-gdn2-kl0-sft
```

Requires `1x` GPU (measured on `1x NVIDIA A100-SXM4-80GB`, `~108` minutes for full 5-checkpoint calibration, training, evaluation, and GGUF export). See `scripts/benchmarks/gdn2_0p8b_replication/README.md` and `scripts/benchmarks/gdn2_0p8b_replication/gdn2_experiment_report.md` for all six experiments and CPU test commands.

## What it builds on

- `fla-org/flash-linear-attention` (MIT License, `scripts/benchmarks/fla_gdn2_gva.LICENSE`)
- `Qwen/Qwen3.5-0.8B` (`https://huggingface.co/Qwen/Qwen3.5-0.8B`)
- Public datasets: `KodCode/KodCode-V1`, `HuggingFaceFW/fineweb-edu`, `zai-org/LongAlign-10k`, `HuggingFaceH4/ultrachat_200k`, `google-research-datasets/mbpp`, `openai/openai_humaneval`, `emozilla/pg19-test`

## Platforms used

- Hugging Face Jobs on NVIDIA A100/H200 GPUs: 0.8B training/evaluation and 27B RULER evaluation.
- Hugging Face Hub: public model artifacts and public datasets.
- GitHub: code, replication scripts, and submission branch.
- No partner best-use track is entered.

## Third-party materials

Qwen base models are Apache-2.0. FLA-derived kernel code is MIT-licensed with attribution in `scripts/benchmarks/fla_gdn2_gva.LICENSE`. Training and evaluation datasets are linked above and remain under their respective dataset-card licenses.

## Limits

GDN-2 upcycling added `1.16x` to `1.50x` step-time overhead and did not consistently outperform stock GDN-1 under short 10–23 minute SFT budgets on `Qwen/Qwen3.5-0.8B` (single seed `42`). Multi-billion-token continual pretraining and direct `Qwen/Qwen3.8-27B` training were not tested.

## Acknowledgment

- Rules read and accepted by: @RaameshB, 2026-12-03

- Rules read and accepted by: @sonawaneutkarsh, 2026-12-13
