# GDN-1 to GDN-2 upcycling report on Qwen3.5-0.8B

Authors: Raamesh & Antigravity
Model tested: `Qwen/Qwen3.5-0.8B` at pinned Hugging Face revision `2fc06364715b967f1860aea9cf38778875588b17`
Hardware: single NVIDIA A100-SXM4-80GB GPU per run on Hugging Face Jobs, random seed `42`, one run per condition

Across six remote A100 experiments on `Qwen/Qwen3.5-0.8B`, replacing Gated DeltaNet `GDN-1` with `GDN-2` and running 10 to 23 minutes of supervised fine-tuning did not beat stock Qwen on long-document language modeling or multi-turn Python bug-fixing. Dense `GDN-2` also ran `1.16x` to `1.50x` slower per training step.

Recommendation: stop this line of work on the small model and do not use larger GPU budgets to upcycle `Qwen/Qwen3.8-27B` under a short post-training regime.

## Summary of the six experiments

Each experiment tested one hypothesis for why GDN-2 had not pulled ahead yet, moving from initialization scaling to data balance, optimizer learning rates, and evaluation bugs.

| # | Experiment | What we changed | Step speed vs stock | Main result |
|---|---|---|---|---|
| 1 | 4K UltraChat gate ([job](https://huggingface.co/jobs/RaameshB/6b139bdfdccc34da94510a91)) | Verified A100 kernels, gentle `inductive_bias` init, 10-minute short-chat fine-tuning | `1.16x` slower (`1.921` vs `1.658 s/step`) | Tied on perplexity (`4.294` vs `4.297`) and RULER (`0.708` vs `0.708`); gates barely moved |
| 2 | 16K LongAlign fine-tuning ([job](https://huggingface.co/jobs/RaameshB/6b13acb5dccc34da94514e18)) | Trained on pure 16K long chat at learning rate `1e-4` | `1.11x` slower (`2.423` vs `2.181 s/step`) | Gates moved `5%` to `7%`, yet 1.6% supervised tokens wrecked PG19 (`23.23 -> 48.73` stock, `25.77 -> 58.30` GDN-2) |
| 3 | Aggressive initialization sweep ([job](https://huggingface.co/jobs/RaameshB/6b14b5295f905d98005dc920)) | Swept 9 perturbation scales at step 0 without training | Same architecture | Winner `invsens_s1` raised overwrite probe (`0.800` vs `0.600`), at `+28.6%` PG19 32K perplexity cost |
| 4 | Mixed 16K FineWeb and LongAlign ([job](https://huggingface.co/jobs/RaameshB/6b14c877dccc34da945673fd)) | Mixed FineWeb-Edu continuations (`20.9%` supervised) at `lr=4e-5` | `1.35x` slower (`2.103` vs `1.557 s/step`) | PG19 drift fixed; LongAlign tied (`13.83` vs `13.86`); RULER strict `0.833` vs `0.889` (`0.926` vs `0.889` substr) |
| 5 | Multi-turn Python bug fixing ([job](https://huggingface.co/jobs/RaameshB/6b1643df5f905d9800640a62)) | Execution-graded code fine-tuning, rank-128 SVD decay, `5x` gate learning rate (`2e-4`) | `1.50x` slower (`2.508` vs `1.670 s/step`) | Low-rank decay ran slower on width 1024; step-0 init hurt coding (`0.267` vs `0.433`); exposed stop-token bug |
| 6 | Clean KL=0 dense run ([job](https://huggingface.co/jobs/RaameshB/6b171213ee3e16bc21b0a364)) | Exact `KL=0` tiled init, dense gates, `5x` gate learning rate, dual stop tokens | `1.48x` slower (`2.471` vs `1.670 s/step`) | Zero step-0 gap (`0.433` vs `0.433`), clean symmetry breaking, `1.000` syntax; still trailed stock (`0.317` vs `0.367` equal steps) |

## What GDN-1 and GDN-2 actually are

`Qwen/Qwen3.5-0.8B` is a 24-layer hybrid model with hidden width `1024`. Eighteen layers are linear-attention blocks running `GDN-1`, and six layers are standard full attention, with one full-attention layer after every three linear layers. Each linear layer uses 16 key heads and 16 value heads of width `128`.

Standard full attention caches every past key and value vector, so memory and compute grow with sequence length. Linear attention instead updates one fixed `128 x 128` state matrix per head as each token arrives. Because the matrix size never grows, the model needs gates that decide what to forget and what to write on every token.

`GDN-1` controls that matrix with two scalar projections per head named `in_proj_a` and `in_proj_b`. For each token, a head predicts one **decay** number and one **update** number. Every channel inside that head shares the same forget rate and the same write rate.

`GDN-2` replaces those two scalar gates with three full vector gates named `in_proj_decay`, `in_proj_erase`, and `in_proj_write`. Each projection outputs `16 x 128 = 2,048` gate values per token, giving every channel its own forget, erase, and write control. Kept dense across the 18 linear layers, those three projections add up to `113,246,784` trainable gate weights across `54` gate matrices. The goal is selective state control: a head should be able to overwrite one fact in long context without smearing neighboring channels.

We tested **upcycling**, meaning we converted a pretrained GDN-1 checkpoint into GDN-2 weights and ran short **supervised fine-tuning (SFT)** rather than pretraining from scratch. In every training run, we trained `linear_attn` parameters in full and applied `LoRA` adapters of rank `32` and alpha `64` to attention `q/k/v/o` and MLP `gate/up/down` weights. Runs used `bfloat16` precision with sequence packing up to `16,384` tokens, except Experiment 1 at `4,096` tokens.

## How we measured quality, speed, and gate health

The tables in this report compare checkpoints on language modeling, synthetic long-context memory, executable Python bug fixing, and internal gate behavior. You can read each group of metrics below before diving into the runs.

- **Perplexity (PPL) on PG19 and LongAlign:** Perplexity measures how uncertain the model is on held-out text, where lower is better. We scored `PG19` books at `8,192`, `16,384`, and `32,768` tokens to verify that short-window fine-tuning did not break long-range reading, and we scored held-out `LongAlign` conversations on both full text and assistant answer tokens.
- **RULER synthetic memory tasks:** RULER hides lookups inside `8,192` to `32,768` tokens of filler text. We tested **multi-key needle-in-a-haystack (NIAH)** on 16 planted 6-digit codes, **multi-hop variable tracking** across assignments such as `V3 = V2`, `V2 = V1`, `V1 = V0 = 5406`, and **key-value overwrite** on 10 registers where half are updated twice and half stay untouched.
- **Multi-turn Python bug fixing (`pass@1`):** To test selective state updates on real code, we built `4,096` to `32,768`-token prompts from held-out `MBPP` and `HumanEval` problems surrounded by unrelated Python modules. Each prompt asks the model to fix a buggy function from a traceback or implement a changed specification. We execute every answer in an isolated Python subprocess and measure **pass@1**, **syntax validity**, and **stale-copy rate**, which tracks how often a failed model copies an old buggy implementation verbatim. We also grade `40` disjoint short `HumanEval` problems.
- **GDN-2 gate health:** During a `32,768`-token forward pass we log `var_b` and `b_w_l2`. When `var_b` is `0.0`, erase gate values are identical across channels inside a head like GDN-1. When `b_w_l2` is `0.0`, erase and write gates remain identical. We also log `mean_decay`, relative Frobenius weight changes during training, and `max_state_norm` to confirm the memory matrix stays numerically bounded.

Because GDN-2 runs slower per step than stock GDN-1, matching wall-clock GPU time gives GDN-2 fewer optimizer steps. Starting in Experiment 5, we saved both an **equal-time** GDN-2 checkpoint at the same GPU seconds as stock and an **equal-step** GDN-2 checkpoint at the same step count as stock. That lets you separate kernel speed loss from representation quality.

## Experiment 1 and the 4K baseline

Before running long-context jobs, we verified CPU tests, A100 `sm80` Triton kernels, checkpoint conversion, BF16 GGUF export, and a 10-minute 4K `UltraChat` fine-tuning baseline in jobs `6b13896edccc34da9450c270` and `6b139bdfdccc34da94510a91`.

On CPU, the full suite passed `133` tests with `1` skipped for the absent `gguf` package, covering `1,147` subtests in `68.14s`. The focused gate run passed `41` tests and `57` subtests in `21.99s`. On the A100 GPU, the `fla_gva` Triton backend matched the reference implementation within `0.000488` on forward outputs and `0.00415` on final states for both `packed=False` and `packed=True`. Single-token recurrent decoding also passed, and GGUF export produced a valid BF16 `qwen3_5_gdn2` model weighing `1.611 GiB` across `338` tensors, including all `54` gate tensors.

We initialized GDN-2 with `inductive_bias` scaling (`lambda_d=0.35`, `lambda_b=0.25`, `lambda_w=0.25`, multiplier `1.0`). That scheme adds small data-calibrated channel differences at step 0, moving calibration perplexity by `+3.1%` from `6.026` to `6.213` while keeping `var_b = 0.000885`, `b_w_l2 = 0.438`, and `max_state_norm = 20.05`.

In 10 minutes of equal-time 4K `UltraChat` training, stock completed `361` steps at `1.658 s/step` over `4.61M` supervised tokens with `train_loss = 1.252`. GDN-2 completed `312` steps at `1.921 s/step`, running `1.16x` slower over `3.97M` supervised tokens with `train_loss = 1.261`. Both models ended virtually tied across every benchmark.

| Checkpoint | Steps | Held-out overall PPL ↓ | Held-out >4K PPL ↓ | RULER 2K–8K overall ↑ | RULER variable tracking ↑ | RULER multi-value NIAH ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `stock_step0` | 0 | `5.362` | `4.823` | `0.583` | `0.167` | `1.000` |
| `gdn2_step0` | 0 | `5.306` | `4.961` | `0.583` | `0.167` | `1.000` |
| `stock_sft` | 361 | `4.297` | `4.245` | `0.708` | `0.417` | `1.000` |
| `gdn2_sft` | 312 | `4.294` | `4.263` | `0.708` | `0.417` | `1.000` |

Channel diversity barely shifted during 4K training. Over `312` steps, `var_b` moved from `0.000792` to `0.000806` and `b_w_l2` moved from `0.415` to `0.421`, showing that short chat did not pressure linear attention enough to specialize GDN-2 gates.

## Experiment 2 and the 16K drift traps

To stress linear memory over longer windows, we trained at `16,384` tokens for `900` seconds per arm at `lr=1e-4` on `zai-org/LongAlign-10k` in job `6b13acb5dccc34da94514e18`. We used `6,936` training conversations up to 16K tokens, holding out `24` rows at 8K to 16K, `16` rows at 16K to 32K, and `8` `PG19` books truncated to 32K. Stock ran `412` steps at `2.181 s/step` with `20.78 GiB` peak GPU memory, while GDN-2 ran `371` steps at `2.423 s/step`.

At `16K` and `lr=1e-4`, GDN-2 gates moved substantially. Weight norms shifted `5.02%` on `in_proj_decay`, `6.61%` on `in_proj_erase`, and `7.32%` on `in_proj_write`, while `var_b` more than doubled from `0.000775` to `0.001731`. Both models also improved assistant-token perplexity on held-out `LongAlign` conversations, dropping from `3.421` to `2.909` on stock and from `3.378` to `2.960` on GDN-2. Yet two measurement traps broke the rest of the run.

First, `PG19` 32K perplexity collapsed from `23.227` to `48.726` on stock and from `25.766` to `58.298` on GDN-2, and full-document `LongAlign` perplexity jumped from `14.630` to `22.218` on stock. In `LongAlign-10k`, long user prompts make up almost all tokens while assistant replies average only `1.61%` of tokens. Stock saw only `179,483` supervised tokens and GDN-2 saw `160,839` over 15 minutes, so taking `400` steps at `lr=1e-4` severely overfit short answers and damaged long-text modeling.

Second, RULER variable tracking dropped to `0.000` after fine-tuning for both models. Our follow-up diagnostic `6b13c1905f905d9800599897` tested `36` raw-completion prompts against `36` chat-templated prompts and isolated a formatting mismatch. Chat-tuned models guessed the final number directly (`"Based on the document, V3 equals 8799."`) instead of writing out intermediate steps `V3 = V2 = V1 = V0`, copying the last distractor `D3`. Switching RULER to chat templates with an explicit step-by-step chain-of-thought instruction fixed that scoring artifact and lifted zero-shot variable tracking from `0.0` to `0.833` strict and `1.000` substring accuracy.

## Experiment 3 and the aggressive initialization sweep

Before re-running 16K training on balanced data, we tested whether GDN-2 needed stronger initial channel diversity at step 0 in job `6b14b5295f905d98005dc920`. We swept `9` initialization candidates varying perturbation scale, erase mode, and per-layer depth scaling. Under `innovation` erase mode, erase weights start oriented away from write weights; under `inv_sens` depth scaling, layers most sensitive to state perturbation receive smaller initial scales.

| Candidate | `lambda_d / b / w` | Calibration PPL (`delta`) | PG19 32K PPL (`delta`) | `var_b` | `b_w_l2` | `max_state_norm_32k` |
|---|---|---|---|---:|---:|---:|
| Stock baseline | scalar | `17.976` | `24.337` | `0.0` | `0.0` | — |
| `baseline_m1` (dami, uniform) | `0.35 / 0.25 / 0.25` | `18.378` (`+2.23%`) | `26.368` (`+8.35%`) | `0.000344` | `0.2237` | `44.12` |
| **`invsens_s1` (winner, innovation)** | `0.65 / 0.40 / 0.40` | `18.975` (`+5.55%`) | `31.287` (`+28.56%`) | `0.002673` | `0.5295` | `147.28` |
| `invsens_s2` (innovation) | `0.85 / 0.50 / 0.50` | `19.410` (`+7.97%`) | `32.679` (`+34.28%`) | `0.003744` | `0.6437` | `176.25` |
| `invsens_ew3` (strongest tested) | `0.90 / 0.80 / 0.80` | `20.899` (`+16.26%`) | `38.304` (`+57.39%`) | `0.007037` | `0.9481` | `407.00` |

We picked `invsens_s1` because it raised `var_b` nearly eightfold over `baseline_m1` while keeping calibration perplexity inside a `+10%` limit. On a 27-prompt step-0 chain-of-thought RULER probe, `invsens_s1` scored `0.800` on `kv_overwrite_updated` against `0.600` for stock, `0.750` against `1.000` on `kv_overwrite_retained`, and `0.889` against `1.000` on multi-key NIAH, starting `+6.95` perplexity points behind stock on two PG19 32K books.

## Experiment 4 on mixed 16K data

To eliminate Experiment 2's language-modeling drift, we mixed all `6,936` `LongAlign` rows with `2,400` `FineWeb-Edu` long document continuations of `6K` to `15K` tokens each, totaling `9,336` rows and `96.1M` tokens with `20.91%` supervised tokens, and lowered learning rate to `4e-5` in job `6b14c877dccc34da945673fd`. Starting from `invsens_s1`, stock ran `578` steps at `1.557 s/step` over `3.37M` supervised tokens in `900` seconds. GDN-2 ran `428` steps at `2.103 s/step`, running `1.35x` slower over `2.42M` supervised tokens.

| Checkpoint | Steps | PG19 32K PPL ↓ | LongAlign 8K–16K Full (Asst) PPL ↓ | LongAlign 16K–32K Full (Asst) PPL ↓ | RULER CoT 54 Strict / Substr ↑ | `kv_overwrite_updated` ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `stock_step0` | 0 | `23.227` | `14.630` (`3.421`) | `10.017` (`3.751`) | `0.870` / `0.926` | `0.556` |
| `gdn2_step0` (`invsens_s1`) | 0 | `29.461` | `15.441` (`3.483`) | `10.700` (`3.813`) | **`0.907` / `0.926`** | `0.556` |
| `stock_sft_16k` | 578 | **`22.379`** | `13.858` (**`2.502`**) | `9.243` (**`2.760`**) | **`0.889`** / `0.889` | `0.333` |
| `gdn2_sft_16k` | 428 | `25.019` | **`13.827`** (`2.517`) | **`9.231`** (`2.784`) | `0.833` / **`0.926`** | **`0.556`** |

Adding `FineWeb-Edu` fixed PG19 drift completely. Stock improved from `23.227` to `22.379`, and GDN-2 recovered most of its step-0 penalty from `29.461` down to `25.019`, bringing `max_state_norm_32k` down from `147.41` to `60.61`. Held-out `LongAlign` scores matched within noise. On the 54-prompt RULER suite, GDN-2 held `kv_overwrite_updated` at `0.556` while stock slipped to `0.333`, and GDN-2 hit `1.000` substring accuracy on variable tracking while trailing stock on strict formatting (`0.722` vs `1.000`). At `lr=4e-5`, gate weights moved only `2.46%` on decay, `3.11%` on erase, and `3.41%` on write, leaving open whether stronger gate updates on a real coding task could decide the comparison.

## Experiment 5 on multi-turn Python bug fixing

Next, we moved to execution-graded Python bug fixing across `4,096` to `32,768` tokens in job `6b1643df5f905d9800640a62`. We constructed `3,800` training rows (`2,200` multi-turn bug-fix traces at `4K/8K/14K`, `1,200` Python module continuations, and `400` `FineWeb-Edu` continuations; `33.63%` supervised tokens) from `2,824` verified `KodCode-V1` problems. Evaluation used `60` disjoint long bug-fix prompts drawn from `8` `MBPP` and `7` `HumanEval` problems across `4K/8K/16K/32K`, `40` disjoint short `HumanEval` problems, and `4` PG19 32K books.

We also tested two ideas aimed at making GDN-2 faster and letting its gates adapt more quickly. First, matching the official `fla` GDN-2 architecture, we replaced dense `in_proj_decay` with an SVD-initialized **rank-128 low-rank bottleneck** (`1024 -> 128 -> 2048`), cutting trainable gate weights from `113.25M` to `82.58M` and folding `up @ down` back into dense weights before export (`max_recon_err = 3.84e-4`, 2K `nll_diff = 0.000323`). Second, we set a **`5x` learning-rate multiplier** (`2e-4`) on GDN-2 gate matrices while keeping `LoRA` at `4e-5`, starting from the gentler `inductive_bias` checkpoint (`converted-0.8b`) and saving both `358`-step equal-time and `538`-step equal-step checkpoints. Three lessons emerged from this run.

1. **Low-rank decay at hidden dimension `1024`:** Rank-128 GDN-2 ran slower than both stock and dense GDN-2. Stock trained at `1.670 s/step` for `538` steps in `900s`, whereas rank-128 GDN-2 ran at `2.508 s/step` (`1.50x` slower, `358` steps in `900s`). Splitting one `1024 x 2048` matrix multiply into two smaller operations (`1024 x 128` and `128 x 2048`) adds kernel launch and memory overhead at this width instead of speeding up the step.
2. **Step-0 coding loss from perturbation:** Even gentle step-0 channel perturbation hurt coding out of the box. Zero-shot long bug-fix `pass@1` dropped from `0.433` on `stock_step0` (`0.967` syntax valid, `0.167` stale copy) to `0.267` on `gdn2_step0` (`0.933` syntax valid, `0.433` stale copy), while PG19 32K perplexity started worse (`28.148` vs `25.327`). The `5x` gate learning rate itself remained completely stable: `var_b` climbed from `0.00080` to `0.00712`, `b_w_l2` climbed from `0.401` to `1.203`, erase and write weights moved `16.39%` and `17.86%`, and `max_state_norm_32k` stayed near `61`.
3. **Stop-token bug in generation:** Post-SFT coding scores initially collapsed (`stock_sft = 0.233`, `gdn2_sft_time = 0.117`, `gdn2_sft_step = 0.050`). Inspecting raw model outputs showed that `Qwen/Qwen3.5-0.8B`'s `generation_config.json` lists only token `248044` (`<|endoftext|>`) as its stop token and omits `248046` (`<|im_end|>`). Because SFT packed multiple conversations together, fine-tuned models emitted a valid Python function followed by `<|im_end|>`, kept generating into a fake second `assistant` turn until hitting the token limit, and our extractor grabbed the last `</think>` block, throwing away the valid first answer.

## Experiment 6 with exact zero-KL initialization

Our final experiment (`6b171213ee3e16bc21b0a364`) removed those confounders on the exact same `3,800`-row bug-fix dataset. We converted `Qwen/Qwen3.5-0.8B` using exact `KL = 0` **tiled initialization** (`--init_mode tiled`), copying `in_proj_a` and `in_proj_b` uniformly across all 128 channels per head so GDN-2 matches stock GDN-1 mathematically at step 0 (`nll_diff = 0.000195` at 2K, `var_b = 0.0`, `b_w_l2 = 0.0`).

Because low-rank decay slowed width `1024` down, we returned to **dense gates** while keeping the `5x` gate learning rate (`2e-4` on `113,246,784` gate weights, `4e-5` on `201,967,872` LoRA weights) so input gradients could break channel symmetry rapidly. We also passed both stop tokens `eos_token_id=[248046, 248044]` during generation, took the first Python block before any turn spillover, raised short HumanEval `max_new_tokens` from `256` to `384`, and re-evaluated `stock_sft` (`538` steps) under the fixed harness.

Everything worked mechanically on the first run. Exact step-0 parity held on every benchmark, and `5x` gate updates broke symmetry cleanly: `var_b` climbed from `0` to `0.00620`, `b_w_l2` climbed from `0` to `1.104`, within-head channel standard deviation rose from `0.0` to `0.0026–0.0030`, gate matrices shifted `11.74%` on decay, `16.33%` on erase, and `17.83%` on write, and `max_state_norm_32k` stayed bounded at `56.48`. The stop-token fix lifted post-SFT bug-fix syntax validity to `1.000` (`60/60`) across all three trained models, raising `stock_sft` from `0.233` to `0.367`.

| Checkpoint | Steps | PG19 8K / 16K / 32K PPL ↓ | Bug-Fix Long `pass@1` (syn / stale) ↑ | Bug-Fix Traceback / Overwrite ↑ | HumanEval Short `pass@1` ↑ |
|---|---:|---:|---:|---:|---:|
| `stock_step0` | 0 | `28.42` / `26.96` / `25.33` | **`0.433`** (`0.983` / `0.167`) | **`0.533`** / `0.333` | **`0.175`** |
| `gdn2_kl0_step0` | 0 | `28.42` / `26.97` / `25.33` | **`0.433`** (`0.967` / `0.150`) | **`0.567`** / `0.300` | **`0.175`** |
| `stock_sft` | 538 | **`27.33` / `25.91` / `24.23`** | **`0.367`** (`1.000` / `0.017`) | **`0.367`** / **`0.367`** | `0.000` |
| `gdn2_kl0_sft_time` | 364 | `32.27` / `30.61` / `28.67` | `0.300` (`1.000` / `0.033`) | `0.267` / `0.333` | `0.000` |
| `gdn2_kl0_sft_step` | 538 | `28.78` / `27.32` / `25.63` | `0.317` (`1.000` / `0.033`) | `0.267` / **`0.367`** | `0.025` |

We also ran the 27-prompt CoT RULER check on these five checkpoints. Both step-0 checkpoints scored `0.852` overall and `0.200` on `kv_overwrite_updated`. After Python-heavy SFT, `enable_thinking=False` chat RULER hit a formatting conflict: `stock_sft` looped `<think>\n\n</think>` to `0.000`, while `gdn2_kl0_sft_time` and `gdn2_kl0_sft_step` emitted bare code fences on `vt_multihop_cot`, landing at `0.370` and `0.185` overall (`kv_overwrite_updated` reached `4/5 = 0.800` at step `364` and `2/5 = 0.400` at step `538`).

Even with zero step-0 loss, dense gates, 100% syntax validity, and a full `538`-step match, `gdn2_kl0` did not beat stock. Pushing `113M` newly untied gate weights `12%` to `18%` out of the pretrained basin pulled PG19 32K perplexity up to `28.67` at step `364` and only partly recovered to `25.63` at step `538`, finishing `+1.40` worse than `stock_sft` at `24.23`. Dense GDN-2 still ran `1.48x` slower per step (`2.471` vs `1.670 s/step`), and `gdn2_kl0_sft_step` trailed `stock_sft` on long Python bug fixing (`0.317` vs `0.367`) despite taking `1.48x` more GPU time. Exported BF16 GGUF verification passed (`1.611 GiB`, `338` BF16 tensors, `54` gate tensors, architecture `qwen3_5_gdn2`).

## Why upcycling struggled and what remains untested

Three factors worked against GDN-2 upcycling on a `0.8B` post-training budget.

1. **Gate adaptation vs short horizon:** At `lr=4e-5`, GDN-2 gates moved only `2.5%` to `3.4%` and stayed close to GDN-1. At `lr=2e-4`, `113.2M` gate weights broke symmetry cleanly (`12%` to `18%`) while perturbing linear-attention states faster than 15 to 21 minutes of SFT could re-stabilize.
2. **Throughput loss:** Dense GDN-2 ran `1.16x` to `1.50x` slower per step than stock GDN-1 on A100, reducing the updates GDN-2 fits into any equal wall-clock run.
3. **Narrow-SFT forgetting on 0.8B:** Even stock `Qwen/Qwen3.5-0.8B` regressed below its own step-0 baseline after narrow 16K code SFT (`0.433` to `0.367` long bug-fix, `0.175` to `0.000` short HumanEval), leaving too little headroom for an architectural swap to recover its adaptation cost.

Because we stopped at `0.8B` before running `27B`, several settings were not checked:

- **Pretraining-scale token budgets:** Multi-billion-token continual pretraining could let GDN-2 settle past its mid-run perplexity dip, unlike our `2.4M` to `5.3M` supervised token runs.
- **`Qwen/Qwen3.8-27B` scale:** We ran zero training or benchmark jobs on `27B`, where wider hidden matrices change kernel efficiency and low-rank decay arithmetic.
- **Intermediate gate learning rates (`1x` to `2x`) at `KL = 0`, multi-seed variance, and unpacked training (`packing=false`):** Every run used seed `42` and sequence packing on a single A100 GPU.

## Artifacts and job index

All remote jobs ran on Hugging Face Jobs (`a100-large`, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) without editing repository source files.

| Run | HF Job ID | Bucket output path | Local log |
|---|---|---|---|
| CPU test suite | `6b13896edccc34da9450c270` | — | [cpu_tests_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/cpu_tests_job.log) |
| Exp 1: SM80 gate & 4K SFT | `6b139bdfdccc34da94510a91` | `/outputs/gdn2-0.8b-gate/` | [a100_gate_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_gate_job.log) |
| Exp 2a: Pure 16K LongAlign SFT | `6b13acb5dccc34da94514e18` | `/outputs/gdn2-0.8b-long16k/` | [a100_long16k_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_long16k_job.log) |
| Exp 2b: RULER format diagnostic | `6b13c1905f905d9800599897` | `/outputs/gdn2-0.8b-long16k/` | [a100_ruler_diag_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_ruler_diag_job.log) |
| Exp 3: Aggressive init sweep | `6b14b5295f905d98005dc920` | `/outputs/gdn2-0.8b-aggressive/` | [a100_agg_sweep_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_agg_sweep_job.log) |
| Exp 4: Mixed 16K FineWeb + LongAlign | `6b14c877dccc34da945673fd` | `/outputs/gdn2-0.8b-mixed16k/` | [a100_mixed16k_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_mixed16k_job.log) |
| Exp 5: Bug-fix 16K + low-rank decay | `6b1643df5f905d9800640a62` | `/outputs/gdn2-0.8b-bugfix16k/` | [a100_bugfix_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_bugfix_job.log) |
| Exp 6: Clean KL=0 dense + fixed EOS | `6b171213ee3e16bc21b0a364` | `/outputs/gdn2-0.8b-kl0/` | [a100_kl0_job.log](file:///home/raameshb/.gemini/antigravity-cli/brain/53dd206c-1a7e-4359-9c55-1aac1cf7d676/scratch/a100_kl0_job.log) |
