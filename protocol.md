# Evaluation & RLVR Experimental Protocol

This document records the global operational invariants, the frozen Phase 1 evaluation protocol, and the pre-registered Phase 2 RLVR experimental protocol for the LittleLearner RL Benefit Analysis.

---

## 0. Global Operational & Methodological Invariants

These rules apply across all phases (Phase 1 evaluation, Phase 2 1.3B RLVR, and Phase 3 5B confirmation):

1. **Compute & Storage Boundary:** Never load 1.3B or 5B models locally on the 8 GB MacBook. Run all GPU inference and RL training on Google Colab (L4/A100) or Qualia Cloud, streaming outputs and checkpoints to persistent storage (Google Drive `/content/drive/MyDrive/littlelearner_runs/...`).
2. **vLLM Subprocess Isolation:** Always invoke vLLM via a standalone Python subprocess (`python3 -u scripts/...`), never inside an interactive Jupyter/IPython cell (IPython triggers `ModuleNotFoundError: No module named 'cutlass'` in vLLM v0.34.0).
3. **Raw `{question}` Prompting Only:** Never append an `"Answer: <number>"` formatting suffix to LittleLearner prompts. Passing the raw `{question}` preserves native K–5 natural-prose chain-of-thought ending in `Answer: <number>`; adding a formatting suffix triggers `5b-chatty`'s answer-only mode and collapses reasoning (verified in Phase 1 pre-run diagnostic: Grade 3 dropped `2/2 → 0/2`).
4. **Checkpoint-Specific Tokenizer & Context Cap:** Always load each checkpoint's own tokenizer (`AutoTokenizer.from_pretrained(model_id)`) with `apply_chat_template(..., add_generation_prompt=True)`. Respect the `4,096` context window and cap `max_new_tokens` at `512` (or `1024`).
5. **Metric & Telemetry Hygiene:**
   - Separate **parse failures** from **wrong math** in every evaluation table and reward log.
   - Track **cumulative generated completion tokens** (summed over actual generated completion lengths) separately from TRL's prompt+completion `num_tokens`.
6. **Repository Hygiene:** Never commit raw `runs/` JSONL files, archive zips, or `.venv/` to Git. Keep `data/`, `scripts/`, `analysis/`, `report/`, `protocol.md`, and `README.md` clean and version-controlled.

---

## 1. Phase 1: Frozen 5B Evaluation Protocol (Complete)

### 1.1 Frozen Evaluation Dataset Funnel

Source dataset: [`mathcamps/mathcamps`](https://huggingface.co/datasets/mathcamps/mathcamps) (`train` split).

| Stage | Items Remaining | Dropped | Details |
| :--- | ---: | ---: | :--- |
| Raw MathCAMPS (`train`) | 9,607 | — | 49 unique Common Core standards |
| Standalone items only | 4,900 | 4,707 | Dropped multi-turn items with non-null `followup_to` |
| Appendix C.2.1 Filter 1 (`< 30` unique answers/standard) | 3,800 | 1,100 | Dropped 11 low-entropy standards (removes Grades K and 1 completely) |
| Appendix C.2.1 Filter 2 (verbatim answer in prompt) | 3,726 | 74 | Dropped items where gold answer appears verbatim as a standalone token |
| Appendix C.2.1 Filter 3 (exclude `6.EE.B.7`) | 3,628 | 98 | Dropped mislabeled `6.EE.B.7` items (`data/mathcamps_filtered_manifest.csv`) |
| **Single-numeric MathCAMPS manifest** | **3,428** | **200** | Excluded 100 `4.OA.B.4` factor-pair lists and 100 `8.EE.C.8` two-variable system dicts |
| Tutor-written clean Grade 8 (`data/tutor_clean_grade8.jsonl`) | +20 | — | 20 single-numeric `8.EE.C.7` items (all verified via `parse_numeric` & substitution) |
| **Total Phase 1 Greedy Evaluation Set** | **3,448** | — | **3,428 single-numeric MathCAMPS + 20 tutor Grade 8** |

#### Filtered MathCAMPS Breakdown by Grade (`3,628` filtered / `3,428` numeric)

| Grade | Total Filtered | Single-Numeric (Evaluated) | Non-Numeric (Excluded) | Standards |
| :---: | ---: | ---: | ---: | ---: |
| 2 | 595 | 595 | 0 | 6 |
| 3 | 668 | 668 | 0 | 7 |
| 4 | 790 | 690 | 100 (`4.OA.B.4` factor-pair lists) | 8 |
| 5 | 678 | 678 | 0 | 7 |
| 6 | 200 | 200 | 0 | 2 |
| 7 | 497 | 497 | 0 | 5 |
| 8 | 200 | 100 | 100 (`8.EE.C.8` system dicts) | 2 |
| **Total** | **3,628** | **3,428** | **200** | **37** |

### 1.2 Target Checkpoints

Phase 1 evaluates the three public 5B LittleLearner checkpoints (exact Hugging Face commit SHAs and UTC run timestamps logged in `runs/phase1/run_meta.json`):

| Checkpoint | Hugging Face Commit SHA | Run Timestamp (UTC) |
| :--- | :--- | :--- |
| `littlelearner/littlelearner-5b-chatty` | `ad669ee430fa242b3424ccc4e52ed2658c101dab` | `2026-12-02T19:01:16Z` |
| `littlelearner/littlelearner-5b-grpo-math-expert` | `2fd1fd65bc4c7a7e99891d9444972882eed43c6c` | `2026-12-02T19:01:56Z` |
| `littlelearner/unfiltered-5b-grpo-math-expert` | `6dea4d0f4a77775b8f31022cb2e78d13c86a2aa2` | `2026-12-02T19:05:22Z` |

### 1.3 Prompting & Exact Equivalence Grading

- **Prompt format:** Single user turn containing only the raw question text (`PROMPT_TEMPLATE = "{question}"`), formatted with each checkpoint's Hugging Face chat template (`add_generation_prompt=True`).
- **Grader (`scripts/grader.py`):**
  - Requires an explicit `Answer:` line (extracts the **last** matching `Answer:` / `Final Answer:` line, preventing credit for echoed prompt numbers or intermediate chain-of-thought steps).
  - Normalizes integers, decimals, fractions, mixed numbers, commas, `$`, and trailing units into exact `fractions.Fraction` values (handling MathCAMPS trailing-zero floats such as `9031.44000000000` vs `9031.44`, as well as equivalent fractions like `38/26` vs `19/13`).
  - Rejects conflicting multiple numbers on the final `Answer:` line.
  - Counts parse failures as incorrect (`is_correct=False`) while logging `parse_failed=True` and `reason` separately so formatting errors can be distinguished from math errors.

### 1.4 Decoding & Sampling Settings (`scripts/run_phase1_eval.py`)

- **vLLM engine:** `dtype="bfloat16"`, `max_model_len=4096`, `gpu_memory_utilization=0.90`.
- **Greedy `pass@1` (all 3,448 items across all 3 checkpoints):** `temperature=0.0`, `n=1`, `max_new_tokens=512`.
- **Sampled `pass@16` (60 Grade 8 items):**
  - Subset (`pass16_items = mc_g8[:40] + tutor_items`): first 40 single-numeric MathCAMPS Grade 8 items plus all 20 items from `data/tutor_clean_grade8.jsonl`.
  - Default `--pass16-models`: `littlelearner/littlelearner-5b-chatty`.
  - Decoding: `temperature=0.8`, `top_p=0.95`, `n=16`, `max_new_tokens=512`.
- **Measured L4 throughput anchor:** `3,448` 5B items in `428.3s` (~8.0 items/sec, ~700–850 completion tok/s).

### 1.5 Interpretive Caveats & Benchmark-Validity Findings

- **Descriptive, not causal:** Comparisons across the three public checkpoints (`5b-chatty`, `5b-grpo-math-expert`, `unfiltered-5b-grpo-math-expert`) are **descriptive rather than causal**, as pretraining mixtures, SFT stages, and RLVR post-training recipes differ across public releases.
- **Documented MathCAMPS audit findings:**
  1. **Grades K and 1 dropped by Filter 1:** Low answer cardinality (`< 30` unique answers per standard) removes all Grade K and Grade 1 items under Appendix C.2.1.
  2. **MathCAMPS Grade 8 narrowness:** Only 2 Grade 8 standards survive Filter 1 (`8.EE.C.7` numeric and `8.EE.C.8` non-numeric dicts), and all 100 numeric `8.EE.C.7` items follow a simple Grade-7-level 2-step `C = (B + (A * var))` template without distribution or variables on both sides—motivating `data/tutor_clean_grade8.jsonl`.
  3. **Grade 6–7 synthetic artifacts:** Manual audit surfaced unrealistic quantities (e.g., `"93.3 teddy bears"`, `"13 out of every 4 sunglasses"`), Grade 5 decimal arithmetic labeled Grade 6/7, and dimensionally broken word problems.
  4. **Floating-point trailing zeros:** MathCAMPS gold answers include strings like `9031.44000000000` and `52.9000000000000`, requiring exact numeric normalization (`Fraction`) rather than string matching.
  5. **Zero-algebra bypasses & outcome-only blind spots:** In `pass@16`, `5b-chatty` scored `0/176` on pure symbolic Tutor Grade 8 equations; its only 2 hits bypassed algebra via Grade 5 relative-rate arithmetic (`gap ÷ rate difference`), motivating symbolic-first curriculum design and qualitative trace auditing in Phase 2.

---

## 2. Phase 2: 1.3B RLVR Dose-Response Protocol (Pre-Registered)

### 2.1 Base Model & Training Regime

- **Base checkpoint:** [`littlelearner/littlelearner-1.3b-chatty`](https://huggingface.co/littlelearner/littlelearner-1.3b-chatty) (pinned commit SHA prefix: `b49234e7812a`, verified during Step 2.2 on NVIDIA L4 in `bfloat16`).
- **Method:** High-rank LoRA (`r = 64`, `lora_alpha = 128`, all 7 linear layers) GRPO via TRL `GRPOTrainer` with colocated vLLM rollouts on a single Colab A100-40GB. *(Pre-registered plan compared full-parameter GRPO vs. `r = 64` LoRA in Step 2.4; `r = 64` LoRA outperformed full-parameter on every dev metric at 2M tokens, runs faster, cuts Drive checkpoint storage by ~25×, and aligns Phase 2 and Phase 3 on the exact same method.)*
- **Prompting & generation:** Raw `{question}` prompt, checkpoint tokenizer, `max_new_tokens=512`.

### 2.2 Synthetic Grade 8 Dataset & Strict Split Hygiene

- **Generator (`scripts/generate_algebra_splits.py`):** 3-rung symbolic linear-equation curriculum ladder designed to avoid both the `0/176` symbolic dead zone and K–5 relative-rate word-problem shortcuts:
  - **Rung 1 (Bridge):** 1-step & 2-step equations (`ax + b = c`, `c = b + ax`) with integer or simple fractional solutions.
  - **Rung 2 (Target):** Variables on both sides (`ax + b = cx + d`).
  - **Rung 3 (Target):** Distribution + variables on both sides (`a(x + b) = cx + d`, `a(x + b) = c(x + d)`).
- **Verification invariants:** Every item's gold answer is independently verified by exact `fractions.Fraction` substitution, with zero verbatim answer leaks in prompts and explicit `template_family_id` tags for deduplication and family-level bootstrapping.
- **Disjoint splits (MathCAMPS excluded from all training; frozen December 4, 2026 before any Phase 2 GPU runs):**
  - `data/phase2/train_pool.jsonl` — 4,500 symbolic Rungs 1–3 items (1,500/rung), SHA-256 `040eaafb0ea4cc6f5f331149573650fab5c7f64d59250b8e92231ccb3317f814`.
  - `data/phase2/dev_split.jsonl` — 180 symbolic Rungs 1–3 items (60/rung), SHA-256 `d18f420dca9022f32c24f765e20fc8fc371cb2d48bf669f76e0f3c6733a8e302`.
  - `data/phase2/sealed_transfer_test.jsonl` — **100 items, frozen before any training** (60 held-out symbolic equations across 6 unseen structural families + 40 independently authored multi-step Grade 8 `8.EE.C.7b` word problems tagged `28 two_sided_contextual`, `11 one_sided_fixed_total`, `1 verbal_equation_translation`), SHA-256 `9c1c9b9020d894bc3a4a4e50d17045f4cbc5940d2a5057e5bbdff42b91d12eb1`.
  - `data/phase2/k5_control_train.jsonl` — 4,500 synthetic K–5 arithmetic/word-problem items for the compute-matched RL control arm (MathCAMPS excluded), SHA-256 `afd27970bd6322f8b9b04d5e8fc5e6f020877a736d6860ff3681e7c6a37ee9b1`.
  - `data/phase2/grade5_retention.jsonl` — Complete Grade 5 MathCAMPS single-numeric retention slice (all 678 items), SHA-256 `bd73fadaa73995849138dfae28ac07e6544d6653822098d4084ec57bb30ddd0e`.

### 2.3 Binary Verifier, Pre-Eval Verifier Audit & Segmented Difficulty Banding (Locked — Option B)

- **Training reward function (`scripts/reward_verifier.py`):** Deterministic binary wrapper around `scripts/grader.py` (`strict_scalar=False` during Step 2.5 training and re-banding: `1.0` for verified final `Answer:`, `0.0` otherwise; gold answer never enters the prompt; parse failures, wrong math, and zero-variance group fractions tracked separately).
- **Pre-Step-2.6 Verifier Audit Disclosure (Logged December 9, 2026 — before evaluating any trained checkpoint):**
  - An independent audit of the `zero_dose` `sealed_transfer` sampled cache identified a fallback bug in `scripts/grader.py` (`strict_scalar=False`): when `parse_numeric(raw_line)` fails, `_NUM_TOKEN_RE.findall(raw_line)` accepts any payload containing a single numeric token, crediting two unsolved symbolic `zero_dose` traces ending in `Answer: -6y` and `Answer: 4k` (`4k` was that item's only credited sample out of 64).
  - Because the same `strict_scalar=False` verifier drives Step 2.5 training rewards and re-banding, we **do not** alter running training arms mid-stream or discard legacy scores; instead, we lock **dual grading** for all Step 2.6 evaluations (see §2.6): preserving original lenient scores (`strict_scalar=False`) to measure any reward-hacking / verifier-loophole inflation (`lenient_only_*` counts), while adopting **`strict_scalar=True`** (rejecting symbolic payloads like `4k`, `-6y`, `2x = 8`, `4 + x` as `non_scalar_answer_line`) as the **primary Step 2.6 capability metric**.
- **Step 2.2 empirical diagnostic results (`littlelearner-1.3b-chatty` on `dev_split.jsonl`, `N = 180`, `n = 16`, `top_p = 0.95`, `max_new_tokens = 512`, L4 `bfloat16`):**
  - **`T = 1.00` (5,000.9 comp tok/s, 96.2s):** Clean reasoning (`0.0%–0.1%` truncation; `10.1%–21.8%` parse failure). Mixed `1–15/16` band: **Rung 1 = `12/60` (`20.0%`)** (`r1_onestep_addsub` `50.0%`), **Rung 2 = `2/60` (`3.3%`)**, **Rung 3 = `4/60` (`6.7%`)**; **Overall = `18/180` (`10.0%`)**, `0/180` saturated. Extrapolates to ~450 active trainable items in the 4,500-item `train_pool.jsonl`.
  - **`T = 2.00` (4,483.7 comp tok/s, 289.5s):** Severe off-manifold collapse (`98.2%–99.8%` parse failure, `77.6%–80.4%` truncation, only `1/180` (`0.6%`) mixed-band items). Eliminated as a rollout setting under `top_p = 0.95`.
- **Locked Option B segmented re-banding rule (faithful to LittleLearner Appendix C.4):**
  - Keep `train_pool.jsonl` (4,500 items, Rungs 1–3) completely unmodified so Phase 2 cleanly isolates Zach's RL-compute scaling hypothesis without bespoke K–5 curriculum bridging.
  - **Initial banding (Step 0) & Step 2.5 segmented re-banding cadence (Locked December 5, 2026):** Run `scripts/reband_pool.py` (`n = 16`, `T = 1.0`, `top_p = 0.95`, `max_new_tokens = 512`, with automatic PEFT LoRA merge for Cycle 1+) over `train_pool.jsonl` (and identically over `k5_control_train.jsonl` for the K–5 control arm) and filter the active training pool strictly to items the current policy solves **`1–15/16` times**. Re-band at **`0M` (Cycle 0, complete: `557/4,500`), `5M` (Cycle 1), `10M` (Cycle 2), and every `10M` completion tokens thereafter (`20M, 30M, ..., 90M`)** — balancing Appendix C.4 dynamic difficulty tracking against the measured ~`10 min` (~`1.8 CU`) cost per 4,500-item re-band (~`18 CUs` total over 100M tokens vs. ~`83 CUs` at 200-step cadence). Log active-pool size and per-rung unlocked counts at every re-band cycle.
  - *Fallback transparency:* If re-banding stalls across the Grade 6 signed-number barrier after 20M–50M tokens, report that null/plateau result honestly as evidence on raw RL compute scaling before considering any Option A curriculum-bridge follow-up.

### 2.4 Mini-Ablations & Frozen Training Recipe (Complete — Locked December 5, 2026)

- **Step 2.4a Cycle-0 active-band build (`scripts/reband_pool.py` over all 4,500 items of `train_pool.jsonl`, `n = 16`, `T = 1.0`, `top_p = 0.95`, `max_new_tokens = 512`, Colab A100-40GB):**
  - Produced **`557 / 4,500` (`12.4%`)** active-band items in the strict `1–15/16` window, saved permanently on Google Drive (`phase2/reband_cycle0/active_band_cycle_0.jsonl`) and shared across Step 2.4b and Step 2.5 Cycle 0.
- **Step 2.4b–2.4c Dev-Split Ablation Results (`~2M` cumulative completion tokens each on `active_band_cycle_0.jsonl`, scored on `data/phase2/dev_split.jsonl`, `N = 180`, greedy `pass@1` + sampled `pass@16` at `T = 1.0, top_p = 0.95`; `sealed_transfer_test.jsonl` untouched):**
  - *Intentional per-regime LR match:* Full-parameter GRPO ran at `lr = 1e-6` (fp32 master weights + AMP `bf16`), whereas high-rank LoRA (`r = 64, lora_alpha = 128`, all 7 linear projections) ran at `lr = 1e-5` (10× per-regime match to account for zero-initialized LoRA `B` matrices). Live KL and parse-failure monitoring confirmed `lr = 1e-5` stayed completely stable (`kl: 0.00098 → 0.00175`, `pf = 11.2%`), so no step-down to `5e-6` was needed.

| Checkpoint | Regime / LR / Temp | End-to-End Speed (2M Wall Time) | Final `kl` | Greedy `pass@1` (Δ) | Sampled `pass@16` (Δ) | Greedy PF% | Sampled PF% | `0 / Mix / Full` | R1 / R2 / R3 (`p@16`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `base` | Unmodified `1.3b-chatty` | — | — | `1.11%` (—) | `9.44%` (—) | `15.0%` | `13.8%` | `163/16/1` | `18.3% / 5.0% / 5.0%` |
| `full_t10` | Full-param, `lr=1e-6`, `T=1.0` | `1,405 tok/s` (`23.1m`) | `0.00066` | `1.67%` (`+0.6pp`) | `8.89%` (`-0.6pp`) | `15.6%` | `14.2%` | `164/16/0` | `15.0% / 5.0% / 6.7%` |
| `full_t125` | Full-param, `lr=1e-6`, `T=1.25` | `1,288 tok/s` (`25.5m`) | `0.00055` | `1.11%` (`+0.0pp`) | `9.44%` (`+0.0pp`) | `13.3%` | `13.2%` | `163/17/0` | `20.0% / 5.0% / 3.3%` |
| **`lora64_t10` (Winner)** | **LoRA `r=64, α=128`, `lr=1e-5`, `T=1.0`** | **`1,511 tok/s` (`21.6m`)** | **`0.00175`** | **`1.67%` (`+0.6pp`)** | **`11.67%` (`+2.2pp`)** | **`12.2%`** | **`13.5%`** | **`159/21/0`** | **`21.7% / 8.3% / 5.0%`** |

- **Ablation conclusions:**
  1. **`T = 1.0` beats `T = 1.25`:** `T = 1.25` degraded rollout reward (`9.35%` vs. `11.32%`), increased rollout parse failures (`17.7%` vs. `11.6%`), reduced speed, and produced `+0.0pp` on both dev metrics.
  2. **`lora64_t10` wins across all metrics:** Best greedy `pass@1` (`1.67%`, unlocking a Rung 3 greedy hit), best `pass@16` (`11.67%`, `+2.2pp` = +4 newly reachable items across Rungs 1 & 2), lowest greedy parse failure (`12.2%`), highest throughput (`1,511 comp tok/s`), and ~25× smaller Drive checkpoints than fp32 full-parameter weights + AdamW states.
- **Frozen Phase 2 Recipe (Locked December 5, 2026 — Option A):**
  - **Base & Adapter:** `littlelearner/littlelearner-1.3b-chatty` (`bfloat16` frozen base) + PEFT LoRA (`r = 64`, `lora_alpha = 128`, `lora_dropout = 0.0`, `target_modules = [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`, `fp32` trainable adapters).
  - **Rollout decoding:** Raw `{question}` prompt, `temperature = 1.0`, `top_p = 0.95`, `top_k = 512`, `max_prompt_length = 512`, `max_completion_length = 512`, `num_generations (G) = 16`, colocated vLLM (`--vllm-gpu-memory-utilization 0.20`).
  - **Optimization:** `learning_rate = 1e-5` (`lr_scheduler_type = constant`, `warmup_steps = 0`), `beta = 0.04` (KL penalty), `per_device_train_batch_size = 16`, `gradient_accumulation_steps = 4` (`64` completions / `4` prompts per optimizer step).
  - **Measured A100-40GB Throughput & Cost Anchor:** **`1,511` completion tok/s** end-to-end (~`11.0 min` and **~`1.84 CUs` per 1M completion tokens** at ~10 CU/hr on Colab A100-40GB; ~`18.4 hrs` / ~`184 CUs` per 100M completion tokens excluding re-banding).

### 2.5 Dose-Response Arms, Segmented GRPO Mechanics & Telemetry

- **Intervention characterization:** **Segmented high-rank LoRA (`r = 64`) GRPO at matched tracked completion-token doses.**
  - **Confirmed TRL `1.19.0` cross-cycle semantics (`scripts/run_phase2_arm.py` + `trl/trainer/grpo_trainer.py`):** At each re-band cycle boundary (`c ≥ 1`), the launcher starts a fresh `train_grpo.py` segment that (a) carries forward the previous cycle's PEFT LoRA adapter (`--init-lora-adapter`), (b) resets AdamW optimizer state, and (c) passes `peft_config=None` to `GRPOTrainer`, which copies the cycle-start `PeftModel` into the KL reference (`ref_model`, functioning as a periodic KL reference reset). This behavior applies identically to both `g8_seed1` and `k5_control`.
  - **Token dose accounting & hardware:** `CompletionTokenTracker` counts generated completion tokens by re-encoding decoded rollout text with the checkpoint tokenizer, so milestone budgets (`5M, 20M, 50M, 100M`) are tracked estimates. `g8_seed1` ran on Colab A100-40GB (`bfloat16`) and `k5_control` ran in parallel on Colab L4-24GB (`bfloat16`) with identical hyperparameters, batch/gradient-accumulation sizes (`16 × 4`), and seed schedule (`42 + cycle`).
- **Experimental arms & pre-committed comparison matrix (Locked December 9, 2026 — before reading any trained held-out scores):**
  1. **Zero-dose baseline:** Unmodified `littlelearner-1.3b-chatty`.
  2. **Grade 8 RLVR dose curve (`g8_seed1`):** Segmented high-rank LoRA (`r = 64`) GRPO on `train_pool.jsonl`, saving named checkpoints at **5M, 20M, 50M, and 100M** tracked completion tokens.
  3. **Token-dose-matched K–5 control arm (`k5_control`):** Identical initial weights, LoRA config, and hyperparameters trained on `k5_control_train.jsonl`, saving named checkpoints at **5M, 20M, and 50M** tracked completion tokens.
     - *Paired arm comparisons:* Primary paired `g8_seed1` vs. `k5_control` comparisons are pre-committed at **5M, 20M, and 50M** as control checkpoints become available.
     - *100M endpoint scope:* Because `k5_control` is scheduled to end at `50M`, the `100M` `g8_seed1` checkpoint supports a **within-arm dose-response comparison vs. `zero_dose` (and vs. `g8_seed1` `50M`)**, not a compute-matched comparison against `k5_control` (unless `k5_control` is later extended to `100M`).
  4. **Grade 8 RLVR replication (`g8_seed2`):** Second random seed (`base_seed = 123`) on `train_pool.jsonl` through **20M–50M** tracked completion tokens. If deferred or omitted due to compute or schedule limits, this must be explicitly logged as a **protocol deviation** in `report/phase2_rlvr_report.md` rather than treated as optional.
- **Mandatory per-checkpoint Drive telemetry (JSONL/CSV):** `seed`, `cumulative_generated_completion_tokens` (separate from TRL `num_tokens`), `total_processed_tokens`, unique/repeated prompt counts, update count, wall time, Colab CUs, reward rate, parse-failure rate, fraction of zero-variance groups, truncation rate, and Drive checkpoint path.

### 2.6 Evaluation & Pre-Committed Interpretation Rules

- **Evaluation suite:** Evaluate `zero_dose` and all saved milestone checkpoints at **`pass@1`** (greedy) and **`pass@64`** (sampled, `T = 1.0, top_p = 0.95`, `max_new_tokens = 512`) on:
  1. `data/phase2/sealed_transfer_test.jsonl` (`100` items)
  2. MathCAMPS Grade 8 (`8.EE.C.7`, `100` items)
  3. `data/phase2/grade5_retention.jsonl` (`678` items, Grade 5 retention check)
- **Dual lenient + strict-scalar grading (`scripts/eval_phase2_suite.py`, locked December 9, 2026):**
  - Every greedy and sampled generation is scored under **both** `strict_scalar=False` (original lenient grader, preserved for continuity and training-reward auditing) and **`strict_scalar=True`** (**primary capability metric** for all Step 2.6 claims).
  - For every sampled item, store all 64 `sample_extracted_raws`, `num_lenient_only_matches`, and earliest passing traces under both graders. Legacy pre-audit sampled caches (`zero_dose`) are backed up untouched to `.legacy_backup.jsonl` and refreshed via `--require-strict-sampled`; legacy greedy caches are backfilled deterministically in pure Python from stored `response_text`.
- **Statistical & qualitative analysis (`analysis/analyze_phase2.py`):**
  - **Disaggregated reporting:** Report `sealed_transfer_test.jsonl` results separately for `symbolic_heldout` (`n=60`, **including all 6 individual `sym:<template_family_id>` family deltas alongside the aggregate**) and `word_problem_multistep_linear` (`n=40`, stratified by `two_sided_contextual` (`n=28`), `one_sided_fixed_total` (`n=11`), and `verbal_equation_translation` (`n=1`, reported descriptively only)) alongside the combined 100-item score.
  - **Paired inference & suite-specific uncertainty intervals:**
    - `sealed_transfer_test.jsonl`: Paired deltas (`g8_seed1` vs. `zero_dose`, and vs. `k5_control` at matched `5M, 20M, 50M` doses) with family-level bootstrap 95% confidence intervals (clustered by `template_family_id`), reported alongside all 6 individual symbolic family deltas so small-cluster uncertainty is transparent.
    - `mathcamps_g8` (`n=100`): Because all 100 items share a single template label (`mc_8.EE.C.7`), a family-level bootstrap cannot estimate between-family variance; report **item-level paired bootstrap 95% CIs explicitly labeled as within-template uncertainty**.
    - `grade5_retention` (`n=678`): Report overall paired deltas, per-`standard` slices, and standard-clustered + item-level bootstrap CIs.
  - **Pre-registered question-independent `pass@64` guessing baseline:** Assign every item the identical deterministic 64-guess list of positive integers `{1, 2, ..., 64}` once each. Reference coverage on `sealed_transfer_test.jsonl`: **33/40 (`82.5%`)** on `word_problem_multistep_linear`, **4/60 (`6.7%`)** on `symbolic_heldout`, and **37/100 (`37.0%`)** overall. Report this baseline alongside strict-scalar model `pass@64` by subset; treat strict-scalar `symbolic_heldout` (low `6.7%` guessing coverage) as the primary `pass@64` transfer signal and require trace verification on both symbolic and word-problem gains.
  - **Symbolic derivation & word-problem equation-modeling trace audit rubric (selection & grading):**
    - *Word-problem selection:* Audit **100%** of strict greedy `pass@1` passing word-problem traces per checkpoint; for strict `pass@64` passing word problems where greedy failed, inspect the earliest strict passing sample (all items if ≤ 20 pass, or a fixed-seed stratified sample of 20 items across families if > 20 pass).
    - *Symbolic selection:* Audit **100%** of strict greedy `pass@1` passing `symbolic_heldout` traces and all earliest strict `pass@64` passing traces (all items if ≤ 20 pass, or a fixed-seed stratified sample of 20 across all 6 families if > 20 pass), plus all `lenient_only` passes to verify whether RL amplifies verifier-loophole formatting.
    - *Valid-derivation criteria:* A passing word-problem trace is credited as algebraic equation modeling only if it (a) uses an explicit variable for the unknown, (b) states a mathematically equivalent equation representing the prompt's quantities and relationship, and (c) derives the final scalar via valid algebraic steps from that equation. A passing symbolic trace is credited as valid algebraic derivation only if it reaches the scalar via sound equation manipulation rather than lucky arithmetic cancellation or unsolved symbolic leakage. Report strict scalar accuracy, lenient scalar accuracy, and trace-verified pass counts side by side.
- **Pre-committed interpretation rules (Yue et al. 2025; ProRL 2025):**
  - **`pass@1` increases while strict `pass@64` stays flat:** Probability sharpening of already-reachable trajectories.
  - **Gains at both strict `pass@1` and strict `pass@64` on held-out symbolic/word tasks (exceeding matched `k5_control` without Grade 5 collapse, confirmed by trace audits):** Bounded capability transfer.
  - **Lenient gains without strict gains:** Verifier-loophole / formatting exploitation rather than mathematical capability gain.
  - **Null result:** Bounded by model scale, task family, binary verifier, curriculum, and token dose.

---

## 3. Phase 3: 5B Confirmation Scope (Planned)

Phase 3 applies the single winning Phase 2 recipe to `littlelearner/littlelearner-5b-chatty` using high-rank LoRA (`r=64`, all linear layers) with checkpoints at **5M, 20M, and 50M** cumulative generated completion tokens, evaluated on the exact same frozen test sets (`pass@1` and `pass@64`). Explicit limitations (high-rank LoRA vs. full-parameter bounded by the Step 2.4 1.3B ablation, single-skill scope, finite `pass@64`, independent extension from `chatty`) will be documented alongside the final cross-scale synthesis.
