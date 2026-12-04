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
- **Method:** Full-parameter GRPO via TRL `GRPOTrainer` with vLLM-backed rollouts on a single 80 GB A100 (eliminating LoRA capacity confounds; compared against `r=64` LoRA in a Step 2.4 mini-ablation to inform Phase 3).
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

### 2.3 Binary Verifier & Segmented Difficulty Banding (Locked — Option B)

- **Reward function (`scripts/reward_verifier.py`):** Deterministic binary wrapper around `scripts/grader.py` (`1.0` for exact verified final `Answer:`, `0.0` otherwise; gold answer never enters the prompt; parse failures, wrong math, and zero-variance group fractions tracked separately).
- **Step 2.2 empirical diagnostic results (`littlelearner-1.3b-chatty` on `dev_split.jsonl`, `N = 180`, `n = 16`, `top_p = 0.95`, `max_new_tokens = 512`, L4 `bfloat16`):**
  - **`T = 1.00` (5,000.9 comp tok/s, 96.2s):** Clean reasoning (`0.0%–0.1%` truncation; `10.1%–21.8%` parse failure). Mixed `1–15/16` band: **Rung 1 = `12/60` (`20.0%`)** (`r1_onestep_addsub` `50.0%`), **Rung 2 = `2/60` (`3.3%`)**, **Rung 3 = `4/60` (`6.7%`)**; **Overall = `18/180` (`10.0%`)**, `0/180` saturated. Extrapolates to ~450 active trainable items in the 4,500-item `train_pool.jsonl`.
  - **`T = 2.00` (4,483.7 comp tok/s, 289.5s):** Severe off-manifold collapse (`98.2%–99.8%` parse failure, `77.6%–80.4%` truncation, only `1/180` (`0.6%`) mixed-band items). Eliminated as a rollout setting under `top_p = 0.95`.
- **Locked Option B segmented re-banding rule (faithful to LittleLearner Appendix C.4):**
  - Keep `train_pool.jsonl` (4,500 items, Rungs 1–3) completely unmodified so Phase 2 cleanly isolates Zach's RL-compute scaling hypothesis without bespoke K–5 curriculum bridging.
  - **Initial banding (Step 0) & periodic re-banding (every `200` GRPO updates):** Run `scripts/reband_pool.py` (`n = 16`, `T = 1.0`, `top_p = 0.95`, `max_new_tokens = 512`) over `train_pool.jsonl` and filter the active training pool strictly to items the current policy solves **`1–15/16` times**. Log active-pool size and per-rung unlocked counts at every re-band cycle.
  - *Fallback transparency:* If re-banding stalls across the Grade 6 signed-number barrier after 20M–50M tokens, report that null/plateau result honestly as evidence on raw RL compute scaling before considering any Option A curriculum-bridge follow-up.

### 2.4 Mini-Ablations & Frozen Training Recipe

- **Pre-freeze dev ablations (~2M completion tokens each on `dev_split.jsonl` / active band):**
  1. **Rollout temperature `1.0` vs. `1.25`** (updated from `1.0 vs. 2.0` after Step 2.2 proved `T = 2.0` at `top_p = 0.95` collapses with `99%` parse failures on `1.3b-chatty`).
  2. **Full-parameter GRPO vs. high-rank LoRA (`r = 64`, all linear layers)** on 1.3B.
- **Frozen Phase 2 recipe `[TBD — lock after Step 2.4]`:** Record winning rollout temperature, KL coefficient, learning rate, batch/group size, and measured `completion_tok/s` + `CUs / 1M tokens` here before launching the 100M-token dose curve.

### 2.5 Dose-Response Arms, Checkpoints & Telemetry

- **Experimental arms:**
  1. **Zero-dose baseline:** Unmodified `littlelearner-1.3b-chatty`.
  2. **Grade 8 RLVR dose curve (Seed 1):** Continuous full-parameter GRPO on `train_pool.jsonl`, saving checkpoints at **5M, 20M, 50M, and 100M** cumulative generated completion tokens.
  3. **Compute-matched K–5 control arm:** Identical initial weights and hyperparameters trained on `k5_control_train.jsonl`, matched on cumulative generated completion tokens.
  4. **Grade 8 RLVR replication (Seed 2):** Second random seed on `train_pool.jsonl` through at least **20M–50M** cumulative generated completion tokens.
- **Mandatory per-checkpoint Drive telemetry (JSONL/CSV):** `seed`, `cumulative_generated_completion_tokens` (separate from TRL `num_tokens`), `total_processed_tokens`, unique/repeated prompt counts, update count, wall time, Colab CUs, reward rate, parse-failure rate, fraction of zero-variance groups, truncation rate, and Drive checkpoint path.

### 2.6 Evaluation & Pre-Committed Interpretation Rules

- **Evaluation suite:** Evaluate all 7 saved checkpoints at **`pass@1`** (greedy) and **`pass@64`** (sampled) on:
  1. `data/phase2/sealed_transfer_test.jsonl` (~100 items)
  2. MathCAMPS Grade 8 (`8.EE.C.7`, 100 items)
  3. `data/phase2/grade5_retention.jsonl` (Grade 5 retention check)
- **Statistical & qualitative analysis (`analysis/analyze_phase2.py`):**
  - **Disaggregated reporting:** Report `sealed_transfer_test.jsonl` results separately for `symbolic_heldout` (`n=60`) and `word_problem_multistep_linear` (`n=40`, stratified by `two_sided_contextual` (`n=28`), `one_sided_fixed_total` (`n=11`), and `verbal_equation_translation` (`n=1`, reported descriptively only)) alongside the combined 100-item score.
  - **Paired inference:** Paired deltas (Grade 8 arm vs. zero-dose and vs. K–5 control) with family-level bootstrap 95% confidence intervals (clustered by `template_family_id`).
  - **Pre-registered question-independent `pass@64` guessing baseline:** Assign every item the identical deterministic 64-guess list of positive integers `{1, 2, ..., 64}` once each. Reference coverage on `sealed_transfer_test.jsonl`: **33/40 (`82.5%`)** on `word_problem_multistep_linear`, **4/60 (`6.7%`)** on `symbolic_heldout`, and **37/100 (`37.0%`)** overall. Report this baseline alongside model `pass@64` by subset; treat `symbolic_heldout` (low `6.7%` guessing coverage) as the primary `pass@64` transfer signal and require equation-modeling trace verification on word-problem gains.
  - **Equation-modeling trace audit rubric (selection & grading):**
    - *Selection:* Audit **100%** of greedy `pass@1` passing word-problem traces per checkpoint; for `pass@64` passing word problems where greedy failed, inspect the earliest passing sample (all items if ≤ 20 pass, or a fixed-seed stratified sample of 20 items across families if > 20 pass).
    - *Valid-equation criterion:* A passing word-problem trace is credited as algebraic equation modeling only if it (a) uses an explicit variable for the unknown, (b) states a mathematically equivalent equation representing the prompt's quantities and relationship, and (c) derives the final scalar via valid algebraic steps from that equation (not an unmodeled arithmetic workaround or lucky guess). Report raw scalar accuracy and equation-verified pass counts side by side.
- **Pre-committed interpretation rules (Yue et al. 2025; ProRL 2025):**
  - **`pass@1` increases while `pass@64` stays flat:** Probability sharpening of already-reachable trajectories.
  - **Gains at both `pass@1` and `pass@64` on held-out symbolic/word tasks (exceeding K–5 control without Grade 5 collapse):** Bounded capability transfer.
  - **Null result:** Bounded by model scale, task family, binary verifier, curriculum, and token dose.

---

## 3. Phase 3: 5B Confirmation Scope (Planned)

Phase 3 applies the single winning Phase 2 recipe to `littlelearner/littlelearner-5b-chatty` using high-rank LoRA (`r=64`, all linear layers) with checkpoints at **5M, 20M, and 50M** cumulative generated completion tokens, evaluated on the exact same frozen test sets (`pass@1` and `pass@64`). Explicit limitations (5B LoRA vs. 1.3B full-parameter, single-skill scope, finite `pass@64`, independent extension from `chatty`) will be documented alongside the final cross-scale synthesis.
