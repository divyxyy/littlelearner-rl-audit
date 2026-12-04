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

- **Base checkpoint:** [`littlelearner/littlelearner-1.3b-chatty`](https://huggingface.co/littlelearner/littlelearner-1.3b-chatty) (pinned commit SHA to be recorded upon first load).
- **Method:** Full-parameter GRPO via TRL `GRPOTrainer` with vLLM-backed rollouts on a single 80 GB A100 (eliminating LoRA capacity confounds; compared against `r=64` LoRA in a Step 2.4 mini-ablation to inform Phase 3).
- **Prompting & generation:** Raw `{question}` prompt, checkpoint tokenizer, `max_new_tokens=512`.

### 2.2 Synthetic Grade 8 Dataset & Strict Split Hygiene

- **Generator (`scripts/generate_algebra_splits.py`):** 3-rung symbolic linear-equation curriculum ladder designed to avoid both the `0/176` symbolic dead zone and K–5 relative-rate word-problem shortcuts:
  - **Rung 1 (Bridge):** 1-step & 2-step equations (`ax + b = c`, `c = b + ax`) with integer or simple fractional solutions.
  - **Rung 2 (Target):** Variables on both sides (`ax + b = cx + d`).
  - **Rung 3 (Target):** Distribution + variables on both sides (`a(x + b) = cx + d`, `a(x + b) = c(x + d)`).
- **Verification invariants:** Every item's gold answer is independently verified by exact `fractions.Fraction` substitution, with zero verbatim answer leaks in prompts and explicit `template_family_id` tags for deduplication and family-level bootstrapping.
- **Disjoint splits (MathCAMPS excluded from all training):**
  - `data/phase2/train_pool.jsonl` — symbolic Rungs 1–3 training pool.
  - `data/phase2/dev_split.jsonl` — difficulty-banding diagnostic, pilot, and mini-ablations.
  - `data/phase2/sealed_transfer_test.jsonl` — **~100 items, frozen before any training** (held-out symbolic structures + independently written Grade 8 algebra word problems that cannot be solved via simple `gap ÷ rate` shortcuts).
  - `data/phase2/k5_control_train.jsonl` — K–5 arithmetic/word-problem pool for the compute-matched RL control arm.
  - `data/phase2/grade5_retention.jsonl` — Grade 5 MathCAMPS retention slice.

### 2.3 Binary Verifier & Segmented Difficulty Banding

- **Reward function:** Deterministic binary wrapper around `scripts/grader.py` (`1.0` for exact verified final `Answer:`, `0.0` otherwise; gold answer never enters the prompt; parse failures logged separately from math errors).
- **Pre-training banding diagnostic (Step 2.2):** 16 samples/item on `littlelearner-1.3b-chatty` across Rungs 1–3 of `dev_split.jsonl` to confirm which rung yields `1–15/16` mixed-reward groups.
- **Segmented re-banding rule `[TBD — lock after Step 2.2]`:** Every `150–300` GRPO steps (exact cadence to be locked), re-filter the active training pool to items the current policy solves `1–15/16` times (matching LittleLearner Appendix C.4).

### 2.4 Mini-Ablations & Frozen Training Recipe

- **Pre-freeze dev ablations (~2M completion tokens each on `dev_split.jsonl`):**
  1. Rollout temperature `1.0` vs. `2.0` (testing the bounded-corpus unlock temperature).
  2. Full-parameter GRPO vs. high-rank LoRA (`r=64`, all linear layers) on 1.3B.
- **Frozen Phase 2 recipe `[TBD — lock after Step 2.4]`:** Record winning rollout temperature, KL coefficient, learning rate, batch/group size, re-banding cadence, and measured `completion_tok/s` + `CUs / 1M tokens` here before launching the 100M-token dose curve.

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
- **Statistical & qualitative analysis (`analysis/analyze_phase2.py`):** Paired deltas (Grade 8 arm vs. zero-dose and vs. K–5 control), family-level bootstrap 95% confidence intervals (clustered by `template_family_id`), and qualitative trace audits verifying genuine symbolic algebra vs. arithmetic shortcuts.
- **Pre-committed interpretation rules (Yue et al. 2025; ProRL 2025):**
  - **`pass@1` increases while `pass@64` stays flat:** Probability sharpening of already-reachable trajectories.
  - **Gains at both `pass@1` and `pass@64` on held-out symbolic/word tasks (exceeding K–5 control without Grade 5 collapse):** Bounded capability transfer.
  - **Null result:** Bounded by model scale, task family, binary verifier, curriculum, and token dose.

---

## 3. Phase 3: 5B Confirmation Scope (Planned)

Phase 3 applies the single winning Phase 2 recipe to `littlelearner/littlelearner-5b-chatty` using high-rank LoRA (`r=64`, all linear layers) with checkpoints at **5M, 20M, and 50M** cumulative generated completion tokens, evaluated on the exact same frozen test sets (`pass@1` and `pass@64`). Explicit limitations (5B LoRA vs. 1.3B full-parameter, single-skill scope, finite `pass@64`, independent extension from `chatty`) will be documented alongside the final cross-scale synthesis.
