# Independent Auditor Summary: LittleLearner RLVR Capability-Boundary Audit

**Author:** Divyam Sharma  
**Date:** December 9, 2026  
**Repository:** `https://github.com/divyxyy/littlelearner-rl-audit`  
**Status:** Phase 1 Complete; Phase 2 Training Active (`g8_seed1` at `60M` / `100M`, `k5_control` at `10M+` / `50M`); Step 2.6 Held-Out Suite Evaluation Pending.  
**Protocol & Audit Trail:** [`protocol.md`](../protocol.md) · [`report/phase1_audit_memo.md`](phase1_audit_memo.md) · [`project_plan.md`](../project_plan.md)

---

## 1. Research Question & Safety Relevance

Pretraining data filtering is one of the few tamper-resistant safety defenses for open-weight models, because refusal alignment can be fine-tuned away cheaply. [LittleLearner (Li et al., NeurIPS 2026)](https://arxiv.org/abs/2608.13545) models this cleanly by pretraining on strictly K–5-bounded math, yet critics noted its public RLVR run used modest RL compute mostly on K–5 tasks.

**Core question tested here:** Starting from a K–5-bounded checkpoint (`littlelearner/littlelearner-1.3b-chatty`), can scaling **direct, answer-verified RLVR (GRPO)** on Grade 8 linear algebra expand genuine out-of-support capability — or does it only sharpen skills already inside pretraining support ([Yue et al., 2025](https://arxiv.org/abs/2504.13837))?

---

## 2. Phase 1: 5B Benchmark-Validity Audit & Baseline (Complete)

Evaluated three pinned public 5B checkpoints (`littlelearner-5b-chatty` `ad669ee430`, `littlelearner-5b-grpo-math-expert` `2fd1fd65bc`, `unfiltered-5b-grpo-math-expert` `6dea4d0f4a`) across **3,448 items** (**3,428** filtered single-numeric MathCAMPS items from `9,607` raw rows via Appendix C.2.1 filters + **20** newly authored, `Fraction`-verified clean Grade 8 `8.EE.C.7` items) — **11,304 total generations** graded by exact [`scripts/grader.py`](../scripts/grader.py) with parse failures separated from wrong math.

| Evaluation Slice | N | 5B Chatty Acc (PF%) | 5B K–5 GRPO Acc (PF%) | Unfiltered 5B GRPO Acc (PF%) |
|---|---:|---:|---:|---:|
| MathCAMPS Grades 2–5 (K–5) | 2,631 | 42.0% (17.1%) | 56.4% (0.4%) | 60.9% (0.4%) |
| MathCAMPS Grades 6–8 | 797 | 13.3% (11.5%) | 17.6% (1.3%) | 34.4% (2.1%) |
| MathCAMPS Grade 8 (`8.EE.C.7`) | 100 | 4.0% (9.0%) | 2.0% (5.0%) | 45.0% (8.0%) |
| **Tutor Clean Grade 8 (`8.EE.C.7`)** | **20** | **0.0% (5.0%)** | **0.0% (10.0%)** | **15.0% (5.0%)** |

**Key Phase 1 Audit Findings:**
1. **Benchmark-validity gap:** All 100 numeric MathCAMPS Grade 8 items follow a uniform Grade-7-level 2-step `C = B + Ax` template; on clean Grade 8 algebra (variables on both sides, distribution, equation-setup word problems), even Unfiltered 5B drops **30 percentage points (`45.0% → 15.0%`)**, and both K–5 models score **`0.0%`**.
2. **Prompt-wrapper confound:** Appending a standard `"Answer: <number>"` suffix triggered `5b-chatty`'s answer-only mode and collapsed CoT (`2/2 → 0/2` on Grade 3); all Phase 1 & 2 runs therefore use raw `{question}` prompting.
3. **Outcome-only blind spot:** Under `pass@16`, `5b-chatty` scored **`0/176`** on pure symbolic Tutor Grade 8 equations; its only `2/20` hits bypassed algebra via Grade 5 relative-rate arithmetic (`gap ÷ rate difference`), motivating symbolic-first training and mandatory trace audits in Phase 2.

---

## 3. Phase 2: Controlled 1.3B RLVR Dose-Response Experiment (In Progress)

### 3.1 Pre-Registered Splits, Controls, & Locked Training Recipe
- **Disjoint datasets (frozen Dec 4, 2026; SHA-256 logged in [`protocol.md`](../protocol.md); MathCAMPS excluded from all training):**
  - `data/phase2/train_pool.jsonl` (`4,500` symbolic Grade 8 items: `1,500` each across Rung 1 1-/2-step, Rung 2 variables on both sides, Rung 3 distributive)
  - `data/phase2/k5_control_train.jsonl` (`4,500` synthetic Grades 2–5 items for compute-matched control)
  - `data/phase2/dev_split.jsonl` (`180` items, used exclusively for Step 2.4 hyperparameter selection)
  - `data/phase2/sealed_transfer_test.jsonl` (`100` items, **untouched during training**: `60` held-out symbolic equations across 6 unseen structures + `40` multi-step Grade 8 word problems; pre-registered `{1..64}` guessing baseline = `6.7%` symbolic / `82.5%` word)
  - `data/phase2/grade5_retention.jsonl` (`678` Grade 5 MathCAMPS items)
- **Step 2.4 Mini-Ablations (`2M` tokens on `dev_split.jsonl`, `N=180`):** `T=2.0` collapsed (`98–99.8%` parse failure); `T=1.25` degraded reward/accuracy vs `T=1.0`; **PEFT LoRA (`r=64, α=128`, all 7 linear layers, `lr=1e-5` constant, `β=0.04`, `G=16`, `T=1.0`, `top_p=0.95`, `top_k=512`, `max_len=512`)** outperformed full-parameter GRPO (`lr=1e-6`) on every metric (`pass@16`: `11.67%` vs `8.89%`, baseline `9.44%`) and was locked for Step 2.5.
- **Segmented Appendix C.4 Difficulty Re-Banding:** Every cycle (`0M, 5M, 10M, 20M, ..., 90M`), [`scripts/reband_pool.py`](../scripts/reband_pool.py) samples `n=16` rollouts across all `4,500` pool items and restricts the next training cycle strictly to `1–15/16` active-band items.

### 3.2 Zero-Dose `1.3b-chatty` Held-Out Suite Baseline (Complete, [`scripts/eval_phase2_suite.py`](../scripts/eval_phase2_suite.py))

| Held-Out Suite | N | Greedy `pass@1` (PF%) | Sampled `pass@16` | Sampled `pass@64` (PF%) | `{1..64}` Guess Baseline |
|---|---:|---:|---:|---:|---:|
| `sealed_transfer` (All) | 100 | `0.00%` (10.0%) | `7.11%` | `18.00%` (26.3%) | `37.0%` |
| ↳ `symbolic_heldout` | 60 | `0.00%` | — | `13.33%` | `6.7%` |
| ↳ `word_problem_multistep_linear` | 40 | `0.00%` | — | `25.00%` | `82.5%` |
| `mathcamps_g8` (`8.EE.C.7`) | 100 | `1.00%` (6.0%) | `3.33%` | `7.00%` (12.5%) | — |
| `grade5_retention` | 678 | `14.16%` (4.4%) | `30.64%` | `41.59%` (18.8%) | — |

### 3.3 Live Training-Pool Re-Band Trajectories (`n=16` Diagnostic Scans, NOT Held-Out Test Scores)

#### Arm 1: `g8_seed1` (`0M → 60M` Complete; Milestones `5M`, `20M`, `50M` Saved; Running `60M → 100M`)

| Group / Family (`N`) | `10M` (`p@1` / `p@16`) | `20M` (`p@1` / `p@16`) | `40M` (`p@1` / `p@16`) | `50M` (`p@1` / `p@16`) | **`60M` (`p@1` / `p@16`)** |
|---|---|---|---|---|---|
| **Rung 1** (`1,500`) | `5.1%` / `20.9%` | `5.9%` / `23.5%` | `8.3%` / `23.0%` | `10.3%` / `23.5%` | **`12.7%` / `25.9%`** *(45 sat)* |
| ↳ `r1_onestep_addsub` (`245`) | `14.7%` / `55.5%` | `17.2%` / `59.6%` | `25.3%` / `59.6%` | `31.5%` / `59.6%` | **`38.7%` / `63.3%`** |
| ↳ `r1_onestep_mul` (`212`) | `15.1%` / `40.6%` | `17.1%` / `41.0%` | `24.5%` / `43.4%` | `29.2%` / `43.9%` | **`34.0%` / `44.3%`** *(30 sat)* |
| ↳ `r1_twostep_left` (`532`) | `0.8%` / `9.8%` | `1.0%` / `11.7%` | `1.2%` / `11.1%` | `1.8%` / `11.8%` | **`2.9%` / `15.0%`** |
| ↳ `r1_twostep_right` (`511`) | `0.7%` / `7.8%` | `0.9%` / `11.2%` | `0.8%` / `9.4%` | `1.2%` / `10.0%` | **`1.5%` / `11.5%`** |
| **Rung 2** (`1,500`, both sides) | `0.8%` / `9.7%` | `0.8%` / `9.2%` | `0.8%` / `10.4%` | `1.0%` / `11.1%` | **`1.1%` / `10.9%`** *(89.1% dead)* |
| **Rung 3** (`1,500`, distributive) | `0.6%` / `6.9%` | `0.6%` / `7.0%` | `0.6%` / `7.6%` | `0.7%` / `8.0%` | **`0.7%` / `7.9%`** *(92.1% dead)* |
| **Parse Failures (`R1/R2/R3`)** | `9.3 / 14.0 / 16.9%` | `8.4 / 13.1 / 15.7%` | `6.4 / 10.9 / 13.1%` | `5.5 / 9.7 / 11.1%` | **`4.4 / 7.9 / 9.8%`** |

#### Arm 2: `k5_control` (`0M → 10M` Complete; `milestone_5M` Saved; Running `10M → 50M`)

| Family (`N=750` each) | `0M` (`p@1` / `p@16`) | `5M` (`p@1` / `p@16`) | **`10M` (`p@1` / `p@16`)** | `0M → 10M` Delta |
|---|---|---|---|---|
| `k5_g2_addsub_word` | `39.6%` / `77.9%` | `42.4%` / `77.6%` | **`44.6%` / `77.7%`** | `+5.0pp` `p@1`, `16/16` sat `36→81` |
| `k5_g3_muldiv_word` | `58.3%` / `90.9%` | `62.7%` / `92.0%` | **`66.7%` / `91.9%`** | `+8.4pp` `p@1`, `16/16` sat `95→185` |
| `k5_g4_fraction_addsub` | `17.0%` / `78.0%` | `22.1%` / `87.3%` | **`25.9%` / `90.1%`** | **`+8.9pp` `p@1`, `+12.1pp` `p@16`** |
| `k5_g4_multidigit_ops` | `18.9%` / `64.1%` | `22.6%` / `65.5%` | **`25.7%` / `66.9%`** | `+6.8pp` `p@1`, `+2.8pp` `p@16` |
| `k5_g5_fraction_unlike` | `25.4%` / `79.7%` | `28.0%` / `79.3%` | **`30.0%` / `80.5%`** | `+4.6pp` `p@1` |
| `k5_g5_decimal_ops` | `1.3%` / `10.8%` | `1.4%` / `11.7%` | **`1.3%` / `10.4%`** | **`0.0pp` (`89.6%` dead)** |

### 3.4 Emerging Scientific Pattern (Provisional Until Step 2.6 Held-Out Eval)
1. **Positive control validated:** Identical GRPO LoRA setup (`Initial L2 = 62.312867` exact match) produces rapid, large gains on in-support K–5 math within `5M–10M` tokens, ruling out trainer/optimizer failure.
2. **Strong sharpening + delayed local composition within/adjacent to support:** On `g8_seed1`, 1-step equations more than doubled in `p@1` (`14.7% → 38.7%` and `15.1% → 34.0%`), and once both 1-step primitives crossed `~34–39%` `p@1` at `60M`, 2-step `r1_twostep_left` showed its first breakout (`p@1`: `1.8% → 2.9%`, `p@16`: `11.8% → 15.0%`, `+17` items unlocked).
3. **Persistent prerequisite wall out of support:** Across both arms, families starting `~89–95%` dead — Grade 8 Rung 2 (`1.1%` `p@1`, `10.9%` `p@16`), Grade 8 Rung 3 (`0.7%` `p@1`, `7.9%` `p@16`), and Grade 5 `decimal_ops` (`1.3%` `p@1`, `10.4%` `p@16`) — remain flat despite parse failures dropping by roughly half.

---

## 4. Methodological Disclosures & Audit Caveats (Updated Dec 9, 2026)

1. **Verifier fallback bug discovered in `zero_dose` baseline & fixed via dual grading (`scripts/grader.py`, `scripts/eval_phase2_suite.py`):** An independent audit found that the original lenient fallback (`strict_scalar=False`, `_NUM_TOKEN_RE.findall`) credited two `zero_dose` `sealed_transfer` `symbolic_heldout` traces ending in unsolved symbolic expressions (`Answer: -6y` and `Answer: 4k`; `4k` was that item's only credited sample). Because the same verifier supplies Step 2.5 training rewards and re-banding, Step 2.6 now scores every sample under **both** original lenient (`strict_scalar=False`, to audit potential reward-hacking inflation) and **strict-scalar (`strict_scalar=True`, primary capability metric)** grading, logs all 64 `sample_extracted_raws`, preserves `.legacy_backup.jsonl` before regenerating legacy sampled caches via `--require-strict-sampled`, and audits both symbolic derivations and word-problem equation modeling.
2. **Segmented GRPO mechanics confirmed in TRL `1.19.0`:** Direct inspection of `scripts/run_phase2_arm.py` and TRL `1.19.0` (`grpo_trainer.py`) confirmed that each new cycle (`c ≥ 1`) carries forward the PEFT LoRA adapter (`--init-lora-adapter`), resets AdamW optimizer state, and copies the cycle-start adapter into the KL reference (`peft_config=None`). `g8_seed1` runs on Colab A100-40GB and `k5_control` on Colab L4-24GB; token doses are tracked estimates obtained by re-encoding decoded rollout text. Both arms are described accurately as **segmented GRPO at matched tracked completion-token doses**.
3. **Training-pool metrics ≠ held-out generalization:** All Step 2.5 tables above are on the `4,500`-item training pools (`reband_pool.py`). No claims of transfer, prerequisite barriers, or composition thresholds are made until Step 2.6 evaluates saved milestones on the frozen `sealed_transfer_test.jsonl`, `mathcamps_g8`, and `grade5_retention` suites.
4. **Locked comparison & statistical plan (`protocol.md` §2.5–§2.6):** Paired `g8_seed1` vs. `k5_control` comparisons are matched at `5M`, `20M`, and `50M`; `100M` `g8_seed1` is evaluated as a within-arm endpoint vs. `zero_dose` (unless `k5_control` also runs to `100M`); `g8_seed2` (`20M–50M`) remains planned in `protocol.md` and any deferral will be logged explicitly as a protocol deviation; all 6 individual `symbolic_heldout` family deltas are reported alongside clustered CIs; `mathcamps_g8` (`mc_8.EE.C.7`, 1 family) uses item-level paired bootstrap CIs explicitly labeled as within-template uncertainty.
5. **Bounded inference scope:** Results strictly bound **1.3B + high-rank LoRA (`r=64`) + outcome-only binary segmented GRPO + unmodified Rungs 1–3 pool (Option B)**; they do not yet test a Grade-6 negative-number curriculum bridge (Option A), SFT/distillation, or 5B scale (Phase 3).

---

## 5. Remaining Execution Roadmap

1. Finish `g8_seed1` (`60M → 100M`, saving `milestone_100M`) and `k5_control` (`10M → 50M`, saving `milestone_20M` & `milestone_50M`); execute `g8_seed2` (`seed=123`) through `20M–50M` (or formally log any deferral as a protocol deviation per `protocol.md` §2.5).
2. Run `git pull` on Colab and execute [`scripts/eval_phase2_suite.py`](../scripts/eval_phase2_suite.py) with `--require-strict-sampled` across `zero_dose` (refreshing legacy sampled cache while preserving `.legacy_backup.jsonl`) and all saved milestones.
3. Build `analysis/analyze_phase2.py` (dual lenient vs. strict-scalar tables, reward-hacking / `lenient_only` audit, all 6 symbolic family deltas + clustered CIs, `mathcamps_g8` within-template item-level bootstrap, `{1..64}` guessing baseline comparison, negative-solution error breakdown, and symbolic + word-problem trace audits) and publish `report/phase2_rlvr_report.md`.
