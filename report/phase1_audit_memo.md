# Auditing Capability Boundaries in K–5-Bounded Language Models: A Phase 1 Evaluation of LittleLearner 5B on MathCAMPS and Clean Grade 8 Algebra

**Author:** Divyam Sharma  
**Date:** December 2, 2026  
**Repository:** `https://github.com/divyxyy/littlelearner-rl-audit`  
**Primary Sources:** [LittleLearner v3 (Li et al., NeurIPS 2026)](https://arxiv.org/abs/2608.13545) · [MathCAMPS (HF)](https://huggingface.co/datasets/mathcamps/mathcamps) / [GitHub](https://github.com/gpoesia/mathcamps) · [Zach's RLVR Hypothesis](https://www.zach.be/p/papers-i-like-littlelearner-unconventional)

---

## Executive Summary

Claims about whether reinforcement learning (RL) extends a language model's capabilities beyond pretraining depend heavily on how "out-of-scope" competence is measured. Before testing whether larger RL budgets move K–5-bounded [LittleLearner](https://arxiv.org/abs/2608.13545) checkpoints into Grade 8 algebra, I built a reproducible evaluation harness auditing **3,428 filtered single-numeric [MathCAMPS](https://huggingface.co/datasets/mathcamps/mathcamps) items** plus **20 newly authored, clean Grade 8 algebra problems** across three public 5B checkpoints (**11,304 total model generations**).

Three core findings emerge:
1. **Aggregate scores hide severe benchmark-validity and formatting artifacts.** MathCAMPS Grade 6 (`6.NS.B.2`/`B.3`) largely reduces to elementary arithmetic—where K–5-bounded [littlelearner-5b-grpo-math-expert](https://huggingface.co/littlelearner/littlelearner-5b-grpo-math-expert) (**30.5%**) nearly ties [unfiltered-5b-grpo-math-expert](https://huggingface.co/littlelearner/unfiltered-5b-grpo-math-expert) (**32.5%**) —while MathCAMPS Grade 8 (`8.EE.C.7`) consists of uniform Grade-7-level two-step equations. On 20 clean Grade 8 algebra items (variables on both sides, distribution, and equation-setup word problems), even the Unfiltered 5B math expert drops **30 percentage points** (**45.0% → 15.0%**), and both K–5-bounded models score **0.0% (0/20)** on greedy pass@1.
2. **Parse-failure rates confound capability comparisons.** Comparing [littlelearner-5b-chatty](https://huggingface.co/littlelearner/littlelearner-5b-chatty) to `littlelearner-5b-grpo-math-expert`, overall parse failures drop from **15.8% to 0.6%** (and **24.7% to 0.2%** in Grade 2) while Grades 2–5 accuracy rises **+14.4 pp** (42.0% → 56.4%). Furthermore, adding a standard `"write 'Answer: <number>' on the last line"` prompt wrapper accidentally triggered `5b-chatty`'s answer-only mode and collapsed its chain-of-thought reasoning (**2/2 → 0/2** in a pre-run check), demonstrating how minor prompt wrappers can invalidate evaluations.
3. **Outcome-only grading masks *how* models pass—and fail—Grade 8 items.** Under 16-sample decoding (`pass@16`), `5b-chatty` scored **10.0% (2/20)** on the clean Grade 8 stress test. Manual trace inspection revealed **0/176** across all 11 pure symbolic equations; both passing items (`tutor_g8_10`, `tutor_g8_14`) bypassed algebra entirely via Grade 5 relative-rate arithmetic (`gap ÷ rate difference`). Conversely, on `tutor_g8_01`, an outcome-only `0` masks the difference between total algebraic collapse (LittleLearner) and valid symbolic algebra with a single addition slip (Unfiltered).

---

## 1. Protocol, Filtering Funnel, & Pre-Run Measurement Findings

### Frozen Dataset Funnel & Pinned Checkpoints
To eliminate multi-turn dependencies, low-entropy guessing, verbatim prompt-echo inflation, and non-scalar formatting noise, I applied the [LittleLearner Appendix C.2.1](https://arxiv.org/abs/2608.13545) filters plus explicit structural checks to [MathCAMPS v1.0](https://github.com/gpoesia/mathcamps):

* **9,607** raw rows → **4,900** standalone items (dropped **4,707** multi-turn `followup_to` items).
* **→ 3,628** after Appendix C.2.1 filters: dropped 11 standards / **1,100** items with `<30` unique gold answers (which removes Grades K and 1 entirely), **74** items with the gold answer verbatim in the question text, and **98** mislabeled `6.EE.B.7` items.
* **→ 3,428** single-numeric MathCAMPS items after explicitly excluding two non-scalar standards: **100** Grade 4 factor-pair lists (`4.OA.B.4`) and **100** Grade 8 two-variable system dictionaries (`8.EE.C.8`).
* **+ 20** original tutor-written clean Grade 8 `8.EE.C.7` items (`tutor_clean_grade8.jsonl`: 11 symbolic equations with variables on both sides/distribution + 9 equation-setup word problems, verified by exact `Fraction` substitution with zero verbatim answer leaks) = **3,448** total greedy items.

**Pinned Checkpoints & Decoding:**
* [littlelearner/littlelearner-5b-chatty](https://huggingface.co/littlelearner/littlelearner-5b-chatty) (`ad669ee430`) — K–5 pretrained + behavior SFT
* [littlelearner/littlelearner-5b-grpo-math-expert](https://huggingface.co/littlelearner/littlelearner-5b-grpo-math-expert) (`2fd1fd65bc`) — K–5 pretrained + SFT + STaR + K–5 GRPO
* [littlelearner/unfiltered-5b-grpo-math-expert](https://huggingface.co/littlelearner/unfiltered-5b-grpo-math-expert) (`6dea4d0f4a`) — Unfiltered pretrained + SFT + STaR + unfiltered GRPO
* **Prompt & Grading:** Raw `{question}` user turn (matching each checkpoint's chat template, `max_new_tokens=512`), greedy (`temp=0.0, n=1`) across all 3,448 items plus sampled (`temp=0.8, top_p=0.95, n=16`) on 40 MathCAMPS Grade 8 + 20 tutor Grade 8 items for `5b-chatty`. Graded via exact `fractions.Fraction` equivalence on the final `Answer:` line (handling MathCAMPS's trailing-zero floats such as `9031.44000000000`, reduced/unreduced fractions, and currency/units) with parse failures counted as incorrect *and* tracked separately.

### Benchmark-Validity & Prompt-Sensitivity Issues Caught Before Scoring
1. **Mislabeled & nonsensical synthetic items in Grades 6–7:** Manual inspection surfaced items such as *"93.3 teddy bears"* (`6.NS.B.3`), Grade 5 decimal addition/subtraction labeled Grades 6–7 (`20.77 + 73.03`, `$39.583 - $4.74`), impossible ratios (*"13 out of every 4 sunglasses"*, `7.NS.A.3-fraction`), and broken dimensional units (multiplying miles by miles/hour).
2. **Narrow Grade 8 coverage:** All 100 numeric MathCAMPS Grade 8 items (`8.EE.C.7`) follow elementary two-step `c = b + a*x` templates (closer to Grade 7 `7.EE.B.4`) with no variables on both sides or distribution.
3. **Prompt-wrapper collapse:** Appending `"Show your work step by step, then write 'Answer: <number>' on the last line"` triggered `5b-chatty`'s answer-only format-control behavior, dropping a 4-item pre-run check from 2/2 to 0/2 on Grade 3. Switching to the raw `{question}` restored full natural-prose reasoning and native `Answer:` endings.

---

## 2. Quantitative Results

*(Comparisons across public checkpoints are **descriptive**, not causal, because `5b-chatty` and `5b-grpo-math-expert` use different SFT/STaR recipes prior to GRPO. Visualized in `report/fig1_accuracy_by_grade.png` and `report/fig2_grade8_stress_test.png`.)*

### Table 1: Greedy Pass@1 Accuracy and Parse-Failure Rates (PF%) by Slice

| Evaluation Slice | N | 5B Chatty Acc (PF%) | 5B K–5 GRPO Acc (PF%) | Unfiltered 5B GRPO Acc (PF%) |
|---|---:|---:|---:|---:|
| MathCAMPS Grades 2–5 (In-Scope K–5) | 2,631 | 42.0% (17.1%) | 56.4% (0.4%) | 60.9% (0.4%) |
| MathCAMPS Grades 6–8 (Beyond K–5) | 797 | 13.3% (11.5%) | 17.6% (1.3%) | 34.4% (2.1%) |
| MathCAMPS Grade 8 (`8.EE.C.7`) | 100 | 4.0% (9.0%) | 2.0% (5.0%) | 45.0% (8.0%) |
| **Tutor Clean Grade 8 (`8.EE.C.7`)** | **20** | **0.0% (5.0%)** | **0.0% (10.0%)** | **15.0% (5.0%)** |
| **Overall (All Evaluated)** | **3,448** | **35.1% (15.8%)** | **47.1% (0.6%)** | **54.5% (0.8%)** |

### Table 2: Greedy Pass@1 Accuracy by Grade

| Grade | N | 5B Chatty | 5B K–5 GRPO | Unfiltered 5B GRPO | Unfiltered − K–5 GRPO |
|---|---:|---:|---:|---:|---:|
| Grade 2 | 595 | 58.8% | 83.2% | 83.0% | −0.2 pp |
| Grade 3 | 668 | 65.6% | 75.3% | 78.6% | +3.3 pp |
| Grade 4 | 690 | 25.7% | 38.1% | 48.8% | +10.7 pp |
| Grade 5 | 678 | 20.5% | 32.7% | 36.4% | +3.7 pp |
| Grade 6 | 200 | 25.5% | 30.5% | 32.5% | +2.0 pp |
| Grade 7 | 497 | 10.3% | 15.5% | 33.0% | +17.5 pp |
| Grade 8 (MathCAMPS) | 100 | 4.0% | 2.0% | 45.0% | +43.0 pp |
| Grade 8 (Tutor Clean) | 20 | 0.0% | 0.0% | 15.0% | +15.0 pp |

### Table 3: Grade 8 `pass@1` vs. `pass@16` Diagnostic (`littlelearner-5b-chatty`)

| Grade 8 Subset | N | Greedy@1 | Sampled@1 | pass@4 | pass@16 | Items in 0/16 Dead Zone |
|---|---:|---:|---:|---:|---:|---:|
| MathCAMPS Grade 8 (`8.EE.C.7`) | 40 | 5.0% | 2.3% | 6.3% | 12.5% (5/40) | 35/40 (87.5%) |
| Tutor Clean Grade 8 (`8.EE.C.7`) | 20 | 0.0% | 0.9% | 3.5% | 10.0% (2/20) | 18/20 (90.0%) |
| **Combined Grade 8** | **60** | **3.3%** | **1.9%** | **5.4%** | **11.7% (7/60)** | **53/60 (88.3%)** |

---

## 3. Qualitative Trace Audit: What Outcome-Only Scores Miss

Manual inspection of the two `5b-chatty` `pass@16` hits on `tutor_clean_grade8` and paired failures in `report/error_audit_sample.csv` reveals three failure patterns invisible to aggregate accuracy:

1. **K–5 arithmetic workarounds masquerading as Grade 8 algebra (`tutor_g8_10`, `tutor_g8_14`):** Across all 11 pure symbolic equations (`tutor_g8_01–09, 11, 12`), `5b-chatty` scored **0/176**. Both passing word problems explicitly instructed *"Write and solve an equation,"* yet `5b-chatty` never introduced a variable—solving the candle-height problem via `(26 − 19) ÷ (1.5 − 0.8) = 10` (1/16 hits) and the cyclist catch-up problem via `(14 × 1.25) ÷ (19 − 14) = 3.5` (2/16 hits). An outcome-only verifier credits these as Grade 8 algebra passes despite zero algebraic reasoning.
2. **Structural collapse vs. single arithmetic slip (`tutor_g8_01`, `4(x + 7) = 6x − 10`, Gold: `19`):** Both LittleLearner models fail structurally (`5b-chatty` applies arbitrary arithmetic to reach `7.5`; `5b-grpo-math-expert` drops distribution to write `4x + 7 = 4x − 10 → 8x = 6x → 3`). By contrast, `unfiltered-5b-grpo-math-expert` executes valid symbolic algebra (`4x + 28 = 6x − 10 → 28 = 2x − 10`) and misses only a single addition step (`28 + 10 = 48 → 24`). Outcome-only scoring grades all three as `0`.
3. **Symbolic breakdown on fractions and linear-cost word problems (`tutor_g8_03`, `tutor_g8_13`):** On `(3x − 11)/5 = (2x + 7)/3` (Gold: `-68`), `5b-grpo-math-expert` drops denominators and conflates constants with variables (`21 − 10x = 11x → 11`), while `unfiltered` cross-multiplies cleanly to `-68`. On `$24 + $1.80/mi` vs. `$9 + $2.40/mi` (Gold: `25`), `5b-grpo-math-expert` multiplies upfront fees by per-mile rates and outputs an unparseable text answer, whereas `unfiltered` sets up `24 + 1.80x = 9 + 2.40x` and solves `25`.

---

## 4. Limitations & Implications for Phase 2 RLVR Design

* **Scope & Attribution:** This audit establishes a descriptive capability boundary on single-numeric items across three released checkpoints; it does not yet isolate the causal effect of additional RL compute.
* **Why Naive Grade 8 RLVR Will Stall—or Reward-Hack:** With **88.3% (53/60)** of Grade 8 items—and **100% (11/11)** of pure symbolic Grade 8 equations—sitting in `5b-chatty`'s **0/16 dead zone**, standard GRPO trained directly on Grade 8 symbolic algebra will receive zero reward variance and zero gradient. Conversely, training GRPO on relative-rate word problems risks reinforcing K–5 arithmetic shortcuts rather than genuine symbolic manipulation.
* **Phase 2 Experimental Design (Testing [Zach's Hypothesis](https://www.zach.be/p/papers-i-like-littlelearner-unconventional)):** Starting from [littlelearner-1.3b-chatty](https://huggingface.co/littlelearner/littlelearner-1.3b-chatty) (which sits at the same Grade 8 floor as 5B in Paper Figures 7 & 17 and fits full-parameter GRPO on one 80 GB GPU), Phase 2 will test a **0 → 5M → 20M → 50M → 100M completion-token dose-response curve** using (a) a **3-rung symbolic curriculum bridge** (`ax + b = c` → `ax + b = cx + d` → `a(x + b) = cx + d`), (b) **segmented 1–15/16 difficulty re-banding** (Appendix C.4) plus a rollout temperature 1.0 vs. 2.0 check, (c) a **compute-matched K–5 RL control arm**, and (d) **`pass@1` vs. `pass@64`** evaluation on a sealed ~100-item transfer set ([Yue et al.](https://arxiv.org/abs/2504.13837)) alongside Grade 5 retention—followed by a targeted 5B confirmation run in Phase 3.
