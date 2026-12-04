# Phase 2 Dataset Construction & Audit Brief (Independent Review Packet)

**Project:** LittleLearner RL Benefit Analysis — Phase 2 (1.3B RLVR Dose-Response)  
**Date:** December 4, 2026  
**Purpose:** Self-contained summary of all Phase 2 dataset splits, LittleLearner paper (`arXiv:2608.13545`) audit criteria, template families, and verification results, designed for independent review by a second agent or human auditor before freezing `data/phase2/sealed_transfer_test.jsonl`.

---

## 1. Source Files & Reproducibility

- **Generator:** `scripts/generate_algebra_splits.py` (fixed seed: `20261204`)
- **40 Drafted Grade 8 Word Problems (code):** `scripts/sealed_word_problems.py`
- **40 Drafted Grade 8 Word Problems (human-readable review sheet):** `data/phase2/sealed_word_problems_review.md`
- **Grader:** `scripts/grader.py` (exact `fractions.Fraction` equivalence on final `Answer:` line; parse failures tracked separately)
- **Automated Audit Tests:** `scripts/test_phase2_splits.py` + `scripts/test_grader.py`

Reproduce & verify locally:
```bash
.venv/bin/python scripts/generate_algebra_splits.py
PYTHONPATH=scripts .venv/bin/pytest scripts/test_grader.py scripts/test_phase2_splits.py -v
```
Current status: **13/13 `pytest` tests passing** (`0.85s`).

---

## 2. Dataset Inventory & Summary Metrics

| Split | File | N | Unique Answers | Verbatim Leaks | Families | Source |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Grade 8 Symbolic Train Pool (Rungs 1–3, 1,500 each) | `data/phase2/train_pool.jsonl` | 4,500 | 1,162 | 0 | 12 | Synthetic |
| Grade 8 Symbolic Dev Split (Rungs 1–3, 60 each) | `data/phase2/dev_split.jsonl` | 180 | 120 | 0 | 12 | Synthetic |
| Sealed Transfer Test (60 held-out symbolic + 40 word) | `data/phase2/sealed_transfer_test.jsonl` | 100 | 97 | 0 | 14 | Synthetic + Authored |
| — *Word-problem subset only* | `scripts/sealed_word_problems.py` | 40 | **40** | 0 | 8 | Authored |
| Compute-Matched K–5 Control Train Pool (Grades 2–5) | `data/phase2/k5_control_train.jsonl` | 4,500 | 1,893 | 0 | 6 | Synthetic |
| Complete Grade 5 Retention Slice | `data/phase2/grade5_retention.jsonl` | 678 | 562 | — | 7 | MathCAMPS (all G5 numeric) |

---

## 3. Audit Criteria Checked (LittleLearner Appendix C.2.1 + Phase 1 Standards)

| Criterion | Standard / Origin | Implementation & Result |
| :--- | :--- | :--- |
| **Standalone items** | LittleLearner Appendix C.2.1 | 100% single-turn standalone items; no `followup_to` dependencies. |
| **Single-numeric exact scalar** | LittleLearner Appendix C.2.1 + `scripts/grader.py` | Every item's gold answer parses cleanly via `parse_numeric()` and passes `grade_response("Step 1...\nAnswer: <gold>", gold)` round-trip (9,958/9,958). |
| **Exact root verification** | Mathematical correctness | Every linear equation (symbolic + all 40 word problems) is verified by exact `Fraction` substitution: `LHS(x*) == RHS(x*)` **and** `LHS(x* + 1) != RHS(x* + 1)` (rules out `0 = 0` identities or contradictions). |
| **High answer entropy (≥ 30)** | LittleLearner Appendix C.2.1 Filter 1 | Every split, every K–5 Common Core standard, and the 40-item word-problem subset (**40/40 unique gold answers**) exceeds ≥ 30 unique answers. |
| **Zero verbatim answer leaks** | LittleLearner Appendix C.2.1 Filter 2 (strengthened) | Standalone-token check across fraction & decimal forms (**0 leaks** across all generated splits), **plus** strict literal-substring check on all 40 sealed word problems (**0/40** after revising `sealed_wp_01` and `sealed_wp_02`). |
| **Raw `{question}` prompting** | Phase 1 prompt-sensitivity finding (`protocol.md` §0.3) | Verified zero `"Answer:"` formatting suffixes appear in any prompt (preventing `chatty` answer-only mode collapse). |
| **Strict split & external disjointness** | Contamination prevention | Zero normalized-question overlap across all 5 Phase 2 splits; zero overlap of `train_pool`, `dev_split`, `sealed_transfer_test`, or `k5_control_train` with `data/mathcamps_filtered_manifest.csv` or `data/tutor_clean_grade8.jsonl` (MathCAMPS is 100% excluded from all training). |
| **Held-out family disjointness** | Structural transfer validity | Zero `template_family_id` overlap between `train_pool`/`dev_split` (12 families) and `sealed_transfer_test` (14 families). |
| **Construct validity & reporting scope** | Pre-freeze audit (`8.EE.C.7b`) | Domain repairs verified on `sealed_wp_20` (continuous meters of cable) and `sealed_wp_27` (mass-based sugar solutions in kg), with explicit exact-fraction wording on repeating-decimal time items (`20`, `33`, `34`) and explicit `equation_structure` tags (`28 two_sided_contextual`, `11 one_sided_fixed_total`, `1 verbal_equation_translation`, descriptive only). Because several families admit multi-step arithmetic routes without writing a variable, `protocol.md` §2.6 mandates disaggregated reporting, a defined equation-modeling trace audit rubric, and the deterministic `{1..64}` question-independent `pass@64` guessing baseline (`82.5%` word / `6.7%` symbolic / `37.0%` overall). |

---

## 4. Template Family Taxonomy & Live Examples

### 4.1 Train & Dev Symbolic Curriculum (12 Families across 3 Rungs)
- **Rung 1 — Bridge (1,500 train / 60 dev):**
  - `r1_onestep_addsub`: `Solve the equation -15 + y = 7 for y.` (`22`)
  - `r1_onestep_mul`: `Find the value of t in the equation -11t = 231.` (`-21`)
  - `r1_twostep_left`: `Solve the equation -3m - 32 = -71 for m.` (`13`)
  - `r1_twostep_right`: `Solve the equation -42 = -11t - 3 for t.` (`39/11`)
- **Rung 2 — Variables on Both Sides (1,500 train / 60 dev):**
  - `r2_both_sides_pos`: `Solve for n: 4n - 36 = 14n + 13` (`-49/10`)
  - `r2_both_sides_neg`: `Find the value of y in the equation 11y - 15 = -y + 117.` (`11`)
  - `r2_both_sides_combine`: `Solve for m: -2m + 32 + 5m = 12m + 5` (`3`)
  - `r2_both_sides_reversed`: `Solve for n: -29 + 7n = -9 + 2n` (`4`)
- **Rung 3 — Distribution + Variables on Both Sides (1,500 train / 60 dev):**
  - `r3_dist_left`: `Find the value of x in the equation 9(x + 9) = 6x + 138.` (`19`)
  - `r3_dist_left_coeff`: `Find the value of k in the equation 7(5k + 2) = 4k - 420.` (`-14`)
  - `r3_dist_both`: `Find the value of k in the equation 4(k - 12) = -2(k - 13).` (`37/3`)
  - `r3_dist_both_coeff`: `Find the value of y in the equation 2(4y + 12) = 8(4y + 3).` (`0`)

### 4.2 Sealed Transfer Test — 60 Held-Out Symbolic Items (6 Unseen Families × 10)
- `sealed_sym_cross_multiply`: `Find the value of k in the equation (k - 10)/2 = (-4k + 5)/5.` (`60/13`)
- `sealed_sym_frac_dist`: `What value of t makes the equation (3/4)(3t - 4) + 2t = (3/4)(7t + 5) true?` (`-27/4`)
- `sealed_sym_decimal_dist`: `Find the value of y in the equation 0.8(2y + 2) + 1.5y = 0.6(2y + 2).` (`-4/19`)
- `sealed_sym_nested_parens`: `What value of k makes the equation -5 - (5k - 5(3k - 5)) = 5(k - 8) true?` (`-2`)
- `sealed_sym_neg_dist_extra`: `What value of t makes the equation 7(5 - 2t) - 8t = -5(4t + 1) - 6 true?` (`23`)
- `sealed_sym_both_combine_frac`: `Solve the equation (4t)/6 - 6 = t/4 + 7 for t.` (`156/5`)

### 4.3 Sealed Transfer Test — 40 Multi-Step Grade 8 Word Problems (8 Families × 5)
Full prompts are in `data/phase2/sealed_word_problems_review.md`. Compact manifest:

| Family | Item IDs | Algebraic Structure | Gold Answers (all 40 unique) |
| :--- | :--- | :--- | :--- |
| `sealed_wp_percent_discount_markup` | `sealed_wp_01–05` | `(1 ± p)(F1 + r1*x) = F2 + r2*x` | `10, 20, 24, 14, 27` |
| `sealed_wp_perimeter_geometry` | `sealed_wp_06–10` | Equal/offset polygon perimeters in `x` | `8, 13, 17/2, 25/2, 11` |
| `sealed_wp_offset_quantity` | `sealed_wp_11–15` | `F1 + r1*(x + k) = F2 + r2*(x - m)` | `60, 28, 33, 22, 26` |
| `sealed_wp_scaled_comparison` | `sealed_wp_16–20` | `m*(A + r1*x) = n*(B + r2*x) + c` | `18, 43, 17, 15, 55/6` |
| `sealed_wp_angle_or_segment_sum` | `sealed_wp_21–25` | Distributed linear expressions summing to `90/180/360/148` | `23, 41/2, 19, 32, 21` |
| `sealed_wp_split_budget_or_mixture` | `sealed_wp_26–30` | `p1*x + p2*(N - x) ± F = T` | `46, 132/5, 40, 34, 45` |
| `sealed_wp_shared_pool_transfer` | `sealed_wp_31–35` | Opposite-direction flows with `2×`, `3×`, `½×`, or `3:2` ratio | `29, 31, 180/11, 535/26, 12` |
| `sealed_wp_consecutive_or_age_relation` | `sealed_wp_36–40` | Number/consecutive/age/grant relations with distribution | `38, 37, 25, 36, 50` |

### 4.4 Compute-Matched K–5 Control Pool (6 Families × 750 = 4,500)
- `k5_g2_addsub_word` (`2.NBT.B.7`): 2–3 digit add/sub/two-step word problems
- `k5_g3_muldiv_word` (`3.OA.D.8`): multiplication/division & two-step word problems
- `k5_g4_multidigit_ops` (`4.OA.A.3`): multi-digit products, rectangle perimeter, cutout area
- `k5_g4_fraction_addsub` (`4.NF.B.3`): like-denominator fraction add/sub
- `k5_g5_decimal_ops` (`5.NBT.B.7`): multi-item money change & decimal multiplication
- `k5_g5_fraction_unlike` (`5.NF.A.1`): unlike-denominator fraction add/sub/multiply

---

## 5. Pre-Freeze Audit Revisions Applied (December 4, 2026)

All recommendations from the independent pre-freeze audit have been incorporated:
1. **Literal substring leaks eliminated (`0/40`):** Revised `sealed_wp_01` (`$21` fee + `$9.90`/mo) and `sealed_wp_02` (`$45` fee vs. `$36.60` + `$6.00`/poster), preserving keys (`10`, `20`) while eliminating literal substring hits.
2. **Domain & exact-fraction precision repaired:** Converted `sealed_wp_20` from discrete parts to continuous meters of cable, converted `sealed_wp_27` from volumetric saline to mass-based sugar solutions (kg), and appended `"Give the exact time in hours, using a fraction if needed."` to `sealed_wp_20`, `sealed_wp_33`, and `sealed_wp_34`.
3. **Transfer claims, guessing baseline & trace rubric locked in `protocol.md` §2.6:** Renamed category to `word_problem_multistep_linear`, added `equation_structure` tags (`28 two_sided_contextual`, `11 one_sided_fixed_total`, `1 verbal_equation_translation` descriptive-only), defined the deterministic `{1..64}` `pass@64` guessing baseline (`33/40 = 82.5%` word, `4/60 = 6.7%` symbolic, `37/100 = 37.0%` overall), and specified the trace-audit selection rule and valid-equation rubric.
4. **Formatting & test coverage:** Fixed `(1t)/4 → t/4` in `sealed_sym_both_combine_frac` and expanded `scripts/test_phase2_splits.py` to enforce literal-substring leak checks on all 40 word problems and full grader round-trip coverage across all 5 splits (9,958 items including `grade5_retention.jsonl`).
