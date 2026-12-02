# Phase 1 Evaluation Protocol

This document freezes the dataset manifest, target checkpoints, prompting and grading rules, decoding configurations, and interpretive caveats for Phase 1 of the LittleLearner RL Benefit Analysis.

## 1. Frozen Evaluation Dataset Funnel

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

### Filtered MathCAMPS Breakdown by Grade (`3,628` filtered / `3,428` numeric)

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

## 2. Target Checkpoints

Phase 1 evaluates the three public 5B LittleLearner checkpoints (pinning and logging each model's exact Hugging Face commit SHA in `run_meta.json`):

1. `littlelearner/littlelearner-5b-chatty`
2. `littlelearner/littlelearner-5b-grpo-math-expert`
3. `littlelearner/unfiltered-5b-grpo-math-expert`

## 3. Prompting & Exact Equivalence Grading

- **Prompt format:** Each checkpoint is prompted using its own Hugging Face tokenizer and `apply_chat_template(..., add_generation_prompt=True)` with a single user turn in natural prose:

  ```text
  Solve the following math problem step by step in plain prose. On the final line, write your final numerical answer in the exact format:
  Answer: <number>

  Problem:
  {question}
  ```

- **Grader (`scripts/grader.py`):**
  - Requires an explicit `Answer:` line (extracts the **last** matching `Answer:` / `Final Answer:` line, preventing credit for echoed prompt numbers or intermediate chain-of-thought steps).
  - Normalizes integers, decimals, fractions, mixed numbers, commas, `$`, and trailing units into exact `fractions.Fraction` values (handling MathCAMPS trailing-zero floats such as `9031.44000000000` vs `9031.44`, as well as equivalent fractions like `38/26` vs `19/13`).
  - Rejects conflicting multiple numbers on the final `Answer:` line.
  - Counts parse failures as incorrect (`is_correct=False`) while logging `parse_failed=True` and `reason` separately so formatting errors can be distinguished from math errors.

## 4. Decoding & Sampling Settings (`scripts/run_phase1_eval.py`)

- **vLLM engine:** `dtype="bfloat16"`, `max_model_len=4096`, `gpu_memory_utilization=0.90`.
- **Greedy pass@1 (all 3,448 items across all 3 checkpoints):**
  - `temperature=0.0`, `n=1`, `max_new_tokens=512`.
- **Sampled pass@16 (60 Grade 8 items):**
  - Subset (`pass16_items = mc_g8[:40] + tutor_items`): the first 40 single-numeric MathCAMPS Grade 8 items plus all 20 items from `data/tutor_clean_grade8.jsonl`.
  - Default `--pass16-models`: `littlelearner/littlelearner-5b-chatty`.
  - Decoding: `temperature=0.8`, `top_p=0.95`, `n=16`, `max_new_tokens=512`.

## 5. Interpretive Caveats & Benchmark-Validity Findings

- **Descriptive, not causal:** Comparisons across the three public checkpoints (`5b-chatty`, `5b-grpo-math-expert`, `unfiltered-5b-grpo-math-expert`) are **descriptive rather than causal**, as pretraining mixtures, SFT stages, and RLVR post-training recipes differ across public releases.
- **Documented MathCAMPS audit findings:**
  1. **Grades K and 1 dropped by Filter 1:** Low answer cardinality (`< 30` unique answers per standard) removes all Grade K and Grade 1 items under Appendix C.2.1.
  2. **MathCAMPS Grade 8 narrowness:** Only 2 Grade 8 standards survive Filter 1 (`8.EE.C.7` numeric and `8.EE.C.8` non-numeric dicts), and sampled `8.EE.C.7` items follow a simple 2-step `C = (B + (A * var))` template without distribution or variables on both sides—motivating `data/tutor_clean_grade8.jsonl`.
  3. **Grade 6–7 synthetic artifacts:** Manual audit surfaced unrealistic quantities (e.g., `"93.3 teddy bears"`, `"13 out of every 4 sunglasses"`), Grade 5 decimal arithmetic labeled Grade 6/7, and dimensionally broken word problems.
  4. **Floating-point trailing zeros:** MathCAMPS gold answers include strings like `9031.44000000000` and `52.9000000000000`, requiring exact numeric normalization (`Fraction`) rather than string matching.
