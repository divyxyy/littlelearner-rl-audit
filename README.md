# LittleLearner RL Benefit Analysis

Phase 1 benchmark audit, exact numeric grading suite, and GPU evaluation pipeline for comparing the public 5B LittleLearner checkpoints across filtered MathCAMPS (Grades 2–8) and a tutor-written clean Grade 8 `8.EE.C.7` evaluation set.

## Repository Layout

- `inspect_mathcamps.py` — Downloads `mathcamps/mathcamps`, applies standalone + LittleLearner Appendix C.2.1 filters, prints grade-level counts, and exports `data/mathcamps_filtered_manifest.csv` and `data/grade6_8_audit_sample.csv`.
- `data/mathcamps_filtered_manifest.csv` — 3,628 filtered standalone MathCAMPS items (3,428 single-numeric + 200 excluded non-numeric).
- `data/grade6_8_audit_sample.csv` — 15-item Grade 6–8 manual audit sample.
- `data/tutor_clean_grade8.jsonl` — 20 tutor-written, single-numeric `8.EE.C.7` problems (distribution, negative coefficients, variables on both sides, and word problems).
- `scripts/grader.py` — Exact `Fraction`-based answer extraction and equivalence grader (`Answer: <number>`).
- `scripts/test_grader.py` — Unit tests for `scripts/grader.py` (9/9 passing).
- `scripts/run_phase1_eval.py` — Resume-safe vLLM GPU evaluation runner (greedy `pass@1` + Grade 8 `pass@16`).
- `analysis/analyze_phase1.py` — Computes slice/grade/`pass@16` tables and exports Phase 1 figures and stratified error-audit CSV.
- `report/phase1_audit_memo.md` — Phase 1 quantitative summary, benchmark-validity audit, and Phase 2 design implications.
- `report/fig1_accuracy_by_grade.png`, `report/fig2_grade8_stress_test.png`, `report/error_audit_sample.csv` — Generated Phase 1 figures and 63-item error-audit sample.
- `protocol.md` — Global operational invariants, frozen Phase 1 protocol, and pre-registered Phase 2 RLVR protocol.
- `project_plan.md` — Master project plan across Phases 1–3.

## Local Setup & Verification (macOS / CPU)

Create a Python 3.12 virtual environment and install local dependencies:

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install datasets pandas pytest
```

Regenerate the MathCAMPS manifest (optional, already committed under `data/`):

```bash
.venv/bin/python inspect_mathcamps.py
```

Run syntax check and unit tests:

```bash
.venv/bin/python -m py_compile scripts/run_phase1_eval.py
PYTHONPATH=scripts .venv/bin/pytest scripts/test_grader.py -v
```

## Phase 1 GPU Evaluation (Colab A100 / Qualia Cloud GPU)

Install GPU runtime dependencies:

```bash
pip install -q vllm huggingface_hub pandas
```

### 1. Smoke Test (5 greedy items + 2 pass@16 items)

Verify chat template formatting, stop tokens, and JSONL streaming on a single checkpoint first:

**Colab (with Google Drive mounted at `/content/drive/MyDrive/littlelearner`):**
```bash
python3 scripts/run_phase1_eval.py \
    --manifest data/mathcamps_filtered_manifest.csv \
    --tutor-jsonl data/tutor_clean_grade8.jsonl \
    --out-dir /content/drive/MyDrive/littlelearner/runs \
    --models littlelearner/littlelearner-5b-chatty \
    --smoke-test
```

**Qualia / local GPU disk:**
```bash
python3 scripts/run_phase1_eval.py \
    --manifest data/mathcamps_filtered_manifest.csv \
    --tutor-jsonl data/tutor_clean_grade8.jsonl \
    --out-dir runs/smoke_test \
    --models littlelearner/littlelearner-5b-chatty \
    --smoke-test
```

### 2. Full Phase 1 Run (All 3 Checkpoints + Tutor Grade 8 Set)

Runs greedy `temperature=0.0, n=1` on all 3,448 single-numeric items for all three checkpoints, plus `temperature=0.8, top_p=0.95, n=16` on 60 Grade 8 items (`mc_g8[:40] + tutor_items`) for `--pass16-models littlelearner/littlelearner-5b-chatty`:

**Colab (Google Drive output):**
```bash
python3 scripts/run_phase1_eval.py \
    --manifest data/mathcamps_filtered_manifest.csv \
    --tutor-jsonl data/tutor_clean_grade8.jsonl \
    --out-dir /content/drive/MyDrive/littlelearner/runs
```

**Qualia / local GPU disk:**
```bash
python3 scripts/run_phase1_eval.py \
    --manifest data/mathcamps_filtered_manifest.csv \
    --tutor-jsonl data/tutor_clean_grade8.jsonl \
    --out-dir runs/phase1
```

See [protocol.md](protocol.md) for frozen counts, decoding settings, and audit caveats.
