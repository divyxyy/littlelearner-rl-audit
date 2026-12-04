# LittleLearner Math Evaluation & RLVR Extension — Master Project Plan (Antigravity Handoff)

**Owner:** Divyam Sharma  
**Repository:** `https://github.com/divyxyy/littlelearner-rl-audit.git`  
**Last Updated:** December 4, 2026  
**Primary References:** [LittleLearner v3 (Li et al., NeurIPS 2026)](https://arxiv.org/abs/2608.13545) · [Zach's RLVR Post](https://www.zach.be/p/papers-i-like-littlelearner-unconventional) · [MathCAMPS (HF)](https://huggingface.co/datasets/mathcamps/mathcamps) / [GitHub](https://github.com/gpoesia/mathcamps) · [TRL GRPO Docs](https://huggingface.co/docs/trl/grpo_trainer) · [PEFT LoRA Docs](https://huggingface.co/docs/peft/main/en/package_reference/lora)

---

## 0. Operating Instructions for Antigravity

Read this entire file before proposing code or edits.
- **Local Machine:** MacBook Air M2, **8 GB RAM**, ~100 GB free disk. Local `.venv` has `datasets`, `pandas`, `pytest`, `matplotlib`, `numpy`. **Never attempt to load 1.3B or 5B models locally on the MacBook**—all GPU inference and RL training scripts must run on **Google Colab (L4/A100)** or **Qualia Cloud** and stream all outputs/checkpoints to persistent storage (Google Drive `/content/drive/MyDrive/littlelearner_runs/...`).
- **Hard-Won Runtime Gotchas (Do Not Violate):**
  1. **Always invoke vLLM via a standalone Python subprocess** (`!python3 -u scripts/...`), never inside an interactive Jupyter/IPython cell (IPython triggers `ModuleNotFoundError: No module named 'cutlass'` in vLLM v0.34.0).
  2. **Never add an `"Answer: <number>"` suffix to LittleLearner prompts.** Passing the raw `{question}` triggers native K–5 natural-prose CoT ending in `Answer: <number>`. Adding a format suffix accidentally triggers `5b-chatty`'s answer-only mode and collapses reasoning (verified in Phase 1 pre-run diagnostic: Grade 3 dropped 2/2 → 0/2).
  3. **Custom tokenizer & 4,096 context:** Always load each checkpoint's own tokenizer (`AutoTokenizer.from_pretrained(model_id)`). Cap `max_new_tokens` at `512` (or `1024`).
  4. **Never commit raw `runs/` JSONL files or `.venv/` to Git.** Keep `data/`, `scripts/`, `analysis/`, `report/`, `protocol.md`, and `README.md` clean and version-controlled.
  5. **Separate parse failures from wrong math** in every table and reward log, and **log cumulative generated completion tokens separately** from TRL's prompt+completion `num_tokens`.

---

## 1. Research Question, Motivation, & Resource Budget

**Core Research Question.** Starting from a K–5-bounded [LittleLearner](https://arxiv.org/abs/2608.13545) checkpoint, does significantly increasing answer-verified reinforcement learning (GRPO) genuinely improve performance on unfamiliar, independently written Grade 8 algebra problems—or does it only sharpen already-accessible K–5 / boundary skills? Do gains hold at high sampling budgets (`pass@64`) and preserve Grade 5 retention?

**Target Use.** Portfolio/GitHub research project supporting the [International Programme on AI Evaluation: Capabilities & Safety](https://ai-evaluation.org/apply) and the [NY OAG ASSET Unit Research Analyst](https://statejobs.ny.gov/public/vacancyDetailsView.cfm?id=229187) role (leverages Divyam's SAT/ACT tutoring background for construct-validity auditing and D.C. OAG experience distinguishing headline metrics from auditable evidence).

**Compute & Budget Status (as of Dec 4, 2026):**
- **Spent so far:** **$0 additional cash** (Phase 1 ran on Colab L4 using ~5–10 of Divyam's existing 800 Colab compute units).
- **Available free/existing compute:** **~790 Google Colab compute units** (~140+ A100 hours at ~5.5 CU/hr per [Fastero](https://fastero.com/blog/google-colab-pro)) + **50 free GPU-hours on [Qualia Cloud](https://docs.quadrillion.ai/kernel-toolbar)** (Quadrillion Pro).
- **Cash ceiling:** **$500 max** (untouched; reserve for Phase 3 if needed—e.g., [Runpod](https://www.runpod.io/pricing) A100 80GB at [$1.39–$2.09/hr](https://www.nodus-compute.ai/blog/google-colab-alternatives-2026/) or 1 month of [Google AI Ultra](https://academy.techpresso.co/reviews/is-google-ai-ultra-worth-it) at $99.99/mo).
- **Technical Advisor:** Uncle (Shrijeet Paliwal) available to sanity-check Phase 2 RL training setup if stuck. No author outreach planned; project is 100% self-contained on public checkpoints.

---

## 2. Phase 1: Reproducible 5B Baseline & Benchmark-Validity Audit — **COMPLETE**

### Completed Repo Artifacts
- `scripts/inspect_mathcamps.py` — Downloaded [MathCAMPS v1.0](https://huggingface.co/datasets/mathcamps/mathcamps) (9,607 rows → 4,900 standalone after dropping 4,707 `followup_to` items → 3,628 after Paper Appendix C.2.1 filters → **3,428 single-numeric items** after excluding 100 `4.OA.B.4` factor-pair lists and 100 `8.EE.C.8` two-variable system dicts).
- `data/mathcamps_filtered_manifest.csv` & `data/grade6_8_audit_sample.csv`
- `data/tutor_clean_grade8.jsonl` — **20 verified single-numeric Grade 8 `8.EE.C.7` items** (11 symbolic equations with variables on both sides/distribution + 9 equation-setup word problems, verified by exact `Fraction` substitution, 0 verbatim answer leaks).
- `scripts/grader.py` & `scripts/test_grader.py` — Exact `fractions.Fraction` grader (handles MathCAMPS trailing-zero floats like `9031.44000000000`, reduced/unreduced fractions, mixed numbers, units, and explicit `Answer:` extraction). **9/9 `pytest` tests passing.**
- `scripts/run_phase1_eval.py` — Crash-safe vLLM batched evaluator (pinned SHAs, raw `{question}` prompt, Drive JSONL streaming, resume-by-ID).
- `runs/phase1/` *(local, gitignored)* — **11,304 live generations** on Colab L4 (`3,448` greedy × 3 checkpoints + `60` Grade 8 `pass@16` on `5b-chatty`) + `run_meta.json`:
  - [`littlelearner/littlelearner-5b-chatty`](https://huggingface.co/littlelearner/littlelearner-5b-chatty) (`ad669ee430`)
  - [`littlelearner/littlelearner-5b-grpo-math-expert`](https://huggingface.co/littlelearner/littlelearner-5b-grpo-math-expert) (`2fd1fd65bc`)
  - [`littlelearner/unfiltered-5b-grpo-math-expert`](https://huggingface.co/littlelearner/unfiltered-5b-grpo-math-expert) (`6dea4d0f4a`)
- `analysis/analyze_phase1.py`, `report/fig1_accuracy_by_grade.png`, `report/fig2_grade8_stress_test.png`, `report/error_audit_sample.csv` (63 items), `report/phase1_audit_memo.md`, `protocol.md`, `README.md`.

### Verified Phase 1 Results Summary
| Slice | N | 5B Chatty Acc (PF%) | 5B K–5 GRPO Acc (PF%) | Unfiltered 5B GRPO Acc (PF%) |
|---|---:|---:|---:|---:|
| MathCAMPS Grades 2–5 (K–5) | 2,631 | 42.0% (17.1%) | 56.4% (0.4%) | 60.9% (0.4%) |
| MathCAMPS Grades 6–8 (Beyond K–5) | 797 | 13.3% (11.5%) | 17.6% (1.3%) | 34.4% (2.1%) |
| MathCAMPS Grade 6 (`6.NS.B.2/B.3`) | 200 | 25.5% (1.5%) | 30.5% (0.0%) | 32.5% (0.5%) |
| MathCAMPS Grade 7 | 497 | 10.3% (16.1%) | 15.5% (1.0%) | 33.0% (1.6%) |
| MathCAMPS Grade 8 (`8.EE.C.7`) | 100 | 4.0% (9.0%) | 2.0% (5.0%) | 45.0% (8.0%) |
| **Tutor Clean Grade 8 (`8.EE.C.7`)** | **20** | **0.0% (5.0%)** | **0.0% (10.0%)** | **15.0% (5.0%)** |

**Key Phase 1 Takeaways Driving Phase 2:**
1. **MathCAMPS Grade 8 is artificially easy** (all 100 numeric items are Grade-7-level 2-step `c = b + ax` templates); on clean Grade 8 algebra, even Unfiltered drops **30 pp** (45.0% → 15.0%).
2. **Grade 8 `pass@16` (`5b-chatty`, `n=60`):** MathCAMPS G8 (`n=40`) = **5.0% greedy → 12.5% `pass@16`** (35/40 in 0/16 dead zone); Tutor Clean G8 (`n=20`) = **0.0% greedy → 10.0% `pass@16`** (18/20 in 0/16 dead zone).
3. **Zero-algebra bypasses & outcome-only blind spots:** `5b-chatty` scored **0/176** across all 11 pure symbolic Tutor Grade 8 equations. Both `pass@16` hits (`tutor_g8_10`, `tutor_g8_14`) bypassed algebra completely using Grade 5 relative-rate arithmetic (`gap ÷ rate difference`). On `tutor_g8_01`, outcome-only scoring hides the gulf between total algebraic collapse (LittleLearner) and valid symbolic algebra with one addition slip (Unfiltered).
4. **Measured L4 throughput:** `3,448` 5B items in `428.3s` (~8.0 items/sec, ~700–850 completion tok/s).
5. **Remaining Phase 1 housecleaning (5 min):** Confirm `report/phase1_audit_memo.md`, `analysis/analyze_phase1.py`, `report/fig1_accuracy_by_grade.png`, `report/fig2_grade8_stress_test.png`, and `protocol.md` are committed and pushed to `origin main`.

---

## 3. Phase 2: 1.3B RLVR Engineering Pilot & Dose-Response Study

**Goal:** Directly test Zach's RLVR scaling hypothesis on [`littlelearner/littlelearner-1.3b-chatty`](https://huggingface.co/littlelearner/littlelearner-1.3b-chatty). Both 1.3B and 5B sit at the exact same ~0–1% Grade 8 floor (Paper Figures 7 & 17), and 1.3B fits **full-parameter GRPO** on a single 80 GB A100—eliminating LoRA capacity confounds.

**Estimated Runtime & Compute (Anchored to Phase 1 L4 Benchmark):**
- **Active coding/debugging time:** ~12–20 hours.
- **GPU runtime (Colab A100, ~1,500–2,800 end-to-end GRPO tok/s):** ~40–70 min for Step 2.4 pilot; ~10–18 hrs per 100M-token arm; ~15–20 min total for all `pass@64` evals across 7 checkpoints.
- **Total Phase 2 GPU budget:** **~140–255 Colab CUs** for the full 250M-token suite (100M G8 + 100M K–5 control + 50M Seed 2 + all evals)—**$0 additional cash**, leaving >500 CUs untouched.

### Step 2.1: Synthetic Grade 8 Algebra Generator & Three Disjoint Splits (3–4 hrs local)
- [ ] Build `scripts/generate_algebra_splits.py` generating exact-answer linear equations across a **3-rung symbolic curriculum ladder** (designed to avoid both the 0/176 symbolic dead zone and K–5 relative-rate word-problem shortcuts):
  - **Rung 1 (Bridge):** 1-step & 2-step equations (`ax + b = c`, `c = b + ax`) with integer/simple fractional solutions.
  - **Rung 2 (Target):** Variables on both sides (`ax + b = cx + d`).
  - **Rung 3 (Target):** Distribution + variables on both sides (`a(x + b) = cx + d`, `a(x + b) = c(x + d)`).
- [ ] Independently verify every gold answer by exact substitution via `fractions.Fraction`; verify zero verbatim answer leaks in prompts.
- [ ] Create three strictly disjoint splits with `template_family_id` tags and deduplication checks (keep MathCAMPS completely out of training):
  - `data/phase2/train_pool.jsonl` (symbolic Rungs 1–3)
  - `data/phase2/dev_split.jsonl` (for difficulty banding, pilot, and ablations)
  - `data/phase2/sealed_transfer_test.jsonl` (**~100 items**, frozen before training: held-out symbolic structures + independently written Grade 8 algebra word problems that cannot be solved via simple `gap ÷ rate` shortcuts).
- [ ] Build `data/phase2/k5_control_train.jsonl` (K–5 arithmetic/word-problem pool for the compute-matched RL control arm) and `data/phase2/grade5_retention.jsonl` (Grade 5 MathCAMPS retention slice).

### Step 2.2: Binary Verifier & 1.3B Difficulty-Banding Diagnostic (2–3 hrs)
- [ ] Wrap `scripts/grader.py` into a deterministic binary reward function (`1.0` for exact verified final `Answer:`, `0.0` otherwise; answer key never enters prompt).
- [ ] Run a 16-sample-per-item diagnostic on `littlelearner/littlelearner-1.3b-chatty` across Rungs 1–3 of `dev_split.jsonl` (Colab L4/A100, ~5 min) to confirm which rung yields **1–15/16 mixed-reward groups**.
- [ ] Lock the segmented re-banding rule in `protocol.md` (every 150–300 GRPO steps, re-filter active pool to items the current policy solves 1–15/16 times, matching Paper Appendix C.4).

### Step 2.3: TRL GRPO + vLLM Pipeline & Resume Smoke Test (3–5 hrs)
- [ ] Build `scripts/train_grpo.py` using [TRL `GRPOTrainer`](https://huggingface.co/docs/trl/grpo_trainer) with vLLM-backed rollouts (`--model littlelearner/littlelearner-1.3b-chatty`, raw `{question}` prompt, `max_new_tokens=512`).
- [ ] Log per checkpoint to Drive JSONL/CSV: `seed`, **cumulative generated completion tokens** (summed across actual completion lengths, tracked separately from TRL's `num_tokens`), total processed tokens, unique/repeated prompts, update count, wall time, Colab CUs, reward rate, fraction of zero-variance groups, truncation rate, and checkpoint path.
- [ ] Run a 20-update smoke test on Colab verifying: (a) weights change, (b) reward grader fires cleanly, (c) checkpoints save to Google Drive every ~50 steps, and (d) stopping and resuming from Drive reproduces state cleanly.

### Step 2.4: Diagnostic Pilot (1M–2M Tokens) & Mini-Ablations (2–3 hrs active + ~1 hr A100)
- [ ] Run a 1M–2M completion-token pilot on `littlelearner-1.3b-chatty`; measure exact end-to-end `completion_tok/s` and `CUs / 1M tokens`.
- [ ] Run two short dev-split ablations (~2M tokens each):
  1. **Rollout temperature 1.0 vs. 2.0** (testing the paper's "bounded-corpus unlock temperature" from [`littlelearner-5b-grpo-math-expert`](https://huggingface.co/littlelearner/littlelearner-5b-grpo-math-expert)).
  2. **Full-parameter GRPO vs. high-rank LoRA (`r=64`, all linear layers)** on 1.3B so you know whether LoRA bottlenecks transfer before Phase 3.
- [ ] Freeze the winning recipe in `protocol.md`.

### Step 2.5: Full 1.3B Dose-Response Curve & Controls (3–5 hrs active + ~25–45 hrs A100)
- [ ] Save **1.3B zero-dose** baseline predictions on `sealed_transfer_test.jsonl`, MathCAMPS Grade 8, and `grade5_retention.jsonl`.
- [ ] Run one continuous **1.3B Grade 8 RLVR dose curve** (full-parameter GRPO, Drive checkpointing across 24-hr Colab boundaries), saving checkpoints at **5M, 20M, 50M, and 100M** generated completion tokens.
- [ ] Run the **compute-matched 1.3B K–5 control arm** from identical `littlelearner-1.3b-chatty` weights/config on `k5_control_train.jsonl`, matched on cumulative generated completion tokens.
- [ ] Run a **second random seed** on the Grade 8 arm (at least through 20M–50M tokens).

### Step 2.6: Paired `pass@1` vs. `pass@64` Evaluation & Phase 2 Report (3–4 hrs local + ~20 min GPU)
- [ ] Evaluate all 7 saved checkpoints at **`pass@1` and `pass@64`** on `sealed_transfer_test.jsonl` (~100 items), plus MathCAMPS Grade 8 and Grade 5 retention.
- [ ] Write `analysis/analyze_phase2.py`: paired deltas (Grade 8 arm vs. zero-dose and vs. K–5 control), family-level bootstrap 95% CIs, qualitative trace comparison (checking for genuine symbolic algebra vs. arithmetic shortcuts!), and dose-response plots.
- [ ] Write `report/phase2_rlvr_report.md` using pre-committed interpretation rules: `pass@1` up + `pass@64` flat = probability sharpening; gains at both budgets on held-out symbolic/word tasks = bounded transfer; null result = bounded by model/task/verifier/curriculum/dose ([Yue et al.](https://arxiv.org/abs/2504.13837); [ProRL](https://arxiv.org/abs/2505.24864)).

---

## 4. Phase 3: Targeted 5B Confirmation Run & Final Portfolio Release *(Placed Past December 11, 2026)*

**Goal:** Test whether the Phase 2 1.3B dose-response curve replicates on the headline 5B model ([`littlelearner/littlelearner-5b-chatty`](https://huggingface.co/littlelearner/littlelearner-5b-chatty)) using the single winning Phase 2 recipe, then publish the complete portfolio repository.

**Estimated Effort & Budget:** **10–15 hours** active work + **~15–30 hours** A100 GPU runtime; covered by remaining Colab CUs or optional Runpod A100 80GB (~$150–$180) / 1 month Google AI Ultra ($99.99) well inside the $500 cap.

### Step 3.1: Platform Choice & 5B Throughput Benchmark (2–3 hrs)
- [ ] Choose between remaining Colab CUs vs. a single Runpod A100 80GB pod with persistent network volume based on Phase 2 measured throughput.
- [ ] Run a 10-minute benchmark of **5B high-rank LoRA (`r=64`, all linear layers) + vLLM GRPO** to verify VRAM headroom and exact `completion_tok/s` before committing spend.

### Step 3.2: 5B Zero-Dose & Confirmation Dose Curve (3–5 hrs active + ~15–30 hrs GPU)
- [ ] Save **5B zero-dose** baseline predictions (`pass@1` and `pass@64`) on `sealed_transfer_test.jsonl`, MathCAMPS Grade 8, and `grade5_retention.jsonl`.
- [ ] Run one continuous **5B Grade 8 confirmation arm** from `littlelearner-5b-chatty` using the frozen Phase 2 recipe, saving checkpoints at **5M, 20M, and 50M** generated completion tokens (plus optional matched 5B K–5 control if budget allows and 5B shows a positive slope).

### Step 3.3: Cross-Scale Synthesis (1.3B vs. 5B) & Final Public Release (5–7 hrs)
- [ ] Evaluate all 5B checkpoints at `pass@1` and `pass@64` on the exact same frozen test sets and plot 1.3B vs. 5B dose-response curves side by side.
- [ ] Document explicit limitations (5B LoRA vs. 1.3B full-parameter, single-skill scope, finite `pass@64`, independent extension from `chatty`).
- [ ] Finalize GitHub repo (`README.md`, pinned configs, license attributions per Paper Appendix E Table 8, reproducible scripts, charts, and combined report) and verify license terms before uploading any adapters or synthetic splits to Hugging Face.
