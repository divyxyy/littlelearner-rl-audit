# Does Reinforcement Learning Post-Training Create New Abilities in Open-Weight Models, or Only Refine Existing Ones?

**Open-Weight AI Capability and Benchmark Audit (LittleLearner)** · Divyam Sharma · Independent Research, Nov.–Dec. 2026

> **Full Reports & Audit Trail:** [Phase 2 Full Statistical & Trace-Audit Report](report/phase2_rlvr_report.md) · [Phase 1 Benchmark Audit Memo](report/phase1_audit_memo.md) · [Pre-Registered Protocol](protocol.md) · [Analysis Script](analysis/analyze_phase2.py)

---

Once a developer releases a model's weights, anyone can keep training it. Before releasing `gpt-oss`, OpenAI researchers tested one version of this risk: they fine-tuned the model to push its biology and cybersecurity capabilities as far as they could and measured how far it moved (Wallace et al., 2025). Researchers still disagree about whether reinforcement learning (RL) can give a model an ability it never had. Yue et al. (2025) find that RL helps a model reach answers it could already find with enough attempts, while Liu et al. (2025) find that prolonged RL uncovers strategies the base model could not reach.

I test this question on grade-school algebra, which stands in for an ability kept out of a model's pretraining data. A grader can check every algebra answer automatically, and in the model I use, the pretraining boundary is known exactly. **I find that 100M tokens of algebra RL sharpened familiar equations 3.5–12× but gave zero advantage on unseen Grade 8 equations over a control arm that never saw an equation—while the same RL pipeline produced a statistically significant `+5.9pp` held-out transfer gain inside pretraining support.**

---

## A Model with a Known Knowledge Boundary

Most models train on an uncharted slice of the internet, so no one can tell whether a skill that appears after RL is new or was latent all along. **LittleLearner** (Li et al., 2026) removes that uncertainty. Its authors trained it from scratch on *LittleCurriculum*, an 88-billion-token corpus drawn only from U.S. K–5 material, and released it alongside "unfiltered" twins trained on ordinary data. The corpus leaves out middle-school algebra, including signed-number equations, variables on both sides, and the distributive property. If the model reliably solves these Grade 8 structures after training, the skill came from post-training. The authors report that post-training helps the model apply what it knows but does not lift it past the K–5 level.

Zach's post on LittleLearner (`zach.be`) introduced me to the model and led me to ask whether an adversary with more compute could push it past that boundary. I stress-test the authors' finding with a larger, adversary-style RL budget and a dose-matched control arm.

## What Each Hypothesis Predicts

| | **Expansion:** RL creates new abilities | **Sharpening:** RL reweights existing abilities |
| :--- | :--- | :--- |
| **On familiar problem types** | Improves | Improves |
| **On unseen problem types, compared with a control** | Beats the control | Matches the control |

Both hypotheses predict gains on familiar problems, so training-set gains cannot tell them apart. The deciding evidence is how the trained model performs on unseen problem types compared with a control.

## Testing Algebra RL Against an Arithmetic Control

I trained `littlelearner-1.3b-chatty` (1.3B parameters, K–5-filtered) with GRPO through a high-rank LoRA adapter (`r = 64`) in segmented cycles. Between cycles, I re-sorted problems by difficulty (`1–15/16` active band) and reset the KL reference across cycles, an approach similar to the prolonged-RL design of Liu et al. (2025).

- **Algebra arm (`g8_seed1`):** Trained on 4,500 synthetic Grade 8 equations across three difficulty rungs for **100M generated completion tokens** (`10,980` steps), about twice the RL budget reported for LittleLearner.
- **Control arm (`k5_control`):** Identical setup trained on 4,500 synthetic Grades 2–5 arithmetic problems for **50M generated completion tokens** (`5,666` steps). Because it never sees an equation, it isolates what generic RL optimization and formatting do on their own (Shao et al., 2025) while testing whether the pipeline transfers on in-scope K–5 math.
- **Sealed test:** Before training, I froze and SHA-256 hashed a sealed test of **60 equations across six unseen Grade 8 structures** (plus 40 multi-step word problems), keeping MathCAMPS strictly out of all training data.
- **Two measures:** *First-try accuracy* (greedy `pass@1`) shows what the model does reliably; *within 64 tries* (`pass@64`, Yue et al.) shows whether it can reach a correct answer at all. Following Wallace et al. (2025), I judge the algebra arm by its marginal gain over the dose-matched control.

## Result: Sharpening Without Transfer

On familiar **training-pool problems** (`0M → 100M`, sampled `pass@1`), algebra RL produced large gains: one-step equations rose from **12% to 43–59%** (`3.5–4.9×`, `174` items mastered at `16/16`), and two-step equations improved **12-fold** (`0.7–0.9% → 8.4–10.8%`). Even so, **34–54%** of one-step items and **87–91%** of harder Rung 2/3 items stayed unsolved across all 16 attempts: although positive integers are only `32.7%` of the training pool, they made up `82.6%` of the `0M` active band and still `79.2%` at `100M`, with **`0 / 844` negative-fraction items** active at `100M`. The arithmetic control mirrored the same pattern inside K–5: five in-support families surged `10` to `18` points by `20M`, while low-support `decimal_ops` stayed `88%` dead.

On the **frozen held-out suites** (strict-scalar grading), algebra RL never beat the arithmetic control at any matched dose (`5M`, `20M`, or `50M`)—and even **100M tokens** (`2×` control compute) failed to surpass the 50M control on unseen Grade 8 equations. Meanwhile, the **50M arithmetic control transferred `+5.9pp` (`40.7% → 46.6%`, 95% CI `[+2.3, +11.0]`)** onto unseen MathCAMPS Grade 5 problems (`+21.5pp` on `5.NF.B.4`, `+10.0pp` on `5.NF.A.2`), proving the RL pipeline *does* produce real held-out transfer when the skill lies inside pretraining support.

![In-Distribution Sharpening vs. Held-Out Transfer](report/fig3_phase2_in_dist_vs_heldout.png)

| Frozen held-out test (strict-scalar grading) | Before RL (`0M`) | Algebra RL (`20M`) | Algebra RL (`50M`) | Algebra RL (`100M`) | Arithmetic ctrl (`20M`) | Arithmetic ctrl (`50M`) | Guessing `1` to `64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unseen Grade 8 equations (`n=60`), first try** | `0.0%` | `1.7%` | `0.0%` | **`0.0%`** | `1.7%` | **`0.0%`** | — |
| **Unseen Grade 8 equations (`n=60`), within 64 tries** | `6.7%` | `11.7%` | **`8.3%`** | **`11.7%`** | `11.7%` | **`11.7%`** | `6.7%` |
| **MathCAMPS Grade 8 (`n=100`), within 64 tries** | `9.0%` | `11.0%` | `8.0%` | `14.0%` | `12.0%` | `9.0%` | — |
| **Grade 5 retention (`n=678`), within 64 tries** | `40.7%` | `42.5%` | `40.9%` | `42.0%` | `42.2%` | **`46.6%`** | — |
| **Grade 5 retention (`n=678`), first try** | `14.2%` | `13.9%` | `14.3%` | `14.2%` | `14.6%` | **`15.2%`** | — |

*The last column shows the score a model would earn by answering every integer from 1 to 64 once across its 64 tries. Matched-dose paired deltas (`Algebra − Control`, strict `pass@64`, 10,000-draw bootstrap 95% CIs): at `20M`, `0.0pp [-5.0, +5.0]` on unseen symbolic G8; at `50M`, **`-3.3pp [-6.7, +0.0]`** on unseen symbolic G8 and **`-5.8pp [-11.5, -1.7]`** on Grade 5 retention (`k5_50M` outperforms).*

The `+5pp` lift within 64 tries on unseen Grade 8 equations (`6.7% → 11.7%`) appears identically in both `g8_s1_100M` and `k5_50M` and tracks a sharp drop in unreadable answers (`39.9% → 24.6%` parse failures on the sealed set). **Manual inspection of all 65 strict `pass@64` passing traces across `0M`, `50M`, `100M`, and `k5_50M` confirmed `0 / 23` valid symbolic derivations and `0 / 42` valid word-problem equation setups (`0 / 100` trace-verified Grade 8 solutions at 100M tokens).** On MathCAMPS Grade 8, `g8_s1_100M`'s `+5pp` uptick (`9.0% → 14.0%`, within-template item CI `[+0.0, +10.0]`) occurs solely on the uniform Grade-7 two-step template flagged in Phase 1.

## Auditing the Benchmark and the Grader

Before trusting any RL curve, I audited both the benchmark and the grader:

- **The benchmark overstated Grade 8 competence (Phase 1, 5B checkpoints):** Across 3,448 items (11,304 responses) on three public 5B LittleLearner models, every numeric "Grade 8" item in MathCAMPS followed one Grade 7 two-step template (`C = B + Ax`). On 20 clean Grade 8 algebra items, the unfiltered 5B model fell **30 points (45% → 15%)**, and both K–5 models solved `0/20`—echoing Mirzadeh et al. (2025) on GSM8K.
- **Final-answer grading hid shortcuts and a verifier loophole:** In Phase 1, the 5B chat model solved its only two Grade 8 word problems using Grade 5 rate arithmetic (`gap ÷ rate difference`) and solved `0/176` purely symbolic items. In Phase 2, a pre-evaluation baseline audit caught a lenient fallback that credited unsolved expressions (`Answer: 4k` as `4`). I built a strict-scalar grader before evaluating any trained checkpoint and scored every run under both graders; lenient-only hits stayed rare (`0–3` items), confirming training-set gains reflected real in-distribution sharpening rather than runaway verifier hacking.

## Limits

These results come from a single Grade 8 training seed (`g8_seed1`; second-seed replication pre-registered in [`protocol.md`](protocol.md#L164) is deferred and logged as a protocol deviation in the [Phase 2 report](report/phase2_rlvr_report.md)) on one 1.3B model (`LoRA r = 64`, outcome-only binary GRPO). They do not show that RL cannot expand capabilities in larger models, with bridging curricula or supervised fine-tuning, or in other domains.

## Implications for Capability Audits

Developers usually support capability claims with public benchmark scores or gains on training-like tasks. In this audit, both overstated what the model could do: a standard benchmark inflated Grade 8 accuracy by 30 points, and 3.5–12× training gains produced zero held-out improvement over a control that never saw algebra (`0/100` trace-verified sealed solutions). A reliable capability audit needs unseen problem structures, a compute-matched control, a strict verifier, and inspection of how the model reaches its answers.

---

## References

Li, Zeller, Prada-Corral, Wiedemer, Mayilvahanan, Cotterell & Brendel (2026), *LittleLearner: Language Models Under Pedagogically Controlled Knowledge Exposure* (`arXiv:2608.13545`) · Liu et al. (2025), *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models* (NeurIPS) · Mirzadeh et al. (2025), *GSM-Symbolic* (ICLR) · Shao et al. (2025), *Spurious Rewards: Rethinking Training Signals in RLVR* (ICML 2026, PMLR 306) · Wallace et al. (2025), *Estimating Worst-Case Frontier Risks of Open-Weight LLMs* (`arXiv:2508.03153`) · Yue et al. (2025), *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* (NeurIPS) · Zach (2026), "Papers I Like: LittleLearner, Unconventional AI," *zach.be*

---

## Repository Map & Reproducibility

- [`protocol.md`](protocol.md) — Pre-registered Phase 1 & Phase 2 protocol, SHA-256 dataset hashes, and audit disclosures.
- [`report/phase1_audit_memo.md`](report/phase1_audit_memo.md) — Phase 1 5B benchmark-validity audit (`fig1`, `fig2`, `error_audit_sample.csv`).
- [`report/phase2_rlvr_report.md`](report/phase2_rlvr_report.md) — Complete Phase 2 statistical report, matched-dose CIs, 6-family breakdown, solution-type wall, and trace audit (`fig3`, `fig4`).
- [`scripts/`](scripts/) — Exact/strict-scalar grader (`grader.py`), binary verifier (`reward_verifier.py`), frozen split generators (`generate_algebra_splits.py`, `sealed_word_problems.py`), segmented GRPO launcher (`train_grpo.py`, `reband_pool.py`, `run_phase2_arm.py`), and dual-graded suite evaluator (`eval_phase2_suite.py`).
- [`analysis/`](analysis/) — Reproducible Phase 1 and Phase 2 analysis pipelines (`analyze_phase1.py`, `analyze_phase2.py`).

```bash
# Run all 39 local CPU unit tests (grader, splits, verifier, evaluator, bootstrap CIs)
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=scripts .venv/bin/pytest scripts/ -v
```
