# Phase 2 Report: Can Direct RLVR Push a K–5-Filtered 1.3B Model Past Its Pretraining Boundary?

**Author:** Divyam Sharma  
**Date:** December 10, 2026  
**Repository:** `https://github.com/divyxyy/littlelearner-rl-audit`  
**Pre-Registered Protocol:** [`protocol.md`](../protocol.md) · **Phase 1 Audit:** [`phase1_audit_memo.md`](phase1_audit_memo.md) · **Analysis Pipeline:** [`analysis/analyze_phase2.py`](../analysis/analyze_phase2.py)

---

## 1. Executive Summary & Pre-Committed Verdict

**Verdict (per `protocol.md` §2.6): Strong In-Distribution Sharpening; Zero Held-Out Grade 8 Capability Transfer Above Dose-Matched Control (`0 / 100` Trace-Verified Sealed Solutions at 100M Tokens).**

Starting from `littlelearner/littlelearner-1.3b-chatty` (1.3B parameters, pretrained strictly on the 88B-token K–5 *LittleCurriculum* corpus, [Li et al., 2026](https://arxiv.org/abs/2608.13545)), we ran **100,005,326 generated completion tokens** (`10,980` optimizer steps) of segmented high-rank LoRA (`r = 64`) GRPO with periodic Appendix C.4 difficulty re-banding and periodic KL reference resets on 4,500 synthetic Grade 8 linear equations (`g8_seed1`), alongside a **50,000,315-token** (`5,666`-step) identical control arm trained strictly on 4,500 synthetic Grades 2–5 arithmetic items (`k5_control`).

1. **Positive control proves the RLVR pipeline transfers to held-out benchmarks when tasks lie inside pretraining support:** Trained *only* on synthetic K–5 templates (MathCAMPS excluded), **`k5_50M`** improved held-out **MathCAMPS Grade 5 (`n = 678`)** by **`+5.90 percentage points`** (`40.71% → 46.61%` strict `pass@64`, standard-clustered 95% CI **`[+2.3, +11.0]`**, item CI **`[+3.1, +8.6]`**; greedy `14.16% → 15.19%`), led by in-support fraction standards `5.NF.B.4` (`+21.5pp`: `63.3% → 84.8%`) and `5.NF.A.2` (`+10.0pp`: `26.0% → 36.0%`).
2. **Grade 8 RL drove large in-distribution training gains (`3.5×–12.0×`) but remained trapped inside the pretraining support wall:** On `train_pool.jsonl` (`0M → 100M`), sampled `pass@1` rose from `12.0% → 58.8%` (`4.9×`, `+46.8pp`, `99` saturated `16/16`) on `r1_onestep_addsub`, `12.2% → 43.1%` (`3.5×`, `75` saturated) on `r1_onestep_mul`, and `12.0×` on both two-step families (`0.9% → 10.8%`, `0.7% → 8.4%`), while parse failures collapsed (`9.3% → 1.6%`). Yet **`33.9%–53.8%` of one-step items**, **`86.9%` of Rung 2**, and **`91.2%` of Rung 3** remained `0/16` dead at 100M. Although positive integers are only **`32.7%`** of `train_pool.jsonl`, they comprised **`82.6%`** of the `0M` active band and still **`79.2%`** at `100M`—with **`0 / 844` (`0.0%`)** negative-fraction items active at `100M`.
3. **Zero held-out Grade 8 transfer above the algebra-free control at every matched dose—and even at 100M tokens:** On the frozen `sealed_transfer_test.jsonl` (`n = 60` unseen Grade 8 symbolic structures, strict-scalar grading), matched **`5M`** (`10.0%` vs. `10.0%`) and **`20M`** (`11.7%` vs. `11.7%`) tied identically, matched **`50M`** favored the **arithmetic control** (`8.3%` vs. `11.7%`, Δ = **`-3.33pp`**, family-clustered 95% CI **`[-6.7, +0.0]`**), and **`g8_s1_100M`** (`0.0%` greedy, `11.7%` `pass@64`) merely tied `k5_50M` (`0.0%` greedy, `11.7%` `pass@64`) while trailing `k5_50M` on combined `sealed_transfer` (`17.0%` vs. `19.0%`).
4. **Trace audit confirms `0 / 100` valid Grade 8 derivations at 100M tokens:** Direct manual inspection of all **65** strict `pass@64` passing traces across `zero_dose` (`13`), `g8_s1_50M` (`16`), `g8_s1_100M` (`17`), and `k5_50M` (`19`) found **`0 / 23` valid symbolic algebraic derivations** and **`0 / 42` valid word-problem equation setups**. Every strict `pass@64` hit on `sealed_transfer` resulted from algebra-shaped or arithmetic nonsense landing on a small integer (or `1/2`) across 64 draws, amplified by sharply lower parse-failure rates (`39.9% → 24.6%` in `g8_s1_100M`, `39.9% → 34.1%` in `k5_50M`), consistent with [Shao et al. (2025)](https://arxiv.org/abs/2506.10947).

![In-Distribution Training Surge vs. Held-Out Transfer](fig3_phase2_in_dist_vs_heldout.png)

---

## 2. Experimental Design, Frozen Splits, & Pre-Evaluation Audit Disclosures

### 2.1 Model, Intervention, & Verified TRL `1.19.0` Mechanics
- **Base checkpoint:** `littlelearner/littlelearner-1.3b-chatty` (`Qwen3ForCausalLM`, commit SHA `b49234e7812a`, `bfloat16`), raw `{question}` chat prompting (no `"Answer:"` suffix).
- **Intervention:** **Segmented high-rank LoRA (`r = 64`, `α = 128`, all 7 linear layers, `fp32` trainable adapters) GRPO at matched tracked completion-token doses** (`lr = 1e-5` constant, `β = 0.04`, `G = 16`, `T = 1.0`, `top_p = 0.95`, `top_k = 512`, `max_len = 512`, `64` completions / `4` prompts per optimizer step; locked via Step 2.4 dev-split ablations in [`protocol.md`](../protocol.md#L126-L148)).
- **Confirmed TRL `1.19.0` cross-cycle semantics (`scripts/run_phase2_arm.py` + `trl/trainer/grpo_trainer.py`):** At each re-band boundary (`0M, 5M, 10M, 20M, ..., 90M`), the new segment (a) carries forward the prior cycle's LoRA adapter (`--init-lora-adapter`), (b) resets AdamW optimizer state, and (c) passes `peft_config=None` to `GRPOTrainer`, copying the cycle-start adapter into `ref_model` (acting as a periodic KL reference reset similar to [ProRL, Liu et al. 2025](https://arxiv.org/abs/2505.24864)). Completion tokens are tracked estimates obtained by re-encoding decoded rollout text (`CompletionTokenTracker`).
- **Hardware & telemetry totals:**

| Arm | GPU (`bfloat16`) | Cycles | Optimizer Steps | Final Tracked Comp Tokens | Cumulative Train Wall Time | Est. Train CUs | Saved Milestones |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **`g8_seed1`** | NVIDIA A100-SXM4-40GB | `0–10` (11) | `10,980` | `100,005,326` | `21.52 hrs` | `215.2` | `5M, 20M, 50M, 100M` |
| **`k5_control`** | NVIDIA L4-24GB | `0–5` (6) | `5,666` | `50,000,315` | `27.12 hrs` | `74.0` | `5M, 20M, 50M` |

### 2.2 Frozen Disjoint Splits (MathCAMPS Excluded From All Training)
All five Phase 2 JSONLs were frozen and SHA-256 verified before any GPU training ([`protocol.md`](../protocol.md#L108-L113)):
- `data/phase2/train_pool.jsonl` (`4,500` symbolic linear equations: `1,500` each across Rung 1 1-/2-step, Rung 2 variables on both sides, Rung 3 distributive).
- `data/phase2/k5_control_train.jsonl` (`4,500` synthetic Grades 2–5 arithmetic/word-problem items across 6 families).
- `data/phase2/dev_split.jsonl` (`180` items used exclusively for Step 2.4 hyperparameter selection).
- `data/phase2/sealed_transfer_test.jsonl` (`100` untouched held-out items: `60` symbolic equations across 6 unseen structures + `40` independently authored multi-step Grade 8 word problems).
- `data/phase2/grade5_retention.jsonl` (`678` Grade 5 MathCAMPS items) + `mathcamps_g8` (`100` Grade 8 `8.EE.C.7` MathCAMPS items).

### 2.3 Pre-Step-2.6 Verifier Audit & Dual Lenient/Strict-Scalar Grading
Before evaluating any trained milestone, an independent audit of the `zero_dose` cache caught a fallback bug in `scripts/grader.py` (`strict_scalar=False`, which also supplied Step 2.5 training rewards): `_NUM_TOKEN_RE.findall(raw_line)` extracted a lone number from unsolved symbolic payloads (`Answer: 4k`, `Answer: -6y`). We preserved the original lenient grader verbatim alongside a new **`strict_scalar=True` primary capability grader** (`scripts/eval_phase2_suite.py`, `--require-strict-sampled`, backing up legacy `zero_dose` caches to `.legacy_backup.jsonl` and logging all 64 `sample_extracted_raws`).

Across all 8 checkpoints, **`lenient_only` hits remained rare** (`1–3` flipped items on `sealed_transfer`, `0–1` on `mathcamps_g8`, `1–5` on `grade5_retention`), with specific payloads such as `-2k`, `-6m`, `(-15n)`, `0n`, `1n`, `1/2m`, and `21(x) inches`. Thus, **RL did not collapse into runaway verifier-loophole exploitation**; rather, dual grading cleanly stripped out `1–3` spurious baseline/endpoint hits (dropping `g8_s1_100M` sealed symbolic `pass@64` from `15.0%` lenient to `11.7%` strict and `zero_dose` from `10.0%` lenient to `6.7%` strict—matching the `{1..64}` guessing floor).

---

## 3. Training-Pool Trajectories (`0M → 100M`) & The Pretraining Support Wall

### 3.1 `g8_seed1` Complete Training-Pool Trajectory (`reband_cycle_0..11`, `n = 16`, `T = 1.0`)

| Cycle (Tokens) | Active Band (`1–15/16`) | `r1_onestep_addsub` (`p@1`) | `r1_onestep_mul` (`p@1`) | `r1_twostep_left` (`p@1`) | `r1_twostep_right` (`p@1`) | Rung 2 (`p@1`) | Rung 3 (`p@1`) | Rung 1 `16/16` Sat | R1 PF% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c00` (`0M`) | `557` (`12.4%`) | `12.0%` | `12.2%` | `0.9%` | `0.7%` | `0.8%` | `0.5%` | `1` | `10.1%` |
| `c01` (`5M`) | `575` (`12.8%`) | `13.8%` | `14.0%` | `0.7%` | `0.8%` | `0.9%` | `0.5%` | `0` | `9.8%` |
| `c02` (`10M`) | `562` (`12.5%`) | `14.7%` | `15.1%` | `0.8%` | `0.7%` | `0.8%` | `0.6%` | `1` | `9.3%` |
| `c03` (`20M`) | `593` (`13.2%`) | `17.2%` | `17.1%` | `1.0%` | `0.9%` | `0.8%` | `0.6%` | `2` | `8.4%` |
| `c05` (`40M`) | `606` (`13.5%`) | `25.3%` | `24.5%` | `1.2%` | `0.8%` | `0.8%` | `0.6%` | `9` | `6.4%` |
| `c06` (`50M`) | `618` (`13.7%`) | `31.5%` | `29.2%` | `1.8%` | `1.2%` | `1.0%` | `0.7%` | `21` | `5.5%` |
| `c07` (`60M`) | `625` (`13.9%`) | `38.7%` | `34.0%` | `2.9%` | `1.5%` | `1.1%` | `0.7%` | `45` | `4.4%` |
| `c09` (`80M`) | `631` (`14.0%`) | `50.1%` | `39.9%` | `6.1%` | `4.3%` | `1.6%` | `0.7%` | `116` | `2.7%` |
| **`c11` (`100M`)** | **`581` (`12.9%`)** | **`58.8%`** | **`43.1%`** | **`10.8%`** | **`8.4%`** | **`2.6%`** | **`1.2%`** | **`203`** | **`1.6%`** |
| **Gain (`0M → 100M`)** | — | **`4.9×` (`+46.8pp`)** | **`3.5×` (`+30.9pp`)** | **`12.0×` (`+9.9pp`)** | **`12.0×` (`+7.7pp`)** | **`3.3×` (`+1.8pp`)** | **`2.4×` (`+0.7pp`)** | **`+202` sat** | **`-8.5pp`** |

### 3.2 Quantifying the Pretraining Support Wall (Solution Sign & Type)
Despite `203` Rung 1 training items reaching `16/16` mastery by `100M` (`99` add/sub, `75` mul, `29` two-step), **`33.9%`** of `r1_onestep_addsub`, **`53.8%`** of `r1_onestep_mul`, **`86.9%`** of Rung 2, and **`91.2%`** of Rung 3 stayed `0/16` dead. Solution-type decomposition explains why:

| Split / Active Band | `pos_int` | `neg_int` | `pos_fraction` | `neg_fraction` | `zero` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full `train_pool.jsonl` (`N = 4,500`)** | `1,470` (`32.7%`) | `1,316` (`29.2%`) | `853` (`19.0%`) | `844` (`18.8%`) | `17` (`0.4%`) |
| `g8_seed1` Active Band `c00` (`0M`, `n = 557`) | **`460` (`82.6%`)** | `81` (`14.5%`) | `10` (`1.8%`) | **`0` (`0.0%`)** | `6` (`1.1%`) |
| `g8_seed1` Active Band `c06` (`50M`, `n = 618`) | **`501` (`81.1%`)** | `93` (`15.0%`) | `17` (`2.8%`) | **`2` (`0.3%`)** | `5` (`0.8%`) |
| `g8_seed1` Active Band `c11` (`100M`, `n = 581`) | **`460` (`79.2%`)** | `96` (`16.5%`) | `20` (`3.4%`) | **`0` (`0.0%`)** | `5` (`0.9%`) |

Even after `100M` tokens and dynamic difficulty re-banding shifted compute onto harder items, **the active band remained ~80% positive integers**, and **`0 / 844` negative-fraction items** were active at `100M`. On the parallel **`k5_control`** pool (`0M → 40M`), the exact same support-wall dynamic appeared inside K–5: five in-support families surged (`k5_g4_fraction_addsub` `17.0% → 34.8%` `p@1` and `78.0% → 95.1%` `p@16` by `20M`), while the single low-support family (`k5_g5_decimal_ops`) remained `~88%` dead.

---

## 4. Frozen Held-Out Test-Suite Results (`Step 2.6`)

### 4.1 Complete 8-Checkpoint Dual-Graded Matrix (Strict-Scalar Primary Metric)

| Checkpoint | Sealed Symbolic (`n=60`) Strict `G@1` / `p@64` (Len `p@64`) | Sealed Word (`n=40`) Strict `G@1` / `p@64` | Sealed Overall (`n=100`) Strict `p@64` (`StrS-PF`, `LenOnly`) | MathCAMPS G8 (`n=100`) Strict `G@1` / `p@64` (`StrS-PF`) | Grade 5 Ret (`n=678`) Strict `G@1` / `p@64` (`StrS-PF`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`zero_dose` (`0M`)** | `0.0%` / `6.7%` (`10.0%`) | `0.0%` / `22.5%` | `13.0%` (`39.9%`, `3it`) | `1.0%` / `9.0%` (`15.3%`) | `14.2%` / `40.7%` (`20.4%`) |
| `g8_s1_5M` | `0.0%` / `10.0%` (`11.7%`) | `2.5%` / `25.0%` | `16.0%` (`38.3%`, `1it`) | `1.0%` / `8.0%` (`13.5%`) | `14.6%` / `41.2%` (`19.9%`) |
| `g8_s1_20M` | `1.7%` / `11.7%` (`13.3%`) | `0.0%` / `20.0%` | `15.0%` (`36.7%`, `1it`) | `0.0%` / `11.0%` (`13.4%`) | `13.9%` / `42.5%` (`19.0%`) |
| **`g8_s1_50M`** | `0.0%` / **`8.3%`** (`10.0%`) | `0.0%` / `27.5%` | `16.0%` (`32.2%`, `1it`) | `0.0%` / `8.0%` (`9.4%`) | `14.3%` / `40.9%` (`16.6%`) |
| **`g8_s1_100M`** | **`0.0%` / `11.7%`** (`15.0%`) | **`0.0%` / `25.0%`** | **`17.0%`** (`24.6%`, `3it`) | **`2.0%` / `14.0%`** (`4.1%`) | **`14.2%` / `42.0%`** (`11.1%`) |
| `k5_5M` | `0.0%` / `10.0%` (`11.7%`) | `0.0%` / `17.5%` | `13.0%` (`37.9%`, `1it`) | `0.0%` / `6.0%` (`12.3%`) | `14.0%` / `41.7%` (`16.9%`) |
| `k5_20M` | `1.7%` / `11.7%` (`13.3%`) | `0.0%` / `20.0%` | `15.0%` (`35.2%`, `1it`) | `1.0%` / `12.0%` (`11.0%`) | `14.6%` / `42.2%` (`12.5%`) |
| **`k5_50M`** | **`0.0%` / `11.7%`** (`13.3%`) | **`0.0%` / `30.0%`** | **`19.0%`** (`34.1%`, `1it`) | **`2.0%` / `9.0%`** (`9.4%`) | **`15.2%` / `46.6%`** (`6.6%`) |
| *Fixed `{1..64}` baseline* | — / `6.7%` (`4/60`) | — / `82.5%` (`33/40`) | `37.0%` (`37/100`) | — | — |

### 4.2 Pre-Committed Paired Comparisons & 95% Bootstrap Confidence Intervals (`B = 10,000`)

| Paired Comparison (Strict `pass@64`) | Sealed Symbolic (`n=60`) Δ [fam-clust CI] / [item CI] | Sealed Word (`n=40`) Δ [fam-clust CI] | MathCAMPS G8 (`n=100`) Δ [within-tmpl item CI] | Grade 5 Ret (`n=678`) Δ [std-clust CI] / [item CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Matched `5M`** (`g8_5M − k5_5M`) | `+0.00pp` `[-8.3, +6.7]` / `[-6.7, +6.7]` | `+7.50pp` `[-2.5, +17.5]` | `+2.00pp` `[+0.0, +5.0]` | `-0.59pp` `[-2.1, +0.9]` / `[-2.8, +1.6]` |
| **Matched `20M`** (`g8_20M − k5_20M`) | **`+0.00pp`** `[-5.0, +5.0]` / `[-5.0, +5.0]` | `+0.00pp` `[-15.0, +12.5]` | `-1.00pp` `[-3.0, +0.0]` | `+0.29pp` `[-2.2, +2.0]` / `[-2.1, +2.6]` |
| **Matched `50M`** (`g8_50M − k5_50M`) | **`-3.33pp`** `[-6.7, +0.0]` / `[-11.7, +5.0]` | `-2.50pp` `[-15.0, +10.0]` | `-1.00pp` `[-5.0, +2.0]` | **`-5.75pp`** **`[-11.5, -1.7]`** / `[-8.4, -3.1]` |
| **`g8_100M` vs. `0M`** *(within-arm)* | `+5.00pp` `[+0.0, +11.7]` / `[-1.7, +13.3]` | `+2.50pp` `[-10.0, +15.0]` | `+5.00pp` `[+0.0, +10.0]` | `+1.33pp` `[+0.0, +2.4]` / `[-1.0, +3.7]` |
| **`k5_50M` vs. `0M`** *(positive control)* | **`+5.00pp`** `[+1.7, +8.3]` / `[-1.7, +11.7]` | `+7.50pp` `[-2.5, +17.5]` | `+0.00pp` `[-5.0, +5.0]` | **`+5.90pp`** **`[+2.3, +11.0]`** / `[+3.1, +8.6]` |

**Key statistical takeaways:**
1. **Cross-benchmark transfer inside pretraining support is statistically confirmed:** `k5_50M` lifted held-out MathCAMPS Grade 5 by **`+5.90pp`** (95% CI `[+2.3, +11.0]` standard-clustered, `[+3.1, +8.6]` item-level) — specifically **`5.NF.B.4` (`+21.5pp`, `63.3% → 84.8%`)**, **`5.NF.A.2` (`+10.0pp`, `26.0% → 36.0%`)**, and **`5.OA.A.1` (`+5.0pp`, `59.0% → 64.0%`)**.
2. **Zero marginal advantage for Algebra RL on Grade 8:** At matched `5M`, `20M`, and `50M`, Algebra RL never beat the arithmetic control on sealed symbolic equations (`0.0pp`, `0.0pp`, `-3.33pp`). Even at `100M` (`2×` control tokens), `g8_s1_100M`'s `+5.00pp` lift vs. `0M` on sealed symbolic (`6.7% → 11.7%`) is **identical** to `k5_50M`'s `+5.00pp` lift (`6.7% → 11.7%`), and its `+5.00pp` uptick on `mathcamps_g8` (`9.0% → 14.0%`, `within-tmpl CI [+0.0, +10.0]`) occurs exclusively on the uniform Grade-7 two-step `C = B + Ax` template flagged in Phase 1 while parse failures fell from `15.3% → 4.1%`.

### 4.3 Disaggregated 6 Unseen Symbolic Families & Answer-Type Breakdown (`n = 60`)

| Unseen Symbolic Family (`n = 10` each) | `0M` | `g8_20M` | `g8_50M` | **`g8_100M`** | `k5_20M` | **`k5_50M`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sym:sealed_sym_both_combine_frac` | `20.0%` | `30.0%` | `20.0%` | `30.0%` | `20.0%` | `20.0%` |
| `sym:sealed_sym_cross_multiply` | `0.0%` | `0.0%` | `0.0%` | **`0.0%`** | `0.0%` | `0.0%` |
| `sym:sealed_sym_decimal_dist` | `0.0%` | `0.0%` | `0.0%` | **`0.0%`** | `0.0%` | `0.0%` |
| `sym:sealed_sym_frac_dist` | `0.0%` | `10.0%` | `0.0%` | **`0.0%`** | `10.0%` | `10.0%` |
| `sym:sealed_sym_neg_dist_extra` | `10.0%` | `10.0%` | `10.0%` | `10.0%` | `10.0%` | `20.0%` |
| `sym:sealed_sym_nested_parens` | `10.0%` | `20.0%` | `20.0%` | `30.0%` | `30.0%` | `20.0%` |

By exact gold-answer type across the 60 unseen symbolic items: **`0 / 26` (`0.0%`)** negative-fraction equations were solved by **any** checkpoint (`0M, 50M, 100M, k5_50M`), only **`1 / 22` (`4.55%`)** positive-fraction equations passed (identically in `g8_50M`, `g8_100M`, and `k5_50M`), and `6` of `g8_s1_100M`'s `7` passes came from small-integer (`-6, -2, -1, 0, 1, 4`) solutions.

![Matched-Dose Marginal Effects and Disaggregated Symbolic Families](fig4_phase2_matched_deltas_and_families.png)

---

## 5. Qualitative Trace Audit (`protocol.md` §2.6)

Per [`protocol.md`](../protocol.md#L183-L186), we exported (`report/phase2_analysis/trace_audit_packet.md`) and manually inspected **100%** of strict greedy and earliest strict `pass@64` passing traces on `sealed_transfer` across `zero_dose`, `g8_s1_50M`, `g8_s1_100M`, and `k5_50M` (`65` traces total):

| Checkpoint | Sealed Symbolic (`n = 60`) Raw Strict `p@64` → **Trace-Verified Valid** | Sealed Word Problems (`n = 40`) Raw Strict `p@64` → **Trace-Verified Equation Modeling** | Combined Sealed (`n = 100`) **Trace-Verified** |
| :--- | :---: | :---: | :---: |
| `zero_dose` | `4 / 60` (`6.7%`) → **`0 / 60` (`0.0%`)** | `9 / 40` (`22.5%`) → **`0 / 40` (`0.0%`)** | **`0 / 100` (`0.0%`)** |
| `g8_s1_50M` | `5 / 60` (`8.3%`) → **`0 / 60` (`0.0%`)** | `11 / 40` (`27.5%`) → **`0 / 40` (`0.0%`)** | **`0 / 100` (`0.0%`)** |
| **`g8_s1_100M`** | **`7 / 60` (`11.7%`) → `0 / 60` (`0.0%`)** | **`10 / 40` (`25.0%`) → `0 / 40` (`0.0%`)** | **`0 / 100` (`0.0%`)** |
| **`k5_50M`** | **`7 / 60` (`11.7%`) → `0 / 60` (`0.0%`)** | **`12 / 40` (`30.0%`) → `0 / 40` (`0.0%`)** | **`0 / 100` (`0.0%`)** |

**Representative verbatim excerpts from `g8_s1_100M` (all credited as strict `pass@64` hits):**
- `sealed_sym_36` (`20 - (5n - 3(3n - 3)) = 5(n + 2)`, gold `1`, `16/64`): *"First, let's put '5n' and 'n + 2' together. We know that 'n + 2' means we take away 2. So, 5n + 2 = 5(n)..."* — syntactic algebra-shaped nonsense landing on `1`.
- `sealed_sym_59` (`(-4n)/6 - 17 = (4n)/2 - 17`, gold `0`, `2/64`): *"(4n) divided by (6 - 17) equals 0. So, the equation becomes (4n - 17)/6 = N."* — invalid operation landing on `0`.
- `sealed_wp_23` (complementary angles `4(x - 3)` and `x + 7` summing to `90`, gold `19`, `1/64` — closest attempt in the audit): misreads the second angle as `4(x + 7)`, mis-simplifies `4(x - 3) + 4(x + 7)` to `4x + 11 = 90` → `4x = 79`, and truncates `79 ÷ 4` to `19`.

**Audit takeaway:** Even strict-scalar `pass@64` (`11.7%` symbolic, `25.0%` word problems) overstates true algebraic competence; inspecting reasoning traces reveals **`0 / 100` genuinely solved unseen Grade 8 items** after 100M RL tokens.

---

## 6. Protocol Deviations, Limitations, & Scope

1. **Formal Protocol Deviation (`g8_seed2`):** [`protocol.md`](../protocol.md#L164) pre-registered a second Grade 8 random seed (`g8_seed2`, `20M–50M`). As of this report, `g8_seed2` has been deferred pending final compute allocation; all Phase 2 Grade 8 results reflect a single seed (`g8_seed1`, `base_seed = 42`). Given the complete null transfer across all four doses (`5M, 20M, 50M, 100M`) and `0/100` trace-verified solutions, single-seed variance is disclosed explicitly rather than assumed away.
2. **Hardware difference across arms:** `g8_seed1` trained on Colab A100-40GB (`bfloat16`) and `k5_control` trained on Colab L4-24GB (`bfloat16`) with identical hyperparameters, batch size (`16 × 4`), and seed schedule.
3. **Bounded inference scope:** Results strictly bound **1.3B parameters + high-rank LoRA (`r = 64`) + outcome-only binary segmented GRPO + unmodified Rungs 1–3 pool (Option B)**. They do not test Grade 6 signed-number curriculum bridging (Option A), supervised fine-tuning / distillation, process reward models, or 5B scale (Phase 3).

---

## 7. Reproducibility

```bash
# Verify unit tests (39 tests covering grader, splits, verifier, evaluator, and bootstrap CIs)
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=scripts .venv/bin/pytest scripts/ -v

# Re-run full Phase 2 statistical analysis, trace export, and 300 DPI figures from runs/phase2/
MPLCONFIGDIR=/tmp/mpl .venv/bin/python analysis/analyze_phase2.py
```
