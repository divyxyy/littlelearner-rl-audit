# Phase 2 sealed word problem audit

**December 4, 2026** · Pre-freeze review of `sealed_wp_01` through `sealed_wp_40`

**Freeze recommendation.** Revise the set before using it as a measure of Grade 8 algebra transfer. All 40 stored answers follow from their intended equations, but `sealed_wp_20` assumes fractional production of discrete parts. Two questions also contain the literal gold string inside a price. The larger measurement issue is that the grader awards full credit for a scalar even when the response omits the equation, and several families have short arithmetic solutions.

The [dataset audit brief](../data/phase2/phase2_dataset_audit_brief.md) supplies the split design. The [review sheet](../data/phase2/sealed_word_problems_review.md) supplies the wording, equations, and keys. The audit checked those against the [saved evaluation rows](../data/phase2/sealed_transfer_test.jsonl) and the [authored source](../scripts/sealed_word_problems.py).

## Common Core alignment

`8.EE.C.7b` is the best fit for the intended algebra in the set. Twenty-nine prompts produce a one-variable equation with nonzero variable terms on both sides after expanding and collecting within each side. The other 11 (`21–30`, `39`) have a fixed total or target, with all variable terms initially on one side. Expression building, distribution, and collection give those 11 an `8.EE.C.7b` practice route, but their one-sided structure overlaps with Grade 7 work in `7.EE.A.1` and `7.EE.B.4a`. Every keyed equation has one solution. The set therefore covers one-solution practice and leaves the equation classification in `8.EE.C.7a` unassessed. [Common Core Grade 7](https://learning.ccsso.org/wp-content/uploads/2022/11/ADA-Compliant-Math-Standards.pdf#page=49) · [Common Core Grade 8](https://learning.ccsso.org/wp-content/uploads/2022/11/ADA-Compliant-Math-Standards.pdf#page=54)

The context can draw on other standards. For example, perimeter supplies the setup in `06–10`. The angle facts in `22–23` overlap with `7.G.B.5`, though both prompts supply the sum and ask for the parameter `x`. Item `21` likewise supplies the triangle angle sum, so it provides no evidence of the informal argument in `8.G.A.5`. Item `36` asks students to translate a verbally stated equation and has little contextual modeling demand. [Common Core geometry standards](https://learning.ccsso.org/wp-content/uploads/2022/11/ADA-Compliant-Math-Standards.pdf#page=50)

## MathCAMPS alignment

MathCAMPS maps problems to Common Core and checks whether a symbolic reconstruction from the wording yields the intended answer. This audit used an independent manual reconstruction and exact rational arithmetic. All 40 reconstructed roots matched the stored equation, key, and review sheet under the intended models. The domain check in `20` shows why agreement on the root alone is insufficient. These items are a custom extension targeting the same skill label. The local filtered MathCAMPS `8.EE.C.7` slice has 100 much shorter items, so a comparison across the two sets also changes the format and reading load. The existing disjointness test covers normalized exact matches against the local filtered manifest and tutor set. [MathCAMPS paper, §3.2 and Appendix C](https://arxiv.org/html/2407.00900) · [MathCAMPS repository](https://github.com/gpoesia/mathcamps) · [Split tests](../scripts/test_phase2_splits.py)

## LittleLearner alignment

Appendix C.2.1 applies three filters to MathCAMPS for high-pass@k evaluation. It requires at least 30 distinct gold answers for a standard, removes questions containing the verbatim gold string, and excludes `6.EE.B.7` because its MathCAMPS items duplicate elementary arithmetic. The Phase 2 word subset has 40 distinct exact answers under its single standard label and no `6.EE.B.7` items. Standalone questions, exact scalar grading, and the precise regex convention are project choices. [LittleLearner v3, Appendix C.2.1](https://arxiv.org/html/2608.13545v3#A3.SS2.SSS1)

- **Verbatim answer check.** The project’s standalone-token test finds zero hits. A literal substring check finds `01` (`10` in `$10.50`) and `02` (`20` in `$27.20` and `$6.20`). These are parts of prices. Report both counts, or adopt the literal check and apply the coefficient edits below before claiming zero matches. [Project leak check](../scripts/generate_algebra_splits.py#L83)
- **Answer concentration.** The 40 distinct answers include 33 integers, all between 8 and 60. A fixed list of guesses from 1 through 64 covers 33 of 40 keys (82.5%). That coverage is a diagnostic for interpreting high-pass@k results. It represents distinct guesses from a prescribed list, and model sampling may repeat answers. Report a question-independent guessing baseline or broaden the range of keys if pass@64 will support the transfer claim.
- **Reading load.** LittleLearner compares readability across its evaluation partitions. A simple whitespace count gives means of 48.8 for the 40 sealed word prompts, 15.1 for the 60 sealed symbolic prompts, 15.8 for the filtered MathCAMPS Grade 8 slice, and 28.6 for Grade 5 retention. Prompt length alone cannot establish readability parity. Keep results for word problems and symbolic equations visible when interpreting the combined score. [LittleLearner v3, Appendix C.2.1 and Table 5](https://arxiv.org/html/2608.13545v3#A3.SS2.SSS1)

## Item review

The table uses the suffix of each `sealed_wp_` ID. Each answer is exact. The context column records the critical domain check or a direct solution route where it matters.

| Item | Key | Context or arithmetic route | Disposition |
| --- | ---: | --- | --- |
| 01 | `10` | The discount scales both the setup fee and the monthly rate. The key occurs inside `$10.50`. | Revise for the literal filter. |
| 02 | `20` | The tax scales both the design fee and the unit price. The key occurs inside two prices. | Revise for the literal filter. |
| 03 | `24` | Compare the adjusted fees and adjusted per-guest prices. The count is a whole number. | Keep for rate-model practice. |
| 04 | `14` | Apply the discount once to the full bill. Compare the resulting fixed and per-print charges. | Keep for rate-model practice. |
| 05 | `27` | The private tutor’s fixed charge is zero. Compare the discounted fee against the per-session difference. | Keep for rate-model practice. |
| 06 | `8` | All lengths are positive. Each perimeter grows by a fixed amount per unit of `x`. | Keep. |
| 07 | `13` | The triangle’s sides are `29`, `38`, and `17`. They satisfy the triangle inequality. | Keep. |
| 08 | `17/2` | The pentagon and rectangle have positive sides and equal perimeters. | Keep. |
| 09 | `25/2` | Half the difference of the trapezoid’s bases is `9.5`, less than the leg length `15.5`. | Keep. |
| 10 | `11` | Compare half-perimeters. The common `x` term from both widths cancels. | Keep with the arithmetic route acknowledged. |
| 11 | `60` | The proof copies add `$6` to the fixed charge. The eight free brochures subtract `$2` from the other fixed charge at the solution. | Keep with the arithmetic route acknowledged. |
| 12 | `28` | Absorb the samples and free cupcakes into the delivery fees. Divide the resulting fee gap by the per-cupcake gap. | Keep with the arithmetic route acknowledged. |
| 13 | `33` | The adjusted fees are `$61` and `$127`. Each club shirt closes the `$66` gap by `$2`. | Keep with the arithmetic route acknowledged. |
| 14 | `22` | The configuration charge and trial credit change the fixed amounts. The result exceeds the four-hour credit. | Keep with the arithmetic route acknowledged. |
| 15 | `26` | The reserve-box charge and rebate change the fixed amounts. The price gap is `$2` per project box. | Keep with the arithmetic route acknowledged. |
| 16 | `18` | Double B’s starting balance and weekly addition, then compare with A. | Keep with the arithmetic route acknowledged. |
| 17 | `43` | Scale both library totals and include the 19-book offset before comparing monthly gains. | Keep with the arithmetic route acknowledged. |
| 18 | `17` | The scaled mileage gap starts at 34 miles and closes by 2 miles per day. | Keep with the arithmetic route acknowledged. |
| 19 | `15` | Both warehouses still have positive inventory. Scaling B’s daily shipments gives the relative rate. | Keep with the arithmetic route acknowledged. |
| 20 | `55/6` | The linear model gives `217.5` parts for A. Counting completed parts by rounding down yields scaled totals of `434` and `435`. | Revise to a continuous output and ask for an exact time. |
| 21 | `23` | The given sum is 180°. The angles are `82°`, `73°`, and `25°`. | Use for fixed-total practice. |
| 22 | `41/2` | The angle measures are `111°` and `69°`. The prompt supplies the relationship. | Use for fixed-total practice. |
| 23 | `19` | The measures are `64°` and `26°`. The prompt supplies the relationship. | Use for fixed-total practice. |
| 24 | `32` | The four angles are `111°`, `126°`, `50°`, and `73°`. | Use for fixed-total practice. |
| 25 | `21` | The pieces are `56`, `57`, and `35` inches under the stated no-waste assumption. | Use for fixed-total practice. |
| 26 | `46` | All student tickets would net `$678`. Each adult substitution adds `$6`, so `(954 − 678) ÷ 6 = 46`. | Use for fixed-total practice. |
| 27 | `132/5` | An all-40% baseline has 6.6 excess concentration-equivalent liters. Each liter swapped lowers that amount by 0.25. The intended model assumes a common concentration basis and additive volumes. | Clarify the concentration basis. |
| 28 | `40` | An all-small-box load weighs `335` pounds with the pallet. Each large-box swap adds `7` pounds. | Use for fixed-total practice. |
| 29 | `34` | Start with all answers wrong and include the bonus. Each correct answer raises the score by `5.5`. | Use for fixed-total practice. |
| 30 | `45` | An all-light batch costs `$788` with packaging. A dark-roast substitution adds `$4` per pound. | Use for fixed-total practice. |
| 31 | `29` | A loses 5 liters per minute while three times B gains 9. The `406`-liter comparison gap closes at `14` per minute. | Keep with the arithmetic route acknowledged. |
| 32 | `31` | The scaled apple gap closes by eight per minute, and both counts remain positive. | Keep with the arithmetic route acknowledged. |
| 33 | `180/11` | At equality both batteries are between 0% and 100%. The time has a repeating decimal expansion. | Ask for an exact time. |
| 34 | `535/26` | Both reservoirs have positive volumes at equality. The time has a repeating decimal expansion. | Ask for an exact time. |
| 35 | `12` | Compare B’s gain with the rate of decrease of half of A. Both balances remain positive. | Keep with the arithmetic route acknowledged. |
| 36 | `38` | The wording states the algebraic relationship directly. | Use for verbal equation translation. |
| 37 | `37` | The largest integer is two above the smallest. Twice the largest adds four to twice the smallest. The remaining difference is one copy of the smallest. | Keep with the arithmetic route acknowledged. |
| 38 | `25` | The age difference is 36 years. The nephew must be `36 − 3 = 33`, which is 25 years away. | Keep with the arithmetic route acknowledged. |
| 39 | `36` | Undo the net adjustment of `−2` and divide `216` cookies among six equal parts. | Use for fixed-total practice. |
| 40 | `50` | Both grant shares are positive. Their difference can be found by collecting the given expressions. | Keep. |

## Revisions before freezing

1. **Repair the prompts.** In `01`, use a `$21` fee and `$9.90` per month for Service B. In `02`, use a `$45` fee for Shop A and a `$36.60` fee plus `$6.00` per poster for Shop B. Both edits preserve the keys and remove the literal matches. In `20`, measure the two machines’ output in meters of cable, keeping the numeric quantities and hourly rates. In `27`, use 15%, 40%, and 29% sugar solutions by mass and measure quantities in kilograms. The key stays `26.4`, and mass balances directly. For `20`, `33`, and `34`, add “Give the exact time in hours, using a fraction if needed.”
2. **Match the transfer claim to the score.** Replace the zero-shortcut claim in both packet files and the corresponding dataset category. The arithmetic routes in `11–15`, `26–30`, and `31–35` demonstrate why changing the story can preserve the shortcut. The current [grader](../scripts/grader.py#L85) accepts a bare scalar on an `Answer:` line and rejects a correct value without the marker under default settings. If the study claims improved equation modeling, evaluate whether responses contain a valid equation that represents the quantities and relationship, alongside the existing exact-answer score. Grade equivalent equations and keep parse failures visible.
3. **Verify the approved revision.** Recheck each revised prompt against its keyed equation and domain, agree on the verbatim filter, and rerun the split and grader tests. Keep fixed-total and verbal-translation items identifiable in reporting so they can be distinguished from contextual comparisons of two variable expressions.

## Verification

The independent arithmetic and consistency checks matched all 40 prompts, equations, and keys across the source, review sheet, and saved rows. All 40 exact scalars round-tripped through the grader, and the three rounded repeating values returned `wrong_value`. A supplementary read-only pass confirmed 9,958 of 9,958 scalar round-trips across all five splits, including Grade 5 retention. The supplied pytest round-trip test itself covers the four non-retention splits. The generator would rewrite the source packet and was skipped. This review did not include model rollouts or a broader standards audit of the other splits.

```text
$ PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts .venv/bin/pytest -p no:cacheprovider scripts/test_grader.py scripts/test_phase2_splits.py -v
collected 13 items
============================== 13 passed in 1.00s ==============================
```
