"""
Phase 2 Synthetic Dataset Generator & LittleLearner-Standard Auditor (Step 2.1).

Generates five strictly disjoint, exact-Fraction-verified datasets under data/phase2/:
  1. train_pool.jsonl            (4,500 symbolic linear equations across Rungs 1-3)
  2. dev_split.jsonl             (180 symbolic linear equations across Rungs 1-3)
  3. sealed_transfer_test.jsonl  (100 items: 60 held-out symbolic structures +
                                  40 multi-step Grade 8 word problems)
  4. k5_control_train.jsonl      (4,500 synthetic K-5 arithmetic/word problems;
                                  keeps MathCAMPS 100% out of all training)
  5. grade5_retention.jsonl      (all 678 single-numeric Grade 5 MathCAMPS items)

Also exports data/phase2/sealed_word_problems_review.md for human tutor review
before freezing sealed_transfer_test.jsonl.

Usage:
    .venv/bin/python scripts/generate_algebra_splits.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from grader import parse_numeric  # noqa: E402
from sealed_word_problems import build_sealed_word_problems  # noqa: E402


# ---------------------------------------------------------------------------
# Formatting & LittleLearner Appendix C.2.1 Audit Utilities
# ---------------------------------------------------------------------------

def fmt_fraction(val: Fraction) -> str:
    """Format an exact Fraction as an integer string or reduced 'p/q' string."""
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def fmt_decimal_if_terminating(val: Fraction) -> str | None:
    """Return a clean decimal string if val has a terminating decimal expansion."""
    d = val.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d != 1:
        return None
    if val.denominator == 1:
        return str(val.numerator)
    sign = "-" if val < 0 else ""
    num = abs(val.numerator)
    den = val.denominator
    twos = 0
    tmp = den
    while tmp % 2 == 0:
        twos += 1
        tmp //= 2
    fives = 0
    while tmp % 5 == 0:
        fives += 1
        tmp //= 5
    k = max(twos, fives)
    scaled = num * (10**k) // den
    s = str(scaled).rjust(k + 1, "0")
    int_part = s[:-k]
    frac_part = s[-k:].rstrip("0")
    return f"{sign}{int_part}.{frac_part}" if frac_part else f"{sign}{int_part}"


def answer_in_question_verbatim(question: str, gold_val: Fraction) -> bool:
    """
    LittleLearner Appendix C.2.1 Filter 2 (strengthened):
    Check if the gold answer appears verbatim as a standalone token in the prompt
    in EITHER its canonical fraction form OR its terminating decimal form.
    """
    candidates = {fmt_fraction(gold_val)}
    dec = fmt_decimal_if_terminating(gold_val)
    if dec is not None:
        candidates.add(dec)
        if "." in dec and len(dec.split(".")[1]) == 1:
            candidates.add(dec + "0")
    q_str = str(question)
    for cand in candidates:
        pattern = r"(?<![\w.])" + re.escape(cand) + r"(?![\w.])"
        if re.search(pattern, q_str):
            return True
    return False


def answer_in_question_literal(question: str, gold_val: Fraction) -> bool:
    """
    Strict literal substring check: returns True if the canonical fraction string
    or terminating decimal string appears anywhere as a literal substring of question.
    """
    candidates = {fmt_fraction(gold_val)}
    dec = fmt_decimal_if_terminating(gold_val)
    if dec is not None:
        candidates.add(dec)
    q_str = str(question)
    return any(cand in q_str for cand in candidates)


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def fmt_coeff_var(a: int, var: str, leading: bool = True) -> str:
    if leading:
        if a == 1:
            return var
        if a == -1:
            return f"-{var}"
        return f"{a}{var}"
    if a == 1:
        return f"+ {var}"
    if a == -1:
        return f"- {var}"
    if a > 0:
        return f"+ {a}{var}"
    return f"- {abs(a)}{var}"


def fmt_const(c: int, leading: bool = False) -> str:
    if leading:
        return str(c)
    if c >= 0:
        return f"+ {c}"
    return f"- {abs(c)}"


def fmt_linear(a: int, b: int, var: str, reversed_order: bool = False) -> str:
    if b == 0:
        return fmt_coeff_var(a, var, leading=True)
    if reversed_order:
        return f"{fmt_const(b, leading=True)} {fmt_coeff_var(a, var, leading=False)}"
    return f"{fmt_coeff_var(a, var, leading=True)} {fmt_const(b, leading=False)}"


def fmt_paren_term(k: int, inner: str, leading: bool = True) -> str:
    if leading:
        if k == 1:
            return f"({inner})"
        if k == -1:
            return f"-({inner})"
        return f"{k}({inner})"
    if k == 1:
        return f"+ ({inner})"
    if k == -1:
        return f"- ({inner})"
    if k > 0:
        return f"+ {k}({inner})"
    return f"- {abs(k)}({inner})"


def verify_linear_solution(
    lhs_fn: Callable[[Fraction], Fraction],
    rhs_fn: Callable[[Fraction], Fraction],
    x_gold: Fraction,
) -> None:
    """Independently verify x_gold is the UNIQUE solution to lhs(x) = rhs(x)."""
    lhs_at = lhs_fn(x_gold)
    rhs_at = rhs_fn(x_gold)
    if lhs_at != rhs_at:
        raise AssertionError(
            f"Substitution check failed: LHS({x_gold})={lhs_at} != RHS({x_gold})={rhs_at}"
        )
    if lhs_fn(x_gold + 1) == rhs_fn(x_gold + 1):
        raise AssertionError(f"Degenerate identity detected at x={x_gold}")


def wrap_symbolic_prompt(rng: random.Random, var: str, eq: str) -> str:
    """Natural raw question wrappers (no 'Answer: <number>' suffix per protocol.md)."""
    templates = [
        f"Solve for {var}: {eq}",
        f"Find the value of {var} in the equation {eq}.",
        f"What value of {var} makes the equation {eq} true?",
        f"Solve the equation {eq} for {var}.",
    ]
    return rng.choice(templates)


def nonzero_randint(rng: random.Random, lo: int, hi: int, exclude: set[int] | None = None) -> int:
    excl = {0} | (exclude or set())
    while True:
        v = rng.randint(lo, hi)
        if v not in excl:
            return v


# ---------------------------------------------------------------------------
# Rungs 1-3 Symbolic Equation Generators (for train_pool & dev_split)
# ---------------------------------------------------------------------------

VARS = ["x", "n", "t", "k", "m", "p", "y"]


def gen_rung1_item(rng: random.Random) -> tuple[str, str, str, Fraction, str]:
    """Rung 1 (Bridge): 1-step and 2-step linear equations."""
    var = rng.choice(VARS)
    family = rng.choices(
        ["r1_onestep_addsub", "r1_onestep_mul", "r1_twostep_left", "r1_twostep_right"],
        weights=[15, 15, 35, 35],
        k=1,
    )[0]

    if family == "r1_onestep_addsub":
        x = Fraction(nonzero_randint(rng, -45, 65))
        b = nonzero_randint(rng, -40, 50)
        c = x + b
        rev = rng.random() < 0.35
        lhs_str = fmt_linear(1, b, var, reversed_order=rev)
        eq = f"{lhs_str} = {fmt_fraction(c)}"
        verify_linear_solution(lambda v: v + b, lambda v: c, x)
        sig = f"{family}|1|{b}|{c}|{rev}"

    elif family == "r1_onestep_mul":
        a = nonzero_randint(rng, -14, 16, exclude={1, -1})
        if rng.random() < 0.7:
            x = Fraction(nonzero_randint(rng, -30, 40))
            c = a * x
        else:
            c_int = nonzero_randint(rng, -80, 90)
            x = Fraction(c_int, a)
            c = Fraction(c_int)
        eq = f"{a}{var} = {fmt_fraction(c)}"
        verify_linear_solution(lambda v: a * v, lambda v: c, x)
        sig = f"{family}|{a}|{c}"

    elif family == "r1_twostep_left":
        a = nonzero_randint(rng, -14, 15, exclude={1, -1})
        b = nonzero_randint(rng, -45, 55)
        if rng.random() < 0.65:
            x = Fraction(nonzero_randint(rng, -25, 35))
            c = a * x + b
        else:
            c_int = nonzero_randint(rng, -75, 85)
            x = Fraction(c_int - b, a)
            c = Fraction(c_int)
        eq = f"{fmt_linear(a, b, var)} = {fmt_fraction(c)}"
        verify_linear_solution(lambda v: a * v + b, lambda v: c, x)
        sig = f"{family}|{a}|{b}|{c}"

    else:  # r1_twostep_right
        a = nonzero_randint(rng, -14, 15, exclude={1, -1})
        b = nonzero_randint(rng, -45, 55)
        if rng.random() < 0.65:
            x = Fraction(nonzero_randint(rng, -25, 35))
            c = a * x + b
        else:
            c_int = nonzero_randint(rng, -75, 85)
            x = Fraction(c_int - b, a)
            c = Fraction(c_int)
        rev = rng.random() < 0.5
        eq = f"{fmt_fraction(c)} = {fmt_linear(a, b, var, reversed_order=rev)}"
        verify_linear_solution(lambda v: c, lambda v: a * v + b, x)
        sig = f"{family}|{a}|{b}|{c}|{rev}"

    q = wrap_symbolic_prompt(rng, var, eq)
    return family, q, eq, x, sig


def gen_rung2_item(rng: random.Random) -> tuple[str, str, str, Fraction, str]:
    """Rung 2 (Target): Variables on both sides (ax + b = cx + d)."""
    var = rng.choice(VARS)
    family = rng.choice(
        ["r2_both_sides_pos", "r2_both_sides_neg", "r2_both_sides_combine", "r2_both_sides_reversed"]
    )

    if family == "r2_both_sides_pos":
        a = rng.randint(2, 16)
        c = nonzero_randint(rng, 1, 16, exclude={a})
        b = nonzero_randint(rng, -40, 50)
        if rng.random() < 0.6:
            x = Fraction(nonzero_randint(rng, -20, 28))
            d = (a - c) * x + b
        else:
            d_int = nonzero_randint(rng, -45, 55)
            x = Fraction(d_int - b, a - c)
            d = Fraction(d_int)
        eq = f"{fmt_linear(a, b, var)} = {fmt_linear(c, int(d), var)}"
        verify_linear_solution(lambda v: a * v + b, lambda v: c * v + d, x)
        sig = f"{family}|{a}|{b}|{c}|{d}"

    elif family == "r2_both_sides_neg":
        a = nonzero_randint(rng, -13, 13)
        c = nonzero_randint(rng, -13, 13, exclude={a})
        b = nonzero_randint(rng, -40, 40)
        if rng.random() < 0.55:
            x = Fraction(nonzero_randint(rng, -18, 22))
            d = (a - c) * x + b
        else:
            d_int = nonzero_randint(rng, -45, 45)
            x = Fraction(d_int - b, a - c)
            d = Fraction(d_int)
        eq = f"{fmt_linear(a, b, var)} = {fmt_linear(c, int(d), var)}"
        verify_linear_solution(lambda v: a * v + b, lambda v: c * v + d, x)
        sig = f"{family}|{a}|{b}|{c}|{d}"

    elif family == "r2_both_sides_combine":
        a1 = nonzero_randint(rng, -11, 13)
        a2 = nonzero_randint(rng, -10, 11, exclude={-a1})
        a_tot = a1 + a2
        c = nonzero_randint(rng, -13, 13, exclude={a_tot})
        b = nonzero_randint(rng, -35, 40)
        if rng.random() < 0.55:
            x = Fraction(nonzero_randint(rng, -16, 22))
            d = (a_tot - c) * x + b
        else:
            d_int = nonzero_randint(rng, -40, 40)
            x = Fraction(d_int - b, a_tot - c)
            d = Fraction(d_int)
        lhs_str = f"{fmt_coeff_var(a1, var, True)} {fmt_const(b)} {fmt_coeff_var(a2, var, False)}"
        rhs_str = fmt_linear(c, int(d), var)
        eq = f"{lhs_str} = {rhs_str}"
        verify_linear_solution(lambda v: a1 * v + b + a2 * v, lambda v: c * v + d, x)
        sig = f"{family}|{a1}|{a2}|{b}|{c}|{d}"

    else:  # r2_both_sides_reversed
        a = nonzero_randint(rng, -13, 13)
        c = nonzero_randint(rng, -13, 13, exclude={a})
        b = nonzero_randint(rng, -40, 45)
        if rng.random() < 0.55:
            x = Fraction(nonzero_randint(rng, -18, 22))
            d = (a - c) * x + b
        else:
            d_int = nonzero_randint(rng, -45, 45)
            x = Fraction(d_int - b, a - c)
            d = Fraction(d_int)
        eq = f"{fmt_linear(a, b, var, reversed_order=True)} = {fmt_linear(c, int(d), var, reversed_order=True)}"
        verify_linear_solution(lambda v: b + a * v, lambda v: d + c * v, x)
        sig = f"{family}|{a}|{b}|{c}|{d}"

    q = wrap_symbolic_prompt(rng, var, eq)
    return family, q, eq, x, sig


def gen_rung3_item(rng: random.Random) -> tuple[str, str, str, Fraction, str]:
    """Rung 3 (Target): Distribution + variables on both sides."""
    var = rng.choice(VARS)
    family = rng.choice(
        ["r3_dist_left", "r3_dist_left_coeff", "r3_dist_both", "r3_dist_both_coeff"]
    )

    if family == "r3_dist_left":
        a = nonzero_randint(rng, -10, 11, exclude={1, -1})
        b = nonzero_randint(rng, -14, 14)
        c = nonzero_randint(rng, -13, 13, exclude={a})
        if rng.random() < 0.55:
            x = Fraction(nonzero_randint(rng, -15, 20))
            d = a * (x + b) - c * x
        else:
            d_int = nonzero_randint(rng, -40, 40)
            x = Fraction(d_int - a * b, a - c)
            d = Fraction(d_int)
        lhs_str = fmt_paren_term(a, fmt_linear(1, b, var), leading=True)
        rhs_str = fmt_linear(c, int(d), var)
        eq = f"{lhs_str} = {rhs_str}"
        verify_linear_solution(lambda v: a * (v + b), lambda v: c * v + d, x)
        sig = f"{family}|{a}|{b}|{c}|{d}"

    elif family == "r3_dist_left_coeff":
        a = nonzero_randint(rng, -9, 10, exclude={1, -1})
        p = nonzero_randint(rng, 2, 5)
        b = nonzero_randint(rng, -12, 12)
        c = nonzero_randint(rng, -14, 14, exclude={a * p})
        if rng.random() < 0.5:
            x = Fraction(nonzero_randint(rng, -14, 18))
            d = a * (p * x + b) - c * x
        else:
            d_int = nonzero_randint(rng, -40, 40)
            x = Fraction(d_int - a * b, a * p - c)
            d = Fraction(d_int)
        lhs_str = fmt_paren_term(a, fmt_linear(p, b, var), leading=True)
        rhs_str = fmt_linear(c, int(d), var)
        eq = f"{lhs_str} = {rhs_str}"
        verify_linear_solution(lambda v: a * (p * v + b), lambda v: c * v + d, x)
        sig = f"{family}|{a}|{p}|{b}|{c}|{d}"

    elif family == "r3_dist_both":
        a = nonzero_randint(rng, -10, 11, exclude={1, -1})
        c = nonzero_randint(rng, -10, 11, exclude={1, -1, a})
        b = nonzero_randint(rng, -14, 14)
        d = nonzero_randint(rng, -14, 14)
        x = Fraction(c * d - a * b, a - c)
        lhs_str = fmt_paren_term(a, fmt_linear(1, b, var), leading=True)
        rhs_str = fmt_paren_term(c, fmt_linear(1, d, var), leading=True)
        eq = f"{lhs_str} = {rhs_str}"
        verify_linear_solution(lambda v: a * (v + b), lambda v: c * (v + d), x)
        sig = f"{family}|{a}|{b}|{c}|{d}"

    else:  # r3_dist_both_coeff
        a = nonzero_randint(rng, -8, 9, exclude={1, -1})
        p = nonzero_randint(rng, 1, 4)
        c = nonzero_randint(rng, -8, 9, exclude={1, -1})
        q_coeff = nonzero_randint(rng, 1, 4)
        while a * p == c * q_coeff:
            q_coeff = nonzero_randint(rng, 1, 4)
        b = nonzero_randint(rng, -12, 12)
        d = nonzero_randint(rng, -12, 12)
        x = Fraction(c * d - a * b, a * p - c * q_coeff)
        lhs_str = fmt_paren_term(a, fmt_linear(p, b, var), leading=True)
        rhs_str = fmt_paren_term(c, fmt_linear(q_coeff, d, var), leading=True)
        eq = f"{lhs_str} = {rhs_str}"
        verify_linear_solution(lambda v: a * (p * v + b), lambda v: c * (q_coeff * v + d), x)
        sig = f"{family}|{a}|{p}|{b}|{c}|{q_coeff}|{d}"

    q = wrap_symbolic_prompt(rng, var, eq)
    return family, q, eq, x, sig


# ---------------------------------------------------------------------------
# Sealed Transfer Test — 60 Held-Out Symbolic Structures (6 Unseen Families)
# ---------------------------------------------------------------------------

SEALED_SYM_FAMILIES = [
    "sealed_sym_cross_multiply",
    "sealed_sym_frac_dist",
    "sealed_sym_decimal_dist",
    "sealed_sym_nested_parens",
    "sealed_sym_neg_dist_extra",
    "sealed_sym_both_combine_frac",
]


def gen_sealed_symbolic_family(rng: random.Random, family: str) -> tuple[str, str, Fraction, str]:
    var = rng.choice(["x", "n", "t", "k", "m", "y"])

    if family == "sealed_sym_cross_multiply":
        d1 = rng.choice([2, 3, 4, 5, 6, 7])
        d2 = rng.choice([d for d in [2, 3, 4, 5, 6, 7] if d != d1])
        a = nonzero_randint(rng, -6, 7)
        c = nonzero_randint(rng, -6, 7)
        while a * d2 == c * d1:
            c = nonzero_randint(rng, -6, 7)
        b = nonzero_randint(rng, -15, 15)
        e = nonzero_randint(rng, -15, 15)
        x = Fraction(e * d1 - b * d2, a * d2 - c * d1)
        eq = f"({fmt_linear(a, b, var)})/{d1} = ({fmt_linear(c, e, var)})/{d2}"
        verify_linear_solution(
            lambda v: Fraction(a * v + b, d1),
            lambda v: Fraction(c * v + e, d2),
            x,
        )
        sig = f"{family}|{a}|{b}|{d1}|{c}|{e}|{d2}"

    elif family == "sealed_sym_frac_dist":
        p, q_den = rng.choice([(1, 2), (2, 3), (3, 4), (1, 3), (3, 5), (2, 5)])
        m, n_den = rng.choice([(1, 2), (1, 4), (2, 3), (3, 4), (1, 5), (2, 5)])
        a = nonzero_randint(rng, 2, 6)
        b = nonzero_randint(rng, -10, 10)
        r = nonzero_randint(rng, -4, 4)
        c = nonzero_randint(rng, 2, 8)
        d = nonzero_randint(rng, -12, 12)
        lhs_coeff = Fraction(p * a, q_den) + r
        rhs_coeff = Fraction(m * c, n_den)
        while lhs_coeff == rhs_coeff:
            r = nonzero_randint(rng, -4, 4)
            lhs_coeff = Fraction(p * a, q_den) + r
        x = (Fraction(m * d, n_den) - Fraction(p * b, q_den)) / (lhs_coeff - rhs_coeff)
        eq = (
            f"({p}/{q_den})({fmt_linear(a, b, var)}) {fmt_coeff_var(r, var, False)} = "
            f"({m}/{n_den})({fmt_linear(c, d, var)})"
        )
        verify_linear_solution(
            lambda v: Fraction(p, q_den) * (a * v + b) + r * v,
            lambda v: Fraction(m, n_den) * (c * v + d),
            x,
        )
        sig = f"{family}|{p}|{q_den}|{a}|{b}|{r}|{m}|{n_den}|{c}|{d}"

    elif family == "sealed_sym_decimal_dist":
        dec1_num = rng.choice([2, 4, 5, 6, 8, 12, 15])
        dec2_num = rng.choice([-15, -12, -8, -5, 5, 8, 12, 15, 18])
        dec3_num = rng.choice([2, 4, 5, 6, 8, 14, 16, 24])
        d1 = Fraction(dec1_num, 10)
        d2 = Fraction(dec2_num, 10)
        d3 = Fraction(dec3_num, 10)
        a = rng.randint(2, 5)
        b = nonzero_randint(rng, -10, 10)
        c = rng.randint(1, 4)
        d = nonzero_randint(rng, -10, 10)
        while d1 * a + d2 == d3 * c:
            c = rng.randint(1, 5)
        x = (d3 * d - d1 * b) / (d1 * a + d2 - d3 * c)
        s1 = f"{dec1_num / 10:.1f}"
        s2_sign = "+" if dec2_num > 0 else "-"
        s2 = f"{abs(dec2_num) / 10:.1f}"
        s3 = f"{dec3_num / 10:.1f}"
        eq = f"{s1}({fmt_linear(a, b, var)}) {s2_sign} {s2}{var} = {s3}({fmt_linear(c, d, var)})"
        verify_linear_solution(
            lambda v: d1 * (a * v + b) + d2 * v,
            lambda v: d3 * (c * v + d),
            x,
        )
        sig = f"{family}|{dec1_num}|{a}|{b}|{dec2_num}|{dec3_num}|{c}|{d}"

    elif family == "sealed_sym_nested_parens":
        k = nonzero_randint(rng, -15, 20)
        a = nonzero_randint(rng, 2, 7)
        b = nonzero_randint(rng, 2, 5)
        c = nonzero_randint(rng, 2, 5)
        d = nonzero_randint(rng, -8, 8)
        m = nonzero_randint(rng, -6, 7, exclude={1, -1})
        n = nonzero_randint(rng, -10, 10)
        lhs_coeff = b * c - a
        while lhs_coeff == m:
            m = nonzero_randint(rng, -6, 7, exclude={1, -1})
        x = Fraction(m * n - (k + b * d), lhs_coeff - m)
        eq = f"{k} - ({a}{var} - {b}({fmt_linear(c, d, var)})) = {fmt_paren_term(m, fmt_linear(1, n, var), True)}"
        verify_linear_solution(
            lambda v: k - (a * v - b * (c * v + d)),
            lambda v: m * (v + n),
            x,
        )
        sig = f"{family}|{k}|{a}|{b}|{c}|{d}|{m}|{n}"

    elif family == "sealed_sym_neg_dist_extra":
        a = rng.randint(2, 7)
        b = nonzero_randint(rng, -9, 9)
        c = rng.randint(2, 6)
        e = nonzero_randint(rng, -8, 8)
        f = rng.randint(2, 6)
        g = rng.randint(2, 6)
        h = nonzero_randint(rng, -9, 9)
        j = nonzero_randint(rng, -15, 15)
        lhs_coeff = -a * c + e
        rhs_coeff = -f * g
        while lhs_coeff == rhs_coeff:
            e = nonzero_randint(rng, -8, 8)
            lhs_coeff = -a * c + e
        x = Fraction(-f * h + j - a * b, lhs_coeff - rhs_coeff)
        eq = (
            f"{a}({b} - {c}{var}) {fmt_coeff_var(e, var, False)} = "
            f"-{f}({fmt_linear(g, h, var)}) {fmt_const(j)}"
        )
        verify_linear_solution(
            lambda v: a * (b - c * v) + e * v,
            lambda v: -f * (g * v + h) + j,
            x,
        )
        sig = f"{family}|{a}|{b}|{c}|{e}|{f}|{g}|{h}|{j}"

    elif family == "sealed_sym_both_combine_frac":
        d1 = rng.choice([2, 3, 4, 5, 6])
        d2 = rng.choice([d for d in [2, 3, 4, 5, 6] if d != d1])
        a = nonzero_randint(rng, -7, 7)
        c = nonzero_randint(rng, -7, 7)
        while Fraction(a, d1) == Fraction(c, d2):
            c = nonzero_randint(rng, -7, 7)
        b = nonzero_randint(rng, -18, 18)
        e = nonzero_randint(rng, -18, 18)
        x = Fraction(e - b, Fraction(a, d1) - Fraction(c, d2))
        lhs_num = fmt_coeff_var(a, var, leading=True)
        rhs_num = fmt_coeff_var(c, var, leading=True)
        lhs_term = f"({lhs_num})/{d1}" if a not in (1, -1) else f"{lhs_num}/{d1}"
        rhs_term = f"({rhs_num})/{d2}" if c not in (1, -1) else f"{rhs_num}/{d2}"
        eq = f"{lhs_term} {fmt_const(b)} = {rhs_term} {fmt_const(e)}"
        verify_linear_solution(
            lambda v: Fraction(a * v, d1) + b,
            lambda v: Fraction(c * v, d2) + e,
            x,
        )
        sig = f"{family}|{a}|{d1}|{b}|{c}|{d2}|{e}"

    else:
        raise ValueError(f"Unknown sealed symbolic family: {family}")

    q = wrap_symbolic_prompt(rng, var, eq)
    return q, eq, x, sig


# ---------------------------------------------------------------------------
# Synthetic K-5 Control Pool Generator (4,500 items; zero MathCAMPS overlap)
# ---------------------------------------------------------------------------

NAMES = ["Maya", "Liam", "Sofia", "Noah", "Ava", "Ethan", "Priya", "Owen", "Chloe", "Lucas"]
ITEMS = ["stickers", "marbles", "pencils", "books", "shells", "stamps", "cards", "blocks", "beads"]


def gen_k5_item(rng: random.Random, family: str) -> tuple[str, str, str, Fraction, str]:
    """Generate a verified synthetic K-5 item (grade, standard, question, gold, sig)."""
    name = rng.choice(NAMES)
    obj = rng.choice(ITEMS)

    if family == "k5_g2_addsub_word":
        mode = rng.choice(["add", "sub", "two_step"])
        if mode == "add":
            a = rng.randint(24, 480)
            b = rng.randint(17, 390)
            ans = Fraction(a + b)
            q = f"{name} had {a} {obj} and collected {b} more {obj}. How many {obj} does {name} have now?"
            sig = f"{family}|add|{a}|{b}|{name}|{obj}"
        elif mode == "sub":
            a = rng.randint(150, 890)
            b = rng.randint(23, a - 19)
            ans = Fraction(a - b)
            q = f"A school bin held {a} {obj}. Students used {b} of them during class. How many {obj} are left?"
            sig = f"{family}|sub|{a}|{b}|{obj}"
        else:
            a = rng.randint(110, 450)
            b = rng.randint(25, 220)
            c = rng.randint(18, a + b - 25)
            ans = Fraction(a + b - c)
            q = f"{name} started with {a} {obj}, received {b} more, and then gave away {c} {obj}. How many {obj} remain?"
            sig = f"{family}|twostep|{a}|{b}|{c}|{name}|{obj}"
        return "2", "2.NBT.B.7", q, ans, sig

    elif family == "k5_g3_muldiv_word":
        mode = rng.choice(["mul_add", "mul_sub", "div_exact"])
        if mode == "mul_add":
            g = rng.randint(4, 15)
            per = rng.randint(6, 24)
            extra = rng.randint(5, 45)
            ans = Fraction(g * per + extra)
            q = f"{name} packed {g} boxes with {per} {obj} in each box, and had {extra} extra {obj} left over. How many {obj} are there in total?"
            sig = f"{family}|ma|{g}|{per}|{extra}|{name}|{obj}"
        elif mode == "mul_sub":
            g = rng.randint(5, 16)
            per = rng.randint(7, 25)
            used = rng.randint(8, g * per - 12)
            ans = Fraction(g * per - used)
            q = f"A teacher bought {g} packs of {per} {obj} and handed out {used} {obj} to the class. How many {obj} remain?"
            sig = f"{family}|ms|{g}|{per}|{used}|{obj}"
        else:
            q_val = rng.randint(6, 38)
            d = rng.randint(3, 14)
            total = q_val * d
            ans = Fraction(q_val)
            q = f"{total} {obj} are shared equally among {d} tables. How many {obj} does each table receive?"
            sig = f"{family}|div|{total}|{d}|{obj}"
        return "3", "3.OA.D.8", q, ans, sig

    elif family == "k5_g4_multidigit_ops":
        mode = rng.choice(["mul", "perim", "area_diff"])
        if mode == "mul":
            a = rng.randint(14, 98)
            b = rng.randint(12, 87)
            ans = Fraction(a * b)
            q = f"Calculate the product of {a} and {b}."
            sig = f"{family}|mul|{a}|{b}"
        elif mode == "perim":
            L = rng.randint(13, 85)
            W = rng.randint(8, L - 2)
            ans = Fraction(2 * (L + W))
            q = f"A rectangular garden is {L} feet long and {W} feet wide. What is its perimeter in feet?"
            sig = f"{family}|perim|{L}|{W}"
        else:
            L1 = rng.randint(15, 45)
            W1 = rng.randint(10, 30)
            L2 = rng.randint(4, L1 - 3)
            W2 = rng.randint(3, W1 - 3)
            ans = Fraction(L1 * W1 - L2 * W2)
            q = f"A rectangular poster is {L1} inches by {W1} inches. A rectangular cutout measuring {L2} inches by {W2} inches is removed from it. What is the remaining area in square inches?"
            sig = f"{family}|area|{L1}|{W1}|{L2}|{W2}"
        return "4", "4.OA.A.3", q, ans, sig

    elif family == "k5_g4_fraction_addsub":
        den = rng.choice([5, 6, 7, 8, 9, 10, 11, 12, 15, 16])
        a = rng.randint(1, den * 3)
        b = rng.randint(1, den * 3)
        op = rng.choice(["add", "sub"])
        if op == "add":
            ans = Fraction(a + b, den)
            q = f"Compute {a}/{den} + {b}/{den}. Write your answer as a simplified fraction or whole number."
            sig = f"{family}|add|{a}|{b}|{den}"
        else:
            hi, lo = max(a, b) + 1, min(a, b)
            ans = Fraction(hi - lo, den)
            q = f"Compute {hi}/{den} - {lo}/{den}. Write your answer as a simplified fraction or whole number."
            sig = f"{family}|sub|{hi}|{lo}|{den}"
        return "4", "4.NF.B.3", q, ans, sig

    elif family == "k5_g5_decimal_ops":
        mode = rng.choice(["add_sub_money", "mul_dec"])
        if mode == "add_sub_money":
            p1 = rng.randint(125, 2450)  # cents
            p2 = rng.randint(115, 1950)
            p3 = rng.randint(105, 1550)
            paid = ((p1 + p2 + p3) // 500 + rng.randint(1, 4)) * 500
            ans = Fraction(paid - (p1 + p2 + p3), 100)
            q = (
                f"{name} bought three supplies costing ${p1/100:.2f}, ${p2/100:.2f}, and ${p3/100:.2f}, "
                f"and paid with ${paid/100:.2f}. How much change, in dollars, should {name} receive?"
            )
            sig = f"{family}|money|{p1}|{p2}|{p3}|{paid}|{name}"
        else:
            a = rng.randint(12, 95)
            b = rng.randint(11, 89)
            ans = Fraction(a * b, 100)
            q = f"Find the exact value of {a/10:.1f} × {b/10:.1f}."
            sig = f"{family}|mul|{a}|{b}"
        return "5", "5.NBT.B.7", q, ans, sig

    elif family == "k5_g5_fraction_unlike":
        d1 = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12])
        d2 = rng.choice([d for d in [2, 3, 4, 5, 6, 7, 8, 9, 10, 12] if d != d1])
        n1 = rng.randint(1, d1 * 2 - 1)
        n2 = rng.randint(1, d2 * 2 - 1)
        op = rng.choice(["add", "sub", "mul"])
        f1, f2 = Fraction(n1, d1), Fraction(n2, d2)
        if op == "add":
            ans = f1 + f2
            q = f"Calculate {n1}/{d1} + {n2}/{d2}."
            sig = f"{family}|add|{n1}|{d1}|{n2}|{d2}"
        elif op == "sub":
            if f1 <= f2:
                f1, f2 = f2 + Fraction(1, d1), f1
                n1, d1 = f1.numerator, f1.denominator
                n2, d2 = f2.numerator, f2.denominator
            ans = f1 - f2
            q = f"Calculate {n1}/{d1} - {n2}/{d2}."
            sig = f"{family}|sub|{n1}|{d1}|{n2}|{d2}"
        else:
            ans = f1 * f2
            q = f"Calculate ({n1}/{d1}) × ({n2}/{d2})."
            sig = f"{family}|mul|{n1}|{d1}|{n2}|{d2}"
        return "5", "5.NF.A.1", q, ans, sig

    else:
        raise ValueError(f"Unknown K-5 family: {family}")


# ---------------------------------------------------------------------------
# Split Builders & Cross-Split Deduplication
# ---------------------------------------------------------------------------

def load_external_questions(manifest_csv: Path, tutor_jsonl: Path) -> set[str]:
    """Load normalized question strings from MathCAMPS and tutor_clean_grade8 for zero-overlap checks."""
    seen: set[str] = set()
    if manifest_csv.exists():
        df = pd.read_csv(manifest_csv)
        if "statement" in df.columns:
            seen.update(normalize_question(str(q)) for q in df["statement"].dropna())
    if tutor_jsonl.exists():
        with tutor_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen.add(normalize_question(rec["question"]))
    return seen


def sample_rung_records(
    rng: random.Random,
    rung: int,
    gen_fn: Callable[[random.Random], tuple[str, str, str, Fraction, str]],
    count: int,
    split_name: str,
    seen_q: set[str],
    seen_sig: set[str],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    attempts = 0
    while len(records) < count:
        attempts += 1
        if attempts > count * 50:
            raise RuntimeError(f"Too many retries generating {split_name} rung {rung}")
        family, q, eq, gold, sig = gen_fn(rng)
        # Keep denominator manageable for clean math
        if gold.denominator > 24 or abs(gold.numerator) > 500:
            continue
        if answer_in_question_verbatim(q, gold):
            continue
        nq = normalize_question(q)
        if nq in seen_q or sig in seen_sig:
            continue
        ans_str = fmt_fraction(gold)
        if parse_numeric(ans_str) != gold:
            raise AssertionError(f"Grader parse mismatch for {ans_str}")
        seen_q.add(nq)
        seen_sig.add(sig)
        idx = len(records) + 1
        records.append(
            {
                "id": f"{split_name}_r{rung}_{idx:04d}",
                "split": split_name,
                "rung": rung,
                "grade": "8",
                "standard": "8.EE.C.7",
                "template_family_id": family,
                "question": q,
                "equation": eq,
                "answer": ans_str,
            }
        )
    return records


def build_grade5_retention(manifest_csv: Path) -> list[dict[str, Any]]:
    """Extract ALL 678 single-numeric Grade 5 MathCAMPS items in complete form."""
    df = pd.read_csv(manifest_csv)
    g5 = df[(df["grade"].astype(str) == "5") & (df["is_numeric"].astype(bool))].copy()
    records: list[dict[str, Any]] = []
    for _, row in g5.iterrows():
        ans_raw = str(row["answer"]).strip()
        val = parse_numeric(ans_raw)
        if val is None:
            raise AssertionError(f"Non-numeric Grade 5 answer in manifest: {row['id']} -> {ans_raw}")
        records.append(
            {
                "id": str(row["id"]),
                "split": "grade5_retention",
                "source": "mathcamps",
                "grade": "5",
                "standard": str(row["standard"]),
                "template_family_id": f"mc_{row['standard']}",
                "question": str(row["statement"]),
                "answer": ans_raw,
                "canonical_answer": fmt_fraction(val),
            }
        )
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def audit_split(name: str, records: list[dict[str, Any]], check_leak: bool = True, min_unique_answers: int = 30) -> dict[str, Any]:
    """Run LittleLearner Appendix C.2.1 & integrity checks on a generated split."""
    n = len(records)
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)), f"{name}: duplicate IDs found!"

    norm_qs = [normalize_question(r["question"]) for r in records]
    assert len(norm_qs) == len(set(norm_qs)), f"{name}: duplicate questions found!"

    leaks = 0
    unique_answers: set[str] = set()
    for r in records:
        val = parse_numeric(r["answer"])
        assert val is not None, f"{name}: unparseable answer {r['id']} -> {r['answer']}"
        unique_answers.add(fmt_fraction(val))
        if check_leak and answer_in_question_verbatim(r["question"], val):
            leaks += 1
            raise AssertionError(f"{name}: verbatim answer leak in {r['id']}: ans={r['answer']} | Q={r['question']}")

    assert len(unique_answers) >= min_unique_answers, (
        f"{name}: answer entropy too low ({len(unique_answers)} < {min_unique_answers})"
    )
    fam_counts = Counter(r["template_family_id"] for r in records)
    return {
        "name": name,
        "count": n,
        "unique_answers": len(unique_answers),
        "verbatim_leaks": leaks,
        "families": len(fam_counts),
    }


def write_word_problem_review_md(path: Path, wp_specs: list[Any]) -> None:
    struct_counts = Counter(s.equation_structure for s in wp_specs)
    lines = [
        "# Phase 2 Sealed Transfer Word Problems — Tutor Review Sheet (40 Items)",
        "",
        "Pre-freeze review sheet for the 40 independently authored multi-step Grade 8 (`8.EE.C.7b`) word problems in `data/phase2/sealed_transfer_test.jsonl`.",
        "",
        "**Automated LittleLearner Appendix C.2.1 & Pre-Freeze Audit:**",
        f"- **Total items:** {len(wp_specs)} (8 algebraic modeling families × 5 items each)",
        f"- **Equation structure breakdown:** {struct_counts['two_sided_contextual']} `two_sided_contextual`, {struct_counts['one_sided_fixed_total']} `one_sided_fixed_total`, {struct_counts['verbal_equation_translation']} `verbal_equation_translation`",
        f"- **Unique gold answers:** {len({fmt_fraction(s.gold) for s in wp_specs})}/{len(wp_specs)} (LittleLearner C.2.1 threshold: ≥ 30)",
        "- **Exact `Fraction` substitution:** 40/40 unique roots verified (`LHS(x*) == RHS(x*)` and `LHS(x*+1) != RHS(x*+1)`)",
        "- **Verbatim answer leaks:** **0/40** under standalone-token check AND **0/40** under strict literal-substring check",
        "- **Evaluation caveat:** Because several families still admit multi-step arithmetic routes without introducing a variable, exact-answer scores on word problems must be reported separately from the 60 held-out symbolic equations and paired with qualitative equation-modeling trace audits.",
        "",
        "---",
        "",
    ]
    current_fam = None
    for idx, spec in enumerate(wp_specs, 1):
        if spec.family != current_fam:
            current_fam = spec.family
            lines.append(f"## Family: `{current_fam}`")
            lines.append("")
        dec = fmt_decimal_if_terminating(spec.gold)
        ans_disp = fmt_fraction(spec.gold)
        if dec and dec != ans_disp:
            ans_disp = f"{ans_disp} (`{dec}`)"
        lines.append(f"### {idx}. `{spec.item_id}` (`{spec.equation_structure}`) — Gold: **{ans_disp}**")
        lines.append(f"- **Prompt:** {spec.question}")
        lines.append(f"- **Equation:** `{spec.equation_note}`")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    manifest_csv = root / "data" / "mathcamps_filtered_manifest.csv"
    tutor_jsonl = root / "data" / "tutor_clean_grade8.jsonl"
    out_dir = root / "data" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261204)
    seen_q = load_external_questions(manifest_csv, tutor_jsonl)
    seen_sig: set[str] = set()

    # 1. Generate train_pool (4,500) & dev_split (180)
    train_pool: list[dict[str, Any]] = []
    dev_split: list[dict[str, Any]] = []
    for rung, fn in [(1, gen_rung1_item), (2, gen_rung2_item), (3, gen_rung3_item)]:
        dev_split.extend(sample_rung_records(rng, rung, fn, 60, "dev", seen_q, seen_sig))
        train_pool.extend(sample_rung_records(rng, rung, fn, 1500, "train", seen_q, seen_sig))

    rng.shuffle(train_pool)
    rng.shuffle(dev_split)

    # 2. Generate sealed_transfer_test (60 held-out symbolic + 40 multi-step Grade 8 word problems)
    sealed_records: list[dict[str, Any]] = []
    sym_idx = 0
    for family in SEALED_SYM_FAMILIES:
        fam_count = 0
        attempts = 0
        while fam_count < 10:
            attempts += 1
            if attempts > 5000:
                raise RuntimeError(f"Too many retries for {family}")
            q, eq, gold, sig = gen_sealed_symbolic_family(rng, family)
            if gold.denominator > 30 or abs(gold.numerator) > 500:
                continue
            if answer_in_question_verbatim(q, gold):
                continue
            nq = normalize_question(q)
            if nq in seen_q or sig in seen_sig:
                continue
            ans_str = fmt_fraction(gold)
            assert parse_numeric(ans_str) == gold
            seen_q.add(nq)
            seen_sig.add(sig)
            sym_idx += 1
            fam_count += 1
            sealed_records.append(
                {
                    "id": f"sealed_sym_{sym_idx:02d}",
                    "split": "sealed_transfer_test",
                    "category": "symbolic_heldout",
                    "grade": "8",
                    "standard": "8.EE.C.7",
                    "template_family_id": family,
                    "question": q,
                    "equation": eq,
                    "answer": ans_str,
                }
            )

    wp_specs = build_sealed_word_problems()
    assert len(wp_specs) == 40, f"Expected 40 word problems, got {len(wp_specs)}"
    for spec in wp_specs:
        verify_linear_solution(spec.lhs_fn, spec.rhs_fn, spec.gold)
        if answer_in_question_verbatim(spec.question, spec.gold):
            raise AssertionError(f"Standalone verbatim leak in {spec.item_id}: gold={spec.gold}")
        if answer_in_question_literal(spec.question, spec.gold):
            raise AssertionError(f"Literal substring leak in {spec.item_id}: gold={spec.gold}")
        nq = normalize_question(spec.question)
        assert nq not in seen_q, f"Duplicate question in {spec.item_id}"
        seen_q.add(nq)
        ans_str = fmt_fraction(spec.gold)
        assert parse_numeric(ans_str) == spec.gold
        sealed_records.append(
            {
                "id": spec.item_id,
                "split": "sealed_transfer_test",
                "category": "word_problem_multistep_linear",
                "equation_structure": spec.equation_structure,
                "grade": "8",
                "standard": "8.EE.C.7",
                "template_family_id": spec.family,
                "question": spec.question,
                "equation": spec.equation_note,
                "answer": ans_str,
            }
        )

    # Verify strict family disjointness between train/dev and sealed_transfer_test
    train_fams = {r["template_family_id"] for r in train_pool} | {r["template_family_id"] for r in dev_split}
    sealed_fams = {r["template_family_id"] for r in sealed_records}
    overlap_fams = train_fams & sealed_fams
    assert not overlap_fams, f"Template family leakage into sealed test: {overlap_fams}"

    # 3. Generate k5_control_train (4,500 synthetic K-5 items; 750 x 6 families)
    k5_families = [
        "k5_g2_addsub_word",
        "k5_g3_muldiv_word",
        "k5_g4_multidigit_ops",
        "k5_g4_fraction_addsub",
        "k5_g5_decimal_ops",
        "k5_g5_fraction_unlike",
    ]
    k5_records: list[dict[str, Any]] = []
    for fam in k5_families:
        fam_recs = 0
        attempts = 0
        while fam_recs < 750:
            attempts += 1
            if attempts > 50000:
                raise RuntimeError(f"Too many retries generating K-5 family {fam}")
            grade, std, q, ans, sig = gen_k5_item(rng, fam)
            if ans <= 0 or ans.denominator > 60 or abs(ans.numerator) > 50000:
                continue
            if answer_in_question_verbatim(q, ans):
                continue
            nq = normalize_question(q)
            if nq in seen_q or sig in seen_sig:
                continue
            ans_str = fmt_fraction(ans)
            assert parse_numeric(ans_str) == ans
            seen_q.add(nq)
            seen_sig.add(sig)
            fam_recs += 1
            k5_records.append(
                {
                    "id": f"k5_ctrl_{len(k5_records) + 1:04d}",
                    "split": "k5_control_train",
                    "grade": grade,
                    "standard": std,
                    "template_family_id": fam,
                    "question": q,
                    "answer": ans_str,
                }
            )
    rng.shuffle(k5_records)

    # 4. Extract complete Grade 5 MathCAMPS retention slice (all 678 items)
    g5_retention = build_grade5_retention(manifest_csv)
    assert len(g5_retention) == 678, f"Expected 678 Grade 5 retention items, got {len(g5_retention)}"

    # 5. Audit every split
    summaries = [
        audit_split("train_pool", train_pool, check_leak=True, min_unique_answers=200),
        audit_split("dev_split", dev_split, check_leak=True, min_unique_answers=80),
        audit_split("sealed_transfer_test (all 100)", sealed_records, check_leak=True, min_unique_answers=70),
        audit_split(
            "sealed_transfer_test (40 word problems)",
            [r for r in sealed_records if r["category"] == "word_problem_multistep_linear"],
            check_leak=True,
            min_unique_answers=30,
        ),
        audit_split("k5_control_train", k5_records, check_leak=True, min_unique_answers=300),
        audit_split("grade5_retention", g5_retention, check_leak=False, min_unique_answers=100),
    ]

    # 6. Write outputs
    write_jsonl(out_dir / "train_pool.jsonl", train_pool)
    write_jsonl(out_dir / "dev_split.jsonl", dev_split)
    write_jsonl(out_dir / "sealed_transfer_test.jsonl", sealed_records)
    write_jsonl(out_dir / "k5_control_train.jsonl", k5_records)
    write_jsonl(out_dir / "grade5_retention.jsonl", g5_retention)
    write_word_problem_review_md(out_dir / "sealed_word_problems_review.md", wp_specs)

    print("=== Phase 2 Split Generation & LittleLearner Audit Summary ===")
    for s in summaries:
        print(
            f"  {s['name']:40s} | N={s['count']:5d} | unique_ans={s['unique_answers']:5d} "
            f"| leaks={s['verbatim_leaks']} | families={s['families']}"
        )
    print(f"\nExported all 5 JSONL splits + review sheet to: {out_dir}")


if __name__ == "__main__":
    main()
