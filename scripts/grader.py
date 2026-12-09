"""
Answer extraction and exact numeric/fraction equivalence grader for
LittleLearner + MathCAMPS evaluation and RLVR reward scoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional


@dataclass(frozen=True)
class GradeResult:
    is_correct: bool
    parse_failed: bool
    extracted_raw: Optional[str]
    extracted_value: Optional[Fraction]
    gold_value: Optional[Fraction]
    reason: str


# Matches explicit final "Answer: <val>" line (case-insensitive), taking the LAST match
_ANSWER_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:final\s+)?answer[ \t]*[:=][ \t]*(.+?)[ \t]*$"
)

# Extracts a single numeric token: mixed number, fraction, decimal, or signed integer
_MIXED_RE = re.compile(r"^\s*([+-]?\d+)\s+(\d+)\s*/\s*(\d+)\s*$")
_NUM_TOKEN_RE = re.compile(
    r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+(?:,\d{3})*)?"
)

# Strict scalar payload patterns (rejects algebraic expressions like "4k", "-6y", "2x = 8", "4 + x")
_LEADING_VAR_ASSIGN_RE = re.compile(r"^[a-zA-Z]\s*=\s*(.+)$")
_STRICT_SCALAR_WITH_UNITS_RE = re.compile(
    r"^(?P<prefix>(?:[+-]\s*)?\$\s*)?"
    r"(?P<num>"
    r"[+-]?\d+\s+\d+\s*/\s*\d+"
    r"|[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+(?:,\d{3})*)?"
    r")"
    r"(?:\s*%|\s+(?P<units>[a-zA-Z]{2,}(?:[\s.-]+[a-zA-Z]{2,})*))?"
    r"\s*\.?$"
)


def parse_strict_scalar(raw_line: str) -> Optional[Fraction]:
    """
    Parse an Answer: payload ONLY if it represents a pure scalar (optionally
    prefixed by a single-variable assignment like `x = 4`, currency `$`, or
    trailing multi-letter natural-language units like `93.8 hours`).

    Explicitly rejects unsolved symbolic/algebraic payloads such as `4k`, `-6y`,
    `4 k`, `x = 4k`, `2x = 8`, `4 + x`, `4/k`, or `4*x`.
    """
    if raw_line is None:
        return None
    s = str(raw_line).strip()
    if not s:
        return None

    # Strip outer markdown/quote/trailing punctuation wrappers without stripping algebraic symbols
    s = s.strip(" \t\r\n.,;:*`\"'")
    if not s:
        return None

    # Allow clean single-variable scalar assignment ("x = 4", "k = -19/13")
    m_assign = _LEADING_VAR_ASSIGN_RE.match(s)
    if m_assign:
        s = m_assign.group(1).strip(" \t\r\n.,;:*`\"'")
        if not s:
            return None

    # Direct clean scalar (handles integers, decimals, fractions, mixed numbers, "$34.84", "(4)")
    direct = parse_numeric(s)
    if direct is not None:
        return direct

    # Clean scalar followed by percentage or multi-letter unit words ("93.8 hours", "$12 dollars")
    m_unit = _STRICT_SCALAR_WITH_UNITS_RE.match(s)
    if m_unit:
        prefix = (m_unit.group("prefix") or "").strip()
        num_str = m_unit.group("num")
        if prefix.startswith(("-", "+")) and num_str.startswith(("-", "+")):
            return None
        if prefix.startswith("-"):
            num_str = "-" + num_str
        return parse_numeric(num_str)

    return None


def parse_numeric(text: str) -> Optional[Fraction]:
    """Parse a clean numeric string (int, decimal, fraction, mixed number) into an exact Fraction."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None

    # Strip common wrapping punctuation, currency symbols, trailing periods, or units like '$'
    s = s.strip(" \t\r\n.,;:*`$()[]{}")
    s = s.replace(",", "").replace("$", "").strip()
    if not s:
        return None

    # Handle mixed numbers like "1 1/2" or "-2 3/4"
    m_mixed = _MIXED_RE.match(s)
    if m_mixed:
        whole = int(m_mixed.group(1))
        num = int(m_mixed.group(2))
        den = int(m_mixed.group(3))
        if den == 0:
            return None
        sign = -1 if whole < 0 or m_mixed.group(1).startswith("-") else 1
        return sign * (abs(whole) + Fraction(num, den))

    # Normalize spaces around fraction slash ("19 / 13" -> "19/13")
    s_compact = re.sub(r"\s*/\s*", "/", s)

    # Reject anything with multiple separate numbers (e.g. "12 or 14")
    if re.search(r"\d\s+\d", s_compact):
        return None

    try:
        return Fraction(s_compact)
    except (ValueError, ZeroDivisionError):
        return None


def extract_answer_line(response: str) -> Optional[str]:
    """
    Extract the payload of the LAST explicit 'Answer:' line in a model response.
    Returns None if no explicit 'Answer:' line is present.
    """
    if not response:
        return None
    matches = _ANSWER_LINE_RE.findall(response)
    if not matches:
        return None
    return matches[-1].strip()


def grade_response(
    response: str,
    gold_answer: str,
    *,
    require_answer_line: bool = True,
    strict_scalar: bool = False,
) -> GradeResult:
    """
    Grade a model response against a numeric/fractional gold answer.

    - Requires an explicit `Answer:` line by default (prevents crediting echoed prompt numbers
      or intermediate steps in chain-of-thought reasoning).
    - Uses exact `fractions.Fraction` equality (so '9031.44' == '9031.44000000000',
      '0.5' == '1/2', '38/26' == '19/13').
    - Rejects conflicting multiple numbers on the final `Answer:` line.
    - Counts parse failures as incorrect (`is_correct=False`) AND flags `parse_failed=True`.
    - When `strict_scalar=True`, rejects unsolved symbolic/algebraic payloads such as
      `Answer: 4k`, `Answer: -6y`, `Answer: 2x = 8`, or `Answer: 4 + x` with
      `reason="non_scalar_answer_line"` instead of extracting the lone numeric token.
      Default `strict_scalar=False` preserves Phase 1 and Step 2.5 training-verifier
      compatibility for side-by-side auditing.
    """
    gold_val = parse_numeric(gold_answer)
    if gold_val is None:
        return GradeResult(
            is_correct=False,
            parse_failed=True,
            extracted_raw=None,
            extracted_value=None,
            gold_value=None,
            reason="non_numeric_gold",
        )

    raw_line = extract_answer_line(response)
    if raw_line is None:
        if require_answer_line:
            return GradeResult(
                is_correct=False,
                parse_failed=True,
                extracted_raw=None,
                extracted_value=None,
                gold_value=gold_val,
                reason="missing_answer_line",
            )
        raw_line = response.strip().splitlines()[-1] if response.strip() else ""

    if strict_scalar:
        pred_val = parse_strict_scalar(raw_line)
        if pred_val is None:
            tokens = _NUM_TOKEN_RE.findall(raw_line)
            if len(tokens) > 1:
                reason = "conflicting_numbers_in_answer_line"
            elif len(tokens) == 1:
                reason = "non_scalar_answer_line"
            else:
                reason = "unparseable_answer_line"
            return GradeResult(
                is_correct=False,
                parse_failed=True,
                extracted_raw=raw_line,
                extracted_value=None,
                gold_value=gold_val,
                reason=reason,
            )
    else:
        # First try parsing the entire Answer: payload directly
        pred_val = parse_numeric(raw_line)
        if pred_val is None:
            # Allow a single number followed by simple units (e.g., "93.8 hours", "$34.843"),
            # but reject lines with multiple conflicting numbers (e.g., "12 or 14").
            # Check mixed number first
            mixed_matches = re.findall(r"[+-]?\d+\s+\d+\s*/\s*\d+", raw_line)
            if len(mixed_matches) == 1:
                pred_val = parse_numeric(mixed_matches[0])
            else:
                tokens = _NUM_TOKEN_RE.findall(raw_line)
                if len(tokens) == 1:
                    pred_val = parse_numeric(tokens[0])
                elif len(tokens) > 1:
                    return GradeResult(
                        is_correct=False,
                        parse_failed=True,
                        extracted_raw=raw_line,
                        extracted_value=None,
                        gold_value=gold_val,
                        reason="conflicting_numbers_in_answer_line",
                    )

        if pred_val is None:
            return GradeResult(
                is_correct=False,
                parse_failed=True,
                extracted_raw=raw_line,
                extracted_value=None,
                gold_value=gold_val,
                reason="unparseable_answer_line",
            )

    is_correct = pred_val == gold_val
    return GradeResult(
        is_correct=is_correct,
        parse_failed=False,
        extracted_raw=raw_line,
        extracted_value=pred_val,
        gold_value=gold_val,
        reason="exact_match" if is_correct else "wrong_value",
    )
