"""
Unit tests for scripts/grader.py covering exact equivalence, MathCAMPS
trailing-zero floats, fractions, parse failures, and prompt-echo traps.

Run locally:
    pytest scripts/test_grader.py -v
"""

from grader import grade_response


def test_mathcamps_trailing_zeros_match():
    res = grade_response("Step 1: 96.8 * 93.3 = 9031.44.\nAnswer: 9031.44", "9031.44000000000")
    assert res.is_correct is True
    assert res.parse_failed is False


def test_integer_matches_decimal_gold():
    res = grade_response("We divide 54020 by 730.\nAnswer: 74", "74.0000000000000")
    assert res.is_correct is True
    assert res.parse_failed is False


def test_equivalent_fractions_and_decimals():
    assert grade_response("Answer: 38/26", "19/13").is_correct is True
    assert grade_response("Answer: 0.5", "1/2").is_correct is True
    assert grade_response("Answer: 1 1/2", "3/2").is_correct is True
    assert grade_response("Answer: -2 1/4", "-9/4").is_correct is True


def test_units_and_currency_on_answer_line():
    res = grade_response("John has $34.843 left.\nAnswer: $34.843", "34.8430000000000")
    assert res.is_correct is True
    assert res.parse_failed is False

    res2 = grade_response("Total is 93.8 hours.\nAnswer: 93.8 hours", "93.8000000000000")
    assert res2.is_correct is True


def test_wrong_sign_rejected():
    res = grade_response("Answer: -19/13", "19/13")
    assert res.is_correct is False
    assert res.parse_failed is False
    assert res.reason == "wrong_value"


def test_correct_in_reasoning_but_wrong_final_answer():
    resp = "First we get 67/56, wait let me check, actually it is 67/55.\nAnswer: 67/55"
    res = grade_response(resp, "67/56")
    assert res.is_correct is False
    assert res.parse_failed is False


def test_echoed_prompt_without_answer_line_is_parse_failure():
    resp = "Solve for x in 111 = 54 + 39*x. The answer might be 19/13."
    res = grade_response(resp, "19/13")
    assert res.is_correct is False
    assert res.parse_failed is True
    assert res.reason == "missing_answer_line"


def test_conflicting_numbers_on_answer_line_rejected():
    res = grade_response("Answer: 12 or 14", "12")
    assert res.is_correct is False
    assert res.parse_failed is True
    assert res.reason == "conflicting_numbers_in_answer_line"


def test_uses_last_answer_line_if_self_corrected():
    resp = "Answer: 10\nWait, I forgot to carry the 1.\nAnswer: 12"
    res = grade_response(resp, "12")
    assert res.is_correct is True
    assert res.parse_failed is False


def test_strict_scalar_rejects_symbolic_expressions_while_lenient_preserves_legacy():
    # Documented audit cases: lenient fallback accepted "4k" and "-6y", strict must reject
    for payload, gold in [
        ("Answer: 4k", "4"),
        ("Answer: -6y", "-6"),
        ("Answer: 4 k", "4"),
        ("Answer: x = 4k", "4"),
        ("Answer: 4*k", "4"),
        ("Answer: 4 + x", "4"),
        ("Answer: 4/k", "4"),
    ]:
        lenient = grade_response(payload, gold, strict_scalar=False)
        strict = grade_response(payload, gold, strict_scalar=True)
        assert lenient.is_correct is True
        assert strict.is_correct is False
        assert strict.parse_failed is True
        assert strict.reason == "non_scalar_answer_line"

    # Unsolved equation with 2 numbers should still fail as conflicting numbers
    eq_strict = grade_response("Answer: 2x = 8", "8", strict_scalar=True)
    assert eq_strict.is_correct is False
    assert eq_strict.parse_failed is True
    assert eq_strict.reason == "conflicting_numbers_in_answer_line"


def test_strict_scalar_accepts_clean_scalars_assignments_and_units():
    assert grade_response("Answer: 4", "4", strict_scalar=True).is_correct is True
    assert grade_response("Answer: -6", "-6", strict_scalar=True).is_correct is True
    assert grade_response("Answer: x = 4", "4", strict_scalar=True).is_correct is True
    assert grade_response("Answer: k = -19/13", "-19/13", strict_scalar=True).is_correct is True
    assert grade_response("Answer: $34.843", "34.843", strict_scalar=True).is_correct is True
    assert grade_response("Answer: -$34.84", "-34.84", strict_scalar=True).is_correct is True
    assert grade_response("Answer: - $34.84 dollars", "-34.84", strict_scalar=True).is_correct is True
    assert grade_response("Answer: -$-34", "-34", strict_scalar=True).is_correct is False
    assert grade_response("Answer: 93.8 hours.", "93.8", strict_scalar=True).is_correct is True
    assert grade_response("Answer: 1 1/2 cups", "3/2", strict_scalar=True).is_correct is True
    assert grade_response("Answer: 40%", "40", strict_scalar=True).is_correct is True
    assert grade_response("Answer: **-9/4**", "-2.25", strict_scalar=True).is_correct is True
