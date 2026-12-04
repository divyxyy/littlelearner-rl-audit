"""
Unit tests for scripts/reward_verifier.py (Step 2.2 deterministic binary verifier).
"""

from __future__ import annotations

import pytest

from reward_verifier import (
    BinaryMathReward,
    binary_math_reward,
    compute_zero_variance_fraction,
    extract_completion_text,
)


def test_binary_reward_plain_strings_and_telemetry_separation() -> None:
    verifier = BinaryMathReward(group_size=4)
    completions = [
        "Step 1: subtract 3.\nAnswer: 17/10",       # exact match -> 1.0
        "Step 1: simplify.\nAnswer: 1.7",           # equivalent decimal -> 1.0
        "Step 1: wrong arithmetic.\nAnswer: 2.5",   # wrong math -> 0.0 (not parse fail)
        "I think the answer might be 1.7",          # missing Answer: line -> 0.0 (parse fail)
    ]
    golds = ["17/10", "17/10", "17/10", "17/10"]

    rewards = verifier(completions=completions, answer=golds)
    assert rewards == [1.0, 1.0, 0.0, 0.0]

    stats = verifier.last_batch_stats()
    assert stats["n_total"] == 4
    assert stats["n_correct"] == 2
    assert stats["n_wrong_math"] == 1
    assert stats["n_parse_failed"] == 1
    assert stats["reward_rate"] == pytest.approx(0.5)
    assert stats["parse_failure_rate"] == pytest.approx(0.25)
    assert stats["wrong_math_rate"] == pytest.approx(0.25)
    assert stats["zero_variance_group_fraction"] == pytest.approx(0.0)


def test_trl_conversational_completion_format() -> None:
    verifier = BinaryMathReward(group_size=2)
    completions = [
        [{"role": "assistant", "content": "Divide by 4.\nAnswer: -19/13"}],
        [{"role": "assistant", "content": "Multiply.\nAnswer: 12 or 14"}],
    ]
    golds = ["-38/26", "-38/26"]
    rewards = verifier(completions=completions, answer=golds, extra_trl_col=["ignored", "ignored"])
    assert rewards == [1.0, 0.0]

    stats = verifier.last_batch_stats()
    assert stats["n_correct"] == 1
    assert stats["n_parse_failed"] == 1
    assert stats["n_wrong_math"] == 0
    assert stats["reason_counts"]["conflicting_numbers_in_answer_line"] == 1


def test_zero_variance_group_fraction() -> None:
    # 3 groups of 4: all-zero, mixed, all-one -> 2/3 zero variance
    rewards = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert compute_zero_variance_fraction(rewards, group_size=4) == pytest.approx(2 / 3)
    assert compute_zero_variance_fraction(rewards, group_size=5) is None


def test_stateless_wrapper_and_cumulative_tracking() -> None:
    assert binary_math_reward(["Answer: 42", "Answer: 41"], answer=["42", "42"]) == [1.0, 0.0]

    v = BinaryMathReward()
    v(["Answer: 5"], gold_answer=["5"])
    v(["No line here"], gold_answer=["5"])
    cum = v.cumulative_stats()
    assert cum["n_total"] == 2
    assert cum["n_correct"] == 1
    assert cum["n_parse_failed"] == 1
    assert cum["n_wrong_math"] == 0


def test_extract_completion_text_variants() -> None:
    assert extract_completion_text("hello") == "hello"
    assert extract_completion_text({"role": "assistant", "content": "Answer: 3"}) == "Answer: 3"
    assert (
        extract_completion_text(
            [
                {"role": "user", "content": "Solve x=3"},
                {"role": "assistant", "content": "Answer: 3"},
            ]
        )
        == "Answer: 3"
    )


def test_banding_summary_buckets() -> None:
    from run_phase2_banding_diag import pass_at_k_unbiased, select_items, summarize_records

    assert pass_at_k_unbiased(16, 0, 16) == 0.0
    assert pass_at_k_unbiased(16, 1, 16) == 1.0
    assert pass_at_k_unbiased(16, 8, 1) == pytest.approx(0.5)

    fake_records = [
        {
            "item_id": "d1",
            "rung": 1,
            "template_family_id": "r1_a",
            "n_samples": 16,
            "num_correct": 0,
            "num_parse_failed": 4,
            "num_wrong_math": 12,
            "num_truncated": 1,
            "completion_tokens": 1600,
        },
        {
            "item_id": "d2",
            "rung": 1,
            "template_family_id": "r1_a",
            "n_samples": 16,
            "num_correct": 5,
            "num_parse_failed": 1,
            "num_wrong_math": 10,
            "num_truncated": 0,
            "completion_tokens": 1400,
        },
        {
            "item_id": "d3",
            "rung": 1,
            "template_family_id": "r1_a",
            "n_samples": 16,
            "num_correct": 16,
            "num_parse_failed": 0,
            "num_wrong_math": 0,
            "num_truncated": 0,
            "completion_tokens": 1200,
        },
    ]
    rows = summarize_records(fake_records, "rung")
    assert len(rows) == 1
    r = rows[0]
    assert r["n_items"] == 3
    assert r["dead_0_of_n"] == 1
    assert r["mixed_1_to_15"] == 1
    assert r["saturated_all"] == 1
    assert r["completion_tokens"] == 4200

    # Smoke test selects 2 per rung
    items = [{"id": f"i{i}", "rung": (i % 3) + 1} for i in range(18)]
    assert len(select_items(items, smoke_test=True)) == 6
    assert len(select_items(items, smoke_test=False)) == 18
