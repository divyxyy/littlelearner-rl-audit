"""
CPU unit tests for Phase 2 frozen test-suite evaluator (scripts/eval_phase2_suite.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_phase2_suite import (
    compute_guessing_baseline,
    compute_suite_paired_deltas,
    load_eval_suites,
    load_mathcamps_g8_items,
    summarize_suite_metrics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_all_three_frozen_suites_exact_counts() -> None:
    suites = load_eval_suites(
        sealed_jsonl=REPO_ROOT / "data/phase2/sealed_transfer_test.jsonl",
        manifest_csv=REPO_ROOT / "data/mathcamps_filtered_manifest.csv",
        grade5_jsonl=REPO_ROOT / "data/phase2/grade5_retention.jsonl",
    )
    assert len(suites["sealed_transfer"]) == 100
    assert len(suites["mathcamps_g8"]) == 100
    assert len(suites["grade5_retention"]) == 678
    assert all(it["standard"] == "8.EE.C.7" for it in suites["mathcamps_g8"])
    assert all(it["question"] and it["answer"] for s in suites.values() for it in s)


def test_preregistered_guessing_baseline_matches_protocol() -> None:
    suites = load_eval_suites(
        sealed_jsonl=REPO_ROOT / "data/phase2/sealed_transfer_test.jsonl",
        manifest_csv=REPO_ROOT / "data/mathcamps_filtered_manifest.csv",
        grade5_jsonl=REPO_ROOT / "data/phase2/grade5_retention.jsonl",
        selected_suites=["sealed_transfer"],
    )
    sealed = suites["sealed_transfer"]
    sym = [it for it in sealed if it["category"] == "symbolic_heldout"]
    wp = [it for it in sealed if it["category"] == "word_problem_multistep_linear"]

    # Matches protocol.md §2.6 exact pre-registered coverage numbers
    assert compute_guessing_baseline(sealed, 64) == {"n_items": 100, "hits": 37, "coverage_pct": 37.0}
    assert compute_guessing_baseline(sym, 64) == {"n_items": 60, "hits": 4, "coverage_pct": 6.67}
    assert compute_guessing_baseline(wp, 64) == {"n_items": 40, "hits": 33, "coverage_pct": 82.5}


def test_summarize_sealed_slices_and_paired_deltas() -> None:
    items = [
        {"id": "s1", "category": "symbolic_heldout", "answer": "5"},
        {"id": "s2", "category": "symbolic_heldout", "answer": "-3/4"},
        {"id": "w1", "category": "word_problem_multistep_linear", "equation_structure": "two_sided_contextual", "answer": "12"},
        {"id": "w2", "category": "word_problem_multistep_linear", "equation_structure": "one_sided_fixed_total", "answer": "20"},
    ]
    base_g = {
        "s1": {"is_correct": False, "parse_failed": False, "wrong_math": True, "truncated": False, "completion_tokens": 120},
        "s2": {"is_correct": False, "parse_failed": True, "wrong_math": False, "truncated": False, "completion_tokens": 100},
        "w1": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 150},
        "w2": {"is_correct": False, "parse_failed": False, "wrong_math": True, "truncated": True, "completion_tokens": 512},
    }
    cand_g = {
        "s1": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 110},
        "s2": {"is_correct": False, "parse_failed": False, "wrong_math": True, "truncated": False, "completion_tokens": 130},
        "w1": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 140},
        "w2": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 180},
    }
    base_s = {
        "s1": {"n_samples": 64, "num_correct": 0, "num_parse_failed": 4, "num_wrong_math": 60, "num_truncated": 0, "completion_tokens": 6400},
        "s2": {"n_samples": 64, "num_correct": 0, "num_parse_failed": 10, "num_wrong_math": 54, "num_truncated": 0, "completion_tokens": 6400},
        "w1": {"n_samples": 64, "num_correct": 64, "num_parse_failed": 0, "num_wrong_math": 0, "num_truncated": 0, "completion_tokens": 6400},
        "w2": {"n_samples": 64, "num_correct": 0, "num_parse_failed": 0, "num_wrong_math": 64, "num_truncated": 0, "completion_tokens": 6400},
    }
    cand_s = {
        "s1": {"n_samples": 64, "num_correct": 16, "num_parse_failed": 0, "num_wrong_math": 48, "num_truncated": 0, "completion_tokens": 6400},
        "s2": {"n_samples": 64, "num_correct": 0, "num_parse_failed": 2, "num_wrong_math": 62, "num_truncated": 0, "completion_tokens": 6400},
        "w1": {"n_samples": 64, "num_correct": 64, "num_parse_failed": 0, "num_wrong_math": 0, "num_truncated": 0, "completion_tokens": 6400},
        "w2": {"n_samples": 64, "num_correct": 32, "num_parse_failed": 0, "num_wrong_math": 32, "num_truncated": 0, "completion_tokens": 6400},
    }

    summary = summarize_suite_metrics("sealed_transfer", items, cand_g, cand_s, k_eval=64)
    assert summary["overall"]["greedy_pass1_pct"] == pytest.approx(75.0)
    assert summary["overall"]["sampled_pass64_pct"] == pytest.approx(75.0)
    assert summary["overall"]["n_dead_0"] == 1
    assert summary["overall"]["n_active_mixed"] == 2
    assert summary["overall"]["n_saturated"] == 1
    assert summary["slices"]["symbolic_heldout"]["greedy_pass1_pct"] == pytest.approx(50.0)
    assert summary["slices"]["word_problem_multistep_linear"]["greedy_pass1_pct"] == pytest.approx(100.0)
    assert summary["slices"]["wp:two_sided_contextual"]["n_items"] == 1
    assert summary["slices"]["wp:one_sided_fixed_total"]["n_items"] == 1

    deltas = compute_suite_paired_deltas(items, base_g, cand_g, base_s, cand_s, k_eval=64)
    assert deltas["greedy_wins_vs_base"] == 2
    assert deltas["greedy_losses_vs_base"] == 0
    assert deltas["greedy_delta_pp"] == pytest.approx(50.0)
    assert deltas["sampled_pass64_delta_pp"] == pytest.approx(50.0)
