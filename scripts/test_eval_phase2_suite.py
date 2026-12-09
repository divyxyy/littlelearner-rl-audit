"""
CPU unit tests for Phase 2 frozen test-suite evaluator (scripts/eval_phase2_suite.py).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from eval_phase2_suite import (
    compute_guessing_baseline,
    compute_suite_paired_deltas,
    ensure_strict_greedy_fields,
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


def test_dual_lenient_and_strict_backfill_family_slices_and_deltas() -> None:
    items = [
        {"id": "s1", "category": "symbolic_heldout", "template_family_id": "sym_fam_a", "answer": "4"},
        {"id": "s2", "category": "symbolic_heldout", "template_family_id": "sym_fam_b", "answer": "-6"},
        {
            "id": "w1",
            "category": "word_problem_multistep_linear",
            "equation_structure": "two_sided_contextual",
            "template_family_id": "wp_fam",
            "answer": "12",
        },
    ]
    # Legacy greedy records (no strict_* keys yet): s1 ends in "Answer: 4k" (lenient-only hit!)
    legacy_s1 = ensure_strict_greedy_fields(
        {
            "is_correct": True,
            "parse_failed": False,
            "wrong_math": False,
            "truncated": False,
            "completion_tokens": 90,
            "gold_answer": "4",
            "response_text": "Simplify to 4k.\nAnswer: 4k",
        }
    )
    assert legacy_s1["is_correct"] is True
    assert legacy_s1["strict_is_correct"] is False
    assert legacy_s1["strict_parse_failed"] is True
    assert legacy_s1["strict_reason"] == "non_scalar_answer_line"
    assert legacy_s1["lenient_only_match"] is True

    base_g = {
        "s1": {
            "is_correct": True,
            "parse_failed": False,
            "wrong_math": False,
            "truncated": False,
            "completion_tokens": 90,
            "gold_answer": "4",
            "response_text": "Answer: 4k",
        },
        "s2": {
            "is_correct": False,
            "parse_failed": False,
            "wrong_math": True,
            "truncated": False,
            "completion_tokens": 90,
            "gold_answer": "-6",
            "response_text": "Answer: 6",
        },
        "w1": {
            "is_correct": True,
            "parse_failed": False,
            "wrong_math": False,
            "truncated": False,
            "completion_tokens": 110,
            "gold_answer": "12",
            "response_text": "Answer: 12 hours",
        },
    }
    cand_g = {
        "s1": {
            "is_correct": True,
            "parse_failed": False,
            "wrong_math": False,
            "truncated": False,
            "completion_tokens": 95,
            "gold_answer": "4",
            "response_text": "Answer: 4",
        },
        "s2": {
            "is_correct": True,
            "parse_failed": False,
            "wrong_math": False,
            "truncated": False,
            "completion_tokens": 100,
            "gold_answer": "-6",
            "response_text": "Answer: -6y",
        },
        "w1": {
            "is_correct": True,
            "parse_failed": False,
            "wrong_math": False,
            "truncated": False,
            "completion_tokens": 115,
            "gold_answer": "12",
            "response_text": "Answer: 12",
        },
    }
    base_s = {
        "s1": {
            "n_samples": 64,
            "num_correct": 1,
            "num_parse_failed": 3,
            "num_wrong_math": 60,
            "strict_num_correct": 0,
            "strict_num_parse_failed": 4,
            "strict_num_wrong_math": 60,
            "num_lenient_only_matches": 1,
            "num_truncated": 0,
            "completion_tokens": 6400,
        },
        "s2": {
            "n_samples": 64,
            "num_correct": 0,
            "num_parse_failed": 4,
            "num_wrong_math": 60,
            "strict_num_correct": 0,
            "strict_num_parse_failed": 4,
            "strict_num_wrong_math": 60,
            "num_lenient_only_matches": 0,
            "num_truncated": 0,
            "completion_tokens": 6400,
        },
        "w1": {
            "n_samples": 64,
            "num_correct": 64,
            "num_parse_failed": 0,
            "num_wrong_math": 0,
            "strict_num_correct": 64,
            "strict_num_parse_failed": 0,
            "strict_num_wrong_math": 0,
            "num_lenient_only_matches": 0,
            "num_truncated": 0,
            "completion_tokens": 6400,
        },
    }
    cand_s = {
        "s1": {
            "n_samples": 64,
            "num_correct": 16,
            "num_parse_failed": 0,
            "num_wrong_math": 48,
            "strict_num_correct": 16,
            "strict_num_parse_failed": 0,
            "strict_num_wrong_math": 48,
            "num_lenient_only_matches": 0,
            "num_truncated": 0,
            "completion_tokens": 6400,
        },
        "s2": {
            "n_samples": 64,
            "num_correct": 2,
            "num_parse_failed": 2,
            "num_wrong_math": 60,
            "strict_num_correct": 0,
            "strict_num_parse_failed": 4,
            "strict_num_wrong_math": 60,
            "num_lenient_only_matches": 2,
            "num_truncated": 0,
            "completion_tokens": 6400,
        },
        "w1": {
            "n_samples": 64,
            "num_correct": 64,
            "num_parse_failed": 0,
            "num_wrong_math": 0,
            "strict_num_correct": 64,
            "strict_num_parse_failed": 0,
            "strict_num_wrong_math": 0,
            "num_lenient_only_matches": 0,
            "num_truncated": 0,
            "completion_tokens": 6400,
        },
    }

    summary = summarize_suite_metrics("sealed_transfer", items, cand_g, cand_s, k_eval=64)
    assert summary["overall"]["greedy_pass1_pct"] == pytest.approx(100.0)
    assert summary["overall"]["strict_greedy_pass1_pct"] == pytest.approx(66.67)
    assert summary["overall"]["lenient_only_greedy_hits"] == 1
    assert summary["overall"]["sampled_pass64_pct"] == pytest.approx(100.0)
    assert summary["overall"]["strict_sampled_pass64_pct"] == pytest.approx(66.67)
    assert summary["overall"]["lenient_only_sampled_items"] == 1
    assert summary["overall"]["lenient_only_sampled_samples"] == 2
    assert "sym:sym_fam_a" in summary["slices"]
    assert "sym:sym_fam_b" in summary["slices"]
    assert summary["slices"]["sym:sym_fam_a"]["strict_greedy_pass1_pct"] == pytest.approx(100.0)
    assert summary["slices"]["sym:sym_fam_b"]["strict_greedy_pass1_pct"] == pytest.approx(0.0)
    assert summary["slices"]["sym:sym_fam_b"]["lenient_only_sampled_items"] == 1

    deltas = compute_suite_paired_deltas(items, base_g, cand_g, base_s, cand_s, k_eval=64)
    # Lenient greedy: base had s1+w1 (2/3), cand has s1+s2+w1 (3/3) -> +33.33pp
    assert deltas["greedy_delta_pp"] == pytest.approx(33.33)
    # Strict greedy: base had w1 (1/3), cand has s1+w1 (2/3) -> +33.33pp
    assert deltas["strict_greedy_wins_vs_base"] == 1
    assert deltas["strict_greedy_losses_vs_base"] == 0
    assert deltas["strict_greedy_delta_pp"] == pytest.approx(33.33)
    # Strict sampled pass@64: base had w1 (1/3), cand has s1+w1 (2/3) -> +33.33pp
    assert deltas["strict_sampled_pass64_delta_pp"] == pytest.approx(33.33)


def test_sealed_suite_exposes_all_six_symbolic_families() -> None:
    suites = load_eval_suites(
        sealed_jsonl=REPO_ROOT / "data/phase2/sealed_transfer_test.jsonl",
        manifest_csv=REPO_ROOT / "data/mathcamps_filtered_manifest.csv",
        grade5_jsonl=REPO_ROOT / "data/phase2/grade5_retention.jsonl",
        selected_suites=["sealed_transfer"],
    )
    summary = summarize_suite_metrics("sealed_transfer", suites["sealed_transfer"], {}, {}, k_eval=64)
    sym_slices = sorted(k for k in summary["slices"] if k.startswith("sym:"))
    assert len(sym_slices) == 6
    assert sum(summary["slices"][k]["n_items"] for k in sym_slices) == 60
