"""
CPU unit tests for Phase 2 statistical analysis helpers (analysis/analyze_phase2.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "analysis") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "analysis"))

from analyze_phase2 import classify_answer_type, paired_bootstrap_ci  # noqa: E402


def test_classify_answer_type_distinguishes_signs_and_fractions() -> None:
    assert classify_answer_type("12") == "pos_int"
    assert classify_answer_type("0") == "zero"
    assert classify_answer_type("-7") == "neg_int"
    assert classify_answer_type("3/4") == "pos_fraction"
    assert classify_answer_type("-19/13") == "neg_fraction"
    assert classify_answer_type("2.5") == "pos_fraction"
    assert classify_answer_type("-0.25") == "neg_fraction"


def test_paired_bootstrap_ci_item_and_cluster_levels() -> None:
    # Constant +0.10 difference -> exact +10.0pp with [10.0, 10.0] CI
    deltas = np.full(20, 0.10)
    ci_item = paired_bootstrap_ci(deltas, clusters=None, n_boot=500, seed=7)
    assert ci_item["mean_pp"] == pytest.approx(10.0)
    assert ci_item["ci_low_pp"] == pytest.approx(10.0)
    assert ci_item["ci_high_pp"] == pytest.approx(10.0)

    # Single cluster cannot estimate between-cluster variance
    ci_single = paired_bootstrap_ci(deltas, clusters=["mc_8.EE.C.7"] * 20, n_boot=500, seed=7)
    assert ci_single["mean_pp"] == pytest.approx(10.0)
    assert ci_single["ci_low_pp"] is None
    assert ci_single["ci_high_pp"] is None
    assert ci_single["n_clusters"] == 1

    # Multi-cluster ratio estimator with 2 distinct clusters
    mixed = np.array([0.0] * 10 + [0.2] * 10)
    clusters = ["fam_a"] * 10 + ["fam_b"] * 10
    ci_clust = paired_bootstrap_ci(mixed, clusters=clusters, n_boot=2000, seed=7)
    assert ci_clust["mean_pp"] == pytest.approx(10.0)
    assert ci_clust["n_clusters"] == 2
    assert ci_clust["ci_low_pp"] == pytest.approx(0.0)
    assert ci_clust["ci_high_pp"] == pytest.approx(20.0)
