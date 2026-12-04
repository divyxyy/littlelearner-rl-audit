"""
Verification test suite for Phase 2 synthetic splits (Step 2.1).

Audits all five data/phase2/*.jsonl files against LittleLearner Appendix C.2.1
standards, grader round-trip compatibility, and strict cross-split disjointness.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from generate_algebra_splits import (
    answer_in_question_literal,
    answer_in_question_verbatim,
    normalize_question,
    verify_linear_solution,
)
from grader import grade_response, parse_numeric
from sealed_word_problems import build_sealed_word_problems

ROOT = Path(__file__).resolve().parent.parent
PHASE2_DIR = ROOT / "data" / "phase2"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_split_counts_and_rung_balance() -> None:
    train = load_jsonl(PHASE2_DIR / "train_pool.jsonl")
    dev = load_jsonl(PHASE2_DIR / "dev_split.jsonl")
    sealed = load_jsonl(PHASE2_DIR / "sealed_transfer_test.jsonl")
    k5 = load_jsonl(PHASE2_DIR / "k5_control_train.jsonl")
    g5 = load_jsonl(PHASE2_DIR / "grade5_retention.jsonl")

    assert len(train) == 4500
    assert Counter(r["rung"] for r in train) == {1: 1500, 2: 1500, 3: 1500}

    assert len(dev) == 180
    assert Counter(r["rung"] for r in dev) == {1: 60, 2: 60, 3: 60}

    assert len(sealed) == 100
    assert Counter(r["category"] for r in sealed) == {
        "symbolic_heldout": 60,
        "word_problem_multistep_linear": 40,
    }
    wp_rows = [r for r in sealed if r["category"] == "word_problem_multistep_linear"]
    assert Counter(r["equation_structure"] for r in wp_rows) == {
        "two_sided_contextual": 28,
        "one_sided_fixed_total": 11,
        "verbal_equation_translation": 1,
    }

    assert len(k5) == 4500
    assert len(g5) == 678


def test_strict_cross_split_and_external_disjointness() -> None:
    train = load_jsonl(PHASE2_DIR / "train_pool.jsonl")
    dev = load_jsonl(PHASE2_DIR / "dev_split.jsonl")
    sealed = load_jsonl(PHASE2_DIR / "sealed_transfer_test.jsonl")
    k5 = load_jsonl(PHASE2_DIR / "k5_control_train.jsonl")
    g5 = load_jsonl(PHASE2_DIR / "grade5_retention.jsonl")

    # Disjoint question sets across all 5 Phase 2 splits
    split_sets = {
        "train": {normalize_question(r["question"]) for r in train},
        "dev": {normalize_question(r["question"]) for r in dev},
        "sealed": {normalize_question(r["question"]) for r in sealed},
        "k5": {normalize_question(r["question"]) for r in k5},
        "g5": {normalize_question(r["question"]) for r in g5},
    }
    names = list(split_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_sets[names[i]] & split_sets[names[j]]
            assert not overlap, f"Overlap between {names[i]} and {names[j]}: {len(overlap)}"

    # Zero overlap of train/dev/sealed/k5 with MathCAMPS manifest or tutor_clean_grade8
    mc_df = pd.read_csv(ROOT / "data" / "mathcamps_filtered_manifest.csv")
    mc_qs = {normalize_question(str(q)) for q in mc_df["statement"].dropna()}
    tutor_qs = {
        normalize_question(r["question"])
        for r in load_jsonl(ROOT / "data" / "tutor_clean_grade8.jsonl")
    }
    external = mc_qs | tutor_qs
    for name in ["train", "dev", "sealed", "k5"]:
        assert not (split_sets[name] & external), f"{name} overlaps MathCAMPS or tutor_clean_grade8!"

    # Strict template_family_id disjointness between train/dev and sealed_transfer_test
    train_dev_fams = {r["template_family_id"] for r in train} | {r["template_family_id"] for r in dev}
    sealed_fams = {r["template_family_id"] for r in sealed}
    assert not (train_dev_fams & sealed_fams)


def test_littlelearner_appendix_c21_standards_and_grader_roundtrip() -> None:
    for fname in [
        "train_pool.jsonl",
        "dev_split.jsonl",
        "sealed_transfer_test.jsonl",
        "k5_control_train.jsonl",
        "grade5_retention.jsonl",
    ]:
        recs = load_jsonl(PHASE2_DIR / fname)
        for r in recs:
            if fname != "grade5_retention.jsonl":
                assert "Answer:" not in r["question"], f"Format suffix leaked into prompt: {r['id']}"
            gold_val = parse_numeric(r["answer"])
            assert gold_val is not None
            if fname != "grade5_retention.jsonl":
                assert not answer_in_question_verbatim(r["question"], gold_val), f"Verbatim leak in {r['id']}"
            res = grade_response(f"Step 1...\nAnswer: {r['answer']}", r["answer"])
            assert res.is_correct and not res.parse_failed

    # K-5 control pool: every Common Core standard has >= 30 unique gold answers
    k5 = load_jsonl(PHASE2_DIR / "k5_control_train.jsonl")
    by_std: dict[str, set[str]] = {}
    for r in k5:
        by_std.setdefault(r["standard"], set()).add(r["answer"])
    for std, ans_set in by_std.items():
        assert len(ans_set) >= 30, f"K-5 standard {std} has <30 unique answers ({len(ans_set)})"


def test_sealed_word_problems_exact_substitution_and_entropy() -> None:
    specs = build_sealed_word_problems()
    assert len(specs) == 40
    unique_golds = set()
    for spec in specs:
        verify_linear_solution(spec.lhs_fn, spec.rhs_fn, spec.gold)
        assert spec.gold > 0, f"Word problem {spec.item_id} has non-positive answer {spec.gold}"
        assert not answer_in_question_verbatim(spec.question, spec.gold)
        assert not answer_in_question_literal(spec.question, spec.gold)
        unique_golds.add(spec.gold)
    assert len(unique_golds) >= 30
    assert len(unique_golds) == 40  # Maximal entropy: all 40 distinct
