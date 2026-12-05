"""
CPU unit tests for Step 2.4c dev ablation evaluator (scripts/eval_phase2_dev.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_phase2_dev import (
    compute_paired_deltas,
    is_peft_adapter_dir,
    parse_checkpoint_specs,
    read_adapter_base_model,
    summarize_checkpoint_metrics,
)


def test_parse_checkpoint_specs_valid_and_invalid() -> None:
    specs = parse_checkpoint_specs(["base=littlelearner/littlelearner-1.3b-chatty", "full=/tmp/ckpt"])
    assert specs == [
        ("base", "littlelearner/littlelearner-1.3b-chatty"),
        ("full", "/tmp/ckpt"),
    ]
    with pytest.raises(ValueError, match="expected"):
        parse_checkpoint_specs(["missing_equals"])
    with pytest.raises(ValueError, match="Duplicate"):
        parse_checkpoint_specs(["a=/x", "a=/y"])


def test_peft_adapter_detection(tmp_path: Path) -> None:
    assert not is_peft_adapter_dir(str(tmp_path))
    assert not is_peft_adapter_dir("littlelearner/littlelearner-1.3b-chatty")

    adapter_dir = tmp_path / "lora_ckpt"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "littlelearner/littlelearner-1.3b-chatty", "r": 64}),
        encoding="utf-8",
    )
    assert is_peft_adapter_dir(str(adapter_dir))
    assert read_adapter_base_model(adapter_dir) == "littlelearner/littlelearner-1.3b-chatty"


def test_summarize_and_paired_deltas() -> None:
    items = [
        {"id": "i1", "rung": 1},
        {"id": "i2", "rung": 1},
        {"id": "i3", "rung": 2},
        {"id": "i4", "rung": 3},
    ]
    base_g = {
        "i1": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 100},
        "i2": {"is_correct": False, "parse_failed": True, "wrong_math": False, "truncated": False, "completion_tokens": 120},
        "i3": {"is_correct": False, "parse_failed": False, "wrong_math": True, "truncated": True, "completion_tokens": 512},
        "i4": {"is_correct": False, "parse_failed": False, "wrong_math": True, "truncated": False, "completion_tokens": 200},
    }
    cand_g = {
        "i1": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 90},
        "i2": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 110},
        "i3": {"is_correct": True, "parse_failed": False, "wrong_math": False, "truncated": False, "completion_tokens": 150},
        "i4": {"is_correct": False, "parse_failed": False, "wrong_math": True, "truncated": False, "completion_tokens": 180},
    }
    base_s = {
        "i1": {"n_samples": 16, "num_correct": 16, "num_parse_failed": 0, "num_wrong_math": 0, "num_truncated": 0, "completion_tokens": 1600},
        "i2": {"n_samples": 16, "num_correct": 2, "num_parse_failed": 4, "num_wrong_math": 10, "num_truncated": 0, "completion_tokens": 1600},
        "i3": {"n_samples": 16, "num_correct": 0, "num_parse_failed": 0, "num_wrong_math": 16, "num_truncated": 0, "completion_tokens": 1600},
        "i4": {"n_samples": 16, "num_correct": 0, "num_parse_failed": 0, "num_wrong_math": 16, "num_truncated": 0, "completion_tokens": 1600},
    }
    cand_s = {
        "i1": {"n_samples": 16, "num_correct": 16, "num_parse_failed": 0, "num_wrong_math": 0, "num_truncated": 0, "completion_tokens": 1600},
        "i2": {"n_samples": 16, "num_correct": 8, "num_parse_failed": 0, "num_wrong_math": 8, "num_truncated": 0, "completion_tokens": 1600},
        "i3": {"n_samples": 16, "num_correct": 4, "num_parse_failed": 0, "num_wrong_math": 12, "num_truncated": 0, "completion_tokens": 1600},
        "i4": {"n_samples": 16, "num_correct": 0, "num_parse_failed": 0, "num_wrong_math": 16, "num_truncated": 0, "completion_tokens": 1600},
    }

    m = summarize_checkpoint_metrics(items, cand_g, cand_s, k_eval=16)
    assert m["overall"]["greedy_pass1_pct"] == pytest.approx(75.0)
    assert m["overall"]["sampled_pass16_pct"] == pytest.approx(75.0)
    assert m["overall"]["n_dead_0"] == 1
    assert m["overall"]["n_active_mixed"] == 2
    assert m["overall"]["n_saturated"] == 1
    assert m["by_rung"]["1"]["greedy_pass1_pct"] == pytest.approx(100.0)
    assert m["by_rung"]["2"]["greedy_pass1_pct"] == pytest.approx(100.0)
    assert m["by_rung"]["3"]["greedy_pass1_pct"] == pytest.approx(0.0)

    deltas = compute_paired_deltas(items, base_g, cand_g, base_s, cand_s, k_eval=16)
    assert deltas["greedy_wins_vs_base"] == 2
    assert deltas["greedy_losses_vs_base"] == 0
    assert deltas["greedy_delta_pp"] == pytest.approx(50.0)
    assert deltas["sampled_pass16_delta_pp"] == pytest.approx(25.0)
