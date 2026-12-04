"""
CPU unit tests for Step 2.3 GRPO training & segmented re-banding utilities
(scripts/train_grpo.py and scripts/reband_pool.py).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from reband_pool import filter_active_band
from train_grpo import (
    TELEMETRY_FIELDS,
    RolloutTokenTracker,
    append_telemetry_row,
    build_grpo_rows,
    find_latest_checkpoint,
    format_milestone_label,
    pending_milestones_crossed,
)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def test_build_grpo_rows_raw_prompt_and_no_answer_leak() -> None:
    items = [
        {"id": "train_r1_0001", "question": "Solve for x: 3x + 5 = 20", "answer": "5", "template_family_id": "r1_twostep_left"},
        {"id": "train_r2_0001", "question": "Solve for n: 4n - 2 = 2n + 8", "answer": "5", "template_family_id": "r2_both_sides_pos"},
    ]
    rows = build_grpo_rows(items, repeat_factor=2, seed=42)
    assert len(rows) == 4
    for r in rows:
        assert r["prompt"][0]["role"] == "user"
        assert "Answer:" not in r["prompt"][0]["content"]
        assert r["answer"] == "5"

    with pytest.raises(ValueError, match="Answer:"):
        build_grpo_rows([{"id": "bad", "question": "Solve x=1. Answer: <number>", "answer": "1"}])


def test_rollout_token_tracker_counts_and_state_restore() -> None:
    tok = _DummyTokenizer()
    tracker = RolloutTokenTracker(tok, group_size=2, max_completion_length=10)

    completions = [
        "Step one divide both sides.\nAnswer: 7",      # 7 words -> 7 tokens, correct
        "one two three four five six seven eight nine ten",  # 10 words -> truncated + parse fail
    ]
    prompts = [
        [{"role": "user", "content": "Solve for x: 2x = 14"}],
        [{"role": "user", "content": "Solve for x: 2x = 14"}],
    ]
    rewards = tracker(
        completions=completions,
        answer=["7", "7"],
        prompts=prompts,
        item_id=["id_1", "id_1"],
    )
    assert rewards == [1.0, 0.0]
    assert tracker.cumulative_completion_tokens == 17  # 7 + 10 (strictly completion tokens!)
    assert tracker.cumulative_prompt_tokens == 12      # 6 + 6 (tracked separately!)
    assert tracker.last_batch_truncation_rate == pytest.approx(0.5)
    assert tracker.total_prompt_draws == 1
    assert tracker.unique_prompt_ids == {"id_1"}

    saved = tracker.state_dict(current_session_wall_sec=12.5)
    restored = RolloutTokenTracker(tok, group_size=2, max_completion_length=10)
    restored.load_state_dict(saved)
    assert restored.cumulative_completion_tokens == 17
    assert restored.prior_wall_time_sec == pytest.approx(12.5)
    assert restored.unique_prompt_ids == {"id_1"}


def test_milestones_and_checkpoint_discovery(tmp_path: Path) -> None:
    milestones = [5_000_000, 20_000_000, 50_000_000]
    saved: set[int] = set()
    assert pending_milestones_crossed(4_999_999, milestones, saved) == []
    assert pending_milestones_crossed(5_100_000, milestones, saved) == [5_000_000]
    saved.add(5_000_000)
    assert pending_milestones_crossed(21_000_000, milestones, saved) == [20_000_000]
    assert format_milestone_label(5_000_000) == "5M"
    assert format_milestone_label(500_000) == "500K"

    assert find_latest_checkpoint(tmp_path) is None
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-20").mkdir()
    (tmp_path / "milestones").mkdir()
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-50"


def test_append_telemetry_row_and_filter_active_band(tmp_path: Path) -> None:
    jpath = tmp_path / "telemetry.jsonl"
    cpath = tmp_path / "telemetry.csv"
    row = {k: 0 for k in TELEMETRY_FIELDS}
    row["step"] = 10
    row["cumulative_generated_completion_tokens"] = 12345
    append_telemetry_row(jpath, cpath, row)

    loaded = json.loads(jpath.read_text(encoding="utf-8").strip())
    assert loaded["cumulative_generated_completion_tokens"] == 12345
    with cpath.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["step"] == "10"

    pool = [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}]
    rollouts = {
        "a": {"num_correct": 0, "n_samples": 16},
        "b": {"num_correct": 1, "n_samples": 16},
        "c": {"num_correct": 15, "n_samples": 16},
        "d": {"num_correct": 16, "n_samples": 16},
    }
    active = filter_active_band(pool, rollouts, min_correct=1, max_correct=15)
    assert [x["id"] for x in active] == ["b", "c"]
