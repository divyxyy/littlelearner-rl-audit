"""
CPU unit tests for Phase 2 Step 2.5 multi-cycle arm orchestrator (scripts/run_phase2_arm.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from run_phase2_arm import (
    DEFAULT_CYCLE_TARGETS,
    build_reband_cmd,
    build_train_cmd,
    compute_dataset_repeat,
    is_cycle_complete,
    is_reband_complete,
    mirror_cycle_milestones,
    resolve_cycle_schedule,
)


def test_resolve_cycle_schedule_full_and_capped() -> None:
    full = resolve_cycle_schedule(DEFAULT_CYCLE_TARGETS)
    assert len(full) == 11
    assert full[0] == (0, 5_000_000)
    assert full[1] == (1, 10_000_000)
    assert full[-1] == (10, 100_000_000)

    capped_exact = resolve_cycle_schedule(DEFAULT_CYCLE_TARGETS, stop_after_tokens=50_000_000)
    assert len(capped_exact) == 6
    assert capped_exact[-1] == (5, 50_000_000)

    capped_mid = resolve_cycle_schedule(DEFAULT_CYCLE_TARGETS, stop_after_tokens=15_000_000)
    assert capped_mid == [(0, 5_000_000), (1, 10_000_000), (2, 15_000_000)]

    with pytest.raises(ValueError, match="strictly increasing"):
        resolve_cycle_schedule([5_000_000, 5_000_000])


def test_compute_dataset_repeat_covers_max_steps() -> None:
    rep = compute_dataset_repeat(
        active_pool_size=557,
        max_steps=5000,
        per_device_train_batch_size=16,
        num_generations=16,
        gradient_accumulation_steps=4,
    )
    assert rep * 557 >= 5000 * 4

    rep_small = compute_dataset_repeat(
        active_pool_size=25,
        max_steps=5000,
        per_device_train_batch_size=16,
        num_generations=16,
        gradient_accumulation_steps=4,
    )
    assert rep_small * 25 >= 5000 * 4


def test_cycle_and_reband_completion_and_milestone_mirroring(tmp_path: Path) -> None:
    cycle_dir = tmp_path / "cycle_0"
    assert not is_cycle_complete(cycle_dir, 5_000_000)

    (cycle_dir / "final_checkpoint").mkdir(parents=True)
    (cycle_dir / "tracker_state.json").write_text(
        json.dumps({"cumulative_completion_tokens": 4_900_000}), encoding="utf-8"
    )
    assert not is_cycle_complete(cycle_dir, 5_000_000)

    (cycle_dir / "tracker_state.json").write_text(
        json.dumps({"cumulative_completion_tokens": 5_012_345}), encoding="utf-8"
    )
    assert is_cycle_complete(cycle_dir, 5_000_000)

    # Milestone mirroring
    m_src = cycle_dir / "milestones" / "milestone_5M"
    m_src.mkdir(parents=True)
    (m_src / "adapter_config.json").write_text("{}", encoding="utf-8")
    arm_milestones = tmp_path / "milestones"
    mirrored = mirror_cycle_milestones(cycle_dir, arm_milestones)
    assert len(mirrored) == 1
    assert (arm_milestones / "milestone_5M" / "adapter_config.json").is_file()

    # Reband completion requires BOTH active_band and report
    reband_dir = tmp_path / "reband"
    reband_dir.mkdir()
    assert not is_reband_complete(reband_dir, 1)
    (reband_dir / "active_band_cycle_1.jsonl").write_text("{}\n", encoding="utf-8")
    assert not is_reband_complete(reband_dir, 1)
    (reband_dir / "reband_cycle_1_report.json").write_text("{}", encoding="utf-8")
    assert is_reband_complete(reband_dir, 1)


def test_build_train_cmd_cycle0_vs_cycle1(tmp_path: Path) -> None:
    c0_cmd = build_train_cmd(
        python_exe="python3",
        scripts_dir=Path("scripts"),
        base_model="littlelearner/littlelearner-1.3b-chatty",
        train_jsonl=tmp_path / "active_0.jsonl",
        cycle_dir=tmp_path / "cycle_0",
        cycle=0,
        seed=42,
        target_tokens=5_000_000,
        milestones=[5_000_000, 20_000_000],
        dataset_repeat=45,
        max_steps=5000,
        prev_cycle_dir=None,
    )
    assert "--lora-r" in c0_cmd
    assert "--init-lora-adapter" not in c0_cmd
    assert "--resume-from-checkpoint" in c0_cmd

    c1_cmd = build_train_cmd(
        python_exe="python3",
        scripts_dir=Path("scripts"),
        base_model="littlelearner/littlelearner-1.3b-chatty",
        train_jsonl=tmp_path / "active_1.jsonl",
        cycle_dir=tmp_path / "cycle_1",
        cycle=1,
        seed=43,
        target_tokens=10_000_000,
        milestones=[5_000_000, 20_000_000],
        dataset_repeat=50,
        max_steps=5000,
        prev_cycle_dir=tmp_path / "cycle_0",
    )
    assert "--lora-r" not in c1_cmd
    assert "--init-lora-adapter" in c1_cmd
    assert str(tmp_path / "cycle_0" / "final_checkpoint") in c1_cmd
    assert "--init-tracker-state" in c1_cmd
    assert str(tmp_path / "cycle_0" / "tracker_state.json") in c1_cmd

    rb_cmd = build_reband_cmd(
        python_exe="python3",
        scripts_dir=Path("scripts"),
        model_ref=str(tmp_path / "cycle_0" / "final_checkpoint"),
        pool_jsonl=Path("data/phase2/train_pool.jsonl"),
        reband_dir=tmp_path / "reband",
        cycle=1,
    )
    assert "--cycle" in rb_cmd and "1" in rb_cmd
