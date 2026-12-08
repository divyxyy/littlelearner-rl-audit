"""
Phase 2 Step 2.5: Multi-Cycle RLVR Arm Orchestrator (Colab A100 / Qualia Cloud).

Chains `scripts/reband_pool.py` (Appendix C.4 1-15/16 difficulty re-banding) and
`scripts/train_grpo.py` (locked Step 2.4 PEFT LoRA r=64 GRPO recipe) across
segmented re-banding cycles and 24-hour Colab disconnect boundaries.

Locked defaults (protocol.md §2.3–§2.5):
  - Base model: `littlelearner/littlelearner-1.3b-chatty` (bf16 frozen base + fp32 LoRA)
  - LoRA: `r=64`, `lora_alpha=128`, `lora_dropout=0.0`, all 7 linear layers
  - Optimization: `lr=1e-5` constant, `warmup_steps=0`, `beta=0.04`,
    `per_device_train_batch_size=16`, `gradient_accumulation_steps=4` (4 prompts / 64 rollouts per step)
  - Rollouts: `G=16`, `T=1.0`, `top_p=0.95`, `top_k=512`, `max_completion_length=512`,
    colocated vLLM (`--vllm-gpu-memory-utilization 0.20`)
  - Re-band schedule: `0M -> 5M -> 10M -> 20M -> 30M -> ... -> 100M` completion tokens
  - Saved milestones mirrored to `<arm-dir>/milestones/`: `5M`, `20M`, `50M`, `100M`

Why run via this orchestrator:
  1. Invokes `reband_pool.py` and `train_grpo.py` as separate standalone Python
     subprocesses so CUDA/vLLM memory is 100% released between re-band and train phases.
  2. Automatically skips completed re-bandings and completed training cycles, and
     resumes interrupted cycles via `--resume-from-checkpoint auto`.
  3. Automatically chains `--init-lora-adapter` and `--init-tracker-state` from
     `cycle_{c-1}` to `cycle_{c}` while keeping KL reference anchored to the
     unmodified base model.
  4. Mirrors milestone checkpoints into `<arm-dir>/milestones/milestone_<label>`
     and writes arm-level progress to `<arm-dir>/arm_status.json`.

IMPORTANT (protocol.md §0.2):
Always invoke via standalone Python subprocess (`!python3 -u scripts/run_phase2_arm.py ...`).

Example usage on Colab (Seed 1 Grade 8 RLVR Arm, reusing Cycle-0 active band):
    !python3 -u scripts/run_phase2_arm.py \
        --arm-name g8_seed1 \
        --pool-jsonl data/phase2/train_pool.jsonl \
        --arm-dir /content/drive/MyDrive/littlelearner_runs/phase2/g8_seed1 \
        --seed 42 \
        --init-cycle0-active-band /content/drive/MyDrive/littlelearner_runs/phase2/reband_cycle0/active_band_cycle_0.jsonl

Example usage on Colab (K-5 Control Arm, fresh Cycle-0 banding):
    !python3 -u scripts/run_phase2_arm.py \
        --arm-name k5_control \
        --pool-jsonl data/phase2/k5_control_train.jsonl \
        --arm-dir /content/drive/MyDrive/littlelearner_runs/phase2/k5_control \
        --seed 42

Example usage on Colab (Seed 2 Grade 8 Replication through 50M):
    !python3 -u scripts/run_phase2_arm.py \
        --arm-name g8_seed2 \
        --pool-jsonl data/phase2/train_pool.jsonl \
        --arm-dir /content/drive/MyDrive/littlelearner_runs/phase2/g8_seed2 \
        --seed 123 \
        --stop-after-tokens 50000000 \
        --init-cycle0-active-band /content/drive/MyDrive/littlelearner_runs/phase2/reband_cycle0/active_band_cycle_0.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "littlelearner/littlelearner-1.3b-chatty"
DEFAULT_CYCLE_TARGETS = [
    5_000_000,
    10_000_000,
    20_000_000,
    30_000_000,
    40_000_000,
    50_000_000,
    60_000_000,
    70_000_000,
    80_000_000,
    90_000_000,
    100_000_000,
]
DEFAULT_MILESTONES = [5_000_000, 20_000_000, 50_000_000, 100_000_000]


# ---------------------------------------------------------------------------
# Pure-Python Orchestration Helpers (Unit-Tested Locally on CPU)
# ---------------------------------------------------------------------------

def resolve_cycle_schedule(
    cycle_targets: Sequence[int],
    stop_after_tokens: int | None = None,
) -> list[tuple[int, int]]:
    """
    Build ordered [(cycle_idx, target_completion_tokens), ...] up to stop_after_tokens.
    Validates strictly increasing positive targets.
    """
    if not cycle_targets:
        raise ValueError("cycle_targets must be non-empty.")
    prev = 0
    schedule: list[tuple[int, int]] = []
    for idx, t in enumerate(cycle_targets):
        if t <= prev:
            raise ValueError(f"cycle_targets must be strictly increasing; got {t} after {prev}.")
        prev = t
        if stop_after_tokens is None or t <= stop_after_tokens:
            schedule.append((idx, int(t)))
        else:
            # Include final capped cycle if stop_after_tokens falls between grid points
            if not schedule or schedule[-1][1] < stop_after_tokens:
                schedule.append((idx, int(stop_after_tokens)))
            break
    if not schedule:
        raise ValueError("Resolved cycle schedule is empty.")
    return schedule


def count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def compute_dataset_repeat(
    active_pool_size: int,
    *,
    max_steps: int,
    per_device_train_batch_size: int,
    num_generations: int,
    gradient_accumulation_steps: int,
    safety_factor: float = 1.25,
) -> int:
    """Ensure train_ds has enough shuffled prompt draws for max_steps optimizer updates."""
    prompts_per_micro = max(1, per_device_train_batch_size // max(1, num_generations))
    prompts_per_step = prompts_per_micro * max(1, gradient_accumulation_steps)
    needed_draws = math.ceil(max_steps * prompts_per_step * safety_factor)
    return max(1, math.ceil(needed_draws / max(1, active_pool_size)))


def read_tracker_tokens(tracker_path: Path) -> int | None:
    if not tracker_path.is_file():
        return None
    try:
        data = json.loads(tracker_path.read_text(encoding="utf-8"))
        return int(data.get("cumulative_completion_tokens", 0))
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def is_cycle_complete(cycle_dir: Path, target_tokens: int) -> bool:
    """Return True iff cycle_dir has final_checkpoint AND reached target_tokens."""
    final_ckpt = cycle_dir / "final_checkpoint"
    tracker_path = cycle_dir / "tracker_state.json"
    if not final_ckpt.is_dir() or not tracker_path.is_file():
        return False
    tokens = read_tracker_tokens(tracker_path)
    return tokens is not None and tokens >= target_tokens


def is_reband_complete(reband_dir: Path, cycle: int) -> bool:
    """Return True iff reband_pool.py finished writing both active band and report."""
    active_path = reband_dir / f"active_band_cycle_{cycle}.jsonl"
    report_path = reband_dir / f"reband_cycle_{cycle}_report.json"
    return active_path.is_file() and report_path.is_file()


def mirror_cycle_milestones(cycle_dir: Path, arm_milestones_dir: Path) -> list[str]:
    """Copy any newly created `milestone_*` dirs from cycle_dir into top-level arm_milestones_dir."""
    src_root = cycle_dir / "milestones"
    if not src_root.is_dir():
        return []
    arm_milestones_dir.mkdir(parents=True, exist_ok=True)
    mirrored: list[str] = []
    for child in sorted(src_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("milestone_"):
            continue
        dst = arm_milestones_dir / child.name
        if not dst.exists():
            shutil.copytree(child, dst)
        mirrored.append(str(dst))
    return mirrored


def build_reband_cmd(
    *,
    python_exe: str,
    scripts_dir: Path,
    model_ref: str,
    pool_jsonl: Path,
    reband_dir: Path,
    cycle: int,
    reband_batch_size: int = 64,
    dtype: str = "auto",
    gpu_memory_utilization: float = 0.90,
) -> list[str]:
    return [
        python_exe,
        "-u",
        str(scripts_dir / "reband_pool.py"),
        "--model",
        model_ref,
        "--pool-jsonl",
        str(pool_jsonl),
        "--out-dir",
        str(reband_dir),
        "--cycle",
        str(cycle),
        "--n-samples",
        "16",
        "--min-correct",
        "1",
        "--max-correct",
        "15",
        "--temperature",
        "1.0",
        "--top-p",
        "0.95",
        "--max-new-tokens",
        "512",
        "--batch-size",
        str(reband_batch_size),
        "--dtype",
        dtype,
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]


def build_train_cmd(
    *,
    python_exe: str,
    scripts_dir: Path,
    base_model: str,
    train_jsonl: Path,
    cycle_dir: Path,
    cycle: int,
    seed: int,
    target_tokens: int,
    milestones: Sequence[int],
    dataset_repeat: int,
    max_steps: int,
    prev_cycle_dir: Path | None,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.0,
    learning_rate: float = 1e-5,
    beta: float = 0.04,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 512,
    num_generations: int = 16,
    per_device_train_batch_size: int = 16,
    gradient_accumulation_steps: int = 4,
    vllm_gpu_memory_utilization: float = 0.20,
    save_steps: int = 50,
    logging_steps: int = 5,
    cu_per_hour: float = 10.0,
) -> list[str]:
    cmd = [
        python_exe,
        "-u",
        str(scripts_dir / "train_grpo.py"),
        "--model",
        base_model,
        "--train-jsonl",
        str(train_jsonl),
        "--out-dir",
        str(cycle_dir),
        "--seed",
        str(seed),
        "--reband-cycle",
        str(cycle),
        "--num-generations",
        str(num_generations),
        "--per-device-train-batch-size",
        str(per_device_train_batch_size),
        "--gradient-accumulation-steps",
        str(gradient_accumulation_steps),
        "--learning-rate",
        str(learning_rate),
        "--lr-scheduler-type",
        "constant",
        "--warmup-steps",
        "0",
        "--beta",
        str(beta),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--top-k",
        str(top_k),
        "--max-prompt-length",
        "512",
        "--max-completion-length",
        "512",
        "--max-steps",
        str(max_steps),
        "--save-steps",
        str(save_steps),
        "--logging-steps",
        str(logging_steps),
        "--dataset-repeat",
        str(dataset_repeat),
        "--target-completion-tokens",
        str(target_tokens),
        "--cu-per-hour",
        str(cu_per_hour),
        "--use-vllm",
        "--vllm-mode",
        "colocate",
        "--vllm-gpu-memory-utilization",
        str(vllm_gpu_memory_utilization),
        "--resume-from-checkpoint",
        "auto",
        "--milestones",
        *[str(m) for m in milestones],
    ]
    if prev_cycle_dir is None:
        cmd.extend(
            [
                "--lora-r",
                str(lora_r),
                "--lora-alpha",
                str(lora_alpha),
                "--lora-dropout",
                str(lora_dropout),
            ]
        )
    else:
        cmd.extend(
            [
                "--init-lora-adapter",
                str(prev_cycle_dir / "final_checkpoint"),
                "--init-tracker-state",
                str(prev_cycle_dir / "tracker_state.json"),
            ]
        )
    return cmd


# ---------------------------------------------------------------------------
# Main Subprocess Orchestration Loop
# ---------------------------------------------------------------------------

def _run_subprocess(cmd: list[str], dry_run: bool, stage_label: str) -> None:
    pretty = " ".join(cmd)
    print(f"\n>>> [{stage_label}] Command:\n{pretty}\n", flush=True)
    if dry_run:
        return
    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{stage_label}] Subprocess failed with exit code {proc.returncode} after {elapsed:.1f}s."
        )
    print(f"<<< [{stage_label}] Finished cleanly in {elapsed / 60.0:.2f} min.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 2.5 Multi-Cycle RLVR Arm Orchestrator.")
    parser.add_argument("--arm-name", type=str, required=True, help="Human-readable arm name (e.g. g8_seed1, k5_control, g8_seed2).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Base HF model ID.")
    parser.add_argument("--pool-jsonl", type=Path, required=True, help="Full candidate pool JSONL (train_pool.jsonl or k5_control_train.jsonl).")
    parser.add_argument("--arm-dir", type=Path, required=True, help="Persistent Drive root directory for this arm.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (cycle c uses seed + c).")
    parser.add_argument(
        "--init-cycle0-active-band",
        type=Path,
        default=None,
        help="Optional pre-computed Cycle-0 active_band_cycle_0.jsonl (e.g. shared 557-item G8 Cycle 0 band).",
    )
    parser.add_argument(
        "--cycle-targets",
        nargs="+",
        type=int,
        default=DEFAULT_CYCLE_TARGETS,
        help="Cumulative completion token targets for each re-banding cycle.",
    )
    parser.add_argument(
        "--stop-after-tokens",
        type=int,
        default=None,
        help="Optional stop ceiling (e.g. 50000000 for Seed 2 or 20000000 for mid-run check).",
    )
    parser.add_argument(
        "--milestones",
        nargs="*",
        type=int,
        default=DEFAULT_MILESTONES,
        help="Cumulative completion token doses to save as named milestones.",
    )
    parser.add_argument("--max-steps-per-cycle", type=int, default=5000)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--cu-per-hour", type=float, default=10.0)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.20)
    parser.add_argument("--reband-gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--reband-batch-size", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--dry-run", action="store_true", help="Print subprocess commands without executing.")
    args = parser.parse_args()

    schedule = resolve_cycle_schedule(args.cycle_targets, args.stop_after_tokens)
    args.arm_dir.mkdir(parents=True, exist_ok=True)
    reband_dir = args.arm_dir / "reband"
    reband_dir.mkdir(parents=True, exist_ok=True)
    arm_milestones_dir = args.arm_dir / "milestones"
    status_path = args.arm_dir / "arm_status.json"

    arm_status: dict[str, Any] = {
        "arm_name": args.arm_name,
        "base_model": args.model,
        "pool_jsonl": str(args.pool_jsonl),
        "arm_dir": str(args.arm_dir),
        "base_seed": args.seed,
        "schedule": [{"cycle": c, "target_tokens": t} for c, t in schedule],
        "milestones": list(args.milestones),
        "status": "running",
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cycles": {},
    }

    print(
        f"=== Starting Phase 2 Arm '{args.arm_name}' ===\n"
        f"  Pool:      {args.pool_jsonl}\n"
        f"  Arm Dir:   {args.arm_dir}\n"
        f"  Base Seed: {args.seed}\n"
        f"  Schedule:  {[(c, f'{t/1e6:.1f}M') for c, t in schedule]}\n"
        f"  Dry Run:   {args.dry_run}"
    )

    for cycle, target_tokens in schedule:
        cycle_dir = args.arm_dir / f"cycle_{cycle}"
        prev_cycle_dir = args.arm_dir / f"cycle_{cycle - 1}" if cycle > 0 else None
        active_band_path = reband_dir / f"active_band_cycle_{cycle}.jsonl"
        reband_report_path = reband_dir / f"reband_cycle_{cycle}_report.json"

        print(f"\n{'=' * 74}\n[{args.arm_name}] Cycle {cycle} (target: {target_tokens:,} comp tokens)\n{'=' * 74}")

        if is_cycle_complete(cycle_dir, target_tokens):
            actual_toks = read_tracker_tokens(cycle_dir / "tracker_state.json")
            mirrored = mirror_cycle_milestones(cycle_dir, arm_milestones_dir)
            print(
                f"[{args.arm_name}] Cycle {cycle} ALREADY COMPLETE "
                f"(cumulative_tokens={actual_toks:,} >= {target_tokens:,}). Skipping."
            )
            arm_status["cycles"][str(cycle)] = {
                "status": "complete",
                "target_tokens": target_tokens,
                "actual_tokens": actual_toks,
                "active_band_jsonl": str(active_band_path),
                "active_pool_size": count_jsonl_lines(active_band_path),
                "final_checkpoint": str(cycle_dir / "final_checkpoint"),
                "mirrored_milestones": mirrored,
            }
            arm_status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status_path.write_text(json.dumps(arm_status, indent=2), encoding="utf-8")
            continue

        # Step A: Ensure active_band_cycle_{cycle}.jsonl exists
        if cycle == 0 and args.init_cycle0_active_band is not None:
            if not active_band_path.is_file():
                if not args.init_cycle0_active_band.is_file():
                    raise FileNotFoundError(
                        f"--init-cycle0-active-band not found: {args.init_cycle0_active_band}"
                    )
                if not args.dry_run:
                    shutil.copy2(args.init_cycle0_active_band, active_band_path)
                print(f"[{args.arm_name}] Seeded Cycle 0 active band from {args.init_cycle0_active_band} -> {active_band_path}")
            else:
                print(f"[{args.arm_name}] Reusing existing Cycle 0 active band: {active_band_path}")
        elif is_reband_complete(reband_dir, cycle):
            print(f"[{args.arm_name}] Cycle {cycle} re-banding ALREADY COMPLETE: {active_band_path}")
        else:
            reband_model = args.model if cycle == 0 else str(prev_cycle_dir / "final_checkpoint")
            reband_cmd = build_reband_cmd(
                python_exe=sys.executable,
                scripts_dir=SCRIPT_DIR,
                model_ref=reband_model,
                pool_jsonl=args.pool_jsonl,
                reband_dir=reband_dir,
                cycle=cycle,
                reband_batch_size=args.reband_batch_size,
                dtype=args.dtype,
                gpu_memory_utilization=args.reband_gpu_memory_utilization,
            )
            _run_subprocess(reband_cmd, dry_run=args.dry_run, stage_label=f"{args.arm_name}:reband_c{cycle}")

        active_size = count_jsonl_lines(active_band_path) if not args.dry_run else 500
        if not args.dry_run and active_size == 0:
            print(
                f"\n!!! [{args.arm_name}] Cycle {cycle} active band is EMPTY (0 items in 1-15/16 window). "
                "Stopping arm cleanly and logging status. !!!"
            )
            arm_status["status"] = f"stopped_empty_active_band_cycle_{cycle}"
            arm_status["cycles"][str(cycle)] = {
                "status": "empty_active_band",
                "target_tokens": target_tokens,
                "active_pool_size": 0,
                "reband_report": str(reband_report_path) if reband_report_path.is_file() else None,
            }
            arm_status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status_path.write_text(json.dumps(arm_status, indent=2), encoding="utf-8")
            return

        # Step B: Train GRPO segment for this cycle
        repeat_factor = compute_dataset_repeat(
            active_size,
            max_steps=args.max_steps_per_cycle,
            per_device_train_batch_size=16,
            num_generations=16,
            gradient_accumulation_steps=4,
        )
        train_cmd = build_train_cmd(
            python_exe=sys.executable,
            scripts_dir=SCRIPT_DIR,
            base_model=args.model,
            train_jsonl=active_band_path,
            cycle_dir=cycle_dir,
            cycle=cycle,
            seed=args.seed + cycle,
            target_tokens=target_tokens,
            milestones=args.milestones,
            dataset_repeat=repeat_factor,
            max_steps=args.max_steps_per_cycle,
            prev_cycle_dir=prev_cycle_dir,
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            cu_per_hour=args.cu_per_hour,
        )
        _run_subprocess(train_cmd, dry_run=args.dry_run, stage_label=f"{args.arm_name}:train_c{cycle}")

        if not args.dry_run:
            actual_toks = read_tracker_tokens(cycle_dir / "tracker_state.json")
            mirrored = mirror_cycle_milestones(cycle_dir, arm_milestones_dir)
            reband_summary = None
            if reband_report_path.is_file():
                rep = json.loads(reband_report_path.read_text(encoding="utf-8"))
                reband_summary = {
                    "n_candidates": rep.get("n_candidates"),
                    "n_dead": rep.get("n_dead"),
                    "n_active_band": rep.get("n_active_band"),
                    "n_saturated": rep.get("n_saturated"),
                    "by_group": rep.get("by_group"),
                }
            arm_status["cycles"][str(cycle)] = {
                "status": "complete" if (actual_toks is not None and actual_toks >= target_tokens) else "stopped_early",
                "target_tokens": target_tokens,
                "actual_tokens": actual_toks,
                "active_band_jsonl": str(active_band_path),
                "active_pool_size": active_size,
                "final_checkpoint": str(cycle_dir / "final_checkpoint"),
                "mirrored_milestones": mirrored,
                "reband_summary": reband_summary,
            }
            arm_status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            status_path.write_text(json.dumps(arm_status, indent=2), encoding="utf-8")

    if not args.dry_run:
        arm_status["status"] = "complete"
        arm_status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status_path.write_text(json.dumps(arm_status, indent=2), encoding="utf-8")
        print(f"\n=== Arm '{args.arm_name}' COMPLETE! Status -> {status_path} ===")
        print(f"Milestones mirrored under -> {arm_milestones_dir}")
    else:
        print(f"\n=== Dry run for '{args.arm_name}' finished ({len(schedule)} cycles planned). ===")


if __name__ == "__main__":
    main()
