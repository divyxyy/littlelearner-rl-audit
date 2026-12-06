"""
Phase 2 Step 2.3+: TRL GRPO + vLLM RLVR Training Pipeline (Colab A100 / Qualia Cloud).

Trains full-parameter GRPO (default on 1.3B) or high-rank PEFT LoRA (--lora-r 64)
starting from `littlelearner/littlelearner-1.3b-chatty` (or a saved Drive checkpoint)
using raw `{question}` prompting, checkpoint-specific tokenizer, deterministic binary
reward verification (`scripts/reward_verifier.py`), and crash-safe Google Drive
checkpointing + telemetry.

Key invariants enforced (protocol.md §0 & §2.5):
  - Always invoke via standalone Python subprocess (`!python3 -u scripts/train_grpo.py ...`).
  - Raw `{question}` chat turn only (zero `"Answer: <number>"` prompt suffixes).
  - Tracks `cumulative_generated_completion_tokens` explicitly from generated completion
    token lengths, completely separate from TRL's prompt+completion `num_tokens`.
  - Separates `parse_failure_rate` from `wrong_math_rate` in every log row.
  - Persists tracker state across `--resume-from-checkpoint auto` and across segmented
    re-banding cycles (`--init-tracker-state`).
  - Automatically saves named token-dose milestones (e.g., 5M, 20M, 50M, 100M).

Example Step 2.3 Smoke Test (Colab A100):
    # Part A: 20 updates, save every 10 steps, verify weight delta & reward firing
    !python3 -u scripts/train_grpo.py \
        --model littlelearner/littlelearner-1.3b-chatty \
        --train-jsonl /content/drive/MyDrive/littlelearner_runs/phase2/smoke/active_band_cycle_0.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/smoke/grpo_run \
        --max-steps 20 \
        --save-steps 10 \
        --logging-steps 1

    # Part B: Resume cleanly from Drive checkpoint to step 25
    !python3 -u scripts/train_grpo.py \
        --model littlelearner/littlelearner-1.3b-chatty \
        --train-jsonl /content/drive/MyDrive/littlelearner_runs/phase2/smoke/active_band_cycle_0.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/smoke/grpo_run \
        --max-steps 25 \
        --save-steps 10 \
        --logging-steps 1 \
        --resume-from-checkpoint auto
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reward_verifier import BinaryMathReward, extract_completion_text  # noqa: E402


DEFAULT_MODEL = "littlelearner/littlelearner-1.3b-chatty"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

TELEMETRY_FIELDS = [
    "timestamp_utc",
    "seed",
    "reband_cycle",
    "step",
    "active_pool_size",
    "cumulative_generated_completion_tokens",
    "batch_generated_completion_tokens",
    "trl_num_tokens",
    "total_processed_tokens",
    "unique_prompts_seen",
    "total_prompt_draws",
    "repeated_prompt_draws",
    "wall_time_sec",
    "completion_tok_per_sec",
    "estimated_colab_cus",
    "reward_rate",
    "parse_failure_rate",
    "wrong_math_rate",
    "zero_variance_group_fraction",
    "truncation_rate",
    "loss",
    "kl",
    "checkpoint_path",
]


# ---------------------------------------------------------------------------
# Pure-Python Helpers (Unit-Tested Locally on CPU)
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_grpo_rows(
    items: list[dict[str, Any]],
    *,
    repeat_factor: int = 1,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Convert Phase 2 JSONL items into TRL GRPOTrainer records.

    Enforces protocol.md invariants:
      - Raw `{question}` user message only (zero `"Answer:"` formatting suffixes).
      - Gold `answer` stays strictly in a separate column, never inside `prompt`.
    """
    if not items:
        raise ValueError("Training dataset is empty (0 items).")
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for _ in range(max(1, repeat_factor)):
        shuffled = list(items)
        rng.shuffle(shuffled)
        for rec in shuffled:
            q = str(rec["question"]).strip()
            if "Answer:" in q:
                raise ValueError(f"Forbidden 'Answer:' suffix found in prompt for {rec.get('id')}")
            rows.append(
                {
                    "prompt": [{"role": "user", "content": q}],
                    "answer": str(rec["answer"]),
                    "item_id": str(rec.get("id", "")),
                    "template_family_id": str(rec.get("template_family_id", "unknown")),
                }
            )
    return rows


def find_latest_checkpoint(out_dir: Path) -> Path | None:
    """Find the highest-step `checkpoint-<N>` directory under out_dir."""
    if not out_dir.exists():
        return None
    best_step = -1
    best_path: Path | None = None
    for child in out_dir.iterdir():
        if not child.is_dir():
            continue
        m = re.fullmatch(r"checkpoint-(\d+)", child.name)
        if m:
            step = int(m.group(1))
            if step > best_step:
                best_step = step
                best_path = child
    return best_path


def format_milestone_label(tokens: int) -> str:
    if tokens >= 1_000_000 and tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens >= 1_000 and tokens % 1_000 == 0:
        return f"{tokens // 1_000}K"
    return str(tokens)


def pending_milestones_crossed(
    cumulative_tokens: int,
    milestones: Sequence[int],
    saved_milestones: set[int],
) -> list[int]:
    """Return sorted milestone thresholds crossed but not yet saved."""
    return sorted(m for m in milestones if m not in saved_milestones and cumulative_tokens >= m)


def filter_supported_kwargs(cls_or_fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop kwargs unsupported by the installed TRL version so training stays version-resilient."""
    sig = inspect.signature(cls_or_fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in params}


class RolloutTokenTracker:
    """
    Wraps BinaryMathReward to track exact generated completion tokens (separate from
    TRL's prompt+completion `num_tokens`), prompt draws, truncation rate, and
    reward/parse-failure/wrong-math telemetry across batches and resume boundaries.
    """

    __name__ = "tracked_binary_math_verifier"

    def __init__(
        self,
        tokenizer: Any,
        *,
        group_size: int,
        max_completion_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.group_size = group_size
        self.max_completion_length = max_completion_length
        self.verifier = BinaryMathReward(group_size=group_size)

        self.cumulative_completion_tokens: int = 0
        self.cumulative_prompt_tokens: int = 0
        self.last_batch_completion_tokens: int = 0
        self.last_batch_truncation_rate: float = 0.0
        self.unique_prompt_ids: set[str] = set()
        self.total_prompt_draws: int = 0
        self.prior_wall_time_sec: float = 0.0
        self.saved_milestones: set[int] = set()

    def _count_tokens(self, text: str) -> int:
        if self.tokenizer is None:
            return len(text.split())
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return len(ids)

    def __call__(
        self,
        completions: Sequence[Any],
        answer: Sequence[str] | None = None,
        *,
        prompts: Sequence[Any] | None = None,
        item_id: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        rewards = self.verifier(completions=completions, answer=answer, **kwargs)

        batch_comp_tokens = 0
        n_truncated = 0
        trunc_threshold = max(1, self.max_completion_length - 2)
        for comp in completions:
            text = extract_completion_text(comp)
            tok_len = self._count_tokens(text)
            batch_comp_tokens += tok_len
            if tok_len >= trunc_threshold:
                n_truncated += 1

        batch_prompt_tokens = 0
        if prompts is not None:
            for p in prompts:
                p_text = extract_completion_text(p)
                batch_prompt_tokens += self._count_tokens(p_text)

        self.cumulative_completion_tokens += batch_comp_tokens
        self.cumulative_prompt_tokens += batch_prompt_tokens
        self.last_batch_completion_tokens = batch_comp_tokens
        self.last_batch_truncation_rate = n_truncated / max(1, len(completions))

        # Each unique prompt in a GRPO rollout batch is repeated `group_size` times
        if item_id is not None and len(item_id) > 0:
            step_ids = list(item_id[:: max(1, self.group_size)]) if len(item_id) >= self.group_size else list(item_id)
            self.total_prompt_draws += len(step_ids)
            self.unique_prompt_ids.update(str(i) for i in step_ids)
        else:
            self.total_prompt_draws += max(1, len(completions) // max(1, self.group_size))

        return rewards

    def state_dict(self, current_session_wall_sec: float = 0.0) -> dict[str, Any]:
        return {
            "cumulative_completion_tokens": self.cumulative_completion_tokens,
            "cumulative_prompt_tokens": self.cumulative_prompt_tokens,
            "unique_prompt_ids": sorted(self.unique_prompt_ids),
            "total_prompt_draws": self.total_prompt_draws,
            "prior_wall_time_sec": self.prior_wall_time_sec + current_session_wall_sec,
            "saved_milestones": sorted(self.saved_milestones),
            "cumulative_verifier_stats": self.verifier.cumulative_stats(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cumulative_completion_tokens = int(state.get("cumulative_completion_tokens", 0))
        self.cumulative_prompt_tokens = int(state.get("cumulative_prompt_tokens", 0))
        self.unique_prompt_ids = set(state.get("unique_prompt_ids", []))
        self.total_prompt_draws = int(state.get("total_prompt_draws", 0))
        self.prior_wall_time_sec = float(state.get("prior_wall_time_sec", 0.0))
        self.saved_milestones = set(int(m) for m in state.get("saved_milestones", []))


def append_telemetry_row(jsonl_path: Path, csv_path: Path, row: dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fj:
        fj.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as fc:
        writer = csv.DictWriter(fc, fieldnames=TELEMETRY_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# GPU Training Entrypoint (TRL GRPOTrainer + Optional PEFT LoRA + Drive Sync)
# ---------------------------------------------------------------------------

def compute_param_checksum(model: Any) -> float:
    """Compute a lightweight float64 L2 norm across trainable parameters to verify weight updates."""
    import torch

    total_sq = 0.0
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                total_sq += float(p.detach().float().pow(2).sum().item())
    return math.sqrt(total_sq)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 TRL GRPO RLVR Trainer with Drive Telemetry.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reband-cycle", type=int, default=0)

    # GRPO rollout & optimization hyperparameters
    parser.add_argument("--num-generations", type=int, default=16, help="GRPO group size G.")
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--lr-scheduler-type", type=str, default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=512, help="Required >0 by TRL vLLM importance sampling when top_p < 1.0.")
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--dataset-repeat", type=int, default=40, help="Virtual epochs over active band.")

    # Token-dose milestones & budget stop
    parser.add_argument(
        "--milestones",
        nargs="*",
        type=int,
        default=[5_000_000, 20_000_000, 50_000_000, 100_000_000],
    )
    parser.add_argument("--target-completion-tokens", type=int, default=None)
    parser.add_argument("--cu-per-hour", type=float, default=5.5, help="Colab CU/hr estimate (A100 ~5.5).")

    # vLLM & LoRA toggles
    parser.add_argument("--use-vllm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vllm-mode", type=str, default="colocate", choices=["colocate", "server"])
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--lora-r", type=int, default=0, help="0 = full-parameter GRPO; >0 = PEFT LoRA rank (e.g. 64).")
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument(
        "--init-lora-adapter",
        type=Path,
        default=None,
        help="Optional existing PEFT LoRA adapter dir from a previous re-banding cycle to continue training against the original base KL reference.",
    )

    # Crash-safe resume & cross-cycle tracker state
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint or 'auto' to resume from latest checkpoint-<N> in --out-dir.",
    )
    parser.add_argument(
        "--init-tracker-state",
        type=Path,
        default=None,
        help="Optional tracker_state.json from a previous re-banding cycle to carry over cumulative completion tokens.",
    )
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_jsonl = args.out_dir / "telemetry.jsonl"
    telemetry_csv = args.out_dir / "telemetry.csv"
    tracker_state_path = args.out_dir / "tracker_state.json"

    raw_items = load_jsonl(args.train_jsonl)
    active_pool_size = len(raw_items)
    grpo_rows = build_grpo_rows(raw_items, repeat_factor=args.dataset_repeat, seed=args.seed)
    train_ds = Dataset.from_list(grpo_rows)
    print(
        f"Loaded {active_pool_size} active-band items from {args.train_jsonl} "
        f"({len(train_ds)} scheduled prompt draws, reband_cycle={args.reband_cycle})."
    )

    tok_source = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tok_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    # CRITICAL: Full-parameter training at lr=1e-6 MUST keep fp32 master weights (pure bf16
    # weights round 1e-6 AdamW updates to 0 under bf16 ULP!). With fp32 master weights +
    # GRPOConfig(bf16=True), forward/backward & vLLM still run fast bf16 while updates are exact.
    # For PEFT LoRA, frozen base weights can stay bf16 because LoRA adapters are fp32.
    if args.lora_r > 0 or args.init_lora_adapter is not None:
        load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        load_dtype = torch.float32
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"Loading model {args.model} on {gpu_name} "
        f"(load_dtype={load_dtype}, amp_bf16={use_bf16}, lora_r={args.lora_r}, "
        f"init_lora_adapter={args.init_lora_adapter}) ..."
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=load_dtype,
    )
    model.config.use_cache = False

    peft_config = None
    if args.init_lora_adapter is not None:
        from peft import PeftModel

        print(f"Loading trainable PEFT LoRA adapter from {args.init_lora_adapter} ...")
        model = PeftModel.from_pretrained(
            model,
            str(args.init_lora_adapter),
            is_trainable=True,
        )
        # Keep trainable LoRA weights in fp32 for exact AdamW updates while frozen base stays bf16
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    elif args.lora_r > 0:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
            task_type="CAUSAL_LM",
        )

    tracker = RolloutTokenTracker(
        tokenizer=tokenizer,
        group_size=args.num_generations,
        max_completion_length=args.max_completion_length,
    )

    # Resolve resume checkpoint & restore tracker state
    resume_path: str | None = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "auto":
            found = find_latest_checkpoint(args.out_dir)
            if found is not None:
                resume_path = str(found)
                print(f"Auto-resuming from checkpoint: {resume_path}")
            else:
                print("No prior checkpoint found under --out-dir; starting fresh.")
        else:
            resume_path = args.resume_from_checkpoint
            print(f"Resuming from explicit checkpoint: {resume_path}")

    if resume_path and tracker_state_path.exists():
        tracker.load_state_dict(json.loads(tracker_state_path.read_text(encoding="utf-8")))
        print(
            f"Restored tracker state: cumulative_completion_tokens="
            f"{tracker.cumulative_completion_tokens:,}, saved_milestones={sorted(tracker.saved_milestones)}"
        )
    elif args.init_tracker_state and args.init_tracker_state.exists():
        tracker.load_state_dict(json.loads(args.init_tracker_state.read_text(encoding="utf-8")))
        print(
            f"Initialized tracker state from {args.init_tracker_state}: "
            f"cumulative_completion_tokens={tracker.cumulative_completion_tokens:,}"
        )

    session_t0 = time.time()
    milestones_dir = args.out_dir / "milestones"

    class DriveTelemetryCallback(TrainerCallback):
        def __init__(self) -> None:
            self.trainer_ref: Any = None
            self.last_logged_step: int = -1

        def _emit_row(
            self,
            step: int,
            logs: dict[str, Any] | None = None,
            ckpt_path: str = "",
        ) -> None:
            logs = logs or {}
            session_elapsed = time.time() - session_t0
            total_wall = tracker.prior_wall_time_sec + session_elapsed
            b_stats = tracker.verifier.last_batch_stats()
            cum_comp = tracker.cumulative_completion_tokens
            tok_s = cum_comp / max(1e-6, total_wall)
            unique_seen = len(tracker.unique_prompt_ids)
            total_draws = tracker.total_prompt_draws
            row = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "seed": args.seed,
                "reband_cycle": args.reband_cycle,
                "step": step,
                "active_pool_size": active_pool_size,
                "cumulative_generated_completion_tokens": cum_comp,
                "batch_generated_completion_tokens": tracker.last_batch_completion_tokens,
                "trl_num_tokens": logs.get("num_tokens", ""),
                "total_processed_tokens": cum_comp + tracker.cumulative_prompt_tokens,
                "unique_prompts_seen": unique_seen,
                "total_prompt_draws": total_draws,
                "repeated_prompt_draws": max(0, total_draws - unique_seen),
                "wall_time_sec": round(total_wall, 2),
                "completion_tok_per_sec": round(tok_s, 1),
                "estimated_colab_cus": round((total_wall / 3600.0) * args.cu_per_hour, 4),
                "reward_rate": round(b_stats["reward_rate"], 4),
                "parse_failure_rate": round(b_stats["parse_failure_rate"], 4),
                "wrong_math_rate": round(b_stats["wrong_math_rate"], 4),
                "zero_variance_group_fraction": (
                    round(b_stats["zero_variance_group_fraction"], 4)
                    if b_stats["zero_variance_group_fraction"] is not None
                    else ""
                ),
                "truncation_rate": round(tracker.last_batch_truncation_rate, 4),
                "loss": logs.get("loss", ""),
                "kl": logs.get("kl", ""),
                "checkpoint_path": ckpt_path,
            }
            append_telemetry_row(telemetry_jsonl, telemetry_csv, row)
            tracker_state_path.write_text(
                json.dumps(tracker.state_dict(session_elapsed), indent=2),
                encoding="utf-8",
            )
            print(
                f"[Step {step:4d}] comp_tok={cum_comp:,} ({tok_s:.1f} tok/s) | "
                f"rew={b_stats['reward_rate']:.3f} | pf={b_stats['parse_failure_rate']:.3f} | "
                f"wm={b_stats['wrong_math_rate']:.3f} | zvar={row['zero_variance_group_fraction']} | "
                f"trunc={tracker.last_batch_truncation_rate:.3f}"
                + (f" | ckpt={ckpt_path}" if ckpt_path else "")
            )

        def on_log(self, tr_args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            if state.global_step != self.last_logged_step:
                self.last_logged_step = state.global_step
                self._emit_row(state.global_step, logs=logs)

        def on_save(self, tr_args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            ckpt = str(args.out_dir / f"checkpoint-{state.global_step}")
            self._emit_row(state.global_step, ckpt_path=ckpt)

        def on_step_end(self, tr_args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            crossed = pending_milestones_crossed(
                tracker.cumulative_completion_tokens,
                args.milestones,
                tracker.saved_milestones,
            )
            for m in crossed:
                label = format_milestone_label(m)
                m_dir = milestones_dir / f"milestone_{label}"
                m_dir.mkdir(parents=True, exist_ok=True)
                if self.trainer_ref is not None:
                    self.trainer_ref.save_model(str(m_dir))
                    tokenizer.save_pretrained(str(m_dir))
                tracker.saved_milestones.add(m)
                session_elapsed = time.time() - session_t0
                meta = {
                    "milestone_tokens": m,
                    "label": label,
                    "actual_cumulative_completion_tokens": tracker.cumulative_completion_tokens,
                    "step": state.global_step,
                    "seed": args.seed,
                    "reband_cycle": args.reband_cycle,
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                (m_dir / "milestone_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                self._emit_row(state.global_step, ckpt_path=str(m_dir))
                print(f"*** SAVED TOKEN-DOSE MILESTONE {label} -> {m_dir} ***")

            if (
                args.target_completion_tokens is not None
                and tracker.cumulative_completion_tokens >= args.target_completion_tokens
            ):
                print(
                    f"Reached target completion token budget ({tracker.cumulative_completion_tokens:,} "
                    f">= {args.target_completion_tokens:,}). Stopping cleanly."
                )
                control.should_save = True
                control.should_training_stop = True

    # Build TRL GRPOConfig defensively across TRL versions
    raw_cfg = {
        "output_dir": str(args.out_dir),
        "seed": args.seed,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": args.warmup_steps,
        "beta": args.beta,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_generations": args.num_generations,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_steps": args.max_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "logging_steps": args.logging_steps,
        "report_to": "none",
        "gradient_checkpointing": True,
        "use_vllm": args.use_vllm,
        "vllm_mode": args.vllm_mode,
        "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
        "remove_unused_columns": False,
    }
    grpo_cfg = GRPOConfig(**filter_supported_kwargs(GRPOConfig.__init__, raw_cfg))

    callback = DriveTelemetryCallback()
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": grpo_cfg,
        "train_dataset": train_ds,
        "reward_funcs": [tracker],
        "callbacks": [callback],
    }
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config

    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    callback.trainer_ref = trainer

    # Record initial parameter checksum + sample tensor snapshot to verify exact weight updates
    init_checksum = compute_param_checksum(trainer.model)
    probe_names: list[str] = []
    probe_inits: dict[str, Any] = {}
    trainable_named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    for idx in sorted({0, len(trainable_named) // 2, max(0, len(trainable_named) - 1)}):
        if trainable_named:
            name, param = trainable_named[idx]
            probe_names.append(name)
            probe_inits[name] = param.detach().float().cpu().clone()
    print(f"Initial trainable parameter L2 norm: {init_checksum:.6f} (probing {len(probe_names)} tensors)")

    # Persist run configuration metadata
    run_meta = {
        "model": args.model,
        "train_jsonl": str(args.train_jsonl),
        "active_pool_size": active_pool_size,
        "gpu": gpu_name,
        "load_dtype": str(load_dtype),
        "amp_bf16": use_bf16,
        "lora_r": args.lora_r,
        "init_lora_adapter": str(args.init_lora_adapter) if args.init_lora_adapter else None,
        "seed": args.seed,
        "reband_cycle": args.reband_cycle,
        "use_vllm": args.use_vllm,
        "vllm_mode": args.vllm_mode if args.use_vllm else None,
        "num_generations": args.num_generations,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_steps": args.warmup_steps,
        "beta": args.beta,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_completion_length": args.max_completion_length,
        "max_steps": args.max_steps,
        "save_steps": args.save_steps,
        "milestones": args.milestones,
        "target_completion_tokens": args.target_completion_tokens,
        "resume_from_checkpoint": resume_path,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.out_dir / "train_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    trainer.train(resume_from_checkpoint=resume_path)

    final_dir = args.out_dir / "final_checkpoint"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    final_checksum = compute_param_checksum(trainer.model)
    delta_norm = abs(final_checksum - init_checksum)
    probe_l2_sq = 0.0
    probe_max_abs = 0.0
    for name, param in trainer.model.named_parameters():
        if name in probe_inits:
            diff = param.detach().float().cpu() - probe_inits[name]
            probe_l2_sq += float(diff.pow(2).sum().item())
            probe_max_abs = max(probe_max_abs, float(diff.abs().max().item()))
    probe_l2 = math.sqrt(probe_l2_sq)
    session_elapsed = time.time() - session_t0
    tracker_state_path.write_text(
        json.dumps(tracker.state_dict(session_elapsed), indent=2),
        encoding="utf-8",
    )

    print("\n=== Training Session Summary ===")
    print(f"  Initial param L2 norm:               {init_checksum:.6f}")
    print(f"  Final param L2 norm:                 {final_checksum:.6f}")
    print(f"  |Delta L2 norm|:                     {delta_norm:.6f}")
    print(f"  Probe ||W_final - W_init||_2:        {probe_l2:.6e}")
    print(f"  Probe max|W_final - W_init|:         {probe_max_abs:.6e}")
    print(f"  Cumulative completion tokens:        {tracker.cumulative_completion_tokens:,}")
    print(f"  Cumulative verifier stats:           {tracker.verifier.cumulative_stats()}")
    print(f"  Final checkpoint saved ->            {final_dir}")
    print(f"  Telemetry logged ->                  {telemetry_csv}")


if __name__ == "__main__":
    main()
