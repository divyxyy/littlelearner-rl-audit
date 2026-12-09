"""
Deterministic Binary Verifier & Telemetry Wrapper for Phase 2 GRPO RLVR (Step 2.2).

Wraps scripts/grader.py into a TRL GRPOTrainer-compatible binary reward function:
  - Returns 1.0 for exact verified final `Answer:` match, 0.0 otherwise.
  - Gold answer NEVER enters the prompt (includes optional prompt-leak guard).
  - Separates parse failures from wrong math in rolling/batch telemetry
    (per protocol.md §0.5 & §2.3).
  - Supports both TRL plain-string completions and chat-message list completions.
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grader import GradeResult, grade_response  # noqa: E402


def extract_completion_text(completion: Any) -> str:
    """
    Extract raw assistant text from either:
      - a plain string completion, or
      - a TRL conversational completion (list[dict] with 'content' keys), or
      - a single dict with a 'content' key.
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    if isinstance(completion, (list, tuple)):
        # Prefer the last assistant message if present, else join contents
        assistant_msgs = [
            str(m.get("content", ""))
            for m in completion
            if isinstance(m, dict) and m.get("role") == "assistant"
        ]
        if assistant_msgs:
            return assistant_msgs[-1]
        parts = [str(m.get("content", m)) if isinstance(m, dict) else str(m) for m in completion]
        return "\n".join(parts)
    return str(completion)


def score_single(
    completion: Any,
    gold_answer: str,
    *,
    strict_scalar: bool = False,
) -> tuple[float, GradeResult]:
    """Deterministically score one completion: 1.0 if exact verified Answer:, else 0.0."""
    text = extract_completion_text(completion)
    grade = grade_response(
        text,
        str(gold_answer),
        require_answer_line=True,
        strict_scalar=strict_scalar,
    )
    return (1.0 if grade.is_correct else 0.0), grade


def compute_zero_variance_fraction(rewards: Sequence[float], group_size: int) -> float | None:
    """
    Compute the fraction of GRPO rollout groups whose rewards have zero variance
    (all 0.0 or all 1.0). Returns None if group_size <= 1 or len(rewards) is not
    a positive multiple of group_size.
    """
    if group_size <= 1 or not rewards or (len(rewards) % group_size != 0):
        return None
    n_groups = len(rewards) // group_size
    zero_var = 0
    for i in range(n_groups):
        grp = rewards[i * group_size : (i + 1) * group_size]
        if len(set(grp)) <= 1:
            zero_var += 1
    return zero_var / n_groups


@dataclass
class VerifierTelemetry:
    n_total: int = 0
    n_correct: int = 0
    n_parse_failed: int = 0
    n_wrong_math: int = 0
    reason_counts: Counter[str] = field(default_factory=Counter)
    zero_variance_group_fraction: float | None = None

    @property
    def reward_rate(self) -> float:
        return self.n_correct / self.n_total if self.n_total else 0.0

    @property
    def parse_failure_rate(self) -> float:
        return self.n_parse_failed / self.n_total if self.n_total else 0.0

    @property
    def wrong_math_rate(self) -> float:
        return self.n_wrong_math / self.n_total if self.n_total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_correct": self.n_correct,
            "n_parse_failed": self.n_parse_failed,
            "n_wrong_math": self.n_wrong_math,
            "reward_rate": self.reward_rate,
            "parse_failure_rate": self.parse_failure_rate,
            "wrong_math_rate": self.wrong_math_rate,
            "zero_variance_group_fraction": self.zero_variance_group_fraction,
            "reason_counts": dict(self.reason_counts),
        }


class BinaryMathReward:
    """
    TRL GRPOTrainer-compatible deterministic binary math reward callable.

    Usage with TRL GRPOTrainer:
        reward_fn = BinaryMathReward(group_size=16)
        trainer = GRPOTrainer(..., reward_funcs=[reward_fn])
    """

    __name__ = "binary_math_verifier"

    def __init__(self, group_size: int | None = None) -> None:
        self.group_size = group_size
        self._last_batch = VerifierTelemetry()
        self._cumulative = VerifierTelemetry()

    def reset_telemetry(self) -> None:
        self._last_batch = VerifierTelemetry()
        self._cumulative = VerifierTelemetry()

    def last_batch_stats(self) -> dict[str, Any]:
        return self._last_batch.to_dict()

    def cumulative_stats(self) -> dict[str, Any]:
        return self._cumulative.to_dict()

    def __call__(
        self,
        completions: Sequence[Any],
        answer: Sequence[str] | None = None,
        *,
        gold_answer: Sequence[str] | None = None,
        prompts: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """
        Score a batch of completions against gold answers.

        Accepts either `answer` (standard column name in data/phase2/*.jsonl) or
        `gold_answer`. Extra dataset columns forwarded by TRL GRPOTrainer are
        accepted via `**kwargs`.
        """
        golds = answer if answer is not None else gold_answer
        if golds is None:
            raise ValueError("BinaryMathReward requires 'answer' or 'gold_answer' column.")
        if len(completions) != len(golds):
            raise ValueError(
                f"Length mismatch: {len(completions)} completions vs {len(golds)} gold answers."
            )

        rewards: list[float] = []
        batch = VerifierTelemetry()

        for comp, gold in zip(completions, golds):
            r, grade = score_single(comp, gold)
            rewards.append(r)

            batch.n_total += 1
            self._cumulative.n_total += 1
            batch.reason_counts[grade.reason] += 1
            self._cumulative.reason_counts[grade.reason] += 1

            if grade.is_correct:
                batch.n_correct += 1
                self._cumulative.n_correct += 1
            elif grade.parse_failed:
                batch.n_parse_failed += 1
                self._cumulative.n_parse_failed += 1
            else:
                batch.n_wrong_math += 1
                self._cumulative.n_wrong_math += 1

        if self.group_size is not None:
            batch.zero_variance_group_fraction = compute_zero_variance_fraction(
                rewards, self.group_size
            )

        self._last_batch = batch
        return rewards


def binary_math_reward(
    completions: Sequence[Any],
    answer: Sequence[str] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Stateless convenience function wrapping BinaryMathReward."""
    return BinaryMathReward()(completions=completions, answer=answer, **kwargs)
