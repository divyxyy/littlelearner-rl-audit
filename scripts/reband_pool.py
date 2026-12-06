"""
Phase 2 Standalone Segmented Difficulty Re-Banding Script (Appendix C.4).

Evaluates a base model or saved Drive checkpoint across a candidate training pool
(data/phase2/train_pool.jsonl or data/phase2/k5_control_train.jsonl) using vLLM
(n=16 rollouts at T=1.0, top_p=0.95) and writes the strict 1-15/16 mixed-reward
active pool for the next 200-step GRPO training segment.

IMPORTANT (protocol.md §0.2):
Always invoke via standalone subprocess (`!python3 -u scripts/reband_pool.py ...`).

Example usage on Colab:
    !python3 -u scripts/reband_pool.py \
        --model littlelearner/littlelearner-1.3b-chatty \
        --pool-jsonl data/phase2/train_pool.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/g8_seed1/reband \
        --cycle 0
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_phase2_dev import is_peft_adapter_dir, maybe_merge_peft_to_tmp  # noqa: E402
from reward_verifier import score_single  # noqa: E402
from run_phase2_banding_diag import (  # noqa: E402
    format_chat_prompt,
    get_model_sha,
    load_completed_records,
    load_jsonl,
    print_summary_table,
    summarize_records,
)


def filter_active_band(
    pool_items: list[dict[str, Any]],
    rollout_by_id: dict[str, dict[str, Any]],
    min_correct: int = 1,
    max_correct: int = 15,
) -> list[dict[str, Any]]:
    """Return original pool items whose rollout num_correct falls in [min_correct, max_correct]."""
    active: list[dict[str, Any]] = []
    for item in pool_items:
        item_id = str(item["id"])
        rec = rollout_by_id.get(item_id)
        if rec is None:
            continue
        c = int(rec["num_correct"])
        if min_correct <= c <= max_correct:
            enriched = dict(item)
            enriched["reband_num_correct"] = c
            enriched["reband_n_samples"] = int(rec["n_samples"])
            active.append(enriched)
    return active


def main() -> None:
    parser = argparse.ArgumentParser(description="Appendix C.4 segmented 1-15/16 difficulty re-banding.")
    parser.add_argument("--model", type=str, required=True, help="HF model ID or local checkpoint directory.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional tokenizer path (defaults to --model).")
    parser.add_argument("--pool-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cycle", type=int, default=0, help="Re-banding cycle index (0 = initial pre-training band).")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--min-correct", type=int, default=1)
    parser.add_argument("--max-correct", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on candidate items (for smoke tests).")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    pool_items = load_jsonl(args.pool_jsonl)
    if args.max_items is not None:
        pool_items = pool_items[: args.max_items]
    print(f"Loaded {len(pool_items)} candidate items from {args.pool_jsonl} (cycle={args.cycle}).")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok_source = args.tokenizer or args.model
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        resolved_dtype = (
            "bfloat16"
            if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
            else "float16"
        )
    else:
        resolved_dtype = args.dtype

    sha = get_model_sha(args.model) if not Path(args.model).exists() else "local_checkpoint"
    is_lora = is_peft_adapter_dir(args.model)
    print(f"Loading {args.model} (sha={sha[:12]}, peft_lora={is_lora}) on {gpu_name} ({resolved_dtype}) ...")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = args.out_dir / f"reband_cycle_{args.cycle}_rollouts.jsonl"
    active_path = args.out_dir / f"active_band_cycle_{args.cycle}.jsonl"
    report_path = args.out_dir / f"reband_cycle_{args.cycle}_report.json"

    existing = load_completed_records(rollouts_path)
    remaining = [it for it in pool_items if str(it["id"]) not in existing]
    print(f"Rollouts: total={len(pool_items)} | cached={len(existing)} | remaining={len(remaining)}")

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=args.n_samples,
    )

    t0 = time.time()
    new_comp_tokens = 0

    if remaining:
        load_path, merged_tok_path, tmp_dir = maybe_merge_peft_to_tmp(
            args.model, resolved_dtype, f"reband_c{args.cycle}"
        )
        effective_tok = args.tokenizer or merged_tok_path
        llm = None
        try:
            tokenizer = AutoTokenizer.from_pretrained(effective_tok)
            llm = LLM(
                model=load_path,
                tokenizer=effective_tok,
                dtype=resolved_dtype,
                max_model_len=4096,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=args.enforce_eager,
            )
            with rollouts_path.open("a", encoding="utf-8") as f:
                for start in range(0, len(remaining), args.batch_size):
                    chunk = remaining[start : start + args.batch_size]
                    prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
                    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

                    for it, out in zip(chunk, outputs):
                        num_correct = 0
                        num_pf = 0
                        num_wrong_math = 0
                        num_trunc = 0
                        item_comp_tokens = 0
                        for o in out.outputs:
                            _, grade = score_single(o.text, it["answer"])
                            tok_len = len(o.token_ids) if getattr(o, "token_ids", None) is not None else 0
                            item_comp_tokens += tok_len
                            if getattr(o, "finish_reason", None) == "length":
                                num_trunc += 1
                            if grade.is_correct:
                                num_correct += 1
                            elif grade.parse_failed:
                                num_pf += 1
                            else:
                                num_wrong_math += 1

                        new_comp_tokens += item_comp_tokens
                        rec = {
                            "item_id": str(it["id"]),
                            "group": str(it.get("rung", it.get("grade", "all"))),
                            "template_family_id": str(it.get("template_family_id", "unknown")),
                            "n_samples": len(out.outputs),
                            "num_correct": num_correct,
                            "num_parse_failed": num_pf,
                            "num_wrong_math": num_wrong_math,
                            "num_truncated": num_trunc,
                            "completion_tokens": item_comp_tokens,
                            "in_active_band": args.min_correct <= num_correct <= args.max_correct,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        existing[rec["item_id"]] = rec

                    f.flush()
                    elapsed = time.time() - t0
                    tok_s = new_comp_tokens / max(1e-6, elapsed)
                    print(
                        f"  Re-banded {min(start + len(chunk), len(remaining))}/{len(remaining)} "
                        f"({elapsed:.1f}s | {new_comp_tokens:,} comp tok | {tok_s:.1f} comp tok/s)"
                    )
        finally:
            if llm is not None:
                del llm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if tmp_dir is not None and tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed_total = time.time() - t0
    ordered_recs = [existing[str(it["id"])] for it in pool_items if str(it["id"]) in existing]
    active_items = filter_active_band(
        pool_items, existing, min_correct=args.min_correct, max_correct=args.max_correct
    )

    with active_path.open("w", encoding="utf-8") as f:
        for item in active_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    by_group = summarize_records(ordered_recs, "group")
    by_family = summarize_records(ordered_recs, "template_family_id")
    print_summary_table(f"Re-Band Cycle {args.cycle} by Group (Rung/Grade)", by_group, "group")
    print_summary_table(f"Re-Band Cycle {args.cycle} by Family", by_family, "template_family_id")

    total_dead = sum(1 for r in ordered_recs if r["num_correct"] < args.min_correct)
    total_active = len(active_items)
    total_sat = sum(1 for r in ordered_recs if r["num_correct"] > args.max_correct)

    report = {
        "cycle": args.cycle,
        "model": args.model,
        "is_peft_lora": is_lora,
        "sha": sha,
        "gpu": gpu_name,
        "dtype": resolved_dtype,
        "pool_jsonl": str(args.pool_jsonl),
        "active_band_jsonl": str(active_path),
        "n_candidates": len(ordered_recs),
        "n_dead": total_dead,
        "n_active_band": total_active,
        "active_band_pct": round(100.0 * total_active / max(1, len(ordered_recs)), 2),
        "n_saturated": total_sat,
        "band_bounds": [args.min_correct, args.max_correct],
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "new_completion_tokens": new_comp_tokens,
        "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in ordered_recs),
        "elapsed_sec": round(elapsed_total, 2),
        "completion_tok_per_sec": round(new_comp_tokens / max(1e-6, elapsed_total), 1) if remaining else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "by_group": by_group,
        "by_family": by_family,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\nCycle {args.cycle} complete: {total_active}/{len(ordered_recs)} items "
        f"({report['active_band_pct']:.1f}%) in [{args.min_correct}-{args.max_correct}/{args.n_samples}] band."
    )
    print(f"Active pool -> {active_path}")
    print(f"Report      -> {report_path}")


if __name__ == "__main__":
    main()
