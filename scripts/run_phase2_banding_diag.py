"""
Phase 2 Step 2.2: 1.3B Difficulty-Banding Diagnostic (Colab L4 / A100).

Runs 16-sample-per-item rollouts on `littlelearner/littlelearner-1.3b-chatty`
across Rungs 1-3 of `data/phase2/dev_split.jsonl` using vLLM, grades every
sample via scripts/reward_verifier.py, streams JSONL to Google Drive, and
prints per-rung & per-family 0/16 vs. 1-15/16 vs. 16/16 banding tables.

IMPORTANT (protocol.md §0.2):
Always run as a standalone Python subprocess (`python3 -u scripts/...`), NEVER
inside an interactive Jupyter/IPython cell (IPython breaks vLLM's cutlass import).

Example usage on Colab (with Google Drive mounted):
    # 1) 30-second smoke test (6 items = 2 per rung):
    !python3 -u scripts/run_phase2_banding_diag.py \
        --dev-jsonl data/phase2/dev_split.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/banding_diag \
        --smoke-test

    # 2) Full 180-item diagnostic at T=1.0 (and optionally T=2.0 in one run):
    !python3 -u scripts/run_phase2_banding_diag.py \
        --dev-jsonl data/phase2/dev_split.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/banding_diag \
        --temperatures 1.0 2.0
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reward_verifier import score_single  # noqa: E402

DEFAULT_MODEL = "littlelearner/littlelearner-1.3b-chatty"
PROMPT_TEMPLATE = "{question}"


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact Chen et al. (2021) unbiased pass@k estimator."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_completed_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load already-saved JSONL rows keyed by item_id for crash-safe resume."""
    done: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "item_id" in rec:
                    done[str(rec["item_id"])] = rec
            except json.JSONDecodeError:
                continue
    return done


def format_chat_prompt(tokenizer: Any, question: str) -> str:
    """Raw `{question}` single user turn using checkpoint's own chat template."""
    user_content = PROMPT_TEMPLATE.format(question=question.strip())
    messages = [{"role": "user", "content": user_content}]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_content + "\n\nSolution:\n"


def get_model_sha(model_id: str) -> str:
    try:
        from huggingface_hub import HfApi

        return str(HfApi().model_info(model_id).sha)
    except Exception:
        return "unknown"


def select_items(items: list[dict[str, Any]], smoke_test: bool) -> list[dict[str, Any]]:
    if not smoke_test:
        return items
    # Pick 2 items per rung for a balanced 6-item smoke test
    by_rung: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_rung[int(it["rung"])].append(it)
    selected: list[dict[str, Any]] = []
    for rung in sorted(by_rung.keys()):
        selected.extend(by_rung[rung][:2])
    return selected


def summarize_records(records: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[rec[group_key]].append(rec)

    summary_rows: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        grp = buckets[key]
        n_items = len(grp)
        dead = sum(1 for r in grp if r["num_correct"] == 0)
        saturated = sum(1 for r in grp if r["num_correct"] == r["n_samples"])
        mixed = n_items - dead - saturated

        total_samples = sum(r["n_samples"] for r in grp)
        total_correct = sum(r["num_correct"] for r in grp)
        total_pf = sum(r["num_parse_failed"] for r in grp)
        total_wrong_math = sum(r["num_wrong_math"] for r in grp)
        total_trunc = sum(r.get("num_truncated", 0) for r in grp)
        total_comp_tokens = sum(r.get("completion_tokens", 0) for r in grp)

        p1 = sum(pass_at_k_unbiased(r["n_samples"], r["num_correct"], 1) for r in grp) / max(1, n_items)
        p4 = sum(pass_at_k_unbiased(r["n_samples"], r["num_correct"], 4) for r in grp) / max(1, n_items)
        p16 = sum(1.0 for r in grp if r["num_correct"] > 0) / max(1, n_items)

        summary_rows.append(
            {
                group_key: key,
                "n_items": n_items,
                "dead_0_of_n": dead,
                "dead_pct": round(100.0 * dead / max(1, n_items), 1),
                "mixed_1_to_15": mixed,
                "mixed_pct": round(100.0 * mixed / max(1, n_items), 1),
                "saturated_all": saturated,
                "saturated_pct": round(100.0 * saturated / max(1, n_items), 1),
                "pass1_pct": round(100.0 * p1, 1),
                "pass4_pct": round(100.0 * p4, 1),
                "pass16_pct": round(100.0 * p16, 1),
                "sample_reward_pct": round(100.0 * total_correct / max(1, total_samples), 1),
                "sample_pf_pct": round(100.0 * total_pf / max(1, total_samples), 1),
                "sample_wrong_math_pct": round(100.0 * total_wrong_math / max(1, total_samples), 1),
                "sample_trunc_pct": round(100.0 * total_trunc / max(1, total_samples), 1),
                "completion_tokens": total_comp_tokens,
            }
        )
    return summary_rows


def print_summary_table(title: str, rows: list[dict[str, Any]], key_col: str) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{key_col:24s} | {'N':>3s} | {'0/16 Dead':>11s} | {'1-15 Mixed':>11s} | {'16/16 Sat':>11s} | "
        f"{'p@1':>5s} | {'p@4':>5s} | {'p@16':>5s} | {'PF%':>5s} | {'WM%':>5s} | {'Trn%':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{str(r[key_col]):24s} | {r['n_items']:3d} | "
            f"{r['dead_0_of_n']:3d} ({r['dead_pct']:4.1f}%) | "
            f"{r['mixed_1_to_15']:3d} ({r['mixed_pct']:4.1f}%) | "
            f"{r['saturated_all']:3d} ({r['saturated_pct']:4.1f}%) | "
            f"{r['pass1_pct']:5.1f} | {r['pass4_pct']:5.1f} | {r['pass16_pct']:5.1f} | "
            f"{r['sample_pf_pct']:5.1f} | {r['sample_wrong_math_pct']:5.1f} | {r['sample_trunc_pct']:5.1f}"
        )


def run_diagnostic_for_temperature(
    llm: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    out_jsonl: Path,
    temperature: float,
    top_p: float,
    n_samples: int,
    max_new_tokens: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from vllm import SamplingParams

    existing = load_completed_records(out_jsonl)
    remaining = [it for it in items if str(it["id"]) not in existing]
    print(
        f"\n[T={temperature:.2f}, top_p={top_p:.2f}, n={n_samples}] "
        f"Total: {len(items)} | Already done: {len(existing)} | Remaining: {len(remaining)}"
    )

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        n=n_samples,
    )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    new_comp_tokens = 0

    if remaining:
        with out_jsonl.open("a", encoding="utf-8") as f:
            for start in range(0, len(remaining), batch_size):
                chunk = remaining[start : start + batch_size]
                prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
                outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

                for it, out in zip(chunk, outputs):
                    samples_out: list[dict[str, Any]] = []
                    num_correct = 0
                    num_pf = 0
                    num_wrong_math = 0
                    num_trunc = 0
                    item_comp_tokens = 0

                    for o in out.outputs:
                        reward, grade = score_single(o.text, it["answer"])
                        tok_len = len(o.token_ids) if getattr(o, "token_ids", None) is not None else 0
                        item_comp_tokens += tok_len
                        truncated = getattr(o, "finish_reason", None) == "length"
                        if truncated:
                            num_trunc += 1
                        if grade.is_correct:
                            num_correct += 1
                        elif grade.parse_failed:
                            num_pf += 1
                        else:
                            num_wrong_math += 1

                        samples_out.append(
                            {
                                "text": o.text,
                                "reward": reward,
                                "is_correct": grade.is_correct,
                                "parse_failed": grade.parse_failed,
                                "extracted_raw": grade.extracted_raw,
                                "reason": grade.reason,
                                "completion_tokens": tok_len,
                                "truncated": truncated,
                            }
                        )

                    new_comp_tokens += item_comp_tokens
                    record = {
                        "item_id": str(it["id"]),
                        "rung": int(it["rung"]),
                        "template_family_id": str(it["template_family_id"]),
                        "standard": str(it.get("standard", "8.EE.C.7")),
                        "gold_answer": str(it["answer"]),
                        "temperature": temperature,
                        "top_p": top_p,
                        "n_samples": len(samples_out),
                        "num_correct": num_correct,
                        "num_parse_failed": num_pf,
                        "num_wrong_math": num_wrong_math,
                        "num_truncated": num_trunc,
                        "completion_tokens": item_comp_tokens,
                        "pass_rate": num_correct / max(1, len(samples_out)),
                        "in_mixed_band": 0 < num_correct < len(samples_out),
                        "samples": samples_out,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    existing[record["item_id"]] = record

                f.flush()
                elapsed = time.time() - t0
                tok_s = new_comp_tokens / max(1e-6, elapsed)
                print(
                    f"  Saved {min(start + len(chunk), len(remaining))}/{len(remaining)} "
                    f"({elapsed:.1f}s | {new_comp_tokens:,} completion tok | {tok_s:.1f} comp tok/s)"
                )

    elapsed_total = time.time() - t0
    ordered_records = [existing[str(it["id"])] for it in items if str(it["id"]) in existing]
    perf = {
        "temperature": temperature,
        "top_p": top_p,
        "n_samples": n_samples,
        "new_items_evaluated": len(remaining),
        "new_completion_tokens": new_comp_tokens,
        "elapsed_sec": round(elapsed_total, 2),
        "completion_tok_per_sec": round(new_comp_tokens / max(1e-6, elapsed_total), 1) if remaining else None,
        "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in ordered_records),
    }
    return ordered_records, perf


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2.2: 1.3B 16-sample difficulty-banding diagnostic.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--dev-jsonl", type=Path, default=Path("data/phase2/dev_split.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--temperatures", nargs="+", type=float, default=[1.0])
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16"],
        help="Model dtype; 'auto' picks bfloat16 on SM>=8.0 (L4/A100) and float16 on T4/V100.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    all_items = load_jsonl(args.dev_jsonl)
    items = select_items(all_items, args.smoke_test)
    print(f"Loaded {len(items)} dev items from {args.dev_jsonl} (smoke_test={args.smoke_test}).")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM

    slug = args.model.split("/")[-1]
    sha = get_model_sha(args.model)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
            resolved_dtype = "bfloat16"
        else:
            resolved_dtype = "float16"
    else:
        resolved_dtype = args.dtype
    print(f"Loading {args.model} (sha: {sha[:12]}) on {gpu_name} with dtype={resolved_dtype} ...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        dtype=resolved_dtype,
        max_model_len=4096,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_payload: dict[str, Any] = {
        "model": args.model,
        "sha": sha,
        "gpu": gpu_name,
        "dtype": resolved_dtype,
        "dev_jsonl": str(args.dev_jsonl),
        "n_items": len(items),
        "n_samples": args.n_samples,
        "max_new_tokens": args.max_new_tokens,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs": {},
    }

    for temp in args.temperatures:
        t_tag = f"t{temp:.2f}".replace(".", "p")
        out_jsonl = args.out_dir / f"{slug}_dev_n{args.n_samples}_{t_tag}.jsonl"
        records, perf = run_diagnostic_for_temperature(
            llm=llm,
            tokenizer=tokenizer,
            items=items,
            out_jsonl=out_jsonl,
            temperature=temp,
            top_p=args.top_p,
            n_samples=args.n_samples,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )

        by_rung = summarize_records(records, "rung")
        by_family = summarize_records(records, "template_family_id")
        print_summary_table(f"Banding by Rung (T={temp:.2f})", by_rung, "rung")
        print_summary_table(f"Banding by Template Family (T={temp:.2f})", by_family, "template_family_id")

        summary_payload["runs"][t_tag] = {
            "jsonl_path": str(out_jsonl),
            "perf": perf,
            "by_rung": by_rung,
            "by_family": by_family,
        }

    summary_path = args.out_dir / f"{slug}_banding_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved full banding summary -> {summary_path}")

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
