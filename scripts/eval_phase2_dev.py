"""
Phase 2 Step 2.4c: Dev-Split Ablation Evaluator (Colab A100 / L4).

Evaluates the zero-dose base model and the Step 2.4b ablation checkpoints on
`data/phase2/dev_split.jsonl` (never touching `sealed_transfer_test.jsonl`)
at both:
  1. Greedy `pass@1` (T=0.0, n=1, max_new_tokens=512)
  2. Sampled `pass@16` (T=1.0, top_p=0.95, n=16, max_new_tokens=512)

Automatically detects PEFT LoRA adapter checkpoints (`adapter_config.json`),
merges them cleanly into a temporary directory under `/tmp`, evaluates via
vLLM with identical decoding kernels to full-parameter checkpoints, and cleans
up `/tmp` after each checkpoint.

IMPORTANT (protocol.md §0.2):
Always invoke via standalone Python subprocess (`!python3 -u scripts/eval_phase2_dev.py ...`).

Example usage on Colab:
    !python3 -u scripts/eval_phase2_dev.py \
        --eval-jsonl data/phase2/dev_split.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/step24_dev_eval \
        --checkpoints \
            base=littlelearner/littlelearner-1.3b-chatty \
            full_t10=/content/drive/MyDrive/littlelearner_runs/phase2/step24_ablations/full_t10/final_checkpoint \
            full_t125=/content/drive/MyDrive/littlelearner_runs/phase2/step24_ablations/full_t125/final_checkpoint \
            lora64_t10=/content/drive/MyDrive/littlelearner_runs/phase2/step24_ablations/lora64_t10/final_checkpoint
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reward_verifier import score_single  # noqa: E402
from run_phase2_banding_diag import (  # noqa: E402
    format_chat_prompt,
    get_model_sha,
    load_completed_records,
    load_jsonl,
    pass_at_k_unbiased,
)


# ---------------------------------------------------------------------------
# Pure-Python Helpers (Unit-Tested Locally on CPU)
# ---------------------------------------------------------------------------

def parse_checkpoint_specs(specs: list[str]) -> list[tuple[str, str]]:
    """Parse `label=model_or_path` specs into ordered (label, model_path) tuples."""
    parsed: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    for raw in specs:
        if "=" not in raw:
            raise ValueError(
                f"Invalid --checkpoints entry {raw!r}; expected 'label=model_id_or_path'."
            )
        label, path = raw.split("=", 1)
        label = label.strip()
        path = path.strip()
        if not label or not path:
            raise ValueError(f"Empty label or path in --checkpoints entry {raw!r}.")
        if label in seen_labels:
            raise ValueError(f"Duplicate checkpoint label: {label!r}.")
        seen_labels.add(label)
        parsed.append((label, path))
    return parsed


def is_peft_adapter_dir(model_ref: str) -> bool:
    """Return True if model_ref is a local directory containing a PEFT adapter."""
    p = Path(model_ref)
    return p.is_dir() and (p / "adapter_config.json").is_file()


def read_adapter_base_model(adapter_dir: Path) -> str:
    """Extract base_model_name_or_path from adapter_config.json."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base = cfg.get("base_model_name_or_path")
    if not base:
        raise ValueError(f"No base_model_name_or_path found in {adapter_dir / 'adapter_config.json'}")
    return str(base)


def summarize_checkpoint_metrics(
    items: list[dict[str, Any]],
    greedy_by_id: dict[str, dict[str, Any]],
    sampled_by_id: dict[str, dict[str, Any]],
    *,
    k_eval: int = 16,
) -> dict[str, Any]:
    """Compute overall and per-rung greedy pass@1 + sampled pass@k metrics."""

    def _agg(sub_items: list[dict[str, Any]]) -> dict[str, Any]:
        n_items = len(sub_items)
        g_correct = 0
        g_pf = 0
        g_wm = 0
        g_trunc = 0
        g_tokens = 0

        s_pass1_sum = 0.0
        s_passk_sum = 0.0
        s_samples = 0
        s_pf = 0
        s_wm = 0
        s_trunc = 0
        s_tokens = 0
        n_dead = 0
        n_active = 0
        n_sat = 0

        for it in sub_items:
            iid = str(it["id"])
            g = greedy_by_id.get(iid)
            if g is not None:
                g_correct += int(g["is_correct"])
                g_pf += int(g["parse_failed"])
                g_wm += int(g["wrong_math"])
                g_trunc += int(g["truncated"])
                g_tokens += int(g.get("completion_tokens", 0))

            s = sampled_by_id.get(iid)
            if s is not None:
                n_s = int(s["n_samples"])
                c_s = int(s["num_correct"])
                s_pass1_sum += pass_at_k_unbiased(n_s, c_s, 1)
                s_passk_sum += pass_at_k_unbiased(n_s, c_s, k_eval)
                s_samples += n_s
                s_pf += int(s["num_parse_failed"])
                s_wm += int(s["num_wrong_math"])
                s_trunc += int(s["num_truncated"])
                s_tokens += int(s.get("completion_tokens", 0))
                if c_s == 0:
                    n_dead += 1
                elif c_s >= n_s:
                    n_sat += 1
                else:
                    n_active += 1

        denom = max(1, n_items)
        s_denom = max(1, s_samples)
        return {
            "n_items": n_items,
            "greedy_pass1_pct": round(100.0 * g_correct / denom, 2),
            "greedy_correct": g_correct,
            "greedy_pf_pct": round(100.0 * g_pf / denom, 2),
            "greedy_wm_pct": round(100.0 * g_wm / denom, 2),
            "greedy_trunc_pct": round(100.0 * g_trunc / denom, 2),
            "greedy_avg_tokens": round(g_tokens / denom, 1),
            "sampled_pass1_pct": round(100.0 * s_pass1_sum / denom, 2),
            f"sampled_pass{k_eval}_pct": round(100.0 * s_passk_sum / denom, 2),
            "sampled_pf_pct": round(100.0 * s_pf / s_denom, 2),
            "sampled_wm_pct": round(100.0 * s_wm / s_denom, 2),
            "sampled_trunc_pct": round(100.0 * s_trunc / s_denom, 2),
            "sampled_avg_tokens": round(s_tokens / s_denom, 1),
            "n_dead_0": n_dead,
            "n_active_mixed": n_active,
            "n_saturated": n_sat,
        }

    by_rung: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_rung[str(it.get("rung", it.get("grade", "all")))].append(it)

    return {
        "overall": _agg(items),
        "by_rung": {r: _agg(by_rung[r]) for r in sorted(by_rung.keys())},
    }


def compute_paired_deltas(
    items: list[dict[str, Any]],
    base_greedy: dict[str, dict[str, Any]],
    cand_greedy: dict[str, dict[str, Any]],
    base_sampled: dict[str, dict[str, Any]],
    cand_sampled: dict[str, dict[str, Any]],
    *,
    k_eval: int = 16,
) -> dict[str, Any]:
    """Compute paired greedy win/loss counts and mean pass@1 / pass@k deltas vs base."""
    g_wins = 0
    g_losses = 0
    g_ties = 0
    s_passk_delta_sum = 0.0
    n_paired = 0

    for it in items:
        iid = str(it["id"])
        if iid in base_greedy and iid in cand_greedy:
            b = int(base_greedy[iid]["is_correct"])
            c = int(cand_greedy[iid]["is_correct"])
            if c > b:
                g_wins += 1
            elif c < b:
                g_losses += 1
            else:
                g_ties += 1
        if iid in base_sampled and iid in cand_sampled:
            bs = base_sampled[iid]
            cs = cand_sampled[iid]
            b_pk = pass_at_k_unbiased(int(bs["n_samples"]), int(bs["num_correct"]), k_eval)
            c_pk = pass_at_k_unbiased(int(cs["n_samples"]), int(cs["num_correct"]), k_eval)
            s_passk_delta_sum += c_pk - b_pk
            n_paired += 1

    n_total = max(1, g_wins + g_losses + g_ties)
    return {
        "greedy_delta_pp": round(100.0 * (g_wins - g_losses) / n_total, 2),
        "greedy_wins_vs_base": g_wins,
        "greedy_losses_vs_base": g_losses,
        "greedy_ties": g_ties,
        f"sampled_pass{k_eval}_delta_pp": round(100.0 * s_passk_delta_sum / max(1, n_paired), 2),
    }


def print_comparison_table(summary: dict[str, Any], k_eval: int = 16) -> None:
    pk_key = f"sampled_pass{k_eval}_pct"
    dk_key = f"sampled_pass{k_eval}_delta_pp"
    print("\n=== Step 2.4c Dev-Split Ablation Comparison (Overall) ===")
    header = (
        f"{'Checkpoint':<16} | {'Greedy p@1':>10} | {'Δp@1':>7} | "
        f"{f'Sampled p@{k_eval}':>12} | {f'Δp@{k_eval}':>7} | "
        f"{'G-PF%':>6} | {'S-PF%':>6} | {'S-Trunc%':>8} | {'0 / Mix / Full':>14}"
    )
    print(header)
    print("-" * len(header))
    for label, entry in summary["checkpoints"].items():
        ov = entry["metrics"]["overall"]
        delta = entry.get("delta_vs_base") or {}
        d1 = f"{delta['greedy_delta_pp']:+.1f}pp" if "greedy_delta_pp" in delta else "   —   "
        dk = f"{delta[dk_key]:+.1f}pp" if dk_key in delta else "   —   "
        band_str = f"{ov['n_dead_0']}/{ov['n_active_mixed']}/{ov['n_saturated']}"
        print(
            f"{label:<16} | {ov['greedy_pass1_pct']:>9.2f}% | {d1:>7} | "
            f"{ov[pk_key]:>11.2f}% | {dk:>7} | "
            f"{ov['greedy_pf_pct']:>5.1f}% | {ov['sampled_pf_pct']:>5.1f}% | "
            f"{ov['sampled_trunc_pct']:>7.2f}% | {band_str:>14}"
        )

    print("\n=== Breakdown by Rung (Greedy pass@1 / Sampled pass@16) ===")
    rungs = sorted(
        {
            r
            for entry in summary["checkpoints"].values()
            for r in entry["metrics"]["by_rung"].keys()
        }
    )
    r_hdr = f"{'Checkpoint':<16} | " + " | ".join(f"{'Rung ' + r + ' (p@1 / p@' + str(k_eval) + ')':>22}" for r in rungs)
    print(r_hdr)
    print("-" * len(r_hdr))
    for label, entry in summary["checkpoints"].items():
        cols = []
        for r in rungs:
            rm = entry["metrics"]["by_rung"].get(r)
            if rm:
                cols.append(f"{rm['greedy_pass1_pct']:>6.1f}% / {rm[pk_key]:>6.1f}%     ")
            else:
                cols.append(f"{'—':>22}")
        print(f"{label:<16} | " + " | ".join(cols))


# ---------------------------------------------------------------------------
# GPU Evaluation Helpers (vLLM + Automatic PEFT LoRA Merging)
# ---------------------------------------------------------------------------

def maybe_merge_peft_to_tmp(model_ref: str, resolved_dtype: str, label: str) -> tuple[str, str, Path | None]:
    """
    If `model_ref` is a PEFT LoRA adapter dir, merge it onto its base model in a temp
    directory under `/tmp` and return (merged_dir, tokenizer_source, temp_dir_to_cleanup).
    Otherwise return (model_ref, model_ref, None).
    """
    if not is_peft_adapter_dir(model_ref):
        return model_ref, model_ref, None

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = Path(model_ref)
    base_id = read_adapter_base_model(adapter_dir)
    torch_dtype = torch.bfloat16 if resolved_dtype == "bfloat16" else torch.float16

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"merged_eval_{label}_"))
    print(f"[{label}] Detected PEFT LoRA adapter -> merging with base '{base_id}' into {tmp_dir} ({resolved_dtype}) ...")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch_dtype)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(tmp_dir))

    tok_src = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else base_id
    tok = AutoTokenizer.from_pretrained(tok_src)
    tok.save_pretrained(str(tmp_dir))

    del merged, peft_model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{label}] Merged LoRA adapter in {time.time() - t0:.1f}s.")
    return str(tmp_dir), str(tmp_dir), tmp_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Step 2.4c Dev-Split Ablation Evaluator.")
    parser.add_argument("--eval-jsonl", type=Path, default=Path("data/phase2/dev_split.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more 'label=model_id_or_path' specs (put base checkpoint first for paired deltas).",
    )
    parser.add_argument("--base-label", type=str, default=None, help="Label used as paired-delta baseline (defaults to first checkpoint).")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap for quick smoke tests.")
    args = parser.parse_args()

    ckpt_specs = parse_checkpoint_specs(args.checkpoints)
    base_label = args.base_label or ckpt_specs[0][0]
    items = load_jsonl(args.eval_jsonl)
    if args.max_items is not None:
        items = items[: args.max_items]
    print(f"Loaded {len(items)} evaluation items from {args.eval_jsonl}.")

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if args.dtype == "auto":
        resolved_dtype = (
            "bfloat16"
            if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
            else "float16"
        )
    else:
        resolved_dtype = args.dtype

    args.out_dir.mkdir(parents=True, exist_ok=True)
    greedy_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, n=1)
    sampled_params = SamplingParams(
        temperature=args.sample_temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=args.n_samples,
    )

    all_greedy: dict[str, dict[str, dict[str, Any]]] = {}
    all_sampled: dict[str, dict[str, dict[str, Any]]] = {}
    summary_ckpts: dict[str, Any] = {}

    for label, model_ref in ckpt_specs:
        print(f"\n{'=' * 70}\nEvaluating checkpoint [{label}]: {model_ref}\n{'=' * 70}")
        greedy_path = args.out_dir / f"{label}_greedy.jsonl"
        sampled_path = args.out_dir / f"{label}_sampled_n{args.n_samples}.jsonl"

        existing_g = load_completed_records(greedy_path)
        existing_s = load_completed_records(sampled_path)
        rem_g = [it for it in items if str(it["id"]) not in existing_g]
        rem_s = [it for it in items if str(it["id"]) not in existing_s]
        print(
            f"[{label}] Greedy cached={len(existing_g)}/{len(items)} | "
            f"Sampled cached={len(existing_s)}/{len(items)}"
        )

        is_lora = is_peft_adapter_dir(model_ref)
        sha = "local_checkpoint" if Path(model_ref).exists() else get_model_sha(model_ref)
        elapsed_g = 0.0
        elapsed_s = 0.0

        if rem_g or rem_s:
            load_path, tok_path, tmp_dir = maybe_merge_peft_to_tmp(model_ref, resolved_dtype, label)
            llm = None
            try:
                tokenizer = AutoTokenizer.from_pretrained(tok_path)
                llm = LLM(
                    model=load_path,
                    tokenizer=tok_path,
                    dtype=resolved_dtype,
                    max_model_len=4096,
                    gpu_memory_utilization=args.gpu_memory_utilization,
                    enforce_eager=args.enforce_eager,
                )

                # Pass 1: Greedy pass@1
                if rem_g:
                    t0 = time.time()
                    with greedy_path.open("a", encoding="utf-8") as fg:
                        for start in range(0, len(rem_g), args.batch_size):
                            chunk = rem_g[start : start + args.batch_size]
                            prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
                            outputs = llm.generate(prompts, greedy_params, use_tqdm=False)
                            for it, out in zip(chunk, outputs):
                                o = out.outputs[0]
                                _, grade = score_single(o.text, it["answer"])
                                tok_len = len(o.token_ids) if getattr(o, "token_ids", None) is not None else 0
                                rec = {
                                    "item_id": str(it["id"]),
                                    "rung": str(it.get("rung", "all")),
                                    "template_family_id": str(it.get("template_family_id", "unknown")),
                                    "is_correct": bool(grade.is_correct),
                                    "parse_failed": bool(grade.parse_failed),
                                    "wrong_math": bool((not grade.is_correct) and (not grade.parse_failed)),
                                    "truncated": bool(getattr(o, "finish_reason", None) == "length"),
                                    "completion_tokens": tok_len,
                                    "extracted_answer": grade.extracted_raw,
                                    "gold_answer": str(it["answer"]),
                                    "reason": grade.reason,
                                    "response_text": o.text,
                                }
                                fg.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                existing_g[rec["item_id"]] = rec
                            fg.flush()
                    elapsed_g = time.time() - t0
                    print(f"[{label}] Greedy pass@1 finished in {elapsed_g:.1f}s.")

                # Pass 2: Sampled pass@16
                if rem_s:
                    t0 = time.time()
                    new_s_toks = 0
                    with sampled_path.open("a", encoding="utf-8") as fs:
                        for start in range(0, len(rem_s), args.batch_size):
                            chunk = rem_s[start : start + args.batch_size]
                            prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
                            outputs = llm.generate(prompts, sampled_params, use_tqdm=False)
                            for it, out in zip(chunk, outputs):
                                num_correct = 0
                                num_pf = 0
                                num_wm = 0
                                num_trunc = 0
                                item_toks = 0
                                for o in out.outputs:
                                    _, grade = score_single(o.text, it["answer"])
                                    tok_len = len(o.token_ids) if getattr(o, "token_ids", None) is not None else 0
                                    item_toks += tok_len
                                    if getattr(o, "finish_reason", None) == "length":
                                        num_trunc += 1
                                    if grade.is_correct:
                                        num_correct += 1
                                    elif grade.parse_failed:
                                        num_pf += 1
                                    else:
                                        num_wm += 1
                                new_s_toks += item_toks
                                rec = {
                                    "item_id": str(it["id"]),
                                    "rung": str(it.get("rung", "all")),
                                    "template_family_id": str(it.get("template_family_id", "unknown")),
                                    "n_samples": len(out.outputs),
                                    "num_correct": num_correct,
                                    "num_parse_failed": num_pf,
                                    "num_wrong_math": num_wm,
                                    "num_truncated": num_trunc,
                                    "completion_tokens": item_toks,
                                }
                                fs.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                existing_s[rec["item_id"]] = rec
                            fs.flush()
                    elapsed_s = time.time() - t0
                    tok_s = new_s_toks / max(1e-6, elapsed_s)
                    print(
                        f"[{label}] Sampled pass@{args.n_samples} finished in {elapsed_s:.1f}s "
                        f"({new_s_toks:,} comp tok | {tok_s:.1f} comp tok/s)."
                    )
            finally:
                if llm is not None:
                    del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if tmp_dir is not None and tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        all_greedy[label] = existing_g
        all_sampled[label] = existing_s
        metrics = summarize_checkpoint_metrics(items, existing_g, existing_s, k_eval=args.n_samples)
        summary_ckpts[label] = {
            "model_ref": model_ref,
            "sha": sha,
            "is_peft_lora": is_lora,
            "greedy_elapsed_sec": round(elapsed_g, 2),
            "sampled_elapsed_sec": round(elapsed_s, 2),
            "metrics": metrics,
        }

    # Compute paired deltas against base_label
    if base_label in all_greedy:
        for label in summary_ckpts:
            if label == base_label:
                summary_ckpts[label]["delta_vs_base"] = None
            else:
                summary_ckpts[label]["delta_vs_base"] = compute_paired_deltas(
                    items,
                    all_greedy[base_label],
                    all_greedy[label],
                    all_sampled[base_label],
                    all_sampled[label],
                    k_eval=args.n_samples,
                )

    summary = {
        "eval_jsonl": str(args.eval_jsonl),
        "n_items": len(items),
        "base_label": base_label,
        "gpu": gpu_name,
        "dtype": resolved_dtype,
        "n_samples": args.n_samples,
        "sample_temperature": args.sample_temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoints": summary_ckpts,
    }
    summary_path = args.out_dir / "dev_ablation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_comparison_table(summary, k_eval=args.n_samples)
    print(f"\nSaved full summary -> {summary_path}")
    print("Done! Remember to disconnect your Colab GPU runtime when finished.")


if __name__ == "__main__":
    main()
