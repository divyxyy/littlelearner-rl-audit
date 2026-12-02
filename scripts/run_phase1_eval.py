"""
Phase 1 GPU Evaluation Script (Google Colab A100 or Qualia Cloud GPU).

Runs batched vLLM inference across the three public 5B LittleLearner checkpoints on:
  1. Single-numeric filtered MathCAMPS (1-try greedy, temp=0.0)
  2. Optional tutor-written clean Grade 8 set (1-try greedy + 16-try sampled)
  3. Grade 8 MathCAMPS slice (16-try sampled, temp=0.8, for pass@1 vs pass@16)

Features:
  - Streams every scored item to JSONL immediately (resume-safe across disconnects)
  - Pins and logs exact Hugging Face commit SHAs + decoding configs to run_meta.json
  - Uses each checkpoint's own tokenizer and chat template (natural-prose prompt)
  - Supports --smoke-test (5 items) to verify stop tokens and formatting before full run

Setup on Colab / Qualia GPU:
    pip install -q vllm huggingface_hub pandas

Example usage (Colab with Google Drive mounted at /content/drive/MyDrive/littlelearner):
    # 1) 30-second smoke test first:
    python3 scripts/run_phase1_eval.py \
        --manifest data/mathcamps_filtered_manifest.csv \
        --out-dir /content/drive/MyDrive/littlelearner/runs \
        --models littlelearner/littlelearner-5b-chatty \
        --smoke-test

    # 2) Full 3-checkpoint run (+ tutor-written Grade 8 set):
    python3 scripts/run_phase1_eval.py \
        --manifest data/mathcamps_filtered_manifest.csv \
        --tutor-jsonl data/tutor_clean_grade8.jsonl \
        --out-dir /content/drive/MyDrive/littlelearner/runs
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# Allow importing scripts/grader.py regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grader import grade_response  # noqa: E402

DEFAULT_MODELS = [
    "littlelearner/littlelearner-5b-chatty",
    "littlelearner/littlelearner-5b-grpo-math-expert",
    "littlelearner/unfiltered-5b-grpo-math-expert",
]

PROMPT_TEMPLATE = (
    "Solve the following math problem step by step in plain prose. "
    "On the final line, write your final numerical answer in the exact format:\n"
    "Answer: <number>\n\n"
    "Problem:\n{question}"
)


def load_completed_ids(jsonl_path: Path) -> set[str]:
    """Return set of item_ids already saved in a JSONL file for crash-safe resume."""
    done: set[str] = set()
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
                    done.add(str(rec["item_id"]))
            except json.JSONDecodeError:
                continue
    return done


def format_chat_prompt(tokenizer: Any, question: str) -> str:
    """Format user-only chat turn using the checkpoint's own chat template."""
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
        info = HfApi().model_info(model_id)
        return str(info.sha)
    except Exception:
        return "unknown"


def load_eval_items(
    manifest_csv: Path,
    tutor_jsonl: Path | None,
    smoke_test: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load single-numeric MathCAMPS items + optional tutor-written clean Grade 8 set."""
    df = pd.read_csv(manifest_csv)
    q_col = next(c for c in ["statement", "question", "problem", "prompt", "text"] if c in df.columns)

    # Restrict strictly to single-numeric items (excludes 4.OA.B.4 lists & 8.EE.C.8 dicts)
    df = df[df["is_numeric"] == True].copy()  # noqa: E712

    greedy_items: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        greedy_items.append(
            {
                "item_id": str(row.get("id", f"mc_{idx}")),
                "source": "mathcamps",
                "grade": str(row["grade"]),
                "standard": str(row["standard"]),
                "question": str(row[q_col]),
                "gold_answer": str(row["answer"]),
            }
        )

    tutor_items: list[dict[str, Any]] = []
    if tutor_jsonl and tutor_jsonl.exists():
        with tutor_jsonl.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tutor_items.append(
                    {
                        "item_id": str(rec.get("id", f"tutor_g8_{idx:02d}")),
                        "source": "tutor_clean_grade8",
                        "grade": "8",
                        "standard": str(rec.get("standard", "8.EE.C.7")),
                        "question": str(rec["question"]),
                        "gold_answer": str(rec["answer"]),
                    }
                )
        greedy_items.extend(tutor_items)

    # Pass@16 subset: up to 40 MathCAMPS Grade 8 items + all tutor-written Grade 8 items
    mc_g8 = [it for it in greedy_items if it["source"] == "mathcamps" and it["grade"] == "8"]
    pass16_items = mc_g8[:40] + tutor_items

    if smoke_test:
        greedy_items = greedy_items[:5]
        pass16_items = pass16_items[:2]

    return greedy_items, pass16_items


def run_batch_and_stream(
    llm: LLM,
    tokenizer: Any,
    items: list[dict[str, Any]],
    out_jsonl: Path,
    sampling_params: SamplingParams,
    batch_size: int,
    mode_label: str,
) -> None:
    """Run vLLM in chunks and append scored JSONL rows immediately after each chunk."""
    done = load_completed_ids(out_jsonl)
    remaining = [it for it in items if it["item_id"] not in done]
    print(f"  [{mode_label}] Total: {len(items)} | Already done: {len(done)} | Remaining: {len(remaining)}")
    if not remaining:
        return

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with out_jsonl.open("a", encoding="utf-8") as f:
        for start in range(0, len(remaining), batch_size):
            chunk = remaining[start : start + batch_size]
            prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)

            for it, out in zip(chunk, outputs):
                completions = [o.text for o in out.outputs]
                grades = [grade_response(txt, it["gold_answer"]) for txt in completions]
                num_correct = sum(1 for g in grades if g.is_correct)
                num_parse_failed = sum(1 for g in grades if g.parse_failed)

                record = {
                    "item_id": it["item_id"],
                    "source": it["source"],
                    "grade": it["grade"],
                    "standard": it["standard"],
                    "gold_answer": it["gold_answer"],
                    "n_samples": len(completions),
                    "num_correct": num_correct,
                    "num_parse_failed": num_parse_failed,
                    "pass_rate": num_correct / max(1, len(completions)),
                    "any_correct": num_correct > 0,
                    "samples": [
                        {
                            "text": txt,
                            "is_correct": g.is_correct,
                            "parse_failed": g.parse_failed,
                            "extracted_raw": g.extracted_raw,
                            "reason": g.reason,
                        }
                        for txt, g in zip(completions, grades)
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

            f.flush()
            done_so_far = start + len(chunk)
            elapsed = time.time() - t0
            print(f"    Saved {done_so_far}/{len(remaining)} ({elapsed:.1f}s elapsed)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tutor-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--pass16-models", nargs="+", default=["littlelearner/littlelearner-5b-chatty"])
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    greedy_items, pass16_items = load_eval_items(args.manifest, args.tutor_jsonl, args.smoke_test)
    print(f"Loaded {len(greedy_items)} greedy items and {len(pass16_items)} pass@16 Grade-8 items.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.out_dir / "run_meta.json"
    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {"models": {}}

    greedy_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, n=1)
    pass16_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=args.max_new_tokens, n=16)

    for model_id in args.models:
        slug = model_id.split("/")[-1]
        sha = get_model_sha(model_id)
        print(f"\n=== Evaluating {model_id} (sha: {sha[:10]}) ===")

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        llm = LLM(
            model=model_id,
            dtype="bfloat16",
            max_model_len=4096,
            gpu_memory_utilization=0.90,
        )

        meta["models"][model_id] = {
            "sha": sha,
            "max_new_tokens": args.max_new_tokens,
            "greedy_items": len(greedy_items),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        meta_path.write_text(json.dumps(meta, indent=2))

        greedy_out = args.out_dir / f"{slug}_greedy.jsonl"
        run_batch_and_stream(
            llm, tokenizer, greedy_items, greedy_out, greedy_params, args.batch_size, "greedy-1"
        )

        if model_id in args.pass16_models and pass16_items:
            p16_out = args.out_dir / f"{slug}_grade8_pass16.jsonl"
            run_batch_and_stream(
                llm, tokenizer, pass16_items, p16_out, pass16_params, max(8, args.batch_size // 4), "pass@16"
            )

        # Free GPU VRAM cleanly before loading the next 5B checkpoint
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    print("\nAll requested models finished! Remember to disconnect your Colab/Qualia GPU runtime.")


if __name__ == "__main__":
    main()