"""
Session 1 starter script: Download MathCAMPS, apply the LittleLearner paper's
Appendix C.2.1 filters (+ multi-turn followup_to check), print grade-level
counts, and export a 15-item Grade 6-8 sample for manual tutoring inspection.

Run locally on your MacBook:
    pip install datasets pandas
    python3 inspect_mathcamps.py
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import pandas as pd
from datasets import load_dataset


def extract_grade(standard: str) -> str:
    """Extract grade prefix (K, 1..8) from a Common Core standard ID like '8.EE.C.7'."""
    if not standard:
        return "UNKNOWN"
    prefix = str(standard).split(".")[0].strip().upper()
    return prefix if prefix in {"K", "1", "2", "3", "4", "5", "6", "7", "8"} else "OTHER"


def is_single_numeric(answer: str) -> bool:
    """Return True if answer parses cleanly as an integer, decimal, or simple fraction."""
    s = str(answer).strip().replace(",", "")
    if not s:
        return False
    # Handle mixed numbers like "1 1/2"
    mixed = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if mixed:
        return int(mixed.group(3)) != 0
    try:
        Fraction(s)
        return True
    except (ValueError, ZeroDivisionError):
        return False


def answer_in_question_verbatim(question: str, answer: str) -> bool:
    """Check if the gold answer string appears verbatim as a standalone token in the prompt."""
    ans = str(answer).strip()
    if not ans:
        return False
    pattern = r"(?<![\w.])" + re.escape(ans) + r"(?![\w.])"
    return bool(re.search(pattern, str(question)))


def main() -> None:
    print("Loading mathcamps/mathcamps from Hugging Face...")
    ds_dict = load_dataset("mathcamps/mathcamps")
    split_name = next(iter(ds_dict.keys()))
    ds = ds_dict[split_name]
    print(f"Split: '{split_name}' | Rows: {len(ds)} | Columns: {ds.column_names}\n")

    df = ds.to_pandas()

    # Detect question text column safely
    q_col = next(
        (c for c in ["statement", "question", "problem", "prompt", "text"] if c in df.columns),
        None,
    )
    if q_col is None:
        raise ValueError(f"Could not find question text column in {list(df.columns)}")

    df["grade"] = df["standard"].apply(extract_grade)
    df["is_followup"] = df["followup_to"].notna() if "followup_to" in df.columns else False
    df["is_numeric"] = df["answer"].apply(is_single_numeric)
    df["ans_in_prompt"] = [
        answer_in_question_verbatim(q, a) for q, a in zip(df[q_col], df["answer"])
    ]

    print("=== 1. Raw Dataset Breakdown ===")
    print(f"Total rows:               {len(df)}")
    print(f"Standalone (no followup): {(~df['is_followup']).sum()}")
    print(f"Follow-up items:          {df['is_followup'].sum()}")
    print(f"Unique standards:         {df['standard'].nunique()}\n")

    # Step 1: Keep standalone items only (no multi-turn dependency)
    work = df[~df["is_followup"]].copy()

    # Step 2: Paper Appendix C.2.1 Filter 1 — drop standards with < 30 unique gold answers
    unique_ans_per_std = work.groupby("standard")["answer"].nunique()
    low_entropy_stds = set(unique_ans_per_std[unique_ans_per_std < 30].index)
    before = len(work)
    work = work[~work["standard"].isin(low_entropy_stds)].copy()
    print(
        f"Filter 1 (<30 unique answers/standard): dropped {len(low_entropy_stds)} standards "
        f"({before - len(work)} items)"
    )

    # Step 3: Paper Appendix C.2.1 Filter 2 — drop items where gold answer appears verbatim in prompt
    before = len(work)
    work = work[~work["ans_in_prompt"]].copy()
    print(f"Filter 2 (answer verbatim in question): dropped {before - len(work)} items")

    # Step 4: Paper Appendix C.2.1 Filter 3 — drop 6.EE.B.7 (mislabeled Grade 3 add/sub)
    before = len(work)
    work = work[work["standard"] != "6.EE.B.7"].copy()
    print(f"Filter 3 (exclude 6.EE.B.7):            dropped {before - len(work)} items\n")

    print("=== 2. Remaining Standalone Items by Grade ===")
    grade_order = ["K", "1", "2", "3", "4", "5", "6", "7", "8", "OTHER", "UNKNOWN"]
    summary = (
        work.groupby("grade")
        .agg(
            total=("answer", "size"),
            numeric=("is_numeric", "sum"),
            non_numeric=("is_numeric", lambda s: (~s).sum()),
            standards=("standard", "nunique"),
        )
        .reindex([g for g in grade_order if g in work["grade"].unique()])
    )
    print(summary.to_string())
    print()

    # Save full filtered manifest for Phase 1
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    manifest_path = out_dir / "mathcamps_filtered_manifest.csv"
    work.to_csv(manifest_path, index=False)
    print(f"Saved full filtered manifest ({len(work)} rows) -> {manifest_path}")

    # Export and print 15 Grade 6-8 items (5 per grade) for manual tutoring inspection
    sample_frames = []
    for g in ["6", "7", "8"]:
        sub = work[(work["grade"] == g) & (work["is_numeric"])]
        if len(sub) > 0:
            sample_frames.append(sub.sample(n=min(5, len(sub)), random_state=42))

    if sample_frames:
        audit_df = pd.concat(sample_frames, ignore_index=True)
        audit_path = out_dir / "grade6_8_audit_sample.csv"
        audit_cols = [c for c in ["id", "grade", "standard", q_col, "answer"] if c in audit_df.columns]
        audit_df[audit_cols].to_csv(audit_path, index=False)
        print(f"Saved 15-item Grade 6-8 manual audit sample -> {audit_path}\n")

        print("=== 3. First 15 Grade 6-8 Items to Audit with Your Tutoring Lens ===")
        for idx, row in audit_df.iterrows():
            item_id = row.get("id", idx)
            print(f"[{idx + 1}] Grade {row['grade']} | {row['standard']} | ID: {item_id}")
            print(f"    Q: {row[q_col]}")
            print(f"    Gold Answer: {row['answer']}\n")


if __name__ == "__main__":
    main()