"""
Phase 1 Evaluation Analysis Script.

Reads streamed JSONL outputs from scripts/run_phase1_eval.py, prints Summary by
Slice, Accuracy by Grade, and Grade 8 pass@1 vs pass@16 tables, and exports
publication-ready figures plus a stratified error-audit CSV.

Usage:
    .venv/bin/python analysis/analyze_phase1.py --runs-dir runs/phase1 --out-dir report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = [
    ("littlelearner-5b-chatty", "5b-chatty"),
    ("littlelearner-5b-grpo-math-expert", "5b-grpo-expert"),
    ("unfiltered-5b-grpo-math-expert", "unfiltered-grpo"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_questions(manifest_csv: Path, tutor_jsonl: Path) -> dict[str, str]:
    questions: dict[str, str] = {}
    if manifest_csv.exists():
        df = pd.read_csv(manifest_csv)
        q_col = next(
            (c for c in ["statement", "question", "problem", "prompt", "text"] if c in df.columns),
            None,
        )
        if q_col and "id" in df.columns:
            for item_id, q in zip(df["id"], df[q_col]):
                questions[str(item_id)] = str(q)
    if tutor_jsonl.exists():
        for rec in load_jsonl(tutor_jsonl):
            if "id" in rec and "question" in rec:
                questions[str(rec["id"])] = str(rec["question"])
    return questions


def load_greedy_frame(runs_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for slug, label in MODELS:
        path = runs_dir / f"{slug}_greedy.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing greedy run file: {path}")
        for rec in load_jsonl(path):
            sample = rec["samples"][0] if rec.get("samples") else {}
            rows.append(
                {
                    "model_slug": slug,
                    "model_label": label,
                    "item_id": str(rec["item_id"]),
                    "source": str(rec["source"]),
                    "grade": str(rec["grade"]),
                    "standard": str(rec["standard"]),
                    "gold_answer": str(rec["gold_answer"]),
                    "is_correct": bool(sample.get("is_correct", rec["num_correct"] > 0)),
                    "parse_failed": bool(sample.get("parse_failed", rec["num_parse_failed"] > 0)),
                    "extracted_raw": sample.get("extracted_raw"),
                    "reason": sample.get("reason"),
                    "response_text": sample.get("text", ""),
                }
            )
    return pd.DataFrame(rows)


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact Chen et al. (2021) unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    if n - c < k_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, k_eff) / math.comb(n, k_eff))


def load_pass16_frame(runs_dir: Path) -> pd.DataFrame:
    path = runs_dir / "littlelearner-5b-chatty_grade8_pass16.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing pass@16 run file: {path}")
    rows: list[dict[str, Any]] = []
    for rec in load_jsonl(path):
        n = int(rec["n_samples"])
        c = int(rec["num_correct"])
        pf = int(rec["num_parse_failed"])
        rows.append(
            {
                "item_id": str(rec["item_id"]),
                "source": str(rec["source"]),
                "grade": str(rec["grade"]),
                "standard": str(rec["standard"]),
                "gold_answer": str(rec["gold_answer"]),
                "n_samples": n,
                "num_correct": c,
                "num_parse_failed": pf,
                "sampled_pass1": pass_at_k_unbiased(n, c, 1),
                "pass4": pass_at_k_unbiased(n, c, 4),
                "pass16": 1.0 if c > 0 else 0.0,
                "sample_parse_fail_rate": pf / max(1, n),
            }
        )
    return pd.DataFrame(rows)


def slice_stats(df: pd.DataFrame, mask_fn) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for slug, _ in MODELS:
        sub = df[(df["model_slug"] == slug) & mask_fn(df)]
        n = len(sub)
        acc = 100.0 * sub["is_correct"].mean() if n else 0.0
        pf = 100.0 * sub["parse_failed"].mean() if n else 0.0
        out[slug] = {"n": n, "acc": acc, "pf": pf}
    return out


def format_slice_row(name: str, stats: dict[str, Any]) -> dict[str, Any]:
    chatty = stats["littlelearner-5b-chatty"]
    grpo = stats["littlelearner-5b-grpo-math-expert"]
    unf = stats["unfiltered-5b-grpo-math-expert"]
    return {
        "Slice": name,
        "N": chatty["n"],
        "5b-chatty Acc%": f"{chatty['acc']:.1f}%",
        "5b-chatty PF%": f"{chatty['pf']:.1f}%",
        "5b-grpo Acc%": f"{grpo['acc']:.1f}%",
        "5b-grpo d(pp)": f"{grpo['acc'] - chatty['acc']:+.1f}",
        "5b-grpo PF%": f"{grpo['pf']:.1f}%",
        "unfilt-grpo Acc%": f"{unf['acc']:.1f}%",
        "unfilt d(pp)": f"{unf['acc'] - chatty['acc']:+.1f}",
        "unfilt PF%": f"{unf['pf']:.1f}%",
    }


def build_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    slices = [
        (
            "MathCAMPS All (Grades 2-8)",
            lambda d: d["source"] == "mathcamps",
        ),
        (
            "MathCAMPS Grades 2-5",
            lambda d: (d["source"] == "mathcamps") & (d["grade"].isin(["2", "3", "4", "5"])),
        ),
        (
            "MathCAMPS Grades 6-8",
            lambda d: (d["source"] == "mathcamps") & (d["grade"].isin(["6", "7", "8"])),
        ),
        (
            "MathCAMPS Grade 8 (8.EE.C.7)",
            lambda d: (d["source"] == "mathcamps") & (d["grade"] == "8"),
        ),
        (
            "Tutor Clean Grade 8 (8.EE.C.7)",
            lambda d: d["source"] == "tutor_clean_grade8",
        ),
        (
            "Overall (All Evaluated)",
            lambda d: pd.Series(True, index=d.index),
        ),
    ]
    return pd.DataFrame([format_slice_row(name, slice_stats(df, fn)) for name, fn in slices])


def build_grade_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grade_specs = [
        ("2 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "2"), "2"),
        ("3 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "3"), "3"),
        ("4 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "4"), "4"),
        ("5 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "5"), "5"),
        ("6 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "6"), "6"),
        ("7 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "7"), "7"),
        ("8 (MathCAMPS)", lambda d: (d["source"] == "mathcamps") & (d["grade"] == "8"), "8 (MC)"),
        ("8 (Tutor Clean)", lambda d: d["source"] == "tutor_clean_grade8", "8 (Tutor)"),
    ]
    display_rows: list[dict[str, Any]] = []
    numeric_rows: list[dict[str, Any]] = []
    for label, fn, short_grade in grade_specs:
        st = slice_stats(df, fn)
        row = format_slice_row(label, st)
        row = {"Grade": row.pop("Slice"), **row}
        display_rows.append(row)
        numeric_rows.append(
            {
                "short_grade": short_grade,
                "n": st["littlelearner-5b-chatty"]["n"],
                "littlelearner-5b-chatty": st["littlelearner-5b-chatty"]["acc"],
                "littlelearner-5b-grpo-math-expert": st["littlelearner-5b-grpo-math-expert"]["acc"],
                "unfiltered-5b-grpo-math-expert": st["unfiltered-5b-grpo-math-expert"]["acc"],
            }
        )
    return pd.DataFrame(display_rows), pd.DataFrame(numeric_rows)


def build_pass16_table(greedy_df: pd.DataFrame, p16_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p16_ids = set(p16_df["item_id"])
    g_sub = greedy_df[greedy_df["item_id"].isin(p16_ids)].copy()
    g_pivot = g_sub.pivot(index="item_id", columns="model_slug", values="is_correct").reset_index()
    merged = p16_df.merge(g_pivot, on="item_id", how="left")

    groups = [
        ("MathCAMPS Grade 8 (8.EE.C.7)", merged["source"] == "mathcamps"),
        ("Tutor Clean Grade 8 (8.EE.C.7)", merged["source"] == "tutor_clean_grade8"),
        ("Combined Grade 8", pd.Series(True, index=merged.index)),
    ]
    rows: list[dict[str, Any]] = []
    numeric_rows: list[dict[str, Any]] = []
    for name, mask in groups:
        sub = merged[mask]
        n = len(sub)
        chatty_greedy = 100.0 * sub["littlelearner-5b-chatty"].mean()
        sampled_p1 = 100.0 * sub["sampled_pass1"].mean()
        p4 = 100.0 * sub["pass4"].mean()
        p16 = 100.0 * sub["pass16"].mean()
        headroom = p16 - chatty_greedy
        pf_rate = 100.0 * sub["sample_parse_fail_rate"].mean()
        grpo_greedy = 100.0 * sub["littlelearner-5b-grpo-math-expert"].mean()
        unf_greedy = 100.0 * sub["unfiltered-5b-grpo-math-expert"].mean()

        rows.append(
            {
                "Grade 8 Subset": name,
                "N": n,
                "Chatty Greedy@1": f"{chatty_greedy:.1f}%",
                "Chatty Sampled@1": f"{sampled_p1:.1f}%",
                "Chatty pass@4": f"{p4:.1f}%",
                "Chatty pass@16": f"{p16:.1f}%",
                "Headroom (p16-g1)": f"{headroom:+.1f} pp",
                "Sample PF%": f"{pf_rate:.1f}%",
                "5b-grpo Greedy@1": f"{grpo_greedy:.1f}%",
                "unfilt Greedy@1": f"{unf_greedy:.1f}%",
            }
        )
        numeric_rows.append(
            {
                "subset": name,
                "n": n,
                "chatty_greedy": chatty_greedy,
                "chatty_sampled_p1": sampled_p1,
                "chatty_pass4": p4,
                "chatty_pass16": p16,
                "grpo_greedy": grpo_greedy,
                "unfilt_greedy": unf_greedy,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(numeric_rows)


def plot_accuracy_by_grade(grade_num_df: pd.DataFrame, out_path: Path) -> None:
    mc_only = grade_num_df[grade_num_df["short_grade"].isin(["2", "3", "4", "5", "6", "7", "8 (MC)"])].copy()
    x = np.arange(len(mc_only))

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=200)
    styles = [
        ("littlelearner-5b-chatty", "littlelearner-5b-chatty", "#4C78A8", "o", "-"),
        ("littlelearner-5b-grpo-math-expert", "littlelearner-5b-grpo-math-expert", "#F58518", "s", "-"),
        ("unfiltered-5b-grpo-math-expert", "unfiltered-5b-grpo-math-expert", "#54A24B", "^", "--"),
    ]

    for slug, label, color, marker, ls in styles:
        y = mc_only[slug].values
        ax.plot(x, y, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.3, markersize=7)
        for xi, yi in zip(x, y):
            offset = 1.6 if slug != "unfiltered-5b-grpo-math-expert" else -3.0
            ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, offset * 3), ha="center", fontsize=8, color=color)

    # Visual divider between Grades 2-5 (in-distribution) and Grades 6-8 (higher-grade)
    ax.axvline(3.5, color="#888888", linestyle=":", linewidth=1.3)
    ax.text(1.5, 96, "Grades 2–5", ha="center", fontsize=9.5, color="#555555", fontweight="bold")
    ax.text(5.0, 96, "Grades 6–8 (MathCAMPS)", ha="center", fontsize=9.5, color="#555555", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Grade {g}\n(n={n})" for g, n in zip(mc_only["short_grade"], mc_only["n"])], fontsize=9.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Greedy Pass@1 Accuracy (%)", fontsize=10.5)
    ax.set_title(
        "MathCAMPS Accuracy by Grade (Single-Numeric Items, N = 3,428)\n"
        "Descriptive comparison across public 5B checkpoints (not causal)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_grade8_stress_test(p16_num_df: pd.DataFrame, out_path: Path) -> None:
    sub = p16_num_df[p16_num_df["subset"] != "Combined Grade 8"].copy()
    labels = [
        "MathCAMPS Grade 8\n(8.EE.C.7 template, n=40)",
        "Tutor Clean Grade 8\n(multi-step 8.EE.C.7, n=20)",
    ]
    x = np.arange(len(sub))
    width = 0.19

    bars = [
        ("chatty_greedy", "5b-chatty (greedy pass@1)", "#4C78A8"),
        ("chatty_pass16", "5b-chatty (sampled pass@16)", "#9ECAE9"),
        ("grpo_greedy", "5b-grpo-math-expert (greedy pass@1)", "#F58518"),
        ("unfilt_greedy", "unfiltered-5b-grpo-math-expert (greedy pass@1)", "#54A24B"),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=200)
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (col, label, color), off in zip(bars, offsets):
        vals = sub[col].values
        rects = ax.bar(x + off, vals, width, label=label, color=color, edgecolor="white", linewidth=0.7)
        for rect, val in zip(rects, vals):
            ax.annotate(
                f"{val:.1f}%",
                (rect.get_x() + rect.get_width() / 2, val),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.set_title(
        "Grade 8 Stress Test: MathCAMPS vs. Tutor Clean 8.EE.C.7\n"
        "5b-chatty pass@16 latent ceiling vs. GRPO greedy pass@1",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, loc="upper right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_error_audit_csv(
    greedy_df: pd.DataFrame,
    p16_df: pd.DataFrame,
    questions: dict[str, str],
    out_path: Path,
    seed: int = 42,
) -> int:
    # Build wide item-level comparison table
    base = (
        greedy_df[greedy_df["model_slug"] == "littlelearner-5b-chatty"][
            ["item_id", "source", "grade", "standard", "gold_answer"]
        ]
        .copy()
        .reset_index(drop=True)
    )
    base["question"] = base["item_id"].map(lambda i: questions.get(i, ""))

    for slug, short in MODELS:
        sub = greedy_df[greedy_df["model_slug"] == slug].set_index("item_id")
        base[f"{short}_correct"] = base["item_id"].map(sub["is_correct"])
        base[f"{short}_parse_failed"] = base["item_id"].map(sub["parse_failed"])
        base[f"{short}_extracted"] = base["item_id"].map(sub["extracted_raw"])
        base[f"{short}_reason"] = base["item_id"].map(sub["reason"])
        base[f"{short}_response"] = base["item_id"].map(sub["response_text"])

    p16_idx = p16_df.set_index("item_id")
    base["chatty_pass16_num_correct"] = base["item_id"].map(p16_idx["num_correct"])

    buckets = [
        ("tutor_clean_grade8_all", base["source"] == "tutor_clean_grade8", 20),
        (
            "grpo_gain_over_chatty",
            (~base["5b-chatty_correct"])
            & (base["5b-grpo-expert_correct"] | base["unfiltered-grpo_correct"]),
            15,
        ),
        (
            "grpo_regression_from_chatty",
            base["5b-chatty_correct"]
            & ((~base["5b-grpo-expert_correct"]) | (~base["unfiltered-grpo_correct"])),
            15,
        ),
        (
            "parse_failure",
            base["5b-chatty_parse_failed"]
            | base["5b-grpo-expert_parse_failed"]
            | base["unfiltered-grpo_parse_failed"],
            10,
        ),
        (
            "chatty_latent_pass16_correct",
            (~base["5b-chatty_correct"]) & (base["chatty_pass16_num_correct"].fillna(0) > 0),
            10,
        ),
    ]

    picked_frames: list[pd.DataFrame] = []
    seen_ids: set[str] = set()
    for bucket_name, mask, limit in buckets:
        cand = base[mask & (~base["item_id"].isin(seen_ids))].copy()
        if len(cand) > limit:
            cand = cand.sample(n=limit, random_state=seed)
        cand.insert(0, "audit_bucket", bucket_name)
        seen_ids.update(cand["item_id"].tolist())
        picked_frames.append(cand)

    audit_df = pd.concat(picked_frames, ignore_index=True) if picked_frames else base.head(0)
    audit_df.to_csv(out_path, index=False)
    return len(audit_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 1 LittleLearner RL audit runs.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/phase1"))
    parser.add_argument("--out-dir", type=Path, default=Path("report"))
    parser.add_argument("--manifest", type=Path, default=Path("data/mathcamps_filtered_manifest.csv"))
    parser.add_argument("--tutor-jsonl", type=Path, default=Path("data/tutor_clean_grade8.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    greedy_df = load_greedy_frame(args.runs_dir)
    p16_df = load_pass16_frame(args.runs_dir)
    questions = load_questions(args.manifest, args.tutor_jsonl)

    summary_tbl = build_summary_table(greedy_df)
    grade_tbl, grade_num_df = build_grade_table(greedy_df)
    p16_tbl, p16_num_df = build_pass16_table(greedy_df, p16_df)

    print("=== 1. Summary by Slice ===")
    print(summary_tbl.to_string(index=False))
    print()

    print("=== 2. Accuracy by Grade ===")
    print(grade_tbl.to_string(index=False))
    print()

    print("=== 3. Grade 8 pass@1 vs pass@16 (littlelearner-5b-chatty + GRPO Greedy@1) ===")
    print(p16_tbl.to_string(index=False))
    print()

    fig1_path = args.out_dir / "fig1_accuracy_by_grade.png"
    fig2_path = args.out_dir / "fig2_grade8_stress_test.png"
    audit_path = args.out_dir / "error_audit_sample.csv"

    plot_accuracy_by_grade(grade_num_df, fig1_path)
    plot_grade8_stress_test(p16_num_df, fig2_path)
    n_audit = build_error_audit_csv(greedy_df, p16_df, questions, audit_path, seed=args.seed)

    print(f"Generated: {fig1_path}")
    print(f"Generated: {fig2_path}")
    print(f"Generated: {audit_path} ({n_audit} stratified items)")


if __name__ == "__main__":
    main()
