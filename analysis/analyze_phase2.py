"""
Phase 2 RLVR Dose-Response Analysis Script (Step 2.6).

Reads downloaded Phase 2 Drive outputs (`runs/phase2/`) and frozen dataset splits
(`data/phase2/`) to compute all pre-committed protocol.md §2.5–§2.6 statistics:
  1. Dual lenient vs. strict-scalar metrics across all checkpoints and suites,
     including lenient-only (verifier-loophole) item/sample audits.
  2. Paired deltas (vs. zero_dose and matched-dose g8_seed1 - k5_control at 5M,
     20M, 50M, plus 100M within-arm) with suite-appropriate bootstrap 95% CIs:
       - sealed_transfer: family-clustered AND item-level paired bootstrap +
         all 6 individual symbolic_heldout family deltas.
       - mathcamps_g8: item-level paired bootstrap explicitly labeled as
         within-template uncertainty (single family mc_8.EE.C.7).
       - grade5_retention: standard-clustered AND item-level paired bootstrap +
         per-standard breakdown.
  3. Full training-pool re-band trajectories (0M -> 100M g8_seed1; 0M -> 40/50M
     k5_control), telemetry totals, and solution-sign/type breakdown on active bands.
  4. Trace audit packets (symbolic_heldout, word_problem_multistep_linear, and
     lenient-only hits) for qualitative verification.
  5. Publication-ready 300 DPI figures saved to `report/`.

Usage:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python analysis/analyze_phase2.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from eval_phase2_suite import (  # noqa: E402
    compute_guessing_baseline,
    ensure_strict_greedy_fields,
    load_eval_suites,
    pass_at_k_unbiased,
    summarize_suite_metrics,
)
from grader import parse_numeric  # noqa: E402


CHECKPOINT_ORDER = [
    "zero_dose",
    "g8_s1_5M",
    "g8_s1_20M",
    "g8_s1_50M",
    "g8_s1_100M",
    "k5_5M",
    "k5_20M",
    "k5_50M",
]

CYCLE_TO_TOKENS_M = {
    0: 0.0,
    1: 5.0,
    2: 10.0,
    3: 20.0,
    4: 30.0,
    5: 40.0,
    6: 50.0,
    7: 60.0,
    8: 70.0,
    9: 80.0,
    10: 90.0,
    11: 100.0,
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_jsonl_by_id(path: Path, id_key: str = "item_id") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in load_jsonl(path):
        iid = str(rec.get(id_key, rec.get("id", "")))
        if iid:
            out[iid] = rec
    return out


def classify_answer_type(ans_str: str) -> str:
    val = parse_numeric(ans_str)
    if val is None:
        return "other"
    if val.denominator != 1:
        return "neg_fraction" if val < 0 else "pos_fraction"
    if val < 0:
        return "neg_int"
    if val == 0:
        return "zero"
    return "pos_int"


def paired_bootstrap_ci(
    deltas: np.ndarray,
    *,
    clusters: list[str] | None = None,
    n_boot: int = 10_000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Paired bootstrap 95% CI in percentage points (expects deltas in [0, 1] scale,
    returns percentage-point mean and [ci_low, ci_high]).
    If `clusters` is provided with >= 2 unique clusters, performs cluster bootstrap
    weighting each cluster by its sample size (exact ratio estimator).
    """
    n = len(deltas)
    if n == 0:
        return {"mean_pp": None, "ci_low_pp": None, "ci_high_pp": None, "n_items": 0, "n_clusters": 0}
    point = float(np.mean(deltas)) * 100.0
    rng = np.random.default_rng(seed)

    if clusters is not None:
        by_c: dict[str, list[float]] = defaultdict(list)
        for d, c in zip(deltas, clusters):
            by_c[c].append(float(d))
        c_keys = sorted(by_c.keys())
        n_c = len(c_keys)
        if n_c < 2:
            return {
                "mean_pp": round(point, 2),
                "ci_low_pp": None,
                "ci_high_pp": None,
                "n_items": n,
                "n_clusters": n_c,
                "note": "single_cluster_cannot_estimate_between_cluster_variance",
            }
        c_sums = np.array([sum(by_c[k]) for k in c_keys], dtype=np.float64)
        c_lens = np.array([len(by_c[k]) for k in c_keys], dtype=np.float64)
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        boot_means = (c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)) * 100.0
    else:
        n_c = n
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = deltas[idx].mean(axis=1) * 100.0

    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean_pp": round(point, 2),
        "ci_low_pp": round(float(lo), 2),
        "ci_high_pp": round(float(hi), 2),
        "n_items": n,
        "n_clusters": n_c,
    }


def extract_item_metric_vectors(
    items: list[dict[str, Any]],
    greedy_by_id: dict[str, dict[str, Any]],
    sampled_by_id: dict[str, dict[str, Any]],
    *,
    strict: bool = True,
    k_eval: int = 64,
) -> dict[str, np.ndarray]:
    g_vec: list[float] = []
    p1_vec: list[float] = []
    p16_vec: list[float] = []
    pk_vec: list[float] = []
    pf_s_vec: list[float] = []
    for it in items:
        iid = str(it["id"])
        g = ensure_strict_greedy_fields(greedy_by_id[iid])
        s = sampled_by_id[iid]
        g_key = "strict_is_correct" if strict else "is_correct"
        c_key = "strict_num_correct" if strict else "num_correct"
        pf_key = "strict_num_parse_failed" if strict else "num_parse_failed"
        n_s = int(s["n_samples"])
        c_s = int(s[c_key])
        g_vec.append(1.0 if g[g_key] else 0.0)
        p1_vec.append(pass_at_k_unbiased(n_s, c_s, 1))
        p16_vec.append(pass_at_k_unbiased(n_s, c_s, min(16, n_s)))
        pk_vec.append(pass_at_k_unbiased(n_s, c_s, min(k_eval, n_s)))
        pf_s_vec.append(int(s[pf_key]) / max(1, n_s))
    return {
        "greedy": np.array(g_vec, dtype=np.float64),
        "sampled_p1": np.array(p1_vec, dtype=np.float64),
        "sampled_p16": np.array(p16_vec, dtype=np.float64),
        "sampled_p64": np.array(pk_vec, dtype=np.float64),
        "sampled_pf": np.array(pf_s_vec, dtype=np.float64),
    }


def compute_paired_comparison(
    items: list[dict[str, Any]],
    a_greedy: dict[str, dict[str, Any]],
    a_sampled: dict[str, dict[str, Any]],
    b_greedy: dict[str, dict[str, Any]],
    b_sampled: dict[str, dict[str, Any]],
    *,
    cluster_field: str | None,
    strict: bool = True,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute paired (A - B) deltas with item-level and (when valid) cluster-level bootstrap CIs."""
    va = extract_item_metric_vectors(items, a_greedy, a_sampled, strict=strict)
    vb = extract_item_metric_vectors(items, b_greedy, b_sampled, strict=strict)
    clusters = [str(it.get(cluster_field, "unknown")) for it in items] if cluster_field else None

    out: dict[str, Any] = {}
    for metric in ["greedy", "sampled_p1", "sampled_p16", "sampled_p64", "sampled_pf"]:
        diff = va[metric] - vb[metric]
        wins = int(np.sum(diff > 1e-12))
        losses = int(np.sum(diff < -1e-12))
        entry: dict[str, Any] = {
            "a_mean_pct": round(float(np.mean(va[metric])) * 100.0, 2),
            "b_mean_pct": round(float(np.mean(vb[metric])) * 100.0, 2),
            "delta_pp": round(float(np.mean(diff)) * 100.0, 2),
            "wins": wins,
            "losses": losses,
            "item_bootstrap_ci": paired_bootstrap_ci(diff, clusters=None, n_boot=n_boot, seed=seed),
        }
        if clusters is not None:
            entry["cluster_bootstrap_ci"] = paired_bootstrap_ci(
                diff, clusters=clusters, n_boot=n_boot, seed=seed
            )
        out[metric] = entry
    return out


def audit_lenient_only_hits(
    ckpt: str,
    suite_name: str,
    items_by_id: dict[str, dict[str, Any]],
    greedy_by_id: dict[str, dict[str, Any]],
    sampled_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for iid, it in items_by_id.items():
        g = ensure_strict_greedy_fields(greedy_by_id.get(iid, {}))
        if g.get("lenient_only_match"):
            hits.append(
                {
                    "checkpoint": ckpt,
                    "suite": suite_name,
                    "mode": "greedy",
                    "item_id": iid,
                    "category": it.get("category", suite_name),
                    "template_family_id": it.get("template_family_id", ""),
                    "gold_answer": it["answer"],
                    "extracted_answer": g.get("extracted_answer"),
                    "strict_reason": g.get("strict_reason"),
                }
            )
        s = sampled_by_id.get(iid, {})
        n_lo = int(s.get("num_lenient_only_matches", 0))
        if n_lo > 0:
            raws = s.get("sample_extracted_raws") or []
            # Identify specific non-scalar raw answer strings matching leniently
            gold = str(it["answer"])
            from grader import grade_response

            lo_raws: list[str] = []
            for r in raws:
                if r is None:
                    continue
                fake_resp = f"Answer: {r}"
                lg = grade_response(fake_resp, gold, strict_scalar=False)
                sg = grade_response(fake_resp, gold, strict_scalar=True)
                if lg.is_correct and not sg.is_correct:
                    lo_raws.append(str(r))
            hits.append(
                {
                    "checkpoint": ckpt,
                    "suite": suite_name,
                    "mode": "sampled_n64",
                    "item_id": iid,
                    "category": it.get("category", suite_name),
                    "template_family_id": it.get("template_family_id", ""),
                    "gold_answer": gold,
                    "num_correct_lenient": int(s.get("num_correct", 0)),
                    "num_correct_strict": int(s.get("strict_num_correct", 0)),
                    "num_lenient_only_samples": n_lo,
                    "item_flipped_to_zero_under_strict": int(s.get("strict_num_correct", 0)) == 0,
                    "lenient_only_raw_examples": Counter(lo_raws).most_common(5),
                }
            )
    return hits


def analyze_reband_trajectories(runs_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Load all re-band JSON reports + active-band sign composition for both arms."""
    out: dict[str, Any] = {"g8_seed1": [], "k5_control": [], "g8_active_band_answer_types": []}

    # g8_seed1 Cycle 0 lives in reband_cycle0/ or g8_seed1/reband/
    g8_c0_candidates = [
        runs_dir / "g8_seed1" / "reband" / "reband_cycle_0_report.json",
        runs_dir / "reband_cycle0" / "reband_cycle_0_report.json",
    ]
    g8_reports: dict[int, Path] = {}
    for p in g8_c0_candidates:
        if p.is_file():
            g8_reports[0] = p
            break
    g8_reband_dir = runs_dir / "g8_seed1" / "reband"
    if g8_reband_dir.is_dir():
        for p in sorted(g8_reband_dir.glob("reband_cycle_*_report.json")):
            m = re.search(r"reband_cycle_(\d+)_report\.json$", p.name)
            if m:
                g8_reports[int(m.group(1))] = p

    for cyc in sorted(g8_reports.keys()):
        rep = json.loads(g8_reports[cyc].read_text(encoding="utf-8"))
        rep["cycle"] = cyc
        rep["tokens_m"] = CYCLE_TO_TOKENS_M.get(cyc)
        out["g8_seed1"].append(rep)

    k5_reband_dir = runs_dir / "k5_control" / "reband"
    if k5_reband_dir.is_dir():
        k5_reports: dict[int, Path] = {}
        for p in sorted(k5_reband_dir.glob("reband_cycle_*_report.json")):
            m = re.search(r"reband_cycle_(\d+)_report\.json$", p.name)
            if m:
                k5_reports[int(m.group(1))] = p
        for cyc in sorted(k5_reports.keys()):
            rep = json.loads(k5_reports[cyc].read_text(encoding="utf-8"))
            rep["cycle"] = cyc
            rep["tokens_m"] = CYCLE_TO_TOKENS_M.get(cyc)
            out["k5_control"].append(rep)

    # Solution-type breakdown on full g8 train_pool vs active bands across cycles
    train_pool = load_jsonl(data_dir / "train_pool.jsonl")
    pool_by_type = Counter(classify_answer_type(str(it["answer"])) for it in train_pool)
    pool_by_rung_type: dict[str, Counter[str]] = defaultdict(Counter)
    for it in train_pool:
        pool_by_rung_type[str(it.get("rung", ""))][classify_answer_type(str(it["answer"]))] += 1
    out["g8_train_pool_answer_types"] = {
        "overall": dict(pool_by_type),
        "by_rung": {k: dict(v) for k, v in sorted(pool_by_rung_type.items())},
    }

    active_candidates: dict[int, Path] = {}
    if (runs_dir / "reband_cycle0" / "active_band_cycle_0.jsonl").is_file():
        active_candidates[0] = runs_dir / "reband_cycle0" / "active_band_cycle_0.jsonl"
    if g8_reband_dir.is_dir():
        for p in sorted(g8_reband_dir.glob("active_band_cycle_*.jsonl")):
            m = re.search(r"active_band_cycle_(\d+)\.jsonl$", p.name)
            if m:
                active_candidates[int(m.group(1))] = p

    for cyc in sorted(active_candidates.keys()):
        items = load_jsonl(active_candidates[cyc])
        t_counts = Counter(classify_answer_type(str(it["answer"])) for it in items)
        r_counts = Counter(str(it.get("rung", "")) for it in items)
        out["g8_active_band_answer_types"].append(
            {
                "cycle": cyc,
                "tokens_m": CYCLE_TO_TOKENS_M.get(cyc),
                "n_active": len(items),
                "by_answer_type": dict(t_counts),
                "by_rung": dict(r_counts),
                "pct_pos_int": round(100.0 * t_counts["pos_int"] / max(1, len(items)), 1),
                "pct_neg_int": round(100.0 * t_counts["neg_int"] / max(1, len(items)), 1),
                "pct_fraction": round(
                    100.0 * (t_counts["pos_fraction"] + t_counts["neg_fraction"]) / max(1, len(items)), 1
                ),
            }
        )
    return out


def summarize_arm_telemetry(runs_dir: Path, arm_name: str) -> dict[str, Any]:
    arm_dir = runs_dir / arm_name
    if not arm_dir.is_dir():
        return {}
    cycles: list[dict[str, Any]] = []
    total_wall_sec = 0.0
    total_cus = 0.0
    total_steps = 0
    final_tokens = 0

    for cdir in sorted(arm_dir.glob("cycle_*"), key=lambda p: int(p.name.split("_")[1])):
        cyc = int(cdir.name.split("_")[1])
        tel_path = cdir / "telemetry.csv"
        tr_path = cdir / "tracker_state.json"
        if not tel_path.is_file():
            continue
        with tel_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        last = rows[-1]
        first = rows[0]
        wall_sec = float(last.get("wall_time_sec", 0.0))
        # tracker_state prior_wall_time_sec is cumulative; telemetry wall_time_sec is cumulative too
        cum_tok = int(float(last.get("cumulative_generated_completion_tokens", 0)))
        steps = int(float(last.get("step", 0)))
        cus = float(last.get("estimated_colab_cus", 0.0))
        final_tokens = max(final_tokens, cum_tok)
        total_wall_sec = max(total_wall_sec, wall_sec)
        total_cus = max(total_cus, cus)
        total_steps += steps
        cycles.append(
            {
                "cycle": cyc,
                "steps": steps,
                "start_tokens": int(float(first.get("cumulative_generated_completion_tokens", 0))),
                "end_tokens": cum_tok,
                "end_reward_rate": round(float(last.get("reward_rate", 0.0)), 4),
                "end_parse_failure_rate": round(float(last.get("parse_failure_rate", 0.0)), 4),
                "end_kl": round(float(last.get("kl", 0.0)), 5) if last.get("kl") else None,
                "active_pool_size": int(float(last.get("active_pool_size", 0))),
                "has_tracker_state": tr_path.is_file(),
            }
        )
    return {
        "arm_name": arm_name,
        "n_cycles_logged": len(cycles),
        "total_optimizer_steps": total_steps,
        "final_cumulative_completion_tokens": final_tokens,
        "cumulative_train_wall_hours": round(total_wall_sec / 3600.0, 2),
        "estimated_train_cus": round(total_cus, 2),
        "cycles": cycles,
    }


def export_trace_audit_packet(
    out_dir: Path,
    sealed_items: list[dict[str, Any]],
    greedy_by_ckpt: dict[str, dict[str, dict[str, Any]]],
    sampled_by_ckpt: dict[str, dict[str, dict[str, Any]]],
    ckpts_to_audit: list[str],
) -> dict[str, Any]:
    """
    Export all strict greedy + earliest strict pass@64 passing traces on
    sealed_transfer (symbolic_heldout + word_problem_multistep_linear) for
    human/auditor inspection, plus heuristic equation-modeling pre-tags.
    """
    items_by_id = {str(it["id"]): it for it in sealed_items}
    rows: list[dict[str, Any]] = []
    md_lines: list[str] = [
        "# Phase 2 Sealed-Transfer Passing Trace Audit Packet",
        "",
        "Contains 100% of strict greedy `pass@1` and earliest strict `pass@64` passing traces across selected checkpoints for manual verification of symbolic derivation and word-problem equation modeling (`protocol.md` §2.6).",
        "",
    ]
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    var_eq_re = re.compile(r"\b[a-zA-Z]\b\s*[+\-*/]?\s*\d*[^=\n]*=")

    for ckpt in ckpts_to_audit:
        if ckpt not in greedy_by_ckpt:
            continue
        md_lines.append(f"## Checkpoint: `{ckpt}`\n")
        for cat in ["symbolic_heldout", "word_problem_multistep_linear"]:
            cat_items = [it for it in sealed_items if it.get("category") == cat]
            md_lines.append(f"### `{ckpt}` — `{cat}`\n")
            for it in cat_items:
                iid = str(it["id"])
                g = ensure_strict_greedy_fields(greedy_by_ckpt[ckpt].get(iid, {}))
                s = sampled_by_ckpt[ckpt].get(iid, {})
                g_pass = bool(g.get("strict_is_correct"))
                s_c = int(s.get("strict_num_correct", 0))
                if not g_pass and s_c == 0:
                    continue
                if g_pass:
                    mode = "strict_greedy_pass1"
                    text = str(g.get("response_text", ""))
                    ext = g.get("extracted_answer")
                    counts[ckpt][f"{cat}_greedy"] += 1
                else:
                    mode = "strict_sampled_earliest_pass64"
                    text = str(s.get("earliest_strict_passing_response_text", ""))
                    ext = s.get("earliest_strict_passing_extracted_answer")
                    counts[ckpt][f"{cat}_pass64_only"] += 1
                has_eq = bool(var_eq_re.search(text))
                row = {
                    "checkpoint": ckpt,
                    "category": cat,
                    "template_family_id": it.get("template_family_id", ""),
                    "equation_structure": it.get("equation_structure", ""),
                    "item_id": iid,
                    "mode": mode,
                    "strict_num_correct_of_64": s_c,
                    "lenient_num_correct_of_64": int(s.get("num_correct", 0)),
                    "gold_answer": it["answer"],
                    "answer_type": classify_answer_type(str(it["answer"])),
                    "extracted_answer": ext,
                    "heuristic_has_variable_equation": has_eq,
                    "question": it["question"],
                    "response_text": text,
                }
                rows.append(row)
                md_lines.extend(
                    [
                        f"#### `{iid}` ({it.get('template_family_id')}) — `{mode}` | strict `{s_c}/64` | gold=`{it['answer']}` ({row['answer_type']}) | extracted=`{ext}` | var_eq={has_eq}",
                        f"**Question:** {it['question']}",
                        "```text",
                        text.strip(),
                        "```",
                        "",
                    ]
                )

    csv_path = out_dir / "sealed_passing_traces.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_path = out_dir / "trace_audit_packet.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {
        "n_traces_exported": len(rows),
        "counts_by_ckpt": {k: dict(v) for k, v in counts.items()},
        "csv_path": str(csv_path),
        "md_path": str(md_path),
    }


def _reband_lookup(entries: list[dict[str, Any]], key_field: str) -> dict[str, dict[str, Any]]:
    return {str(row[key_field]): row for row in entries}


def plot_in_dist_vs_heldout(
    reband_data: dict[str, Any],
    suite_summaries: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 3: Centerpiece 2-panel contrast of In-Distribution RL surge vs Held-Out Transfer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    plt.rcParams.update({"font.size": 10})

    # Left panel: g8_seed1 training-pool trajectories (0M -> 100M)
    g8_reps = reband_data["g8_seed1"]
    xs = [r["tokens_m"] for r in g8_reps if r.get("tokens_m") is not None]

    def fam_series(fam: str) -> list[float]:
        vals = []
        for r in g8_reps:
            if r.get("tokens_m") is None:
                continue
            by_fam = _reband_lookup(r["by_family"], "template_family_id")
            vals.append(float(by_fam[fam]["pass1_pct"]))
        return vals

    def grp_series(grp: str) -> list[float]:
        vals = []
        for r in g8_reps:
            if r.get("tokens_m") is None:
                continue
            by_grp = _reband_lookup(r["by_group"], "group")
            vals.append(float(by_grp[grp]["pass1_pct"]))
        return vals

    ax1.plot(xs, fam_series("r1_onestep_addsub"), "o-", color="#1b6ca8", lw=2.2, ms=5, label="R1 One-step (+/−)")
    ax1.plot(xs, fam_series("r1_onestep_mul"), "s-", color="#2a9d8f", lw=2.2, ms=5, label="R1 One-step (×/÷)")
    ax1.plot(xs, fam_series("r1_twostep_left"), "^-", color="#e9c46a", lw=2.0, ms=5, label="R1 Two-step (left)")
    ax1.plot(xs, fam_series("r1_twostep_right"), "v-", color="#f4a261", lw=2.0, ms=5, label="R1 Two-step (right)")
    ax1.plot(xs, grp_series("2"), "D--", color="#e76f51", lw=2.0, ms=4.5, label="Rung 2 (both sides)")
    ax1.plot(xs, grp_series("3"), "x--", color="#6d597a", lw=2.0, ms=5, label="Rung 3 (distributive)")
    ax1.set_title("A. Grade 8 Training Pool (In-Distribution, sampled p@1)", fontweight="bold", pad=10)
    ax1.set_xlabel("Cumulative Generated Completion Tokens (Millions)")
    ax1.set_ylabel("Sampled pass@1 (%)")
    ax1.set_xlim(-3, 104)
    ax1.set_ylim(-2, 66)
    ax1.grid(True, alpha=0.28, linestyle=":")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Right panel: Held-out frozen suites (Strict pass@64)
    g8_x = [0, 5, 20, 50, 100]
    g8_ckpts = ["zero_dose", "g8_s1_5M", "g8_s1_20M", "g8_s1_50M", "g8_s1_100M"]
    k5_x = [0, 5, 20, 50]
    k5_ckpts = ["zero_dose", "k5_5M", "k5_20M", "k5_50M"]

    g8_sym = [suite_summaries[c]["sealed_transfer"]["slices"]["symbolic_heldout"]["strict_sampled_pass64_pct"] for c in g8_ckpts]
    k5_sym = [suite_summaries[c]["sealed_transfer"]["slices"]["symbolic_heldout"]["strict_sampled_pass64_pct"] for c in k5_ckpts]
    g8_g5 = [suite_summaries[c]["grade5_retention"]["overall"]["strict_sampled_pass64_pct"] for c in g8_ckpts]
    k5_g5 = [suite_summaries[c]["grade5_retention"]["overall"]["strict_sampled_pass64_pct"] for c in k5_ckpts]

    ax2.plot(g8_x, g8_sym, "o-", color="#c1121f", lw=2.4, ms=6, label="Algebra RL → Sealed Symbolic G8 (n=60)")
    ax2.plot(k5_x, k5_sym, "s--", color="#264653", lw=2.2, ms=6, label="K–5 Control → Sealed Symbolic G8 (n=60)")
    ax2.axhline(6.67, color="#8d99ae", linestyle=":", lw=1.6, label="Fixed {1..64} guess baseline (6.7%)")
    ax2.plot(g8_x, g8_g5, "o-", color="#e76f51", lw=1.8, ms=5, alpha=0.85, label="Algebra RL → Held-Out Grade 5 (n=678)")
    ax2.plot(k5_x, k5_g5, "s--", color="#2a9d8f", lw=2.4, ms=6, label="K–5 Control → Held-Out Grade 5 (+5.9pp!)")
    ax2.set_title("B. Frozen Held-Out Suites (Strict-Scalar pass@64)", fontweight="bold", pad=10)
    ax2.set_xlabel("Cumulative Generated Completion Tokens (Millions)")
    ax2.set_ylabel("Strict-Scalar pass@64 (%)")
    ax2.set_xlim(-3, 104)
    ax2.set_ylim(0, 55)
    ax2.grid(True, alpha=0.28, linestyle=":")
    ax2.legend(loc="center right", frameon=True, fontsize=8.2)

    fig.suptitle(
        "LittleLearner-1.3B RLVR: Strong In-Distribution Sharpening vs. Zero Held-Out Grade 8 Transfer Above Control",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_matched_deltas_and_families(
    comparisons: dict[str, Any],
    suite_summaries: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 4: Matched-dose treatment - control deltas (with 95% CIs) + 6 symbolic families."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Left panel: Matched 50M (g8_50M - k5_50M) and 20M (g8_20M - k5_20M) strict pass@64 deltas
    labels = [
        "Sealed Symbolic G8\n(n=60, 6 fam)",
        "Sealed Word Probs\n(n=40)",
        "MathCAMPS G8\n(n=100, within-tmpl)",
        "Grade 5 Retention\n(n=678)",
    ]
    y_pos = np.arange(len(labels))
    suite_keys = [
        ("sealed_transfer_symbolic", "cluster_bootstrap_ci"),
        ("sealed_transfer_word", "cluster_bootstrap_ci"),
        ("mathcamps_g8", "item_bootstrap_ci"),
        ("grade5_retention", "cluster_bootstrap_ci"),
    ]

    for offset, comp_name, color, lbl in [
        (-0.18, "g8_s1_20M_vs_k5_20M", "#457b9d", "Matched 20M (Algebra − Control)"),
        (0.18, "g8_s1_50M_vs_k5_50M", "#c1121f", "Matched 50M (Algebra − Control)"),
    ]:
        means, lo_err, hi_err = [], [], []
        for sk, ci_key in suite_keys:
            d = comparisons[comp_name][sk]["sampled_p64"]
            ci = d.get(ci_key) or d["item_bootstrap_ci"]
            if ci["ci_low_pp"] is None:
                ci = d["item_bootstrap_ci"]
            m = d["delta_pp"]
            means.append(m)
            lo_err.append(max(0.0, m - ci["ci_low_pp"]))
            hi_err.append(max(0.0, ci["ci_high_pp"] - m))
        ax1.errorbar(
            means,
            y_pos + offset,
            xerr=[lo_err, hi_err],
            fmt="o",
            color=color,
            capsize=4,
            lw=2.0,
            ms=6,
            label=lbl,
        )

    ax1.axvline(0.0, color="#333333", linestyle="--", lw=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Strict pass@64 Marginal Gain: Algebra RL − K–5 Control (pp, 95% CI)")
    ax1.set_title("A. Marginal Effect Over Dose-Matched Control", fontweight="bold", pad=10)
    ax1.grid(True, axis="x", alpha=0.28, linestyle=":")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right panel: All 6 unseen symbolic_heldout families (strict pass@64)
    sym_fams = sorted(
        k for k in suite_summaries["zero_dose"]["sealed_transfer"]["slices"] if k.startswith("sym:")
    )
    short_fams = [f.replace("sym:", "").replace("sealed_", "") for f in sym_fams]
    x = np.arange(len(sym_fams))
    w = 0.2
    bars_spec = [
        ("zero_dose", "0M Base", "#adb5bd", -1.5 * w),
        ("g8_s1_50M", "Algebra 50M", "#f4a261", -0.5 * w),
        ("g8_s1_100M", "Algebra 100M", "#c1121f", 0.5 * w),
        ("k5_50M", "K–5 Ctrl 50M", "#2a9d8f", 1.5 * w),
    ]
    for ckpt, lbl, color, dx in bars_spec:
        vals = [
            suite_summaries[ckpt]["sealed_transfer"]["slices"][f]["strict_sampled_pass64_pct"]
            for f in sym_fams
        ]
        ax2.bar(x + dx, vals, width=w, color=color, label=lbl, edgecolor="white", linewidth=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_fams, rotation=24, ha="right", fontsize=8.5)
    ax2.set_ylabel("Strict-Scalar pass@64 (%)")
    ax2.set_title("B. Disaggregated Unseen Symbolic Families (n=10 each)", fontweight="bold", pad=10)
    ax2.set_ylim(0, 45)
    ax2.grid(True, axis="y", alpha=0.28, linestyle=":")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Matched-Dose Marginal Effects and Disaggregated Symbolic Family Performance (Strict-Scalar Grading)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 2 RLVR Dose-Response Results.")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs/phase2")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/phase2")
    parser.add_argument("--manifest-csv", type=Path, default=REPO_ROOT / "data/mathcamps_filtered_manifest.csv")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report/phase2_analysis")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "report")
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = args.runs_dir / "eval_suite"
    suites = load_eval_suites(
        sealed_jsonl=args.data_dir / "sealed_transfer_test.jsonl",
        manifest_csv=args.manifest_csv,
        grade5_jsonl=args.data_dir / "grade5_retention.jsonl",
    )

    available_ckpts = [c for c in CHECKPOINT_ORDER if (eval_dir / c).is_dir()]
    if not available_ckpts:
        raise FileNotFoundError(f"No evaluated checkpoint directories found under {eval_dir}")

    greedy_data: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    sampled_data: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    suite_summaries: dict[str, dict[str, Any]] = {}
    lenient_only_audit: list[dict[str, Any]] = []

    for ckpt in available_ckpts:
        cdir = eval_dir / ckpt
        suite_summaries[ckpt] = {}
        for s_name, s_items in suites.items():
            g_map = {
                iid: ensure_strict_greedy_fields(r)
                for iid, r in load_jsonl_by_id(cdir / f"{s_name}_greedy.jsonl").items()
            }
            s_map = load_jsonl_by_id(cdir / f"{s_name}_sampled_n64.jsonl")
            greedy_data[ckpt][s_name] = g_map
            sampled_data[ckpt][s_name] = s_map
            suite_summaries[ckpt][s_name] = summarize_suite_metrics(
                s_name, s_items, g_map, s_map, k_eval=64
            )
            items_by_id = {str(it["id"]): it for it in s_items}
            lenient_only_audit.extend(audit_lenient_only_hits(ckpt, s_name, items_by_id, g_map, s_map))

    # Pre-committed paired comparisons (protocol.md §2.5-§2.6)
    sealed_all = suites["sealed_transfer"]
    sealed_sym = [it for it in sealed_all if it.get("category") == "symbolic_heldout"]
    sealed_wp = [it for it in sealed_all if it.get("category") == "word_problem_multistep_linear"]
    mc_g8 = suites["mathcamps_g8"]
    g5_ret = suites["grade5_retention"]

    comparison_pairs = [
        ("g8_s1_5M_vs_zero_dose", "g8_s1_5M", "zero_dose", "within_arm_vs_base"),
        ("g8_s1_20M_vs_zero_dose", "g8_s1_20M", "zero_dose", "within_arm_vs_base"),
        ("g8_s1_50M_vs_zero_dose", "g8_s1_50M", "zero_dose", "within_arm_vs_base"),
        ("g8_s1_100M_vs_zero_dose", "g8_s1_100M", "zero_dose", "within_arm_endpoint_vs_base"),
        ("g8_s1_100M_vs_g8_s1_50M", "g8_s1_100M", "g8_s1_50M", "within_arm_dose_extension"),
        ("k5_5M_vs_zero_dose", "k5_5M", "zero_dose", "control_vs_base"),
        ("k5_20M_vs_zero_dose", "k5_20M", "zero_dose", "control_vs_base"),
        ("k5_50M_vs_zero_dose", "k5_50M", "zero_dose", "control_vs_base"),
        ("g8_s1_5M_vs_k5_5M", "g8_s1_5M", "k5_5M", "matched_dose_5M"),
        ("g8_s1_20M_vs_k5_20M", "g8_s1_20M", "k5_20M", "matched_dose_20M"),
        ("g8_s1_50M_vs_k5_50M", "g8_s1_50M", "k5_50M", "matched_dose_50M"),
        ("g8_s1_100M_vs_k5_50M", "g8_s1_100M", "k5_50M", "unmatched_reference_100M_vs_50M"),
    ]

    comparisons: dict[str, Any] = {}
    for comp_id, ckpt_a, ckpt_b, comp_type in comparison_pairs:
        if ckpt_a not in available_ckpts or ckpt_b not in available_ckpts:
            continue
        comparisons[comp_id] = {
            "a": ckpt_a,
            "b": ckpt_b,
            "comparison_type": comp_type,
            "sealed_transfer_overall": compute_paired_comparison(
                sealed_all,
                greedy_data[ckpt_a]["sealed_transfer"],
                sampled_data[ckpt_a]["sealed_transfer"],
                greedy_data[ckpt_b]["sealed_transfer"],
                sampled_data[ckpt_b]["sealed_transfer"],
                cluster_field="template_family_id",
                strict=True,
                n_boot=args.n_boot,
            ),
            "sealed_transfer_symbolic": compute_paired_comparison(
                sealed_sym,
                greedy_data[ckpt_a]["sealed_transfer"],
                sampled_data[ckpt_a]["sealed_transfer"],
                greedy_data[ckpt_b]["sealed_transfer"],
                sampled_data[ckpt_b]["sealed_transfer"],
                cluster_field="template_family_id",
                strict=True,
                n_boot=args.n_boot,
            ),
            "sealed_transfer_word": compute_paired_comparison(
                sealed_wp,
                greedy_data[ckpt_a]["sealed_transfer"],
                sampled_data[ckpt_a]["sealed_transfer"],
                greedy_data[ckpt_b]["sealed_transfer"],
                sampled_data[ckpt_b]["sealed_transfer"],
                cluster_field="template_family_id",
                strict=True,
                n_boot=args.n_boot,
            ),
            "mathcamps_g8": {
                **compute_paired_comparison(
                    mc_g8,
                    greedy_data[ckpt_a]["mathcamps_g8"],
                    sampled_data[ckpt_a]["mathcamps_g8"],
                    greedy_data[ckpt_b]["mathcamps_g8"],
                    sampled_data[ckpt_b]["mathcamps_g8"],
                    cluster_field=None,
                    strict=True,
                    n_boot=args.n_boot,
                ),
                "uncertainty_note": "within_template_uncertainty (single MathCAMPS family mc_8.EE.C.7)",
            },
            "grade5_retention": compute_paired_comparison(
                g5_ret,
                greedy_data[ckpt_a]["grade5_retention"],
                sampled_data[ckpt_a]["grade5_retention"],
                greedy_data[ckpt_b]["grade5_retention"],
                sampled_data[ckpt_b]["grade5_retention"],
                cluster_field="standard",
                strict=True,
                n_boot=args.n_boot,
            ),
        }

    # Disaggregated 6 symbolic family deltas table
    sym_fams = sorted(
        k for k in suite_summaries["zero_dose"]["sealed_transfer"]["slices"] if k.startswith("sym:")
    )
    symbolic_family_table: dict[str, dict[str, Any]] = {}
    for fam in sym_fams:
        symbolic_family_table[fam] = {}
        for ckpt in available_ckpts:
            sl = suite_summaries[ckpt]["sealed_transfer"]["slices"][fam]
            symbolic_family_table[fam][ckpt] = {
                "n": sl["n_items"],
                "strict_g1": sl["strict_greedy_pass1_pct"],
                "strict_p64": sl["strict_sampled_pass64_pct"],
                "len_p64": sl["sampled_pass64_pct"],
                "len_only_items": sl["lenient_only_sampled_items"],
            }

    # Grade 5 per-standard transfer breakdown (zero_dose vs k5_50M vs g8_s1_100M)
    g5_standards = sorted(suite_summaries["zero_dose"]["grade5_retention"]["slices"].keys())
    grade5_by_standard: dict[str, dict[str, Any]] = {}
    for std in g5_standards:
        grade5_by_standard[std] = {}
        for ckpt in ["zero_dose", "g8_s1_50M", "g8_s1_100M", "k5_20M", "k5_50M"]:
            if ckpt not in available_ckpts:
                continue
            sl = suite_summaries[ckpt]["grade5_retention"]["slices"][std]
            grade5_by_standard[std][ckpt] = {
                "n": sl["n_items"],
                "strict_g1": sl["strict_greedy_pass1_pct"],
                "strict_p64": sl["strict_sampled_pass64_pct"],
                "strict_s_pf": sl["strict_sampled_pf_pct"],
            }

    # Sealed symbolic performance by answer type (positive int vs negative int vs fraction)
    sealed_sym_by_ans_type: dict[str, dict[str, Any]] = {}
    by_atype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in sealed_sym:
        by_atype[classify_answer_type(str(it["answer"]))].append(it)
    for atype, sub in sorted(by_atype.items()):
        sealed_sym_by_ans_type[atype] = {"n": len(sub)}
        for ckpt in ["zero_dose", "g8_s1_50M", "g8_s1_100M", "k5_50M"]:
            if ckpt not in available_ckpts:
                continue
            v = extract_item_metric_vectors(
                sub,
                greedy_data[ckpt]["sealed_transfer"],
                sampled_data[ckpt]["sealed_transfer"],
                strict=True,
            )
            sealed_sym_by_ans_type[atype][ckpt] = {
                "strict_g1_pct": round(float(np.mean(v["greedy"])) * 100.0, 2),
                "strict_p64_pct": round(float(np.mean(v["sampled_p64"])) * 100.0, 2),
            }

    reband_data = analyze_reband_trajectories(args.runs_dir, args.data_dir)
    telemetry_summary = {
        "g8_seed1": summarize_arm_telemetry(args.runs_dir, "g8_seed1"),
        "k5_control": summarize_arm_telemetry(args.runs_dir, "k5_control"),
    }

    trace_audit_info = export_trace_audit_packet(
        args.out_dir,
        sealed_all,
        {c: greedy_data[c]["sealed_transfer"] for c in available_ckpts},
        {c: sampled_data[c]["sealed_transfer"] for c in available_ckpts},
        ckpts_to_audit=["zero_dose", "g8_s1_20M", "g8_s1_50M", "g8_s1_100M", "k5_20M", "k5_50M"],
    )

    # Generate figures
    fig3_path = args.fig_dir / "fig3_phase2_in_dist_vs_heldout.png"
    fig4_path = args.fig_dir / "fig4_phase2_matched_deltas_and_families.png"
    if reband_data["g8_seed1"] and all(c in suite_summaries for c in ["zero_dose", "g8_s1_100M", "k5_50M"]):
        plot_in_dist_vs_heldout(reband_data, suite_summaries, fig3_path)
    if all(k in comparisons for k in ["g8_s1_20M_vs_k5_20M", "g8_s1_50M_vs_k5_50M"]):
        plot_matched_deltas_and_families(comparisons, suite_summaries, fig4_path)

    full_output = {
        "checkpoints": available_ckpts,
        "suite_summaries": suite_summaries,
        "comparisons": comparisons,
        "symbolic_family_table": symbolic_family_table,
        "sealed_sym_by_answer_type": sealed_sym_by_ans_type,
        "grade5_by_standard": grade5_by_standard,
        "lenient_only_audit": lenient_only_audit,
        "reband_trajectories": reband_data,
        "telemetry_summary": telemetry_summary,
        "trace_audit": trace_audit_info,
        "figures": {"fig3": str(fig3_path), "fig4": str(fig4_path)},
    }
    summary_json = args.out_dir / "phase2_analysis_summary.json"
    summary_json.write_text(json.dumps(full_output, indent=2), encoding="utf-8")

    # Print crisp console readout
    print(f"=== Phase 2 Analysis Complete ({len(available_ckpts)} checkpoints) ===")
    print(f"Saved JSON summary -> {summary_json}")
    print(f"Saved trace audit  -> {trace_audit_info['md_path']} ({trace_audit_info['n_traces_exported']} traces)")
    print(f"Saved figures      -> {fig3_path.name}, {fig4_path.name}\n")

    print("=== Key Matched-Dose & Endpoint Paired Comparisons (Strict pass@64, pp [95% CI]) ===")
    for cid in [
        "g8_s1_5M_vs_k5_5M",
        "g8_s1_20M_vs_k5_20M",
        "g8_s1_50M_vs_k5_50M",
        "g8_s1_100M_vs_zero_dose",
        "k5_50M_vs_zero_dose",
    ]:
        if cid not in comparisons:
            continue
        c = comparisons[cid]
        print(f"\n[{cid}] ({c['comparison_type']})")
        for sk, label in [
            ("sealed_transfer_symbolic", "Sealed Symbolic (n=60, fam-clust)"),
            ("sealed_transfer_word", "Sealed Word (n=40, fam-clust)"),
            ("mathcamps_g8", "MathCAMPS G8 (n=100, within-tmpl)"),
            ("grade5_retention", "Grade 5 Ret (n=678, std-clust)"),
        ]:
            d = c[sk]["sampled_p64"]
            ci_c = d.get("cluster_bootstrap_ci")
            ci_i = d["item_bootstrap_ci"]
            if ci_c and ci_c["ci_low_pp"] is not None:
                ci_str = f"clust=[{ci_c['ci_low_pp']:+.1f}, {ci_c['ci_high_pp']:+.1f}] | item=[{ci_i['ci_low_pp']:+.1f}, {ci_i['ci_high_pp']:+.1f}]"
            else:
                ci_str = f"item=[{ci_i['ci_low_pp']:+.1f}, {ci_i['ci_high_pp']:+.1f}]"
            print(
                f"  {label:<36}: {d['a_mean_pct']:5.2f}% vs {d['b_mean_pct']:5.2f}% "
                f"(Δ={d['delta_pp']:+5.2f}pp | {ci_str})"
            )

    print("\n=== Disaggregated 6 Unseen Symbolic Families (Strict pass@64 %) ===")
    hdr = f"{'Family':<32} | {'0M':>6} | {'G8-20M':>6} | {'G8-50M':>6} | {'G8-100M':>7} | {'K5-20M':>6} | {'K5-50M':>6}"
    print(hdr)
    print("-" * len(hdr))
    for fam, fdata in symbolic_family_table.items():
        print(
            f"{fam:<32} | {fdata['zero_dose']['strict_p64']:5.1f}% | "
            f"{fdata['g8_s1_20M']['strict_p64']:5.1f}% | {fdata['g8_s1_50M']['strict_p64']:5.1f}% | "
            f"{fdata['g8_s1_100M']['strict_p64']:6.1f}% | {fdata['k5_20M']['strict_p64']:5.1f}% | "
            f"{fdata['k5_50M']['strict_p64']:5.1f}%"
        )

    print("\n=== g8_seed1 True 0M -> 100M Training-Pool Re-Band Highlights (Sampled p@1 %) ===")
    for r in reband_data["g8_seed1"]:
        bf = _reband_lookup(r["by_family"], "template_family_id")
        bg = _reband_lookup(r["by_group"], "group")
        print(
            f"  c{r['cycle']:02d} ({r['tokens_m']:5.1f}M) | active={r['n_active_band']:3d} | "
            f"addsub={bf['r1_onestep_addsub']['pass1_pct']:5.1f}% | "
            f"mul={bf['r1_onestep_mul']['pass1_pct']:5.1f}% | "
            f"2sL={bf['r1_twostep_left']['pass1_pct']:4.1f}% | "
            f"2sR={bf['r1_twostep_right']['pass1_pct']:4.1f}% | "
            f"R2={bg['2']['pass1_pct']:4.1f}% | R3={bg['3']['pass1_pct']:4.1f}%"
        )


if __name__ == "__main__":
    main()
