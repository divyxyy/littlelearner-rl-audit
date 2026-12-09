"""
Phase 2 Step 2.5 / 2.6: Frozen Test-Suite Evaluator (Colab A100 / L4).

Evaluates the zero-dose base model and Phase 2 RLVR checkpoints across the three
frozen evaluation suites specified in protocol.md §2.6:
  1. `sealed_transfer`   — `data/phase2/sealed_transfer_test.jsonl` (100 items:
                           60 symbolic_heldout + 40 word_problem_multistep_linear)
  2. `mathcamps_g8`      — MathCAMPS Grade 8 single-numeric `8.EE.C.7` (100 items
                           loaded from `data/mathcamps_filtered_manifest.csv`)
  3. `grade5_retention`  — `data/phase2/grade5_retention.jsonl` (678 items)

For every checkpoint and suite, runs BOTH:
  - Greedy `pass@1` (`T=0.0, n=1, max_new_tokens=512`), saving full `response_text`
  - Sampled `pass@64` (`T=1.0, top_p=0.95, n=64, max_new_tokens=512`), saving
    per-item pass/parse-failure/wrong-math/truncation counts plus the earliest
    passing sample's `response_text` (required by the protocol.md §2.6
    equation-modeling trace audit rubric without bloating Drive storage).

Key invariants enforced:
  - Always invoke via standalone Python subprocess (`!python3 -u scripts/eval_phase2_suite.py ...`).
  - Raw `{question}` chat turn only (zero `"Answer: <number>"` prompt suffixes).
  - Automatic PEFT LoRA adapter detection (`adapter_config.json`) + clean merge
    to `/tmp` once per checkpoint across all suites, with `/tmp` cleanup.
  - Crash-safe item-level JSONL streaming and resume-by-ID per checkpoint & suite.
  - Reports disaggregated `sealed_transfer` subsets (`symbolic_heldout`,
    `word_problem_multistep_linear`, and `equation_structure` strata) alongside
    the pre-registered `{1..64}` guessing baseline and paired deltas vs base.

Example usage on Colab (Step 2.5 Zero-Dose Baseline):
    !python3 -u scripts/eval_phase2_suite.py \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/eval_suite \
        --checkpoints zero_dose=littlelearner/littlelearner-1.3b-chatty

Example usage on Colab (Step 2.6 Full 7-Checkpoint Comparison):
    !python3 -u scripts/eval_phase2_suite.py \
        --out-dir /content/drive/MyDrive/littlelearner_runs/phase2/eval_suite \
        --checkpoints \
            zero_dose=littlelearner/littlelearner-1.3b-chatty \
            g8_s1_5M=/content/drive/MyDrive/littlelearner_runs/phase2/g8_seed1/milestones/milestone_5M \
            g8_s1_20M=/content/drive/MyDrive/littlelearner_runs/phase2/g8_seed1/milestones/milestone_20M \
            g8_s1_50M=/content/drive/MyDrive/littlelearner_runs/phase2/g8_seed1/milestones/milestone_50M \
            g8_s1_100M=/content/drive/MyDrive/littlelearner_runs/phase2/g8_seed1/milestones/milestone_100M
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import shutil
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_phase2_dev import (  # noqa: E402
    is_peft_adapter_dir,
    maybe_merge_peft_to_tmp,
    parse_checkpoint_specs,
)
from grader import parse_numeric  # noqa: E402
from reward_verifier import score_single  # noqa: E402
from run_phase2_banding_diag import (  # noqa: E402
    format_chat_prompt,
    get_model_sha,
    load_completed_records,
    load_jsonl,
    pass_at_k_unbiased,
)

ALL_SUITES = ("sealed_transfer", "mathcamps_g8", "grade5_retention")


# ---------------------------------------------------------------------------
# Dataset Loaders & Pure-Python Analysis Helpers (Unit-Tested Locally on CPU)
# ---------------------------------------------------------------------------

def load_mathcamps_g8_items(manifest_csv: Path) -> list[dict[str, Any]]:
    """Load the 100 single-numeric Grade 8 (`8.EE.C.7`) items from MathCAMPS manifest."""
    items: list[dict[str, Any]] = []
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        q_col = next(
            (c for c in ("statement", "question", "problem", "prompt", "text") if c in fieldnames),
            None,
        )
        if q_col is None:
            raise ValueError(f"Could not find question column in {manifest_csv}: {fieldnames}")
        for row in reader:
            grade = str(row.get("grade", "")).strip()
            is_num = str(row.get("is_numeric", "")).strip().lower() == "true"
            if grade != "8" or not is_num:
                continue
            std = str(row.get("standard", "8.EE.C.7")).strip()
            items.append(
                {
                    "id": str(row["id"]).strip(),
                    "split": "mathcamps_g8",
                    "category": "mathcamps_g8",
                    "grade": "8",
                    "standard": std,
                    "template_family_id": f"mc_{std}",
                    "question": str(row[q_col]).strip(),
                    "answer": str(row["answer"]).strip(),
                }
            )
    return items


def load_eval_suites(
    *,
    sealed_jsonl: Path,
    manifest_csv: Path,
    grade5_jsonl: Path,
    selected_suites: list[str] | tuple[str, ...] = ALL_SUITES,
    max_items: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load requested frozen Phase 2 evaluation suites."""
    suites: dict[str, list[dict[str, Any]]] = {}
    for name in selected_suites:
        if name == "sealed_transfer":
            rows = load_jsonl(sealed_jsonl)
        elif name == "mathcamps_g8":
            rows = load_mathcamps_g8_items(manifest_csv)
        elif name == "grade5_retention":
            rows = load_jsonl(grade5_jsonl)
        else:
            raise ValueError(f"Unknown suite name {name!r}; expected one of {ALL_SUITES}.")
        if max_items is not None:
            rows = rows[:max_items]
        suites[name] = rows
    return suites


def compute_guessing_baseline(items: list[dict[str, Any]], max_int: int = 64) -> dict[str, Any]:
    """
    Pre-registered question-independent pass@64 guessing baseline (protocol.md §2.6):
    every item receives the identical deterministic guess set {1, 2, ..., max_int}.
    """
    guess_set = {Fraction(i) for i in range(1, max_int + 1)}
    hits = 0
    for it in items:
        val = parse_numeric(str(it["answer"]))
        if val is not None and val in guess_set:
            hits += 1
    n = len(items)
    return {
        "n_items": n,
        "hits": hits,
        "coverage_pct": round(100.0 * hits / max(1, n), 2),
    }


def ensure_strict_greedy_fields(rec: dict[str, Any]) -> dict[str, Any]:
    """
    Backfill strict-scalar fields onto a cached greedy JSONL record in pure Python
    using its stored `response_text` and `gold_answer` (no GPU rerun required).
    """
    if "strict_is_correct" in rec:
        return rec
    if "response_text" not in rec or "gold_answer" not in rec:
        return rec
    _, strict_grade = score_single(rec["response_text"], rec["gold_answer"], strict_scalar=True)
    updated = dict(rec)
    updated["strict_is_correct"] = bool(strict_grade.is_correct)
    updated["strict_parse_failed"] = bool(strict_grade.parse_failed)
    updated["strict_wrong_math"] = bool((not strict_grade.is_correct) and (not strict_grade.parse_failed))
    updated["strict_reason"] = strict_grade.reason
    updated["lenient_only_match"] = bool(rec.get("is_correct") and not strict_grade.is_correct)
    return updated


def _aggregate_slice(
    sub_items: list[dict[str, Any]],
    greedy_by_id: dict[str, dict[str, Any]],
    sampled_by_id: dict[str, dict[str, Any]],
    *,
    k_eval: int,
) -> dict[str, Any]:
    n_items = len(sub_items)
    g_n = 0
    g_correct = 0
    g_pf = 0
    g_wm = 0
    g_trunc = 0
    g_tokens = 0
    sg_n = 0
    sg_correct = 0
    sg_pf = 0
    sg_wm = 0
    g_lenient_only = 0

    s_n = 0
    s_pass1_sum = 0.0
    s_pass16_sum = 0.0
    s_passk_sum = 0.0
    s_samples = 0
    s_pf = 0
    s_wm = 0
    s_trunc = 0
    s_tokens = 0
    n_dead = 0
    n_active = 0
    n_sat = 0

    ss_n = 0
    ss_pass1_sum = 0.0
    ss_pass16_sum = 0.0
    ss_passk_sum = 0.0
    ss_samples = 0
    ss_pf = 0
    ss_wm = 0
    sn_dead = 0
    sn_active = 0
    sn_sat = 0
    s_lenient_only_samples = 0
    s_lenient_only_items = 0

    for it in sub_items:
        iid = str(it["id"])
        g = greedy_by_id.get(iid)
        if g is not None:
            g = ensure_strict_greedy_fields(g)
            g_n += 1
            g_correct += int(g["is_correct"])
            g_pf += int(g["parse_failed"])
            g_wm += int(g["wrong_math"])
            g_trunc += int(g["truncated"])
            g_tokens += int(g.get("completion_tokens", 0))
            if "strict_is_correct" in g:
                sg_n += 1
                sg_correct += int(g["strict_is_correct"])
                sg_pf += int(g["strict_parse_failed"])
                sg_wm += int(g["strict_wrong_math"])
                if g["is_correct"] and not g["strict_is_correct"]:
                    g_lenient_only += 1

        s = sampled_by_id.get(iid)
        if s is not None:
            s_n += 1
            n_s = int(s["n_samples"])
            c_s = int(s["num_correct"])
            s_pass1_sum += pass_at_k_unbiased(n_s, c_s, 1)
            if n_s >= 16:
                s_pass16_sum += pass_at_k_unbiased(n_s, c_s, 16)
            s_passk_sum += pass_at_k_unbiased(n_s, c_s, min(k_eval, n_s))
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

            if "strict_num_correct" in s:
                ss_n += 1
                sc_s = int(s["strict_num_correct"])
                ss_pass1_sum += pass_at_k_unbiased(n_s, sc_s, 1)
                if n_s >= 16:
                    ss_pass16_sum += pass_at_k_unbiased(n_s, sc_s, 16)
                ss_passk_sum += pass_at_k_unbiased(n_s, sc_s, min(k_eval, n_s))
                ss_samples += n_s
                ss_pf += int(s["strict_num_parse_failed"])
                ss_wm += int(s["strict_num_wrong_math"])
                s_lenient_only_samples += int(s.get("num_lenient_only_matches", max(0, c_s - sc_s)))
                if c_s > 0 and sc_s == 0:
                    s_lenient_only_items += 1
                if sc_s == 0:
                    sn_dead += 1
                elif sc_s >= n_s:
                    sn_sat += 1
                else:
                    sn_active += 1

    g_denom = max(1, g_n)
    sg_denom = max(1, sg_n)
    s_item_denom = max(1, s_n)
    s_tok_denom = max(1, s_samples)
    ss_item_denom = max(1, ss_n)
    ss_tok_denom = max(1, ss_samples)
    out: dict[str, Any] = {
        "n_items": n_items,
        "greedy_evaluated": g_n,
        "greedy_correct": g_correct,
        "greedy_pass1_pct": round(100.0 * g_correct / g_denom, 2) if g_n else None,
        "greedy_pf_pct": round(100.0 * g_pf / g_denom, 2) if g_n else None,
        "greedy_wm_pct": round(100.0 * g_wm / g_denom, 2) if g_n else None,
        "greedy_trunc_pct": round(100.0 * g_trunc / g_denom, 2) if g_n else None,
        "greedy_avg_tokens": round(g_tokens / g_denom, 1) if g_n else None,
        "strict_greedy_evaluated": sg_n,
        "strict_greedy_correct": sg_correct if sg_n else None,
        "strict_greedy_pass1_pct": round(100.0 * sg_correct / sg_denom, 2) if sg_n else None,
        "strict_greedy_pf_pct": round(100.0 * sg_pf / sg_denom, 2) if sg_n else None,
        "strict_greedy_wm_pct": round(100.0 * sg_wm / sg_denom, 2) if sg_n else None,
        "lenient_only_greedy_hits": g_lenient_only if sg_n else None,
        "sampled_evaluated": s_n,
        "sampled_pass1_pct": round(100.0 * s_pass1_sum / s_item_denom, 2) if s_n else None,
        "sampled_pass16_pct": round(100.0 * s_pass16_sum / s_item_denom, 2) if (s_n and k_eval >= 16) else None,
        f"sampled_pass{k_eval}_pct": round(100.0 * s_passk_sum / s_item_denom, 2) if s_n else None,
        "sampled_pf_pct": round(100.0 * s_pf / s_tok_denom, 2) if s_n else None,
        "sampled_wm_pct": round(100.0 * s_wm / s_tok_denom, 2) if s_n else None,
        "sampled_trunc_pct": round(100.0 * s_trunc / s_tok_denom, 2) if s_n else None,
        "sampled_avg_tokens": round(s_tokens / s_tok_denom, 1) if s_n else None,
        "n_dead_0": n_dead if s_n else None,
        "n_active_mixed": n_active if s_n else None,
        "n_saturated": n_sat if s_n else None,
        "strict_sampled_evaluated": ss_n,
        "strict_sampled_pass1_pct": round(100.0 * ss_pass1_sum / ss_item_denom, 2) if ss_n else None,
        "strict_sampled_pass16_pct": (
            round(100.0 * ss_pass16_sum / ss_item_denom, 2) if (ss_n and k_eval >= 16) else None
        ),
        f"strict_sampled_pass{k_eval}_pct": round(100.0 * ss_passk_sum / ss_item_denom, 2) if ss_n else None,
        "strict_sampled_pf_pct": round(100.0 * ss_pf / ss_tok_denom, 2) if ss_n else None,
        "strict_sampled_wm_pct": round(100.0 * ss_wm / ss_tok_denom, 2) if ss_n else None,
        "strict_n_dead_0": sn_dead if ss_n else None,
        "strict_n_active_mixed": sn_active if ss_n else None,
        "strict_n_saturated": sn_sat if ss_n else None,
        "lenient_only_sampled_samples": s_lenient_only_samples if ss_n else None,
        "lenient_only_sampled_items": s_lenient_only_items if ss_n else None,
    }
    return out


def summarize_suite_metrics(
    suite_name: str,
    items: list[dict[str, Any]],
    greedy_by_id: dict[str, dict[str, Any]],
    sampled_by_id: dict[str, dict[str, Any]],
    *,
    k_eval: int = 64,
) -> dict[str, Any]:
    """Summarize overall and protocol-mandated disaggregated sub-slices for a suite."""
    result: dict[str, Any] = {
        "overall": _aggregate_slice(items, greedy_by_id, sampled_by_id, k_eval=k_eval),
        "slices": {},
    }
    if suite_name == "sealed_transfer":
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_struct: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_sym_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            cat = str(it.get("category", "unknown"))
            by_cat[cat].append(it)
            if cat == "symbolic_heldout":
                by_sym_fam[f"sym:{it.get('template_family_id', 'unknown')}"].append(it)
            if "equation_structure" in it and it["equation_structure"]:
                by_struct[f"wp:{it['equation_structure']}"].append(it)
        for key in sorted(by_cat.keys()):
            result["slices"][key] = _aggregate_slice(
                by_cat[key], greedy_by_id, sampled_by_id, k_eval=k_eval
            )
        for key in sorted(by_sym_fam.keys()):
            result["slices"][key] = _aggregate_slice(
                by_sym_fam[key], greedy_by_id, sampled_by_id, k_eval=k_eval
            )
        for key in sorted(by_struct.keys()):
            result["slices"][key] = _aggregate_slice(
                by_struct[key], greedy_by_id, sampled_by_id, k_eval=k_eval
            )
        result["guessing_baseline_1_to_64"] = {
            "overall": compute_guessing_baseline(items, max_int=64),
            **{k: compute_guessing_baseline(v, max_int=64) for k, v in sorted(by_cat.items())},
        }
    elif suite_name == "grade5_retention":
        by_std: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_std[str(it.get("standard", "unknown"))].append(it)
        for key in sorted(by_std.keys()):
            result["slices"][key] = _aggregate_slice(
                by_std[key], greedy_by_id, sampled_by_id, k_eval=k_eval
            )
    return result


def compute_suite_paired_deltas(
    items: list[dict[str, Any]],
    base_greedy: dict[str, dict[str, Any]],
    cand_greedy: dict[str, dict[str, Any]],
    base_sampled: dict[str, dict[str, Any]],
    cand_sampled: dict[str, dict[str, Any]],
    *,
    k_eval: int = 64,
) -> dict[str, Any]:
    """Compute paired greedy win/loss counts and unbiased pass@16 / pass@k deltas vs base (lenient + strict)."""
    g_wins = 0
    g_losses = 0
    g_ties = 0
    sg_wins = 0
    sg_losses = 0
    sg_ties = 0
    s_p16_delta_sum = 0.0
    s_pk_delta_sum = 0.0
    n_s_paired = 0
    ss_p16_delta_sum = 0.0
    ss_pk_delta_sum = 0.0
    n_ss_paired = 0

    for it in items:
        iid = str(it["id"])
        if iid in base_greedy and iid in cand_greedy:
            bg = ensure_strict_greedy_fields(base_greedy[iid])
            cg = ensure_strict_greedy_fields(cand_greedy[iid])
            b = int(bg["is_correct"])
            c = int(cg["is_correct"])
            if c > b:
                g_wins += 1
            elif c < b:
                g_losses += 1
            else:
                g_ties += 1
            if "strict_is_correct" in bg and "strict_is_correct" in cg:
                sb = int(bg["strict_is_correct"])
                sc = int(cg["strict_is_correct"])
                if sc > sb:
                    sg_wins += 1
                elif sc < sb:
                    sg_losses += 1
                else:
                    sg_ties += 1
        if iid in base_sampled and iid in cand_sampled:
            bs = base_sampled[iid]
            cs = cand_sampled[iid]
            nb, cb = int(bs["n_samples"]), int(bs["num_correct"])
            nc, cc = int(cs["n_samples"]), int(cs["num_correct"])
            if nb >= 16 and nc >= 16:
                s_p16_delta_sum += pass_at_k_unbiased(nc, cc, 16) - pass_at_k_unbiased(nb, cb, 16)
            s_pk_delta_sum += pass_at_k_unbiased(nc, cc, min(k_eval, nc)) - pass_at_k_unbiased(
                nb, cb, min(k_eval, nb)
            )
            n_s_paired += 1
            if "strict_num_correct" in bs and "strict_num_correct" in cs:
                scb = int(bs["strict_num_correct"])
                scc = int(cs["strict_num_correct"])
                if nb >= 16 and nc >= 16:
                    ss_p16_delta_sum += pass_at_k_unbiased(nc, scc, 16) - pass_at_k_unbiased(nb, scb, 16)
                ss_pk_delta_sum += pass_at_k_unbiased(nc, scc, min(k_eval, nc)) - pass_at_k_unbiased(
                    nb, scb, min(k_eval, nb)
                )
                n_ss_paired += 1

    n_g = g_wins + g_losses + g_ties
    n_sg = sg_wins + sg_losses + sg_ties
    return {
        "n_greedy_paired": n_g,
        "greedy_wins_vs_base": g_wins,
        "greedy_losses_vs_base": g_losses,
        "greedy_ties": g_ties,
        "greedy_delta_pp": round(100.0 * (g_wins - g_losses) / max(1, n_g), 2) if n_g else None,
        "n_strict_greedy_paired": n_sg,
        "strict_greedy_wins_vs_base": sg_wins if n_sg else None,
        "strict_greedy_losses_vs_base": sg_losses if n_sg else None,
        "strict_greedy_delta_pp": round(100.0 * (sg_wins - sg_losses) / max(1, n_sg), 2) if n_sg else None,
        "n_sampled_paired": n_s_paired,
        "sampled_pass16_delta_pp": (
            round(100.0 * s_p16_delta_sum / max(1, n_s_paired), 2) if (n_s_paired and k_eval >= 16) else None
        ),
        f"sampled_pass{k_eval}_delta_pp": (
            round(100.0 * s_pk_delta_sum / max(1, n_s_paired), 2) if n_s_paired else None
        ),
        "n_strict_sampled_paired": n_ss_paired,
        "strict_sampled_pass16_delta_pp": (
            round(100.0 * ss_p16_delta_sum / max(1, n_ss_paired), 2)
            if (n_ss_paired and k_eval >= 16)
            else None
        ),
        f"strict_sampled_pass{k_eval}_delta_pp": (
            round(100.0 * ss_pk_delta_sum / max(1, n_ss_paired), 2) if n_ss_paired else None
        ),
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val:6.2f}%" if val is not None else "   —   "


def _fmt_delta(val: float | None) -> str:
    return f"{val:+6.1f}pp" if val is not None else "    —   "


def print_suite_summary_tables(summary: dict[str, Any], k_eval: int = 64) -> None:
    pk_key = f"sampled_pass{k_eval}_pct"
    dk_key = f"sampled_pass{k_eval}_delta_pp"
    spk_key = f"strict_sampled_pass{k_eval}_pct"
    sdk_key = f"strict_sampled_pass{k_eval}_delta_pp"

    for suite_name in summary["suites"]:
        print(f"\n=== Suite: {suite_name} (N={summary['suite_counts'][suite_name]}) ===")
        hdr = (
            f"{'Checkpoint':<18} | {'Strict G@1':>10} | {'Len G@1':>8} | "
            f"{f'Strict p@{k_eval}':>11} | {f'Len p@{k_eval}':>10} | {f'ΔStr@{k_eval}':>8} | "
            f"{'StrG-PF':>7} | {'StrS-PF':>7} | {'LenOnly':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for label, ckpt_entry in summary["checkpoints"].items():
            sm = ckpt_entry["suites"][suite_name]
            ov = sm["overall"]
            delta = (ckpt_entry.get("deltas_vs_base") or {}).get(suite_name) or {}
            len_only = (
                f"{ov['lenient_only_sampled_items']}it"
                if ov.get("lenient_only_sampled_items") is not None
                else "—"
            )
            print(
                f"{label:<18} | {_fmt_pct(ov.get('strict_greedy_pass1_pct')):>10} | "
                f"{_fmt_pct(ov['greedy_pass1_pct']):>8} | "
                f"{_fmt_pct(ov.get(spk_key)):>11} | "
                f"{_fmt_pct(ov[pk_key]):>10} | "
                f"{_fmt_delta(delta.get(sdk_key)):>8} | "
                f"{_fmt_pct(ov.get('strict_greedy_pf_pct')):>7} | "
                f"{_fmt_pct(ov.get('strict_sampled_pf_pct')):>7} | {len_only:>7}"
            )

        if suite_name == "sealed_transfer":
            print(
                "\n  -- Disaggregated Sealed Transfer Subsets "
                f"(Strict / Lenient Greedy p@1 & Sampled p@{k_eval}) --"
            )
            sub_keys = ["symbolic_heldout", "word_problem_multistep_linear"]
            for label, ckpt_entry in summary["checkpoints"].items():
                slices = ckpt_entry["suites"][suite_name]["slices"]
                parts = []
                for sk in sub_keys:
                    if sk in slices:
                        s_ov = slices[sk]
                        parts.append(
                            f"{sk} (n={s_ov['n_items']}): "
                            f"G@1={_fmt_pct(s_ov.get('strict_greedy_pass1_pct')).strip()}/"
                            f"{_fmt_pct(s_ov['greedy_pass1_pct']).strip()}, "
                            f"p@{k_eval}={_fmt_pct(s_ov.get(spk_key)).strip()}/"
                            f"{_fmt_pct(s_ov[pk_key]).strip()}"
                        )
                print(f"  {label:<18} | " + " | ".join(parts))
            first_entry = next(iter(summary["checkpoints"].values()))
            gb = first_entry["suites"][suite_name].get("guessing_baseline_1_to_64", {})
            if gb:
                ov_gb = gb.get("overall", {})
                sym_gb = gb.get("symbolic_heldout", {})
                wp_gb = gb.get("word_problem_multistep_linear", {})
                print(
                    f"  {'Guess {1..64}':<18} | "
                    f"overall={ov_gb.get('hits')}/{ov_gb.get('n_items')} ({ov_gb.get('coverage_pct')}%), "
                    f"symbolic={sym_gb.get('hits')}/{sym_gb.get('n_items')} ({sym_gb.get('coverage_pct')}%), "
                    f"word_problems={wp_gb.get('hits')}/{wp_gb.get('n_items')} ({wp_gb.get('coverage_pct')}%)"
                )


# ---------------------------------------------------------------------------
# GPU Evaluation Entrypoint (vLLM + Single-Merge-Per-Checkpoint PEFT Support)
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Frozen Test-Suite Evaluator (pass@1 + pass@64).")
    parser.add_argument("--sealed-jsonl", type=Path, default=Path("data/phase2/sealed_transfer_test.jsonl"))
    parser.add_argument("--manifest-csv", type=Path, default=Path("data/mathcamps_filtered_manifest.csv"))
    parser.add_argument("--grade5-jsonl", type=Path, default=Path("data/phase2/grade5_retention.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more 'label=model_id_or_path' specs (put zero-dose baseline first for paired deltas).",
    )
    parser.add_argument("--base-label", type=str, default=None)
    parser.add_argument(
        "--suites",
        nargs="+",
        default=list(ALL_SUITES),
        choices=list(ALL_SUITES),
        help="Evaluation suites to run (default: all three frozen Phase 2 suites).",
    )
    parser.add_argument(
        "--skip-sampled-suites",
        nargs="*",
        default=[],
        choices=list(ALL_SUITES),
        help="Optional suite names to evaluate greedy-only (default: run pass@64 on all selected suites).",
    )
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--greedy-batch-size", type=int, default=64)
    parser.add_argument(
        "--sampled-batch-size",
        type=int,
        default=16,
        help="Prompts per vLLM batch for sampled pass@64 (16 prompts * 64 samples = 1,024 seqs/call).",
    )
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--save-all-sampled-texts", action="store_true")
    parser.add_argument(
        "--require-strict-sampled",
        action="store_true",
        help=(
            "If cached sampled JSONL records lack strict-scalar fields (e.g., pre-audit caches), "
            "preserve a `.legacy_backup.jsonl` copy and regenerate those sampled items with dual grading."
        ),
    )
    parser.add_argument("--max-items", type=int, default=None, help="Optional per-suite cap for smoke tests.")
    args = parser.parse_args()

    ckpt_specs = parse_checkpoint_specs(args.checkpoints)
    base_label = args.base_label or ckpt_specs[0][0]
    skip_sampled = set(args.skip_sampled_suites)

    suites = load_eval_suites(
        sealed_jsonl=args.sealed_jsonl,
        manifest_csv=args.manifest_csv,
        grade5_jsonl=args.grade5_jsonl,
        selected_suites=args.suites,
        max_items=args.max_items,
    )
    for s_name, s_items in suites.items():
        print(f"Loaded suite '{s_name}': {len(s_items)} items.")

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

    all_greedy: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    all_sampled: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(dict)
    summary_ckpts: dict[str, Any] = {}

    for label, model_ref in ckpt_specs:
        print(f"\n{'=' * 74}\nEvaluating checkpoint [{label}]: {model_ref}\n{'=' * 74}")
        ckpt_dir = args.out_dir / label
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        existing_g_by_suite: dict[str, dict[str, dict[str, Any]]] = {}
        existing_s_by_suite: dict[str, dict[str, dict[str, Any]]] = {}
        rem_g_by_suite: dict[str, list[dict[str, Any]]] = {}
        rem_s_by_suite: dict[str, list[dict[str, Any]]] = {}
        needs_gpu = False

        for s_name, s_items in suites.items():
            g_path = ckpt_dir / f"{s_name}_greedy.jsonl"
            s_path = ckpt_dir / f"{s_name}_sampled_n{args.n_samples}.jsonl"
            eg = {iid: ensure_strict_greedy_fields(r) for iid, r in load_completed_records(g_path).items()}
            es = load_completed_records(s_path)
            if args.require_strict_sampled and es and s_name not in skip_sampled:
                legacy_ids = [iid for iid, r in es.items() if "strict_num_correct" not in r]
                if legacy_ids:
                    backup_path = s_path.with_suffix(".legacy_backup.jsonl")
                    if not backup_path.exists():
                        shutil.copy2(s_path, backup_path)
                        print(f"  [{label} | {s_name}] Preserved legacy sampled cache -> {backup_path}")
                    strict_es = {iid: r for iid, r in es.items() if "strict_num_correct" in r}
                    with s_path.open("w", encoding="utf-8") as fw:
                        for r in strict_es.values():
                            fw.write(json.dumps(r, ensure_ascii=False) + "\n")
                    es = strict_es
            rg = [it for it in s_items if str(it["id"]) not in eg]
            rs = [] if s_name in skip_sampled else [it for it in s_items if str(it["id"]) not in es]
            existing_g_by_suite[s_name] = eg
            existing_s_by_suite[s_name] = es
            rem_g_by_suite[s_name] = rg
            rem_s_by_suite[s_name] = rs
            if rg or rs:
                needs_gpu = True
            print(
                f"  [{label} | {s_name:<16}] greedy cached={len(eg):3d}/{len(s_items):3d} | "
                f"sampled(n={args.n_samples}) cached={len(es):3d}/{len(s_items):3d}"
                + (" (skipped)" if s_name in skip_sampled else "")
            )

        is_lora = is_peft_adapter_dir(model_ref)
        sha = "local_checkpoint" if Path(model_ref).exists() else get_model_sha(model_ref)
        timings: dict[str, dict[str, float]] = {s: {"greedy_sec": 0.0, "sampled_sec": 0.0} for s in suites}

        if needs_gpu:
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

                for s_name, s_items in suites.items():
                    g_path = ckpt_dir / f"{s_name}_greedy.jsonl"
                    s_path = ckpt_dir / f"{s_name}_sampled_n{args.n_samples}.jsonl"
                    rg = rem_g_by_suite[s_name]
                    rs = rem_s_by_suite[s_name]

                    if rg:
                        t0 = time.time()
                        with g_path.open("a", encoding="utf-8") as fg:
                            for start in range(0, len(rg), args.greedy_batch_size):
                                chunk = rg[start : start + args.greedy_batch_size]
                                prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
                                outputs = llm.generate(prompts, greedy_params, use_tqdm=False)
                                for it, out in zip(chunk, outputs):
                                    o = out.outputs[0]
                                    _, grade = score_single(o.text, it["answer"], strict_scalar=False)
                                    _, strict_grade = score_single(o.text, it["answer"], strict_scalar=True)
                                    tok_len = len(o.token_ids) if getattr(o, "token_ids", None) is not None else 0
                                    rec = {
                                        "item_id": str(it["id"]),
                                        "suite": s_name,
                                        "category": str(it.get("category", s_name)),
                                        "equation_structure": it.get("equation_structure"),
                                        "standard": str(it.get("standard", "")),
                                        "template_family_id": str(it.get("template_family_id", "unknown")),
                                        "is_correct": bool(grade.is_correct),
                                        "parse_failed": bool(grade.parse_failed),
                                        "wrong_math": bool((not grade.is_correct) and (not grade.parse_failed)),
                                        "strict_is_correct": bool(strict_grade.is_correct),
                                        "strict_parse_failed": bool(strict_grade.parse_failed),
                                        "strict_wrong_math": bool(
                                            (not strict_grade.is_correct) and (not strict_grade.parse_failed)
                                        ),
                                        "lenient_only_match": bool(
                                            grade.is_correct and not strict_grade.is_correct
                                        ),
                                        "truncated": bool(getattr(o, "finish_reason", None) == "length"),
                                        "completion_tokens": tok_len,
                                        "extracted_answer": grade.extracted_raw,
                                        "gold_answer": str(it["answer"]),
                                        "reason": grade.reason,
                                        "strict_reason": strict_grade.reason,
                                        "response_text": o.text,
                                    }
                                    fg.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    existing_g_by_suite[s_name][rec["item_id"]] = rec
                                fg.flush()
                        elapsed = time.time() - t0
                        timings[s_name]["greedy_sec"] = round(elapsed, 2)
                        print(f"  [{label} | {s_name}] Greedy pass@1 finished ({len(rg)} items in {elapsed:.1f}s).")

                    if rs:
                        t0 = time.time()
                        new_toks = 0
                        with s_path.open("a", encoding="utf-8") as fs:
                            for start in range(0, len(rs), args.sampled_batch_size):
                                chunk = rs[start : start + args.sampled_batch_size]
                                prompts = [format_chat_prompt(tokenizer, it["question"]) for it in chunk]
                                outputs = llm.generate(prompts, sampled_params, use_tqdm=False)
                                for it, out in zip(chunk, outputs):
                                    num_correct = 0
                                    num_pf = 0
                                    num_wm = 0
                                    strict_num_correct = 0
                                    strict_num_pf = 0
                                    strict_num_wm = 0
                                    num_lenient_only = 0
                                    num_trunc = 0
                                    item_toks = 0
                                    earliest_pass_idx: int | None = None
                                    earliest_pass_text: str | None = None
                                    earliest_pass_extracted: str | None = None
                                    earliest_strict_pass_idx: int | None = None
                                    earliest_strict_pass_text: str | None = None
                                    earliest_strict_pass_extracted: str | None = None
                                    sample_extracted_raws: list[str | None] = []
                                    all_texts: list[str] = []

                                    for idx, o in enumerate(out.outputs):
                                        _, grade = score_single(o.text, it["answer"], strict_scalar=False)
                                        _, strict_grade = score_single(o.text, it["answer"], strict_scalar=True)
                                        tok_len = len(o.token_ids) if getattr(o, "token_ids", None) is not None else 0
                                        item_toks += tok_len
                                        sample_extracted_raws.append(grade.extracted_raw)
                                        if args.save_all_sampled_texts:
                                            all_texts.append(o.text)
                                        if getattr(o, "finish_reason", None) == "length":
                                            num_trunc += 1
                                        if grade.is_correct:
                                            num_correct += 1
                                            if earliest_pass_idx is None:
                                                earliest_pass_idx = idx
                                                earliest_pass_text = o.text
                                                earliest_pass_extracted = grade.extracted_raw
                                        elif grade.parse_failed:
                                            num_pf += 1
                                        else:
                                            num_wm += 1

                                        if strict_grade.is_correct:
                                            strict_num_correct += 1
                                            if earliest_strict_pass_idx is None:
                                                earliest_strict_pass_idx = idx
                                                earliest_strict_pass_text = o.text
                                                earliest_strict_pass_extracted = strict_grade.extracted_raw
                                        elif strict_grade.parse_failed:
                                            strict_num_pf += 1
                                        else:
                                            strict_num_wm += 1

                                        if grade.is_correct and not strict_grade.is_correct:
                                            num_lenient_only += 1

                                    new_toks += item_toks
                                    rec = {
                                        "item_id": str(it["id"]),
                                        "suite": s_name,
                                        "category": str(it.get("category", s_name)),
                                        "equation_structure": it.get("equation_structure"),
                                        "standard": str(it.get("standard", "")),
                                        "template_family_id": str(it.get("template_family_id", "unknown")),
                                        "gold_answer": str(it["answer"]),
                                        "n_samples": len(out.outputs),
                                        "num_correct": num_correct,
                                        "num_parse_failed": num_pf,
                                        "num_wrong_math": num_wm,
                                        "strict_num_correct": strict_num_correct,
                                        "strict_num_parse_failed": strict_num_pf,
                                        "strict_num_wrong_math": strict_num_wm,
                                        "num_lenient_only_matches": num_lenient_only,
                                        "num_truncated": num_trunc,
                                        "completion_tokens": item_toks,
                                        "sample_extracted_raws": sample_extracted_raws,
                                        "earliest_passing_sample_idx": earliest_pass_idx,
                                        "earliest_passing_extracted_answer": earliest_pass_extracted,
                                        "earliest_passing_response_text": earliest_pass_text,
                                        "earliest_strict_passing_sample_idx": earliest_strict_pass_idx,
                                        "earliest_strict_passing_extracted_answer": earliest_strict_pass_extracted,
                                        "earliest_strict_passing_response_text": earliest_strict_pass_text,
                                    }
                                    if args.save_all_sampled_texts:
                                        rec["sample_texts"] = all_texts
                                    fs.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    existing_s_by_suite[s_name][rec["item_id"]] = rec
                                fs.flush()
                                done_n = min(start + len(chunk), len(rs))
                                elapsed_now = time.time() - t0
                                tok_s = new_toks / max(1e-6, elapsed_now)
                                print(
                                    f"    [{label} | {s_name}] sampled {done_n}/{len(rs)} "
                                    f"({elapsed_now:.1f}s | {new_toks:,} comp tok | {tok_s:.1f} tok/s)"
                                )
                        elapsed = time.time() - t0
                        timings[s_name]["sampled_sec"] = round(elapsed, 2)
            finally:
                if llm is not None:
                    del llm
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if tmp_dir is not None and tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)

        suite_summaries: dict[str, Any] = {}
        for s_name, s_items in suites.items():
            all_greedy[label][s_name] = existing_g_by_suite[s_name]
            all_sampled[label][s_name] = existing_s_by_suite[s_name]
            suite_summaries[s_name] = summarize_suite_metrics(
                s_name,
                s_items,
                existing_g_by_suite[s_name],
                existing_s_by_suite[s_name],
                k_eval=args.n_samples,
            )

        summary_ckpts[label] = {
            "model_ref": model_ref,
            "sha": sha,
            "is_peft_lora": is_lora,
            "timings": timings,
            "suites": suite_summaries,
        }

    # Compute paired deltas vs base_label for every suite
    if base_label in all_greedy:
        for label in summary_ckpts:
            if label == base_label:
                summary_ckpts[label]["deltas_vs_base"] = None
            else:
                deltas: dict[str, Any] = {}
                for s_name, s_items in suites.items():
                    deltas[s_name] = compute_suite_paired_deltas(
                        s_items,
                        all_greedy[base_label][s_name],
                        all_greedy[label][s_name],
                        all_sampled[base_label][s_name],
                        all_sampled[label][s_name],
                        k_eval=args.n_samples,
                    )
                summary_ckpts[label]["deltas_vs_base"] = deltas

    summary = {
        "suites": list(suites.keys()),
        "suite_counts": {k: len(v) for k, v in suites.items()},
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
    summary_path = args.out_dir / "phase2_suite_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_suite_summary_tables(summary, k_eval=args.n_samples)
    print(f"\nSaved Phase 2 test-suite summary -> {summary_path}")


if __name__ == "__main__":
    main()
