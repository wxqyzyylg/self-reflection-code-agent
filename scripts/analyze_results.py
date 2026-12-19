"""Quantitative analysis, paired comparisons, cost accounting, and real case extraction."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import load_trace_records, sanitize_model_name
from src.dataset import load_jsonl_gz


EVAL_POINTS = [
    ("M0", 0),
    ("M1", 1),
    ("M1", 2),
    ("M2", 1),
    ("M2", 2),
    ("M3", 1),
    ("M3", 2),
]


def _safe_div(num: int | float, den: int | float) -> float | None:
    if den == 0:
        return None
    return float(num) / float(den)


def compute_scope_metrics(
    task_ids: list[str],
    m0_verdicts: dict[str, dict[str, Any]],
    pt_verdicts: dict[str, dict[str, Any]],
    method: str,
    shared_fail_ids: set[str],
) -> dict[str, Any]:
    """Compute pass counts, state transitions, and surface-fix stats over a fixed task_id list."""
    n = len(task_ids)
    c0_orig = sum(1 for tid in task_ids if m0_verdicts[tid]["orig_humaneval_pass"])
    ct_orig = sum(1 for tid in task_ids if pt_verdicts[tid]["orig_humaneval_pass"])

    ep_base_0 = sum(1 for tid in task_ids if m0_verdicts[tid]["evalplus_base_pass"])
    ep_base_t = sum(1 for tid in task_ids if pt_verdicts[tid]["evalplus_base_pass"])
    ep_plus_t = sum(1 for tid in task_ids if pt_verdicts[tid]["evalplus_plus_pass"])

    stay_pass = 0
    fixed = 0
    regressed = 0
    stay_fail = 0
    fixed_ids: list[str] = []
    regressed_ids: list[str] = []

    for tid in task_ids:
        p0 = bool(m0_verdicts[tid]["orig_humaneval_pass"])
        pt = bool(pt_verdicts[tid]["orig_humaneval_pass"])
        if p0 and pt:
            stay_pass += 1
        elif (not p0) and pt:
            fixed += 1
            fixed_ids.append(tid)
        elif p0 and (not pt):
            regressed += 1
            regressed_ids.append(tid)
        else:
            stay_fail += 1

    assert stay_pass + fixed + regressed + stay_fail == n
    assert fixed - regressed == ct_orig - c0_orig

    plus_extra_fail = sum(
        1
        for tid in task_ids
        if pt_verdicts[tid]["evalplus_base_pass"] and (not pt_verdicts[tid]["evalplus_plus_pass"])
    )
    plus_inherited_ids = [
        tid
        for tid in task_ids
        if (pt_verdicts[tid]["evalplus_base_pass"] and not pt_verdicts[tid]["evalplus_plus_pass"])
        and (m0_verdicts[tid]["evalplus_base_pass"] and not m0_verdicts[tid]["evalplus_plus_pass"])
    ]
    plus_new_ids = [
        tid
        for tid in task_ids
        if (pt_verdicts[tid]["evalplus_base_pass"] and not pt_verdicts[tid]["evalplus_plus_pass"])
        and not (m0_verdicts[tid]["evalplus_base_pass"] and not m0_verdicts[tid]["evalplus_plus_pass"])
    ]

    vis_flipped_pass = 0
    pseudo_fix = 0
    pseudo_fix_ids: list[str] = []
    if method in ("M2", "M3"):
        for tid in task_ids:
            if tid in shared_fail_ids and pt_verdicts[tid].get("visible_status") == "passed":
                vis_flipped_pass += 1
                if not pt_verdicts[tid]["orig_humaneval_pass"]:
                    pseudo_fix += 1
                    pseudo_fix_ids.append(tid)

    return {
        "n": n,
        "c0_orig": c0_orig,
        "orig_pass": ct_orig,
        "orig_rate": round(ct_orig / n, 6) if n else None,
        "delta_orig_pp": round(100.0 * (ct_orig - c0_orig) / n, 4) if n else None,
        "ep_base_0": ep_base_0,
        "ep_base_pass": ep_base_t,
        "ep_base_rate": round(ep_base_t / n, 6) if n else None,
        "ep_plus_pass": ep_plus_t,
        "ep_plus_rate": round(ep_plus_t / n, 6) if n else None,
        "plus_extra_fail_num": plus_extra_fail,
        "plus_extra_fail_den": ep_base_t,
        "plus_extra_fail_rate": _safe_div(plus_extra_fail, ep_base_t),
        "plus_extra_fail_inherited_m0": len(plus_inherited_ids),
        "plus_extra_fail_new_after_repair": len(plus_new_ids),
        "plus_extra_fail_inherited_ids": plus_inherited_ids,
        "plus_extra_fail_new_ids": plus_new_ids,
        "stay_pass": stay_pass,
        "fixed": fixed,
        "regressed": regressed,
        "stay_fail": stay_fail,
        "net_fix": fixed - regressed,
        "fix_rate_num": fixed,
        "fix_rate_den": n - c0_orig,
        "fix_rate": _safe_div(fixed, n - c0_orig),
        "regression_rate_num": regressed,
        "regression_rate_den": c0_orig,
        "regression_rate": _safe_div(regressed, c0_orig),
        "pseudo_fix_num": pseudo_fix if method in ("M2", "M3") else None,
        "pseudo_fix_den": vis_flipped_pass if method in ("M2", "M3") else None,
        "pseudo_fix_rate": _safe_div(pseudo_fix, vis_flipped_pass) if method in ("M2", "M3") else None,
        "fixed_ids": fixed_ids,
        "regressed_ids": regressed_ids,
        "pseudo_fix_ids": pseudo_fix_ids,
    }


def compute_cost_metrics(
    trace_recs: list[dict[str, Any]],
    m0_recs: list[dict[str, Any]],
    m0_vis_cache: dict[str, Any],
    method: str,
    round_idx: int,
    subset_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute incremental (beyond M0) and end-to-end token, call, and latency metrics."""
    def match_tid(tid: str) -> bool:
        return subset_ids is None or tid in subset_ids

    m0_calls = sum(1 for r in m0_recs if match_tid(r["task_id"]) and not r.get("api_error"))
    m0_pt = sum(int(r["prompt_tokens"]) for r in m0_recs if match_tid(r["task_id"]))
    m0_ct = sum(int(r["completion_tokens"]) for r in m0_recs if match_tid(r["task_id"]))
    m0_lat = sum(float(r["latency_s"]) for r in m0_recs if match_tid(r["task_id"]))
    m0_vis_exec_s = sum(
        float(v["elapsed_s"]) for tid, v in m0_vis_cache.items() if match_tid(tid)
    )

    if method == "M0":
        return {
            "inc_calls": 0,
            "inc_prompt_tokens": 0,
            "inc_completion_tokens": 0,
            "inc_total_tokens": 0,
            "inc_api_latency_s": 0.0,
            "inc_exec_elapsed_s": 0.0,
            "e2e_calls": m0_calls,
            "e2e_prompt_tokens": m0_pt,
            "e2e_completion_tokens": m0_ct,
            "e2e_total_tokens": m0_pt + m0_ct,
            "e2e_api_latency_s": round(m0_lat, 4),
            "e2e_exec_elapsed_s": 0.0,
            "no_change_count": 0,
            "truncation_count": sum(
                1 for r in m0_recs if match_tid(r["task_id"]) and r.get("finish_reason") == "length"
            ),
        }

    llm_stages = {"refine"} if method == "M1" else {"reflect", "fix"}
    inc_calls = 0
    inc_pt = 0
    inc_ct = 0
    inc_lat = 0.0
    inc_exec = m0_vis_exec_s if method in ("M2", "M3") else 0.0
    no_change = 0
    trunc = 0

    for r in trace_recs:
        if not match_tid(r["task_id"]):
            continue
        if int(r["round"]) > round_idx:
            continue
        if r["stage"] in llm_stages and not r.get("api_error"):
            inc_calls += 1
            inc_pt += int(r["prompt_tokens"])
            inc_ct += int(r["completion_tokens"])
            inc_lat += float(r["latency_s"])
            if r.get("stop_reason") == "no_change":
                no_change += 1
            if r.get("finish_reason") == "length":
                trunc += 1
        if method in ("M2", "M3") and r["stage"] == "fix":
            inc_exec += float(r.get("visible_elapsed_s", 0.0))

    return {
        "inc_calls": inc_calls,
        "inc_prompt_tokens": inc_pt,
        "inc_completion_tokens": inc_ct,
        "inc_total_tokens": inc_pt + inc_ct,
        "inc_api_latency_s": round(inc_lat, 4),
        "inc_exec_elapsed_s": round(inc_exec, 4),
        "e2e_calls": m0_calls + inc_calls,
        "e2e_prompt_tokens": m0_pt + inc_pt,
        "e2e_completion_tokens": m0_ct + inc_ct,
        "e2e_total_tokens": m0_pt + m0_ct + inc_pt + inc_ct,
        "e2e_api_latency_s": round(m0_lat + inc_lat, 4),
        "e2e_exec_elapsed_s": round(inc_exec, 4),
        "no_change_count": no_change,
        "truncation_count": trunc,
    }


def exact_mcnemar_p(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar binomial test p-value for discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_2x2(
    task_ids: list[str],
    va: dict[str, dict[str, Any]],
    vb: dict[str, dict[str, Any]],
    field: str = "orig_humaneval_pass",
) -> dict[str, Any]:
    """Compute exact 2x2 paired comparison on a fixed task list."""
    both_pass: list[str] = []
    only_a: list[str] = []
    only_b: list[str] = []
    both_fail: list[str] = []
    for tid in task_ids:
        pa = bool(va[tid][field])
        pb = bool(vb[tid][field])
        if pa and pb:
            both_pass.append(tid)
        elif pa and (not pb):
            only_a.append(tid)
        elif (not pa) and pb:
            only_b.append(tid)
        else:
            both_fail.append(tid)
    return {
        "n": len(task_ids),
        "a_pass": len(both_pass) + len(only_a),
        "b_pass": len(both_pass) + len(only_b),
        "both_pass": len(both_pass),
        "only_a": len(only_a),
        "only_b": len(only_b),
        "both_fail": len(both_fail),
        "only_a_ids": only_a,
        "only_b_ids": only_b,
        "both_pass_ids": both_pass,
        "both_fail_ids": both_fail,
    }


def paired_bootstrap_ci_pp(
    task_ids: list[str],
    va: dict[str, dict[str, Any]],
    vb: dict[str, dict[str, Any]],
    field: str = "orig_humaneval_pass",
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI for (A - B) pass rate in percentage points."""
    n = len(task_ids)
    if n == 0:
        return {"n": 0, "delta_pp": None, "ci_low_pp": None, "ci_high_pp": None}
    diffs = np.array(
        [int(bool(va[tid][field])) - int(bool(vb[tid][field])) for tid in task_ids],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_deltas = diffs[idx].mean(axis=1) * 100.0
    delta_pp = float(diffs.mean() * 100.0)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n": n,
        "delta_pp": round(delta_pp, 2),
        "ci_low_pp": round(float(lo), 2),
        "ci_high_pp": round(float(hi), 2),
        "n_boot": n_boot,
        "seed": seed,
    }


def compute_m2_fixed_points(
    m2_recs: list[dict[str, Any]], shared_fail_ids: list[str]
) -> dict[str, Any]:
    """Count shared_fail_vis tasks where M2 R1 failed and M2 R2 emitted the exact same sha256."""
    by_key = {
        (r["task_id"], int(r["round"]), r["stage"]): r
        for r in m2_recs
        if not r.get("api_error")
    }
    r1_failed_ids: list[str] = []
    repeated_ids: list[str] = []
    for tid in shared_fail_ids:
        r1 = by_key.get((tid, 1, "fix"))
        r2 = by_key.get((tid, 2, "fix"))
        if r1 and r1.get("visible_status") == "failed":
            r1_failed_ids.append(tid)
            if r2 and r2["candidate_sha256"] == r1["candidate_sha256"]:
                repeated_ids.append(tid)
    return {
        "r1_failed_count": len(r1_failed_ids),
        "r2_exact_repeat_count": len(repeated_ids),
        "r2_exact_repeat_ids": repeated_ids,
    }


def classify_error(err: str) -> str:
    """Group Python error names into clean reporting buckets."""
    if not err:
        return "Pass"
    if err in ("SyntaxError", "IndentationError", "TabError", "syntax_error", "missing_entry_point", "MissingEntryPoint"):
        return "Syntax/Entry"
    if err == "AssertionError":
        return "AssertionError"
    if err == "TimeoutError":
        return "TimeoutError"
    return "RuntimeError"


def extract_trace_bundle(
    trace_recs: list[dict[str, Any]], task_id: str
) -> list[dict[str, Any]]:
    """Return compact ordered trace records for one task."""
    out = []
    for r in trace_recs:
        if r["task_id"] != task_id:
            continue
        out.append(
            {
                "round": r["round"],
                "stage": r["stage"],
                "visible_status": r["visible_status"],
                "stop_reason": r["stop_reason"],
                "error_type": r["error_type"],
                "visible_feedback": r.get("visible_feedback", ""),
                "raw_output": r["raw_output"],
                "extracted_code": r["extracted_code"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "latency_s": r["latency_s"],
            }
        )
    return out


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    models: list[str] = cfg["models"]
    tasks = load_jsonl_gz(ROOT / "data" / "HumanEval.jsonl.gz")
    task_map = {t["task_id"]: t for t in tasks}
    all_ids = [t["task_id"] for t in tasks]

    trace_dir = ROOT / "results" / "traces" / "main_v1"
    verdicts = json.loads((ROOT / "results" / "evaluation" / "offline_verdicts.json").read_text(encoding="utf-8"))
    vis_manifest = json.loads((ROOT / "results" / "manifests" / "visible_examples_verified.json").read_text(encoding="utf-8"))
    m0_vis_summary = json.loads((trace_dir / "m0_visible_summary.json").read_text(encoding="utf-8"))

    visible_141_ids = [
        tid for tid in all_ids if vis_manifest["tasks"][tid]["num_examples"] > 0
    ]
    assert len(visible_141_ids) == 141

    summary_rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "n_total": len(all_ids),
        "n_vis_verified": len(visible_141_ids),
        "models": {},
    }

    for model in models:
        safe_m = sanitize_model_name(model)
        m0_recs = load_trace_records(trace_dir / f"{safe_m}__M0.jsonl")
        m0_vis_cache = json.loads((trace_dir / f"{safe_m}__M0_visible.json").read_text(encoding="utf-8"))
        shared_fail_ids = list(m0_vis_summary["models"][model]["failed_vis_task_ids"])
        shared_fail_set = set(shared_fail_ids)

        trace_by_method = {
            "M0": m0_recs,
            "M1": load_trace_records(trace_dir / f"{safe_m}__M1.jsonl"),
            "M2": load_trace_records(trace_dir / f"{safe_m}__M2.jsonl"),
            "M3": load_trace_records(trace_dir / f"{safe_m}__M3.jsonl"),
        }

        m0_verdicts = verdicts["models"][model]["M0"]["R0"]
        model_report: dict[str, Any] = {
            "shared_fail_vis_count": len(shared_fail_ids),
            "shared_fail_vis_ids": shared_fail_ids,
            "points": {},
            "paired_comparisons": {},
            "error_breakdown": {},
            "orig_vs_evalplus_base_diffs": [],
        }

        # Check Orig HumanEval vs EvalPlus Base differences
        for method, rnd in EVAL_POINTS:
            pt_v = verdicts["models"][model][method][f"R{rnd}"]
            diffs = [
                {
                    "task_id": tid,
                    "method": method,
                    "round": rnd,
                    "orig": pt_v[tid]["orig_humaneval_pass"],
                    "orig_err": pt_v[tid]["orig_error_type"],
                    "ep_base": pt_v[tid]["evalplus_base_pass"],
                    "ep_base_status": pt_v[tid]["evalplus_base_status"],
                }
                for tid in all_ids
                if bool(pt_v[tid]["orig_humaneval_pass"]) != bool(pt_v[tid]["evalplus_base_pass"])
            ]
            if diffs:
                model_report["orig_vs_evalplus_base_diffs"].extend(diffs)

        for method, rnd in EVAL_POINTS:
            pt_key = f"{method}_R{rnd}"
            pt_v = verdicts["models"][model][method][f"R{rnd}"]

            scopes = {
                "all_164": compute_scope_metrics(all_ids, m0_verdicts, pt_v, method, shared_fail_set),
                "visible_141": compute_scope_metrics(visible_141_ids, m0_verdicts, pt_v, method, shared_fail_set),
                "shared_fail_vis": compute_scope_metrics(shared_fail_ids, m0_verdicts, pt_v, method, shared_fail_set),
            }
            cost_all = compute_cost_metrics(trace_by_method[method], m0_recs, m0_vis_cache, method, rnd, None)
            cost_fail = compute_cost_metrics(trace_by_method[method], m0_recs, m0_vis_cache, method, rnd, shared_fail_set)

            net_fix_all = scopes["all_164"]["net_fix"]
            tokens_per_net_fix = (
                round(cost_all["inc_total_tokens"] / net_fix_all, 1)
                if net_fix_all > 0 and method != "M0"
                else None
            )
            cost_all["avg_inc_tokens_per_task"] = round(cost_all["inc_total_tokens"] / len(all_ids), 2)
            cost_all["tokens_per_net_fix"] = tokens_per_net_fix

            model_report["points"][pt_key] = {
                "method": method,
                "round": rnd,
                "scopes": scopes,
                "cost_all_164": cost_all,
                "cost_shared_fail_vis": cost_fail,
            }

            for scope_name, sc in scopes.items():
                summary_rows.append(
                    {
                        "model": model,
                        "method": method,
                        "round": rnd,
                        "scope": scope_name,
                        "n": sc["n"],
                        "orig_pass": sc["orig_pass"],
                        "orig_rate": sc["orig_rate"],
                        "delta_orig_pp": sc["delta_orig_pp"],
                        "ep_base_pass": sc["ep_base_pass"],
                        "ep_base_rate": sc["ep_base_rate"],
                        "ep_plus_pass": sc["ep_plus_pass"],
                        "ep_plus_rate": sc["ep_plus_rate"],
                        "plus_extra_fail_num": sc["plus_extra_fail_num"],
                        "plus_extra_fail_den": sc["plus_extra_fail_den"],
                        "stay_pass": sc["stay_pass"],
                        "fixed": sc["fixed"],
                        "regressed": sc["regressed"],
                        "stay_fail": sc["stay_fail"],
                        "net_fix": sc["net_fix"],
                        "pseudo_fix_num": sc["pseudo_fix_num"],
                        "pseudo_fix_den": sc["pseudo_fix_den"],
                        "inc_calls_all": cost_all["inc_calls"],
                        "inc_tokens_all": cost_all["inc_total_tokens"],
                        "avg_inc_tokens_per_task": cost_all["avg_inc_tokens_per_task"],
                        "inc_api_latency_s_all": cost_all["inc_api_latency_s"],
                        "tokens_per_net_fix": tokens_per_net_fix,
                        "inc_calls_fail_subset": cost_fail["inc_calls"],
                        "inc_tokens_fail_subset": cost_fail["inc_total_tokens"],
                    }
                )

            # Error breakdown on all_164
            buckets = Counter(classify_error(pt_v[tid]["orig_error_type"]) for tid in all_ids)
            model_report["error_breakdown"][pt_key] = dict(buckets)

        # Required paired comparisons
        v_m0_r0 = m0_verdicts
        v_m1_r1 = verdicts["models"][model]["M1"]["R1"]
        v_m1_r2 = verdicts["models"][model]["M1"]["R2"]
        v_m2_r1 = verdicts["models"][model]["M2"]["R1"]
        v_m2_r2 = verdicts["models"][model]["M2"]["R2"]
        v_m3_r1 = verdicts["models"][model]["M3"]["R1"]
        v_m3_r2 = verdicts["models"][model]["M3"]["R2"]

        model_report["m2_fixed_point_trap"] = compute_m2_fixed_points(
            trace_by_method["M2"], shared_fail_ids
        )

        model_report["bootstrap_ci_pp"] = {
            "M2_R2_minus_M0_all_164": paired_bootstrap_ci_pp(all_ids, v_m2_r2, v_m0_r0),
            "M3_R2_minus_M0_all_164": paired_bootstrap_ci_pp(all_ids, v_m3_r2, v_m0_r0),
            "M1_R2_minus_M0_all_164": paired_bootstrap_ci_pp(all_ids, v_m1_r2, v_m0_r0),
            "M2_R2_minus_M1_R2_all_164": paired_bootstrap_ci_pp(all_ids, v_m2_r2, v_m1_r2),
            "M2_R2_minus_M3_R1_shared_fail": paired_bootstrap_ci_pp(shared_fail_ids, v_m2_r2, v_m3_r1),
            "M2_R2_minus_M3_R1_all_164": paired_bootstrap_ci_pp(all_ids, v_m2_r2, v_m3_r1),
        }

        # Zero-cost M1-S R1 (selective early-stop M1 on shared_fail_vis only, no error feedback)
        v_m1s_r1 = {
            tid: (v_m1_r1[tid] if tid in shared_fail_set else v_m0_r0[tid])
            for tid in all_ids
        }
        m1s_all = compute_scope_metrics(all_ids, v_m0_r0, v_m1s_r1, "M1", shared_fail_set)
        m1s_fail = compute_scope_metrics(shared_fail_ids, v_m0_r0, v_m1s_r1, "M1", shared_fail_set)
        m1s_cost = compute_cost_metrics(trace_by_method["M1"], m0_recs, m0_vis_cache, "M1", 1, shared_fail_set)
        model_report["m1_selective_r1_ablation"] = {
            "all_164": m1s_all,
            "shared_fail_vis": m1s_fail,
            "inc_cost_all_164": {
                "inc_calls": m1s_cost["inc_calls"],
                "inc_total_tokens": m1s_cost["inc_total_tokens"],
                "inc_api_latency_s": m1s_cost["inc_api_latency_s"],
            },
        }

        p_m2r2_m0 = paired_2x2(all_ids, v_m2_r2, v_m0_r0)
        p_m3r2_m0 = paired_2x2(all_ids, v_m3_r2, v_m0_r0)
        p_m1r2_m0 = paired_2x2(all_ids, v_m1_r2, v_m0_r0)
        p_m2r2_m1r2 = paired_2x2(all_ids, v_m2_r2, v_m1_r2)
        p_m2r2_m3r1_sf = paired_2x2(shared_fail_ids, v_m2_r2, v_m3_r1)
        p_m2r2_m3r1_all = paired_2x2(all_ids, v_m2_r2, v_m3_r1)
        p_m2r1_m1sr1_sf = paired_2x2(shared_fail_ids, v_m2_r1, v_m1s_r1)

        model_report["mcnemar_exact"] = {
            name: {
                "n": p["n"],
                "only_a": p["only_a"],
                "only_b": p["only_b"],
                "p_exact": exact_mcnemar_p(p["only_a"], p["only_b"]),
            }
            for name, p in (
                ("M2_R2_vs_M0_all_164", p_m2r2_m0),
                ("M3_R2_vs_M0_all_164", p_m3r2_m0),
                ("M1_R2_vs_M0_all_164", p_m1r2_m0),
                ("M2_R2_vs_M1_R2_all_164", p_m2r2_m1r2),
                ("M2_R2_vs_M3_R1_shared_fail", p_m2r2_m3r1_sf),
                ("M2_R2_vs_M3_R1_all_164", p_m2r2_m3r1_all),
                ("M2_R1_vs_M1S_R1_shared_fail", p_m2r1_m1sr1_sf),
            )
        }

        model_report["paired_comparisons"] = {
            "M1_R1_vs_M2_R1_shared_fail_orig": paired_2x2(shared_fail_ids, v_m1_r1, v_m2_r1),
            "M1S_R1_vs_M2_R1_shared_fail_orig": paired_2x2(shared_fail_ids, v_m1s_r1, v_m2_r1),
            "M2_R1_vs_M3_R1_shared_fail_orig": paired_2x2(shared_fail_ids, v_m2_r1, v_m3_r1),
            "M2_R2_vs_M3_R2_shared_fail_orig": paired_2x2(shared_fail_ids, v_m2_r2, v_m3_r2),
            "M2_R2_vs_M3_R1_equal_budget_shared_fail_orig": p_m2r2_m3r1_sf,
            "M2_R2_vs_M3_R1_equal_budget_shared_fail_plus": paired_2x2(
                shared_fail_ids, v_m2_r2, v_m3_r1, field="evalplus_plus_pass"
            ),
            "M2_R2_vs_M3_R1_all_164_orig": p_m2r2_m3r1_all,
        }

        report["models"][model] = model_report

    # Write CSV
    csv_path = ROOT / "results" / "summary_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Write JSON report
    rep_path = ROOT / "results" / "analysis_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Extract 4 real auditable case studies
    cases: list[dict[str, Any]] = []

    def build_case(case_type: str, model: str, tid: str, note: str) -> dict[str, Any]:
        safe_m = sanitize_model_name(model)
        m0_vis = json.loads((trace_dir / f"{safe_m}__M0_visible.json").read_text(encoding="utf-8"))
        t_m0 = extract_trace_bundle(load_trace_records(trace_dir / f"{safe_m}__M0.jsonl"), tid)
        t_m1 = extract_trace_bundle(load_trace_records(trace_dir / f"{safe_m}__M1.jsonl"), tid)
        t_m2 = extract_trace_bundle(load_trace_records(trace_dir / f"{safe_m}__M2.jsonl"), tid)
        t_m3 = extract_trace_bundle(load_trace_records(trace_dir / f"{safe_m}__M3.jsonl"), tid)
        return {
            "case_type": case_type,
            "model": model,
            "task_id": tid,
            "entry_point": task_map[tid]["entry_point"],
            "note": note,
            "m0_visible": m0_vis.get(tid),
            "verdicts": {
                f"{m}_R{r}": verdicts["models"][model][m][f"R{r}"][tid]
                for m, r in EVAL_POINTS
            },
            "traces": {"M0": t_m0, "M1": t_m1, "M2": t_m2, "M3": t_m3},
        }

    # Case 1: M3 R1 algorithmic win over M2 R2 (prefer non-SyntaxError pure logic win, e.g. laguna HumanEval/93)
    c1_done = False
    for model in sorted(models, key=lambda m: 0 if "laguna" in m else 1):
        eq = report["models"][model]["paired_comparisons"]["M2_R2_vs_M3_R1_equal_budget_shared_fail_orig"]
        for tid in eq["only_b_ids"]:
            m2_err = verdicts["models"][model]["M2"]["R2"][tid]["orig_error_type"]
            if m2_err != "SyntaxError":
                cases.append(build_case("M3_success_M2_fail", model, tid, "Equal-budget M3 R1 algorithmic win while M2 R2 repeats failure"))
                c1_done = True
                break
        if c1_done:
            break
    if not c1_done:
        for model in models:
            eq = report["models"][model]["paired_comparisons"]["M2_R2_vs_M3_R1_equal_budget_shared_fail_orig"]
            if eq["only_b_ids"]:
                tid = eq["only_b_ids"][0]
                cases.append(build_case("M3_success_M2_fail", model, tid, "Equal-budget M3 R1 succeeds while M2 R2 fails"))
                c1_done = True
                break
    if not c1_done:
        for model in models:
            p22 = report["models"][model]["paired_comparisons"]["M2_R2_vs_M3_R2_shared_fail_orig"]
            if p22["only_b_ids"]:
                cases.append(build_case("M3_success_M2_fail", model, p22["only_b_ids"][0], "M3 R2 succeeds while M2 R2 fails"))
                break

    # Case 2: M2 R2 succeeds while M3 R1/R2 fails
    for model in models:
        eq = report["models"][model]["paired_comparisons"]["M2_R2_vs_M3_R1_equal_budget_shared_fail_orig"]
        if eq["only_a_ids"]:
            tid = eq["only_a_ids"][0]
            cases.append(build_case("M2_R2_success_M3_fail", model, tid, "Equal-budget M2 R2 succeeds while M3 R1 fails"))
            break

    # Case 3: M1 blind self-refine regression (M0 passed, M1 R2 regressed)
    for model in ["poolside/laguna-xs-2.1", "nvidia/nemotron-3.5-bolt-e4b"]:
        reg_ids = report["models"][model]["points"]["M1_R2"]["scopes"]["all_164"]["regressed_ids"]
        if reg_ids:
            cases.append(build_case("M1_blind_regression", model, reg_ids[0], "M0 passed hidden tests, M1 blind self-refine broke it"))
            break

    # Case 4: Pseudo-fix (passes visible tests after repair, fails orig HumanEval or fails EvalPlus+)
    c4_added = False
    for model in models:
        for pt_k in ("M2_R2", "M3_R2"):
            pf_ids = report["models"][model]["points"][pt_k]["scopes"]["shared_fail_vis"]["pseudo_fix_ids"]
            if pf_ids:
                cases.append(build_case("pseudo_fix_or_plus_miss", model, pf_ids[0], f"Passed visible tests in {pt_k} but failed hidden HumanEval"))
                c4_added = True
                break
        if c4_added:
            break
    if not c4_added:
        for model in models:
            pt_v = verdicts["models"][model]["M2"]["R2"]
            fail_ids = m0_vis_summary["models"][model]["failed_vis_task_ids"]
            for tid in fail_ids:
                if pt_v[tid]["evalplus_base_pass"] and not pt_v[tid]["evalplus_plus_pass"]:
                    cases.append(build_case("evalplus_edge_miss", model, tid, "Passed visible and base tests after M2 R2 repair, but failed HumanEval+ extra tests"))
                    c4_added = True
                    break
            if c4_added:
                break

    case_path = ROOT / "results" / "case_studies.json"
    case_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean summary for verification
    for model in models:
        mr = report["models"][model]
        print(f"\n================ {model} (shared_fail_vis={mr['shared_fail_vis_count']}) ================")
        print("Orig vs EP-Base diffs:", mr["orig_vs_evalplus_base_diffs"])
        for pt_k, pdata in mr["points"].items():
            s_all = pdata["scopes"]["all_164"]
            s_fail = pdata["scopes"]["shared_fail_vis"]
            ca = pdata["cost_all_164"]
            cf = pdata["cost_shared_fail_vis"]
            print(
                f"  {pt_k:6s} | All164 Orig={s_all['orig_pass']:3d} ({s_all['orig_rate']*100:5.1f}%, {s_all['delta_orig_pp']:+5.2f}pp) "
                f"EP-B={s_all['ep_base_pass']:3d} EP-P={s_all['ep_plus_pass']:3d} "
                f"Fix/Reg={s_all['fixed']:2d}/{s_all['regressed']:2d} | "
                f"FailSub={s_fail['orig_pass']:2d}/{s_fail['n']:2d} Pseudo={s_fail['pseudo_fix_num']}/{s_fail['pseudo_fix_den']} | "
                f"IncCalls={ca['inc_calls']:3d} IncTok={ca['inc_total_tokens']:6d} (FailTok={cf['inc_total_tokens']:5d})"
            )
        for cmp_k, cmp_v in mr["paired_comparisons"].items():
            print(f"  [Paired] {cmp_k}: a={cmp_v['a_pass']}, b={cmp_v['b_pass']}, both={cmp_v['both_pass']}, only_a={cmp_v['only_a_ids']}, only_b={cmp_v['only_b_ids']}")
        print(f"  [FixedPoint M2] {mr['m2_fixed_point_trap']}")
        for ci_k, ci_v in mr["bootstrap_ci_pp"].items():
            print(f"  [BootCI 95%] {ci_k}: {ci_v['delta_pp']:+.2f} pp [{ci_v['ci_low_pp']:+.2f}, {ci_v['ci_high_pp']:+.2f}]")

    print("\nExtracted cases:")
    for c in cases:
        print(f"  - {c['case_type']} | {c['model']} | {c['task_id']} ({c['entry_point']}) | {c['note']}")


if __name__ == "__main__":
    main()
