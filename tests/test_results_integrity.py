"""Automated integrity and audit checks over frozen experiment artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import load_trace_records, sanitize_model_name

MODELS = ["nvidia/nemotron-3.5-bolt-e4b", "poolside/laguna-xs-2.1"]
METHODS = ["M0", "M1", "M2", "M3"]


def test_trace_completeness_and_zero_api_errors() -> None:
    trace_dir = ROOT / "results" / "traces" / "main_v1"
    for model in MODELS:
        safe_m = sanitize_model_name(model)
        m0_recs = load_trace_records(trace_dir / f"{safe_m}__M0.jsonl")
        assert len(m0_recs) == 164
        m0_shas = {r["task_id"]: r["candidate_sha256"] for r in m0_recs}

        for method in METHODS:
            recs = load_trace_records(trace_dir / f"{safe_m}__{method}.jsonl")
            assert {r["task_id"] for r in recs} == set(m0_shas.keys())
            assert all(not r.get("api_error") for r in recs)

            for r in recs:
                if r["stage"] == "carry_forward":
                    assert int(r["prompt_tokens"]) == 0
                    assert int(r["completion_tokens"]) == 0
                    assert float(r["latency_s"]) == 0.0

            # Early-stopped M2/M3 tasks at R1 carry_forward must preserve exact M0 sha256
            if method in ("M2", "M3"):
                for r in recs:
                    if int(r["round"]) == 1 and r["stage"] == "carry_forward":
                        assert r["candidate_sha256"] == m0_shas[r["task_id"]]


def test_analysis_conservation_laws() -> None:
    report = json.loads((ROOT / "results" / "analysis_report.json").read_text(encoding="utf-8"))
    for model in MODELS:
        mr = report["models"][model]
        for pt_k, pdata in mr["points"].items():
            for scope_name, sc in pdata["scopes"].items():
                assert sc["stay_pass"] + sc["fixed"] + sc["regressed"] + sc["stay_fail"] == sc["n"], (
                    f"State sum mismatch in {model} {pt_k} {scope_name}"
                )
                assert sc["fixed"] - sc["regressed"] == sc["orig_pass"] - sc["c0_orig"], (
                    f"Net fix mismatch in {model} {pt_k} {scope_name}"
                )
        assert "M2_R2_minus_M0_all_164" in mr["bootstrap_ci_pp"]
        assert "r2_exact_repeat_count" in mr["m2_fixed_point_trap"]


def test_sandbox_selftest_and_no_secret_leaks() -> None:
    selftest = json.loads((ROOT / "results" / "manifests" / "sandbox_selftest.json").read_text(encoding="utf-8"))
    assert selftest["all_passed"] is True
    assert len(selftest["checks"]) == 5

    p1, p2 = "".join(["nv", "api", "-"]), "".join(["tk", "-", "Jo0"])
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in p.parts for part in (".venv", ".pytest_cache", "__pycache__", "data", "tmp")) or p.name == ".env":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert p1 not in txt, f"Found NVIDIA API key pattern in {p}"
        assert p2 not in txt, f"Found API key pattern in {p}"
