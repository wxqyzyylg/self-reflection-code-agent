"""CLI entry point to run M0-M3 experiments with resumable JSONL logging."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import (
    load_trace_records,
    run_iterative_method_for_model,
    run_m0_for_model,
    sanitize_model_name,
)
from src.dataset import load_jsonl_gz
from src.llm_client import NVIDIANIMClient, load_dotenv
from src.prompts import PROMPT_VERSION
from src.runner import BaseRunner, DockerWSLRunner, ExecutionResult, LocalSubprocessRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Self-Reflection Code Agent experiments.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=["M0"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument("--run-id", default="main_v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--runner",
        choices=["none", "docker_wsl", "local_unsafe"],
        default="none",
        help="Execution sandbox for M2/M3 (Phase 1 M0 requires none).",
    )
    return parser.parse_args()


def load_or_compute_m0_visible(
    cache_path: Path,
    runner: BaseRunner,
    tasks: list[dict[str, Any]],
    vis_manifest: dict[str, Any],
    m0_records: dict[str, dict[str, Any]],
    timeout_s: float,
) -> dict[str, ExecutionResult]:
    """Compute or load cached M0 visible test results so M2 and M3 share identical baselines."""
    raw_cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    updated = False
    results: dict[str, ExecutionResult] = {}
    for idx, task in enumerate(tasks, 1):
        tid = task["task_id"]
        ep = task["entry_point"]
        vis_examples = vis_manifest["tasks"].get(tid, {}).get("examples", [])
        if not vis_examples:
            continue

        m0_sha = m0_records[tid]["candidate_sha256"]
        cached = raw_cache.get(tid)
        if cached and cached.get("candidate_sha256") == m0_sha:
            results[tid] = ExecutionResult(
                passed=bool(cached["passed"]),
                error_type=str(cached["error_type"]),
                feedback_summary=str(cached["feedback_summary"]),
                elapsed_s=float(cached["elapsed_s"]),
                num_total=int(cached["num_total"]),
                num_passed=int(cached["num_passed"]),
            )
            continue

        res = runner.run_visible_tests(
            m0_records[tid]["extracted_code"], ep, vis_examples, timeout_s=timeout_s
        )
        results[tid] = res
        raw_cache[tid] = {
            "task_id": tid,
            "candidate_sha256": m0_sha,
            "passed": res.passed,
            "error_type": res.error_type,
            "feedback_summary": res.feedback_summary,
            "elapsed_s": res.elapsed_s,
            "num_total": res.num_total,
            "num_passed": res.num_passed,
        }
        updated = True
        if idx % 20 == 0 or not res.passed:
            print(
                f"[M0-visible] {idx}/{len(tasks)} {tid} | passed={res.passed} ({res.num_passed}/{res.num_total}) {res.error_type}",
                flush=True,
            )

    if updated or not cache_path.exists():
        cache_path.write_text(json.dumps(raw_cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def main() -> None:
    args = parse_args()
    load_dotenv(ROOT / ".env")
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))

    models = args.models or cfg["models"]
    methods = args.methods
    max_rounds = args.max_rounds if args.max_rounds is not None else int(cfg["max_rounds"])

    if any(m in ("M2", "M3") for m in methods) and args.runner == "none":
        raise SystemExit("Methods M2/M3 require --runner docker_wsl.")

    runner: BaseRunner | None = None
    if args.runner == "docker_wsl":
        runner = DockerWSLRunner()
    elif args.runner == "local_unsafe":
        runner = LocalSubprocessRunner(allow_local_unsafe=False)

    tasks = load_jsonl_gz(ROOT / cfg["data_dir"] / "HumanEval.jsonl.gz")
    if args.task_ids is not None:
        wanted = set(args.task_ids)
        tasks = [t for t in tasks if t["task_id"] in wanted]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    verified_vis_path = ROOT / cfg["results_dir"] / "manifests" / "visible_examples_verified.json"
    static_vis_path = ROOT / cfg["results_dir"] / "manifests" / "visible_examples_static.json"
    if verified_vis_path.exists():
        vis_manifest = json.loads(verified_vis_path.read_text(encoding="utf-8"))
        vis_source = "verified"
    elif static_vis_path.exists():
        vis_manifest = json.loads(static_vis_path.read_text(encoding="utf-8"))
        vis_source = "static_fallback"
    else:
        vis_manifest = {"tasks": {}}
        vis_source = "none"

    client = NVIDIANIMClient(
        api_base_url=cfg["api_base_url"],
        request_timeout_s=int(cfg["request_timeout_s"]),
        request_spacing_s=float(cfg["request_spacing_s"]),
        max_retries=int(cfg["max_retries"]),
    )

    trace_dir = ROOT / cfg["results_dir"] / "traces" / args.run_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    run_manifest_path = trace_dir / "run_manifest.json"
    existing_methods: list[str] = []
    if run_manifest_path.exists() and args.resume:
        old_m = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        existing_methods = list(old_m.get("methods", []))
    merged_methods = list(dict.fromkeys(existing_methods + list(methods)))

    run_manifest = {
        "run_id": args.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "api_base_url": cfg["api_base_url"],
        "models": models,
        "methods": merged_methods,
        "limit": args.limit,
        "max_rounds": max_rounds,
        "temperature": cfg["temperature"],
        "seed_requested": cfg["seed"],
        "max_tokens_code": cfg["max_tokens_code"],
        "max_tokens_reflect": cfg["max_tokens_reflect"],
        "prompt_version": PROMPT_VERSION,
        "visible_manifest_source": vis_source,
        "runner": args.runner,
        "seed_supported_by_model": {},
    }

    for model in models:
        safe_m = sanitize_model_name(model)
        m0_trace = trace_dir / f"{safe_m}__M0.jsonl"
        if "M0" in methods:
            recs = run_m0_for_model(
                client=client,
                tasks=tasks,
                model=model,
                run_id=args.run_id,
                trace_path=m0_trace,
                temperature=float(cfg["temperature"]),
                max_tokens_code=int(cfg["max_tokens_code"]),
                seed=cfg.get("seed"),
                resume=args.resume,
            )
            seed_flags = [r.get("seed_accepted", True) for r in recs]
            run_manifest["seed_supported_by_model"][model] = all(seed_flags) if seed_flags else None

        m0_records = {r["task_id"]: r for r in load_trace_records(m0_trace)}
        m0_vis_cache: dict[str, ExecutionResult] | None = None
        if any(m in ("M2", "M3") for m in methods):
            assert runner is not None
            cache_path = trace_dir / f"{safe_m}__M0_visible.json"
            m0_vis_cache = load_or_compute_m0_visible(
                cache_path=cache_path,
                runner=runner,
                tasks=tasks,
                vis_manifest=vis_manifest,
                m0_records=m0_records,
                timeout_s=float(cfg["exec_timeout_s"]),
            )

        for method in methods:
            if method == "M0":
                continue
            if len(m0_records) < len(tasks):
                raise SystemExit(
                    f"Missing M0 records for {model}: expected {len(tasks)}, found {len(m0_records)}."
                )
            m_trace = trace_dir / f"{safe_m}__{method}.jsonl"
            run_iterative_method_for_model(
                client=client,
                runner=runner,
                tasks=tasks,
                visible_manifest=vis_manifest,
                m0_records=m0_records,
                model=model,
                method=method,
                run_id=args.run_id,
                trace_path=m_trace,
                max_rounds=max_rounds,
                temperature=float(cfg["temperature"]),
                max_tokens_code=int(cfg["max_tokens_code"]),
                max_tokens_reflect=int(cfg["max_tokens_reflect"]),
                seed=cfg.get("seed"),
                feedback_max_chars=int(cfg["feedback_max_chars"]),
                exec_timeout_s=float(cfg["exec_timeout_s"]),
                resume=args.resume,
                m0_visible_cache=m0_vis_cache,
            )

    run_manifest_path.write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved run manifest to {run_manifest_path}")


if __name__ == "__main__":
    main()
