"""Offline evaluation of frozen M0-M3 candidates on original HumanEval and EvalPlus (HumanEval+)."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import load_trace_records, sanitize_model_name
from src.dataset import load_jsonl_gz
from src.runner import DockerWSLRunner


EVAL_POINTS = [
    ("M0", 0),
    ("M1", 1),
    ("M1", 2),
    ("M2", 1),
    ("M2", 2),
    ("M3", 1),
    ("M3", 2),
]


def _wsl_env() -> dict[str, str]:
    env = os.environ.copy()
    env["WSL_UTF8"] = "1"
    return env


def extract_prompt_helper_defs(prompt: str, entry_point: str) -> list[tuple[str, str]]:
    """Extract top-level helper functions from prompt excluding the target entry_point."""
    try:
        tree = ast.parse(prompt)
    except SyntaxError:
        return []
    lines = prompt.splitlines()
    helpers: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name != entry_point:
            start = node.lineno - 1
            end = node.end_lineno if getattr(node, "end_lineno", None) else start + 1
            src = "\n".join(lines[start:end]).strip()
            if src:
                helpers.append((node.name, src))
    return helpers


def assemble_original_candidate(code: str, prompt: str, entry_point: str) -> str:
    """Prepend prompt-defined helper functions if missing, matching EvalPlus assembly."""
    if not code.strip():
        return code
    helpers = extract_prompt_helper_defs(prompt, entry_point)
    if not helpers:
        return code
    missing_src = [
        src
        for name, src in helpers
        if not re.search(rf"(?m)^\s*def\s+{re.escape(name)}\b", code)
    ]
    if not missing_src:
        return code
    return "\n\n".join(missing_src) + "\n\n" + code


def extract_point_candidates(
    trace_dir: Path, model: str, method: str, round_idx: int, task_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Extract frozen candidate record for each task_id at (model, method, round)."""
    safe_m = sanitize_model_name(model)
    trace_path = trace_dir / f"{safe_m}__{method}.jsonl"
    recs = load_trace_records(trace_path)
    valid_stages = {"generate"} if method == "M0" else ({"refine", "carry_forward"} if method == "M1" else {"fix", "carry_forward"})
    by_tid: dict[str, dict[str, Any]] = {}
    for rec in recs:
        if rec.get("api_error"):
            continue
        if int(rec["round"]) == round_idx and rec["stage"] in valid_stages:
            by_tid[rec["task_id"]] = rec
    missing = [tid for tid in task_ids if tid not in by_tid]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} tasks for ({model}, {method}, R{round_idx}): {missing[:5]}"
        )
    return by_tid


def run_evalplus_in_isolated_container(
    samples_dir: Path,
    evalplus_out_dir: Path,
    he_plus_gz: Path,
    sample_filenames: list[str],
) -> None:
    """Run official evalplus.evaluate offline inside isolated WSL2/Docker container."""
    evalplus_out_dir.mkdir(parents=True, exist_ok=True)
    # Use a WSL-native staging path (no /mnt/c mounted inside container)
    stage_root = "/tmp/evalplus_stage"
    wsl_samples_mnt = "/mnt/" + samples_dir.drive[0].lower() + samples_dir.as_posix()[2:]
    wsl_heplus_mnt = "/mnt/" + he_plus_gz.drive[0].lower() + he_plus_gz.as_posix()[2:]
    wsl_out_mnt = "/mnt/" + evalplus_out_dir.drive[0].lower() + evalplus_out_dir.as_posix()[2:]

    setup_cmd = (
        f"rm -rf {stage_root} && mkdir -p {stage_root}/data {stage_root}/work {stage_root}/cache && "
        f"cp '{wsl_heplus_mnt}' {stage_root}/data/HumanEvalPlus.jsonl.gz && "
        f"cp '{wsl_samples_mnt}'/*.jsonl {stage_root}/work/ && "
        f"chown -R 1000:1000 {stage_root}"
    )
    subprocess.run(
        ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "bash", "-lc", setup_cmd],
        check=True,
        env=_wsl_env(),
    )

    try:
        eval_lines = []
        for fn in sample_filenames:
            stem = Path(fn).stem
            expected_res = f"/work/{stem}_eval_results.json"
            eval_lines.append(
                f"echo '=== EVALPLUS {fn} ===' && "
                f"python -m evalplus.evaluate --dataset humaneval --samples /work/{fn} --parallel 4 && "
                f"test -f {expected_res}"
            )
        inner_script = " && ".join(eval_lines)
        docker_cmd = (
            f"docker run --rm --name evalplus_offline "
            f"--network=none --read-only --tmpfs /tmp:size=256m "
            f"--cap-drop=ALL --security-opt=no-new-privileges "
            f"--pids-limit=256 --memory=2g --cpus=4 "
            f"-e HUMANEVAL_OVERRIDE_PATH=/evaldata/HumanEvalPlus.jsonl.gz "
            f"-v {stage_root}/data:/evaldata:ro "
            f"-v {stage_root}/work:/work "
            f"-v {stage_root}/cache:/home/sandbox/.cache/evalplus "
            f"code-agent-sandbox:v1 bash -lc \"{inner_script}\""
        )
        subprocess.run(
            ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "bash", "-lc", docker_cmd],
            check=True,
            env=_wsl_env(),
        )
        copy_cmd = f"cp {stage_root}/work/*_eval_results.json '{wsl_out_mnt}'/"
        subprocess.run(
            ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "bash", "-lc", copy_cmd],
            check=True,
            env=_wsl_env(),
        )
    finally:
        subprocess.run(
            ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "rm", "-rf", stage_root],
            capture_output=True,
            env=_wsl_env(),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline HumanEval and EvalPlus evaluation.")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--run-id", default="main_v1")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    models: list[str] = cfg["models"]
    tasks = load_jsonl_gz(ROOT / cfg["data_dir"] / "HumanEval.jsonl.gz")
    task_map = {t["task_id"]: t for t in tasks}
    task_ids = [t["task_id"] for t in tasks]

    trace_dir = ROOT / cfg["results_dir"] / "traces" / args.run_id
    eval_dir = ROOT / cfg["results_dir"] / "evaluation"
    samples_dir = eval_dir / "samples"
    evalplus_dir = eval_dir / "evalplus"
    eval_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all 14 evaluation points and deduplicate unique (task_id, sha256)
    candidates_by_point: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    unique_pairs: dict[tuple[str, str], str] = {}
    sample_filenames: list[str] = []

    for model in models:
        safe_m = sanitize_model_name(model)
        for method, rnd in EVAL_POINTS:
            by_tid = extract_point_candidates(trace_dir, model, method, rnd, task_ids)
            candidates_by_point[(model, method, rnd)] = by_tid

            sample_fn = f"{safe_m}__{method}__R{rnd}.jsonl"
            sample_filenames.append(sample_fn)
            with (samples_dir / sample_fn).open("w", encoding="utf-8") as fh:
                for tid in task_ids:
                    rec = by_tid[tid]
                    code = rec["extracted_code"] or ""
                    sha = rec["candidate_sha256"]
                    unique_pairs[(tid, sha)] = code
                    fh.write(json.dumps({"task_id": tid, "solution": code}, ensure_ascii=False) + "\n")

    print(f"Collected {len(sample_filenames)} evaluation points, {len(unique_pairs)} unique (task_id, sha256) pairs.")

    # 2. Original HumanEval hidden test evaluation inside DockerWSLRunner
    orig_cache_path = eval_dir / "orig_humaneval_cache.json"
    orig_cache: dict[str, dict[str, Any]] = (
        json.loads(orig_cache_path.read_text(encoding="utf-8"))
        if orig_cache_path.exists()
        else {}
    )
    runner = DockerWSLRunner()
    helper_task_ids = {
        tid for tid, t in task_map.items() if extract_prompt_helper_defs(t["prompt"], t["entry_point"])
    }
    if helper_task_ids:
        evicted = [
            k for k in list(orig_cache.keys())
            if k.split("::", 1)[0] in helper_task_ids and orig_cache[k].get("assembly_mode") != "prompt_helpers"
        ]
        for k in evicted:
            del orig_cache[k]
        if evicted:
            print(f"Re-evaluating {len(evicted)} helper-task cache entries with unified assembly ({sorted(helper_task_ids)})...")

    pending = [(tid, sha, code) for (tid, sha), code in sorted(unique_pairs.items()) if f"{tid}::{sha}" not in orig_cache]
    print(f"Original HumanEval pending evaluations: {len(pending)} (cached: {len(orig_cache)})")

    for idx, (tid, sha, code) in enumerate(pending, 1):
        key = f"{tid}::{sha}"
        task = task_map[tid]
        assembled = assemble_original_candidate(code, task["prompt"], task["entry_point"])
        res = runner.run_hidden_tests(
            assembled, task["entry_point"], task["test"], timeout_s=float(cfg["exec_timeout_s"])
        )
        orig_cache[key] = {
            "task_id": tid,
            "candidate_sha256": sha,
            "passed": res.passed,
            "error_type": res.error_type,
            "elapsed_s": res.elapsed_s,
            "assembly_mode": "prompt_helpers" if tid in helper_task_ids else "direct",
        }
        if idx % 25 == 0 or idx == len(pending):
            orig_cache_path.write_text(json.dumps(orig_cache, indent=2), encoding="utf-8")
            print(f"[Orig-HumanEval] {idx}/{len(pending)}", flush=True)

    if pending or not orig_cache_path.exists():
        orig_cache_path.write_text(json.dumps(orig_cache, indent=2), encoding="utf-8")

    # 3. Official EvalPlus evaluation inside isolated container
    he_plus_gz = ROOT / cfg["data_dir"] / "HumanEvalPlus.jsonl.gz"
    missing_ep = [
        fn for fn in sample_filenames
        if not (evalplus_dir / f"{Path(fn).stem}_eval_results.json").exists()
    ]
    if missing_ep:
        run_evalplus_in_isolated_container(samples_dir, evalplus_dir, he_plus_gz, missing_ep)
    else:
        print("All 14 EvalPlus result files already exist; reusing cached files.")

    # 4. Merge all verdicts into offline_verdicts.json
    verdicts: dict[str, Any] = {"run_id": args.run_id, "models": {}}
    m0_vis_summary = json.loads((trace_dir / "m0_visible_summary.json").read_text(encoding="utf-8"))

    print("\n=== Phase 2C Offline Evaluation Summary ===")
    print(f"{'Model':32s} {'Method':4s} {'R':2s} {'Orig':>6s} {'EP-Base':>8s} {'EP-Plus':>8s}")
    for model in models:
        safe_m = sanitize_model_name(model)
        verdicts["models"][model] = {}
        for method, rnd in EVAL_POINTS:
            by_tid = candidates_by_point[(model, method, rnd)]
            ep_path = evalplus_dir / f"{safe_m}__{method}__R{rnd}_eval_results.json"
            ep_data = json.loads(ep_path.read_text(encoding="utf-8"))["eval"]

            task_verdicts: dict[str, Any] = {}
            orig_cnt = 0
            ep_base_cnt = 0
            ep_plus_cnt = 0

            for tid in task_ids:
                rec = by_tid[tid]
                sha = rec["candidate_sha256"]
                orig_entry = orig_cache[f"{tid}::{sha}"]
                ep_entry = ep_data[tid][0]
                base_pass = ep_entry["base_status"] == "pass"
                plus_pass = base_pass and (ep_entry["plus_status"] == "pass")
                orig_pass = bool(orig_entry["passed"])

                orig_cnt += int(orig_pass)
                ep_base_cnt += int(base_pass)
                ep_plus_cnt += int(plus_pass)

                task_verdicts[tid] = {
                    "candidate_sha256": sha,
                    "orig_humaneval_pass": orig_pass,
                    "orig_error_type": orig_entry["error_type"],
                    "evalplus_base_pass": base_pass,
                    "evalplus_plus_pass": plus_pass,
                    "evalplus_base_status": ep_entry["base_status"],
                    "evalplus_plus_status": ep_entry["plus_status"],
                    "visible_status": rec.get("visible_status", ""),
                    "stop_reason": rec.get("stop_reason", ""),
                }

            verdicts["models"][model].setdefault(method, {})[f"R{rnd}"] = task_verdicts
            print(
                f"{model:32s} {method:4s} R{rnd} {orig_cnt:3d}/164 "
                f"{ep_base_cnt:4d}/164 {ep_plus_cnt:4d}/164"
            )

        # Print shared failing subset preview for M2 R2 vs M3 R1
        fail_ids = m0_vis_summary["models"][model]["failed_vis_task_ids"]
        m2_r2 = verdicts["models"][model]["M2"]["R2"]
        m3_r1 = verdicts["models"][model]["M3"]["R1"]
        m2_r2_pass = sum(1 for tid in fail_ids if m2_r2[tid]["orig_humaneval_pass"])
        m3_r1_pass = sum(1 for tid in fail_ids if m3_r1[tid]["orig_humaneval_pass"])
        print(
            f"  [Equal-Budget Preview | {model}] shared_fail_vis={len(fail_ids)} -> "
            f"M2 R2={m2_r2_pass}/{len(fail_ids)}, M3 R1={m3_r1_pass}/{len(fail_ids)}"
        )

    out_path = eval_dir / "offline_verdicts.json"
    out_path.write_text(json.dumps(verdicts, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved merged verdicts to {out_path}")


if __name__ == "__main__":
    main()
