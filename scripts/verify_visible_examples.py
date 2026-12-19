"""Verify statically extracted visible examples against official canonical solutions inside DockerWSLRunner."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import load_jsonl_gz
from src.runner import DockerWSLRunner


def build_canonical_program(task: dict[str, Any]) -> str:
    """Combine HumanEval prompt and canonical_solution into an executable program."""
    prompt = task["prompt"]
    sol = task["canonical_solution"]
    if not prompt.endswith("\n"):
        prompt += "\n"
    return prompt + sol


def main() -> None:
    tasks = load_jsonl_gz(ROOT / "data" / "HumanEval.jsonl.gz")
    static_path = ROOT / "results" / "manifests" / "visible_examples_static.json"
    static_manifest = json.loads(static_path.read_text(encoding="utf-8"))

    runner = DockerWSLRunner()
    verified_tasks: dict[str, Any] = {}
    excluded: list[dict[str, Any]] = []
    no_vis_ids: list[str] = []
    n_vis_verified = 0
    total_verified = 0

    for idx, task in enumerate(tasks, 1):
        tid = task["task_id"]
        ep = task["entry_point"]
        st_entry = static_manifest["tasks"][tid]
        examples = st_entry["examples"]
        if not examples:
            no_vis_ids.append(tid)
            verified_tasks[tid] = {
                "task_id": tid,
                "entry_point": ep,
                "num_examples": 0,
                "examples": [],
                "excluded": [],
            }
            continue

        canon_code = build_canonical_program(task)
        batch_res = runner.run_visible_tests(canon_code, ep, examples, timeout_s=3.0)
        if batch_res.passed:
            kept = examples
            task_excluded: list[dict[str, Any]] = []
        else:
            kept = []
            task_excluded = []
            for ex in examples:
                single_res = runner.run_visible_tests(canon_code, ep, [ex], timeout_s=3.0)
                if single_res.passed:
                    kept.append(ex)
                else:
                    reason = (
                        "canonical_mismatch"
                        if single_res.error_type == "AssertionError"
                        else f"canonical_error:{single_res.error_type}"
                    )
                    item = {
                        "task_id": tid,
                        "call": ex["call"],
                        "expected_repr": ex["expected_repr"],
                        "reason": reason,
                        "detail": single_res.feedback_summary,
                    }
                    task_excluded.append(item)
                    excluded.append(item)

        if kept:
            n_vis_verified += 1
        else:
            no_vis_ids.append(tid)
        total_verified += len(kept)

        verified_tasks[tid] = {
            "task_id": tid,
            "entry_point": ep,
            "num_examples": len(kept),
            "examples": kept,
            "excluded": task_excluded,
        }
        if idx % 20 == 0 or task_excluded:
            print(
                f"[{idx}/{len(tasks)}] {tid}: kept={len(kept)}/{len(examples)}"
                + (f" excluded={len(task_excluded)}" if task_excluded else ""),
                flush=True,
            )

    out = {
        "total_tasks": len(tasks),
        "n_vis_verified": n_vis_verified,
        "coverage_ratio": round(n_vis_verified / len(tasks), 4) if tasks else 0.0,
        "total_examples": total_verified,
        "num_excluded": len(excluded),
        "excluded_examples": excluded,
        "no_visible_task_ids": no_vis_ids,
        "tasks": verified_tasks,
    }
    out_path = ROOT / "results" / "manifests" / "visible_examples_verified.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Verified visible coverage: {n_vis_verified}/{len(tasks)} "
        f"({out['coverage_ratio']*100:.1f}%), total_examples={total_verified}, excluded={len(excluded)}"
    )


if __name__ == "__main__":
    main()
