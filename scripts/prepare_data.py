"""Download, verify, and statically parse HumanEval & HumanEval+ datasets."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import build_visible_manifest, load_jsonl_gz

HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
HUMANEVAL_PLUS_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using existing file: {dest}")
        return
    print(f"Downloading {url} -> {dest} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    print(f"Downloaded {dest.stat().st_size} bytes.")


def main() -> None:
    data_dir = ROOT / "data"
    manifests_dir = ROOT / "results" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    he_path = data_dir / "HumanEval.jsonl.gz"
    hep_path = data_dir / "HumanEvalPlus.jsonl.gz"

    download_if_missing(HUMANEVAL_URL, he_path)
    download_if_missing(HUMANEVAL_PLUS_URL, hep_path)

    he_tasks = load_jsonl_gz(he_path)
    hep_tasks = load_jsonl_gz(hep_path)

    he_ids = [t["task_id"] for t in he_tasks]
    hep_ids = [t["task_id"] for t in hep_tasks]
    assert len(he_tasks) == 164, f"Expected 164 HumanEval tasks, got {len(he_tasks)}"
    assert len(set(he_ids)) == 164, "Duplicate task_ids in HumanEval"
    assert len(hep_tasks) == 164, f"Expected 164 HumanEvalPlus tasks, got {len(hep_tasks)}"
    assert set(he_ids) == set(hep_ids), "task_id mismatch between HumanEval and HumanEvalPlus"

    hep_by_id = {t["task_id"]: t for t in hep_tasks}
    ep_mismatches = [
        t["task_id"]
        for t in he_tasks
        if t["entry_point"] != hep_by_id[t["task_id"]]["entry_point"]
    ]
    assert not ep_mismatches, f"entry_point mismatch: {ep_mismatches}"

    data_manifest = {
        "humaneval": {
            "url": HUMANEVAL_URL,
            "path": str(he_path.relative_to(ROOT)),
            "sha256": sha256_file(he_path),
            "num_tasks": len(he_tasks),
        },
        "humaneval_plus": {
            "url": HUMANEVAL_PLUS_URL,
            "path": str(hep_path.relative_to(ROOT)),
            "sha256": sha256_file(hep_path),
            "num_tasks": len(hep_tasks),
        },
        "alignment_ok": True,
        "entry_point_mismatches": ep_mismatches,
    }
    (manifests_dir / "data_manifest.json").write_text(
        json.dumps(data_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    vis_manifest = build_visible_manifest(he_tasks)
    (manifests_dir / "visible_examples_static.json").write_text(
        json.dumps(vis_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Verified 164 aligned tasks. Static visible coverage: "
        f"{vis_manifest['n_vis']}/{vis_manifest['total_tasks']} "
        f"({vis_manifest['coverage_ratio']*100:.1f}%), "
        f"total_examples={vis_manifest['total_examples']}"
    )
    print(f"Format counts: {vis_manifest['format_counts']}")
    print(f"Skip reasons: {vis_manifest['skip_reasons']}")
    print(f"No-visible tasks ({len(vis_manifest['no_visible_task_ids'])}): {vis_manifest['no_visible_task_ids']}")


if __name__ == "__main__":
    main()
