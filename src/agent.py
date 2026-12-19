"""Multi-round M0-M3 agent orchestration, JSONL logging, and resumability."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.code_extractor import ExtractedCode, extract_candidate_code
from src.llm_client import LLMResponse, NVIDIANIMClient
from src.prompts import (
    PROMPT_VERSION,
    build_m0_messages,
    build_m1_messages,
    build_m2_messages,
    build_m3_fix_messages,
    build_m3_reflect_messages,
)
from src.runner import BaseRunner, ExecutionResult


def sanitize_model_name(model: str) -> str:
    """Convert model ID into a safe filename token."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def truncate_feedback(text: str, max_chars: int = 800) -> str:
    """Truncate execution feedback to bounded character length."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 15].rstrip() + "\n...[truncated]"


@dataclass
class TraceRecord:
    """Single LLM call or carry-forward trace entry stored as JSONL."""

    run_id: str
    model: str
    task_id: str
    method: str
    round: int
    stage: str
    prompt_version: str
    raw_output: str
    extracted_code: str
    syntax_ok: bool
    has_entry_point: bool
    candidate_sha256: str
    visible_status: str
    stop_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    finish_reason: str
    error_type: str
    api_error: str
    seed_accepted: bool
    visible_feedback: str = ""
    visible_elapsed_s: float = 0.0


def load_trace_records(trace_path: Path) -> list[dict[str, Any]]:
    """Load existing JSONL trace records if present."""
    if not trace_path.exists():
        return []
    records: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_completed_keys(records: list[dict[str, Any]]) -> set[tuple[str, str, str, int, str]]:
    """Build deduplication keys for successful (non-API-error) trace records."""
    keys: set[tuple[str, str, str, int, str]] = set()
    for rec in records:
        if rec.get("api_error"):
            continue
        keys.add(
            (
                rec["model"],
                rec["task_id"],
                rec["method"],
                int(rec["round"]),
                rec["stage"],
            )
        )
    return keys


def _index_completed_records(
    records: list[dict[str, Any]],
) -> dict[tuple[str, str, str, int, str], dict[str, Any]]:
    """Index successful trace records by (model, task_id, method, round, stage)."""
    indexed: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for rec in records:
        if rec.get("api_error"):
            continue
        key = (
            rec["model"],
            rec["task_id"],
            rec["method"],
            int(rec["round"]),
            rec["stage"],
        )
        indexed[key] = rec
    return indexed


def append_trace_record(trace_path: Path, record: TraceRecord) -> None:
    """Append one trace record immediately to JSONL for crash-safe resumability."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def _make_record_from_llm(
    run_id: str,
    model: str,
    task_id: str,
    method: str,
    round_idx: int,
    stage: str,
    resp: LLMResponse,
    extracted: ExtractedCode | None,
    visible_status: str,
    stop_reason: str,
    error_type: str,
    visible_feedback: str = "",
    visible_elapsed_s: float = 0.0,
) -> TraceRecord:
    return TraceRecord(
        run_id=run_id,
        model=model,
        task_id=task_id,
        method=method,
        round=round_idx,
        stage=stage,
        prompt_version=PROMPT_VERSION,
        raw_output=resp.content,
        extracted_code=extracted.code if extracted else "",
        syntax_ok=extracted.syntax_ok if extracted else False,
        has_entry_point=extracted.has_entry_point if extracted else False,
        candidate_sha256=extracted.sha256 if extracted else "",
        visible_status=visible_status,
        stop_reason=stop_reason,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        reasoning_tokens=resp.reasoning_tokens,
        latency_s=resp.latency_s,
        finish_reason=resp.finish_reason,
        error_type=error_type,
        api_error=resp.api_error,
        seed_accepted=resp.seed_accepted,
        visible_feedback=visible_feedback,
        visible_elapsed_s=visible_elapsed_s,
    )


def run_m0_for_model(
    client: NVIDIANIMClient,
    tasks: list[dict[str, Any]],
    model: str,
    run_id: str,
    trace_path: Path,
    temperature: float = 0.0,
    max_tokens_code: int = 512,
    seed: int | None = 42,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Run pure API M0 initial generation for all provided tasks (zero code execution)."""
    existing = load_trace_records(trace_path) if resume else []
    done_keys = build_completed_keys(existing) if resume else set()
    if not resume and trace_path.exists():
        trace_path.unlink()

    for idx, task in enumerate(tasks, 1):
        tid = task["task_id"]
        ep = task["entry_point"]
        key = (model, tid, "M0", 0, "generate")
        if key in done_keys:
            continue

        messages = build_m0_messages(task["prompt"])
        resp = client.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens_code,
            seed=seed,
        )
        extracted = extract_candidate_code(resp.content, task["prompt"], ep)
        err_type = ""
        if resp.api_error:
            err_type = "api_error"
        elif not extracted.syntax_ok:
            err_type = "syntax_error"
        elif not extracted.has_entry_point:
            err_type = "missing_entry_point"

        rec = _make_record_from_llm(
            run_id=run_id,
            model=model,
            task_id=tid,
            method="M0",
            round_idx=0,
            stage="generate",
            resp=resp,
            extracted=extracted,
            visible_status="not_evaluated_in_m0",
            stop_reason="m0_complete",
            error_type=err_type,
        )
        append_trace_record(trace_path, rec)
        print(
            f"[{model}] M0 {idx}/{len(tasks)} {tid} | "
            f"syn={extracted.syntax_ok} ep={extracted.has_entry_point} "
            f"fin={resp.finish_reason} pt={resp.prompt_tokens} ct={resp.completion_tokens} "
            f"t={resp.latency_s:.2f}s" + (f" ERR={resp.api_error}" if resp.api_error else ""),
            flush=True,
        )

    return load_trace_records(trace_path)


def run_iterative_method_for_model(
    client: NVIDIANIMClient,
    runner: BaseRunner | None,
    tasks: list[dict[str, Any]],
    visible_manifest: dict[str, Any],
    m0_records: dict[str, dict[str, Any]],
    model: str,
    method: str,
    run_id: str,
    trace_path: Path,
    max_rounds: int = 2,
    temperature: float = 0.0,
    max_tokens_code: int = 512,
    max_tokens_reflect: int = 256,
    seed: int | None = 42,
    feedback_max_chars: int = 800,
    exec_timeout_s: float = 3.0,
    resume: bool = True,
    m0_visible_cache: dict[str, ExecutionResult] | None = None,
) -> list[dict[str, Any]]:
    """Run M1, M2, or M3 starting from frozen M0 candidates with crash-safe state resume."""
    if method in ("M2", "M3") and runner is None:
        raise RuntimeError(f"Method {method} requires an isolated execution runner.")

    existing = load_trace_records(trace_path) if resume else []
    if not resume and trace_path.exists():
        trace_path.unlink()
    completed = _index_completed_records(existing) if resume else {}

    for idx, task in enumerate(tasks, 1):
        tid = task["task_id"]
        ep = task["entry_point"]
        m0 = m0_records[tid]
        current_code = m0["extracted_code"]
        current_sha = m0["candidate_sha256"]
        current_syntax_ok = bool(m0.get("syntax_ok", False))
        current_has_ep = bool(m0.get("has_entry_point", False))
        vis_examples = visible_manifest["tasks"].get(tid, {}).get("examples", [])

        if method == "M1":
            stopped = False
            for r in range(1, max_rounds + 1):
                existing_rec = completed.get((model, tid, method, r, "refine")) or completed.get(
                    (model, tid, method, r, "carry_forward")
                )
                if existing_rec is not None:
                    current_code = existing_rec["extracted_code"]
                    current_sha = existing_rec["candidate_sha256"]
                    current_syntax_ok = bool(existing_rec["syntax_ok"])
                    current_has_ep = bool(existing_rec["has_entry_point"])
                    if existing_rec.get("stop_reason") in ("no_change", "no_change_early_stop"):
                        stopped = True
                    continue

                if stopped:
                    rec = TraceRecord(
                        run_id=run_id,
                        model=model,
                        task_id=tid,
                        method=method,
                        round=r,
                        stage="carry_forward",
                        prompt_version=PROMPT_VERSION,
                        raw_output="",
                        extracted_code=current_code,
                        syntax_ok=current_syntax_ok,
                        has_entry_point=current_has_ep,
                        candidate_sha256=current_sha,
                        visible_status="not_used",
                        stop_reason="no_change_early_stop",
                        prompt_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                        latency_s=0.0,
                        finish_reason="carry_forward",
                        error_type="",
                        api_error="",
                        seed_accepted=True,
                    )
                    append_trace_record(trace_path, rec)
                    continue

                resp = client.chat(
                    model=model,
                    messages=build_m1_messages(task["prompt"], current_code),
                    temperature=temperature,
                    max_tokens=max_tokens_code,
                    seed=seed,
                )
                if resp.api_error:
                    err_rec = _make_record_from_llm(
                        run_id=run_id,
                        model=model,
                        task_id=tid,
                        method=method,
                        round_idx=r,
                        stage="refine",
                        resp=resp,
                        extracted=None,
                        visible_status="not_used",
                        stop_reason="api_error",
                        error_type="api_error",
                    )
                    append_trace_record(trace_path, err_rec)
                    print(f"[{model}] {method} R{r} {idx}/{len(tasks)} {tid} | API_ERR={resp.api_error}", flush=True)
                    break

                if resp.content.strip().upper().startswith("NO_CHANGE"):
                    stopped = True
                    rec = TraceRecord(
                        run_id=run_id,
                        model=model,
                        task_id=tid,
                        method=method,
                        round=r,
                        stage="refine",
                        prompt_version=PROMPT_VERSION,
                        raw_output=resp.content,
                        extracted_code=current_code,
                        syntax_ok=current_syntax_ok,
                        has_entry_point=current_has_ep,
                        candidate_sha256=current_sha,
                        visible_status="not_used",
                        stop_reason="no_change",
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        reasoning_tokens=resp.reasoning_tokens,
                        latency_s=resp.latency_s,
                        finish_reason=resp.finish_reason,
                        error_type="",
                        api_error="",
                        seed_accepted=resp.seed_accepted,
                    )
                    append_trace_record(trace_path, rec)
                    print(
                        f"[{model}] {method} R{r} {idx}/{len(tasks)} {tid} | NO_CHANGE "
                        f"pt={resp.prompt_tokens} ct={resp.completion_tokens} t={resp.latency_s:.2f}s",
                        flush=True,
                    )
                else:
                    extracted = extract_candidate_code(resp.content, task["prompt"], ep)
                    current_code = extracted.code
                    current_sha = extracted.sha256
                    current_syntax_ok = extracted.syntax_ok
                    current_has_ep = extracted.has_entry_point
                    err_t = "" if extracted.syntax_ok else "syntax_error"
                    if extracted.syntax_ok and not extracted.has_entry_point:
                        err_t = "missing_entry_point"
                    rec = _make_record_from_llm(
                        run_id=run_id,
                        model=model,
                        task_id=tid,
                        method=method,
                        round_idx=r,
                        stage="refine",
                        resp=resp,
                        extracted=extracted,
                        visible_status="not_used",
                        stop_reason="max_rounds" if r == max_rounds else "continue",
                        error_type=err_t,
                    )
                    append_trace_record(trace_path, rec)
                    print(
                        f"[{model}] {method} R{r} {idx}/{len(tasks)} {tid} | "
                        f"syn={extracted.syntax_ok} ep={extracted.has_entry_point} "
                        f"pt={resp.prompt_tokens} ct={resp.completion_tokens} t={resp.latency_s:.2f}s",
                        flush=True,
                    )
            continue

        # M2 / M3 branches
        assert runner is not None
        if not vis_examples:
            for r in range(1, max_rounds + 1):
                if (model, tid, method, r, "carry_forward") in completed:
                    continue
                rec = TraceRecord(
                    run_id=run_id,
                    model=model,
                    task_id=tid,
                    method=method,
                    round=r,
                    stage="carry_forward",
                    prompt_version=PROMPT_VERSION,
                    raw_output="",
                    extracted_code=current_code,
                    syntax_ok=current_syntax_ok,
                    has_entry_point=current_has_ep,
                    candidate_sha256=current_sha,
                    visible_status="NA",
                    stop_reason="no_visible_examples",
                    prompt_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=0,
                    latency_s=0.0,
                    finish_reason="carry_forward",
                    error_type="",
                    api_error="",
                    seed_accepted=True,
                )
                append_trace_record(trace_path, rec)
            continue

        # Determine if all rounds are already done before invoking sandbox for M0
        all_rounds_done = all(
            ((model, tid, method, r, "fix") in completed or (model, tid, method, r, "carry_forward") in completed)
            for r in range(1, max_rounds + 1)
        )
        if all_rounds_done:
            continue

        if m0_visible_cache is not None and tid in m0_visible_cache:
            exec_res = m0_visible_cache[tid]
        else:
            exec_res = runner.run_visible_tests(current_code, ep, vis_examples, timeout_s=exec_timeout_s)

        for r in range(1, max_rounds + 1):
            cf_rec = completed.get((model, tid, method, r, "carry_forward"))
            fix_rec_done = completed.get((model, tid, method, r, "fix"))
            if cf_rec is not None:
                current_code = cf_rec["extracted_code"]
                current_sha = cf_rec["candidate_sha256"]
                current_syntax_ok = bool(cf_rec["syntax_ok"])
                current_has_ep = bool(cf_rec["has_entry_point"])
                exec_res = ExecutionResult(
                    passed=(cf_rec["visible_status"] == "passed"),
                    error_type=cf_rec.get("error_type", ""),
                    feedback_summary=cf_rec.get("visible_feedback", ""),
                    elapsed_s=float(cf_rec.get("visible_elapsed_s", 0.0)),
                    num_total=len(vis_examples),
                    num_passed=len(vis_examples) if cf_rec["visible_status"] == "passed" else 0,
                )
                continue
            if fix_rec_done is not None:
                current_code = fix_rec_done["extracted_code"]
                current_sha = fix_rec_done["candidate_sha256"]
                current_syntax_ok = bool(fix_rec_done["syntax_ok"])
                current_has_ep = bool(fix_rec_done["has_entry_point"])
                exec_res = ExecutionResult(
                    passed=(fix_rec_done["visible_status"] == "passed"),
                    error_type=fix_rec_done.get("error_type", ""),
                    feedback_summary=fix_rec_done.get("visible_feedback", ""),
                    elapsed_s=float(fix_rec_done.get("visible_elapsed_s", 0.0)),
                    num_total=len(vis_examples),
                    num_passed=len(vis_examples) if fix_rec_done["visible_status"] == "passed" else 0,
                )
                continue

            if exec_res.passed:
                rec = TraceRecord(
                    run_id=run_id,
                    model=model,
                    task_id=tid,
                    method=method,
                    round=r,
                    stage="carry_forward",
                    prompt_version=PROMPT_VERSION,
                    raw_output="",
                    extracted_code=current_code,
                    syntax_ok=current_syntax_ok,
                    has_entry_point=current_has_ep,
                    candidate_sha256=current_sha,
                    visible_status="passed",
                    stop_reason="visible_passed",
                    prompt_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=0,
                    latency_s=0.0,
                    finish_reason="carry_forward",
                    error_type="",
                    api_error="",
                    seed_accepted=True,
                    visible_feedback="",
                    visible_elapsed_s=exec_res.elapsed_s if r == 1 else 0.0,
                )
                append_trace_record(trace_path, rec)
                continue

            feedback = truncate_feedback(exec_res.feedback_summary, feedback_max_chars)
            reflection_text = ""
            if method == "M3":
                ref_done = completed.get((model, tid, method, r, "reflect"))
                if ref_done is not None:
                    reflection_text = ref_done["raw_output"]
                else:
                    ref_resp = client.chat(
                        model=model,
                        messages=build_m3_reflect_messages(task["prompt"], current_code, feedback),
                        temperature=temperature,
                        max_tokens=max_tokens_reflect,
                        seed=seed,
                    )
                    reflection_text = ref_resp.content
                    ref_rec = _make_record_from_llm(
                        run_id=run_id,
                        model=model,
                        task_id=tid,
                        method=method,
                        round_idx=r,
                        stage="reflect",
                        resp=ref_resp,
                        extracted=None,
                        visible_status="failed",
                        stop_reason="api_error" if ref_resp.api_error else "reflect_step",
                        error_type="api_error" if ref_resp.api_error else exec_res.error_type,
                        visible_feedback=feedback,
                        visible_elapsed_s=exec_res.elapsed_s,
                    )
                    append_trace_record(trace_path, ref_rec)
                    if ref_resp.api_error:
                        print(f"[{model}] {method} R{r} reflect {idx}/{len(tasks)} {tid} | API_ERR={ref_resp.api_error}", flush=True)
                        break

            fix_msgs = (
                build_m2_messages(task["prompt"], current_code, feedback)
                if method == "M2"
                else build_m3_fix_messages(task["prompt"], current_code, feedback, reflection_text)
            )
            fix_resp = client.chat(
                model=model,
                messages=fix_msgs,
                temperature=temperature,
                max_tokens=max_tokens_code,
                seed=seed,
            )
            if fix_resp.api_error:
                err_fix = _make_record_from_llm(
                    run_id=run_id,
                    model=model,
                    task_id=tid,
                    method=method,
                    round_idx=r,
                    stage="fix",
                    resp=fix_resp,
                    extracted=None,
                    visible_status="failed",
                    stop_reason="api_error",
                    error_type="api_error",
                    visible_feedback=feedback,
                )
                append_trace_record(trace_path, err_fix)
                print(f"[{model}] {method} R{r} fix {idx}/{len(tasks)} {tid} | API_ERR={fix_resp.api_error}", flush=True)
                break

            extracted = extract_candidate_code(fix_resp.content, task["prompt"], ep)
            current_code = extracted.code
            current_sha = extracted.sha256
            current_syntax_ok = extracted.syntax_ok
            current_has_ep = extracted.has_entry_point

            exec_res = runner.run_visible_tests(
                current_code, ep, vis_examples, timeout_s=exec_timeout_s
            )
            vis_stat = "passed" if exec_res.passed else "failed"
            next_fb = "" if exec_res.passed else truncate_feedback(exec_res.feedback_summary, feedback_max_chars)
            fix_rec = _make_record_from_llm(
                run_id=run_id,
                model=model,
                task_id=tid,
                method=method,
                round_idx=r,
                stage="fix",
                resp=fix_resp,
                extracted=extracted,
                visible_status=vis_stat,
                stop_reason="visible_passed" if exec_res.passed else ("max_rounds" if r == max_rounds else "continue"),
                error_type="" if exec_res.passed else exec_res.error_type,
                visible_feedback=next_fb,
                visible_elapsed_s=exec_res.elapsed_s,
            )
            append_trace_record(trace_path, fix_rec)
            print(
                f"[{model}] {method} R{r} {idx}/{len(tasks)} {tid} | "
                f"vis={vis_stat} ({exec_res.num_passed}/{exec_res.num_total}) "
                f"pt={fix_resp.prompt_tokens} ct={fix_resp.completion_tokens} t={fix_resp.latency_s:.2f}s",
                flush=True,
            )

    return load_trace_records(trace_path)
