"""Pure unit tests (no untrusted LLM code execution)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import (
    TraceRecord,
    append_trace_record,
    build_completed_keys,
    load_trace_records,
    run_iterative_method_for_model,
)
from src.code_extractor import extract_candidate_code
from src.dataset import extract_visible_examples
from src.llm_client import LLMResponse
from src.prompts import (
    build_m0_messages,
    build_m1_messages,
    build_m2_messages,
    build_m3_fix_messages,
    build_m3_reflect_messages,
)
from src.runner import BaseRunner, ExecutionResult, LocalSubprocessRunner


def test_visible_example_doctest_and_arrows() -> None:
    prompt = '''from typing import List

def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """Check if any two numbers are closer than threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    """
'''
    res = extract_visible_examples(prompt, "has_close_elements")
    assert res.has_visible
    assert len(res.examples) == 2
    assert res.examples[0].expected_repr == "False"
    assert res.examples[1].expected_repr == "True"


def test_visible_example_inline_formats_and_skip_prose() -> None:
    prompt = '''def foo(x: int) -> int:
    """Example:
    foo(3) == 6
    foo(-1) => -2
    foo(0) -> 0
    assert foo(2) == 4
    >>> foo(5)
    some natural language description not a literal
    """
'''
    res = extract_visible_examples(prompt, "foo")
    assert len(res.examples) == 4
    assert {ex.source_format for ex in res.examples} == {
        "inline_eq",
        "inline_fat_arrow",
        "inline_arrow",
        "assert_eq",
    }
    assert len(res.skipped) == 1
    assert res.skipped[0].reason in ("expected_syntax_error", "expected_not_literal")


def test_visible_example_extended_formats() -> None:
    prompt = '''def bar(x: int) -> int:
    """Examples:
    * bar(1) ==> 2
    bar(2) ➞ 4
    bar(3) # returns 6
    bar(4) should return 8.
    for bar(5) = 10
    """
'''
    res = extract_visible_examples(prompt, "bar")
    assert len(res.examples) == 5

    prompt_io = '''def pluck(arr):
    """Example 1:
    Input: [4, 2, 3]
    Output: [2, 1]
    """
'''
    res_io = extract_visible_examples(prompt_io, "pluck")
    assert len(res_io.examples) == 1
    assert res_io.examples[0].call == "pluck([4, 2, 3])"
    assert res_io.examples[0].expected_repr == "[2, 1]"


def test_code_extractor_fenced_body_and_imports() -> None:
    prompt = """from typing import List

def sum_list(nums: List[int]) -> int:
    \"\"\"Return sum.\"\"\"
"""
    raw_fenced = """Here is the code:
```python
def sum_list(nums: List[int]) -> int:
    return sum(nums)
```"""
    ext1 = extract_candidate_code(raw_fenced, prompt, "sum_list")
    assert ext1.syntax_ok
    assert ext1.has_entry_point
    assert "from typing import List" in ext1.code

    raw_body = "return sum(nums)"
    ext2 = extract_candidate_code(raw_body, prompt, "sum_list")
    assert ext2.syntax_ok
    assert ext2.has_entry_point
    assert "prepended_header" in ext2.extraction_mode

    ext1_again = extract_candidate_code(raw_fenced, prompt, "sum_list")
    assert ext1.sha256 == ext1_again.sha256


def test_prompts_and_runner_guard() -> None:
    prompt = "def add(a: int, b: int) -> int:\n    pass\n"
    assert len(build_m0_messages(prompt)) == 2
    assert "NO_CHANGE" in build_m1_messages(prompt, "def add(a,b): return a+b")[1]["content"]
    assert "AssertionError" in build_m2_messages(prompt, "code", "AssertionError")[1]["content"]
    assert "Root cause" in build_m3_reflect_messages(prompt, "code", "err")[1]["content"]
    assert "plan text" in build_m3_fix_messages(prompt, "code", "err", "plan text")[1]["content"]

    with pytest.raises(RuntimeError):
        LocalSubprocessRunner()


def test_trace_resume_dedup(tmp_path: Path) -> None:
    p = tmp_path / "trace.jsonl"
    rec_ok = TraceRecord(
        run_id="r1",
        model="m1",
        task_id="HumanEval/0",
        method="M0",
        round=0,
        stage="generate",
        prompt_version="v1",
        raw_output="code",
        extracted_code="def f(): pass\n",
        syntax_ok=True,
        has_entry_point=True,
        candidate_sha256="abc",
        visible_status="not_evaluated_in_m0",
        stop_reason="m0_complete",
        prompt_tokens=10,
        completion_tokens=20,
        reasoning_tokens=0,
        latency_s=1.0,
        finish_reason="stop",
        error_type="",
        api_error="",
        seed_accepted=True,
    )
    rec_err = TraceRecord(**{**rec_ok.__dict__, "task_id": "HumanEval/1", "api_error": "HTTP 429"})
    append_trace_record(p, rec_ok)
    append_trace_record(p, rec_err)
    loaded = load_trace_records(p)
    assert len(loaded) == 2
    keys = build_completed_keys(loaded)
    assert ("m1", "HumanEval/0", "M0", 0, "generate") in keys
    assert ("m1", "HumanEval/1", "M0", 0, "generate") not in keys


def test_resume_state_reconstruction_and_carry_forward(tmp_path: Path) -> None:
    class FakeClient:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.calls: list[dict] = []

        def chat(self, model, messages, temperature=0.0, max_tokens=512, seed=42):
            self.calls.append({"model": model, "messages": messages})
            return LLMResponse(
                content=self.reply,
                reasoning_content="",
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=12,
                reasoning_tokens=0,
                total_tokens=22,
                latency_s=0.1,
                retries=0,
                http_status=200,
                seed_accepted=True,
                api_error="",
            )

    class FakeRunner(BaseRunner):
        def run_visible_tests(self, candidate_code, entry_point, examples, timeout_s=3.0):
            passed = "return x + 1" in candidate_code
            return ExecutionResult(
                passed=passed,
                error_type="" if passed else "AssertionError",
                feedback_summary="" if passed else "Failed on foo(1)",
                elapsed_s=0.01,
                num_total=1,
                num_passed=1 if passed else 0,
            )

        def run_hidden_tests(self, candidate_code, entry_point, test_code, timeout_s=3.0):
            raise NotImplementedError

    tasks = [{"task_id": "T/0", "entry_point": "foo", "prompt": "def foo(x):\n    \"\"\"d\"\"\"\n"}]
    vis_manifest = {"tasks": {"T/0": {"examples": [{"call": "foo(1)", "expected_repr": "2"}]}}}
    m0_records = {
        "T/0": {
            "task_id": "T/0",
            "extracted_code": "def foo(x):\n    return x\n",
            "candidate_sha256": "sha_m0",
            "syntax_ok": True,
            "has_entry_point": True,
        }
    }

    # Test M1 NO_CHANGE carry_forward preserves syntax_ok=False when M0 had invalid syntax
    m1_path = tmp_path / "m1.jsonl"
    m0_bad_syntax = {
        "T/0": {
            "task_id": "T/0",
            "extracted_code": "def foo(x:\n",
            "candidate_sha256": "sha_bad",
            "syntax_ok": False,
            "has_entry_point": False,
        }
    }
    fc_nochange = FakeClient("NO_CHANGE")
    recs_m1 = run_iterative_method_for_model(
        client=fc_nochange,
        runner=None,
        tasks=tasks,
        visible_manifest=vis_manifest,
        m0_records=m0_bad_syntax,
        model="m",
        method="M1",
        run_id="r",
        trace_path=m1_path,
        max_rounds=2,
        resume=True,
    )
    assert len(recs_m1) == 2
    assert recs_m1[0]["syntax_ok"] is False
    assert recs_m1[1]["stage"] == "carry_forward"
    assert recs_m1[1]["syntax_ok"] is False

    # Test M2 partial resume: Round 1 already finished with still-failing code; Round 2 fixes it
    m2_path = tmp_path / "m2.jsonl"
    r1_rec = TraceRecord(
        run_id="r",
        model="m",
        task_id="T/0",
        method="M2",
        round=1,
        stage="fix",
        prompt_version="v1",
        raw_output="code1",
        extracted_code="def foo(x):\n    return x + 2\n",
        syntax_ok=True,
        has_entry_point=True,
        candidate_sha256="sha_r1",
        visible_status="failed",
        stop_reason="continue",
        prompt_tokens=10,
        completion_tokens=10,
        reasoning_tokens=0,
        latency_s=0.1,
        finish_reason="stop",
        error_type="AssertionError",
        api_error="",
        seed_accepted=True,
        visible_feedback="Failed on foo(1): expected 2, got 3",
    )
    append_trace_record(m2_path, r1_rec)
    fc_fix = FakeClient("```python\ndef foo(x):\n    return x + 1\n```")
    recs_m2 = run_iterative_method_for_model(
        client=fc_fix,
        runner=FakeRunner(),
        tasks=tasks,
        visible_manifest=vis_manifest,
        m0_records=m0_records,
        model="m",
        method="M2",
        run_id="r",
        trace_path=m2_path,
        max_rounds=2,
        resume=True,
    )
    assert len(recs_m2) == 2
    assert recs_m2[1]["round"] == 2
    assert recs_m2[1]["visible_status"] == "passed"
    assert "expected 2, got 3" in fc_fix.calls[0]["messages"][1]["content"]
