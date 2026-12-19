"""Versioned prompt templates for M0-M3 code generation and repair."""

from __future__ import annotations

PROMPT_VERSION = "v1"

SYSTEM_CODE = (
    "You are a precise Python programming assistant. "
    "Return only valid, self-contained Python code implementing the requested function "
    "(including necessary imports and exact function signature), with no extra prose."
)

SYSTEM_REFLECT = (
    "You are a careful Python debugging assistant. "
    "Analyze why the current implementation failed the test and produce a concise, "
    "actionable repair plan without writing full code."
)


def build_m0_messages(prompt: str) -> list[dict[str, str]]:
    """Initial zero-shot generation prompt from HumanEval problem statement."""
    user = (
        "Complete the following Python function according to its docstring specification.\n"
        "Output the complete Python function (including any necessary imports and exact signature) "
        "inside a single ```python code block, without test code or explanations.\n\n"
        f"{prompt.rstrip()}"
    )
    return [
        {"role": "system", "content": SYSTEM_CODE},
        {"role": "user", "content": user},
    ]


def build_m1_messages(prompt: str, current_code: str) -> list[dict[str, str]]:
    """Blind self-refine prompt (no external execution feedback)."""
    user = (
        "Review your Python implementation below against the problem specification.\n"
        "Check carefully for logic bugs, edge cases, off-by-one errors, type mismatches, or missing imports.\n"
        "If the implementation is already completely correct, reply with exactly: NO_CHANGE\n"
        "Otherwise, output the complete revised Python function inside a single ```python code block.\n\n"
        f"### Problem Specification\n{prompt.rstrip()}\n\n"
        f"### Current Implementation\n```python\n{current_code.rstrip()}\n```"
    )
    return [
        {"role": "system", "content": SYSTEM_CODE},
        {"role": "user", "content": user},
    ]


def build_m2_messages(
    prompt: str, current_code: str, failure_summary: str
) -> list[dict[str, str]]:
    """Direct repair prompt using truncated visible test failure feedback."""
    user = (
        "The Python implementation below failed a public example test.\n"
        "Read the problem specification, current code, and failure summary, then fix the bug.\n"
        "Output the complete revised Python function inside a single ```python code block, "
        "without test code or explanations.\n\n"
        f"### Problem Specification\n{prompt.rstrip()}\n\n"
        f"### Current Implementation\n```python\n{current_code.rstrip()}\n```\n\n"
        f"### Public Test Failure\n{failure_summary.strip()}"
    )
    return [
        {"role": "system", "content": SYSTEM_CODE},
        {"role": "user", "content": user},
    ]


def build_m3_reflect_messages(
    prompt: str, current_code: str, failure_summary: str
) -> list[dict[str, str]]:
    """Explicit error-attribution and repair-plan reflection prompt."""
    user = (
        "Analyze why the current Python implementation failed the public example test.\n"
        "In 3 concise bullet points (under 150 words total), state:\n"
        "1. Root cause of the bug.\n"
        "2. Concrete evidence from the failing input/output or error.\n"
        "3. Exact fix strategy to apply next.\n\n"
        f"### Problem Specification\n{prompt.rstrip()}\n\n"
        f"### Current Implementation\n```python\n{current_code.rstrip()}\n```\n\n"
        f"### Public Test Failure\n{failure_summary.strip()}"
    )
    return [
        {"role": "system", "content": SYSTEM_REFLECT},
        {"role": "user", "content": user},
    ]


def build_m3_fix_messages(
    prompt: str, current_code: str, failure_summary: str, reflection: str
) -> list[dict[str, str]]:
    """Repair prompt adding current-round explicit reflection on top of M2."""
    reflection_block = reflection.strip() if reflection.strip() else "(Reflection empty; rely on failure summary.)"
    user = (
        "The Python implementation below failed a public example test.\n"
        "Use the problem specification, failure summary, and error analysis below to fix the bug.\n"
        "Output the complete revised Python function inside a single ```python code block, "
        "without test code or explanations.\n\n"
        f"### Problem Specification\n{prompt.rstrip()}\n\n"
        f"### Current Implementation\n```python\n{current_code.rstrip()}\n```\n\n"
        f"### Public Test Failure\n{failure_summary.strip()}\n\n"
        f"### Error Analysis & Fix Plan\n{reflection_block}"
    )
    return [
        {"role": "system", "content": SYSTEM_CODE},
        {"role": "user", "content": user},
    ]
