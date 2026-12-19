"""Candidate Python code extraction, normalization, and static checks."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass


FENCE_PATTERN = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class ExtractedCode:
    """Result of extracting executable candidate code from raw LLM output."""

    code: str
    syntax_ok: bool
    has_entry_point: bool
    syntax_error: str
    sha256: str
    extraction_mode: str


def _extract_prompt_imports(prompt: str) -> list[str]:
    """Collect top-level import lines from the HumanEval prompt."""
    imports: list[str] = []
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            imports.append(stripped)
    return imports


def _extract_prompt_header_before_def(prompt: str, entry_point: str) -> str:
    """Return prompt lines up to and including the target def line."""
    lines = prompt.splitlines()
    def_pattern = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b")
    for idx, line in enumerate(lines):
        if def_pattern.match(line):
            # Include signature lines if def spans multiple lines
            end_idx = idx
            while end_idx < len(lines) and not lines[end_idx].rstrip().endswith(":"):
                end_idx += 1
            return "\n".join(lines[: end_idx + 1])
    return prompt.rstrip()


def _select_fence_block(raw_output: str, entry_point: str) -> tuple[str, str]:
    """Choose the best fenced code block if present."""
    blocks = FENCE_PATTERN.findall(raw_output)
    if not blocks:
        # Handle unclosed opening fence
        unclosed = re.split(r"```(?:python|py)?\s*\n", raw_output, maxsplit=1, flags=re.IGNORECASE)
        if len(unclosed) == 2:
            return unclosed[1].replace("```", "").strip(), "unclosed_fence"
        return raw_output.strip(), "raw_text"

    def_pat = re.compile(rf"\bdef\s+{re.escape(entry_point)}\b")
    for blk in blocks:
        if def_pat.search(blk):
            return blk.strip(), "fenced_with_def"
    # Otherwise take the longest block
    longest = max(blocks, key=len).strip()
    return longest, "fenced_fallback"


def _check_ast(code: str, entry_point: str) -> tuple[bool, bool, str]:
    """Check Python syntax and presence of def <entry_point>."""
    if not code.strip():
        return False, False, "EmptyCode"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    has_ep = any(
        isinstance(node, ast.FunctionDef) and node.name == entry_point
        for node in ast.walk(tree)
    )
    return True, has_ep, ""


def extract_candidate_code(raw_output: str, prompt: str, entry_point: str) -> ExtractedCode:
    """Extract candidate Python code from raw model output without modifying logic."""
    text = (raw_output or "").strip()
    if not text:
        sha = hashlib.sha256(b"").hexdigest()
        return ExtractedCode(
            code="",
            syntax_ok=False,
            has_entry_point=False,
            syntax_error="EmptyOutput",
            sha256=sha,
            extraction_mode="empty",
        )

    candidate, mode = _select_fence_block(text, entry_point)

    # Strip any lingering markdown fence markers
    candidate = re.sub(r"^```(?:python|py)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate).strip()

    def_pat = re.compile(rf"(?m)^\s*def\s+{re.escape(entry_point)}\b")
    if not def_pat.search(candidate):
        # Model likely returned a body continuation; prepend prompt signature
        header = _extract_prompt_header_before_def(prompt, entry_point)
        body_lines = candidate.splitlines()
        indented_lines = [
            ("    " + ln if ln and not ln.startswith((" ", "\t")) else ln)
            for ln in body_lines
        ]
        candidate = header + "\n" + "\n".join(indented_lines)
        mode = f"{mode}_prepended_header"
    else:
        # Ensure prompt's top-level imports (e.g., from typing import List) are present
        prompt_imports = _extract_prompt_imports(prompt)
        missing_imports = [imp for imp in prompt_imports if imp not in candidate]
        if missing_imports:
            candidate = "\n".join(missing_imports) + "\n\n" + candidate

    normalized = candidate.replace("\r\n", "\n").strip() + "\n"
    syntax_ok, has_ep, syntax_err = _check_ast(normalized, entry_point)
    sha = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    return ExtractedCode(
        code=normalized,
        syntax_ok=syntax_ok,
        has_entry_point=has_ep,
        syntax_error=syntax_err,
        sha256=sha,
        extraction_mode=mode,
    )
