"""Dataset loading and static visible-example extraction (no code execution)."""

from __future__ import annotations

import ast
import gzip
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VisibleExample:
    """A statically parsed and validated visible example from a task prompt."""

    call: str
    expected_repr: str
    source_format: str
    raw_text: str


@dataclass
class SkippedExample:
    """Record of a candidate example line that was skipped with an explicit reason."""

    raw_text: str
    reason: str


@dataclass
class TaskExtractionResult:
    """Static visible-example extraction result for one HumanEval task."""

    task_id: str
    entry_point: str
    examples: list[VisibleExample]
    skipped: list[SkippedExample]

    @property
    def has_visible(self) -> bool:
        return len(self.examples) > 0


def load_jsonl_gz(path: str | Path) -> list[dict[str, Any]]:
    """Load records from a gzip-compressed JSONL file."""
    records: list[dict[str, Any]] = []
    with gzip.open(Path(path), "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_docstring(prompt: str, entry_point: str) -> str:
    """Extract the target function's docstring from a HumanEval prompt safely."""
    for indent in ("    ", "        ", "\t"):
        try:
            tree = ast.parse(prompt + f"\n{indent}pass\n")
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == entry_point:
                    doc = ast.get_docstring(node, clean=True)
                    if doc is not None:
                        return doc
        except SyntaxError:
            continue

    # Fallback: find triple-quoted string after def entry_point
    pattern = re.compile(
        rf"def\s+{re.escape(entry_point)}\b.*?:\s*(?P<q>\"\"\"|''')(?P<body>.*?)(?P=q)",
        re.DOTALL,
    )
    match = pattern.search(prompt)
    if match:
        return match.group("body")
    return ""


def _safe_eval_expected(expr_str: str) -> tuple[bool, Any, str]:
    """Validate and parse expected output strictly as a literal/container."""
    text = expr_str.strip()
    if not text:
        return False, None, "empty_expected"
    try:
        node = ast.parse(text, mode="eval")
    except SyntaxError:
        return False, None, "expected_syntax_error"

    if isinstance(node.body, ast.Call):
        if (
            isinstance(node.body.func, ast.Name)
            and node.body.func.id == "set"
            and not node.body.args
            and not node.body.keywords
        ):
            return True, set(), ""
        return False, None, "expected_not_literal"

    try:
        val = ast.literal_eval(node.body)
        return True, val, ""
    except (ValueError, SyntaxError):
        return False, None, "expected_not_literal"


def _is_pure_literal_ast(node: ast.AST) -> bool:
    """Check that call arguments contain only safe literals/containers/unary ops."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        return _is_pure_literal_ast(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_pure_literal_ast(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is not None and _is_pure_literal_ast(k) and _is_pure_literal_ast(v))
            for k, v in zip(node.keys, node.values)
        )
    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "set"
            and not node.args
            and not node.keywords
        ):
            return True
    return False


def _validate_call(call_str: str, entry_point: str) -> tuple[bool, str, str]:
    """Validate that call_str is a pure AST Call to entry_point with literal args."""
    cleaned = call_str.strip()
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return False, cleaned, "call_syntax_error"

    if not isinstance(tree.body, ast.Call):
        return False, cleaned, "not_a_call"
    func = tree.body.func
    if not (isinstance(func, ast.Name) and func.id == entry_point):
        return False, cleaned, "not_entry_point_call"

    for arg in tree.body.args:
        if not _is_pure_literal_ast(arg):
            return False, cleaned, "non_literal_call_arg"
    for kw in tree.body.keywords:
        if not _is_pure_literal_ast(kw.value):
            return False, cleaned, "non_literal_call_kwarg"

    return True, cleaned, ""


def _split_top_level_arrow(line: str, sep: str) -> tuple[str, str] | None:
    """Split line by sep only when outside strings and parentheses/brackets."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    n = len(line)
    m = len(sep)
    i = 0
    while i <= n - m:
        ch = line[i]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            i += 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and line[i : i + m] == sep:
            return line[:i].strip(), line[i + m :].strip()
        i += 1
    return None


def _strip_trailing_comment(text: str) -> str:
    """Strip # comments outside string literals."""
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(text):
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "#":
                return text[:idx].strip()
    return text.strip()


def _count_signature_params(prompt: str, entry_point: str) -> int | None:
    """Return number of positional parameters of entry_point if determinable via AST."""
    for indent in ("    ", "        ", "\t"):
        try:
            tree = ast.parse(prompt + f"\n{indent}pass\n")
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == entry_point:
                    return len(node.args.posonlyargs) + len(node.args.args)
        except SyntaxError:
            continue
    return None


def _clean_expected_text(rhs: str) -> str:
    """Clean trailing sentence periods or explanation equations from expected literal."""
    text = rhs.strip()
    if text.endswith(".") and not text.endswith(".."):
        # Only strip trailing period if without it parses cleanly
        no_dot = text[:-1].strip()
        ok_no_dot, _, _ = _safe_eval_expected(no_dot)
        if ok_no_dot:
            return no_dot
    return text


def extract_visible_examples(prompt: str, entry_point: str) -> TaskExtractionResult:
    """Extract and statically validate visible examples from a task prompt."""
    doc = extract_docstring(prompt, entry_point)
    lines = doc.splitlines()
    n_params = _count_signature_params(prompt, entry_point)
    examples: list[VisibleExample] = []
    skipped: list[SkippedExample] = []
    seen_pairs: set[tuple[str, str]] = set()

    def add_example(call_s: str, exp_val: Any, fmt: str, raw: str) -> None:
        exp_repr = repr(exp_val)
        key = (call_s, exp_repr)
        if key not in seen_pairs:
            seen_pairs.add(key)
            examples.append(
                VisibleExample(
                    call=call_s,
                    expected_repr=exp_repr,
                    source_format=fmt,
                    raw_text=raw,
                )
            )

    i = 0
    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        # Case 1: Doctest lines starting with >>>
        if stripped.startswith(">>>"):
            call_parts = [stripped[3:].strip()]
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("..."):
                call_parts.append(lines[j].strip()[3:].strip())
                j += 1
            call_candidate = _strip_trailing_comment(" ".join(call_parts))

            # Handle inline `>>> assert ...` or `>>> func(...) == expected`
            if call_candidate.startswith("assert "):
                stmt = call_candidate[len("assert ") :].strip()
                parts = _split_top_level_arrow(stmt, "==")
                if parts:
                    ok_c, clean_c, reason_c = _validate_call(parts[0], entry_point)
                    ok_e, exp_v, reason_e = _safe_eval_expected(_clean_expected_text(parts[1]))
                    if ok_c and ok_e:
                        add_example(clean_c, exp_v, "doctest_assert", raw_line.strip())
                    else:
                        skipped.append(
                            SkippedExample(raw_line.strip(), reason_c or reason_e)
                        )
                    i = j
                    continue

            parts_eq = _split_top_level_arrow(call_candidate, "==")
            if parts_eq and entry_point in parts_eq[0]:
                ok_c, clean_c, reason_c = _validate_call(parts_eq[0], entry_point)
                ok_e, exp_v, reason_e = _safe_eval_expected(_clean_expected_text(parts_eq[1]))
                if ok_c and ok_e:
                    add_example(clean_c, exp_v, "doctest_eq", raw_line.strip())
                else:
                    skipped.append(
                        SkippedExample(raw_line.strip(), reason_c or reason_e)
                    )
                i = j
                continue

            ok_c, clean_c, reason_c = _validate_call(call_candidate, entry_point)
            if not ok_c:
                skipped.append(SkippedExample(raw_line.strip(), reason_c))
                i = j
                continue

            # Collect expected output line(s) until blank line or next >>>
            exp_lines: list[str] = []
            k = j
            while k < len(lines):
                nxt = lines[k].strip()
                if not nxt or nxt.startswith(">>>"):
                    break
                exp_lines.append(nxt)
                joined_try = _strip_trailing_comment(" ".join(exp_lines))
                ok_e, exp_v, _ = _safe_eval_expected(_clean_expected_text(joined_try))
                if ok_e:
                    k += 1
                    break
                k += 1

            if not exp_lines:
                skipped.append(SkippedExample(raw_line.strip(), "missing_expected_line"))
                i = j
                continue

            exp_joined = _strip_trailing_comment(" ".join(exp_lines))
            ok_e, exp_v, reason_e = _safe_eval_expected(_clean_expected_text(exp_joined))
            if ok_e:
                add_example(
                    clean_c,
                    exp_v,
                    "doctest",
                    "\n".join(lines[i:k]).strip(),
                )
                i = k
            else:
                skipped.append(
                    SkippedExample("\n".join(lines[i:k]).strip(), reason_e)
                )
                i = j
            continue

        # Case 2: Input: <literal> followed by Output: <literal> for 1-arg functions
        if n_params == 1 and re.match(r"^Input\s*:\s*(.+)$", stripped, re.IGNORECASE):
            m_in = re.match(r"^Input\s*:\s*(.+)$", stripped, re.IGNORECASE)
            assert m_in is not None
            in_expr = m_in.group(1).strip()
            k = i + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines):
                m_out = re.match(r"^Output\s*:\s*(.+)$", lines[k].strip(), re.IGNORECASE)
                if m_out:
                    cand_call = f"{entry_point}({in_expr})"
                    ok_c, clean_c, _ = _validate_call(cand_call, entry_point)
                    ok_e, exp_v, _ = _safe_eval_expected(_clean_expected_text(m_out.group(1)))
                    if ok_c and ok_e:
                        add_example(
                            clean_c,
                            exp_v,
                            "input_output_pair",
                            f"{stripped} | {lines[k].strip()}",
                        )
                        i = k + 1
                        continue

        # Case 3: Inline assert / ==> / == / => / -> / ➞ / = / returns lines
        # Preserve `# returns ...` before comment stripping
        line_for_inline = re.sub(r"^(?:[\*\-\u2022]\s+)", "", stripped)
        if re.search(r"#\s*(?:should\s+return|returns?)\b", line_for_inline, re.IGNORECASE):
            clean_line = line_for_inline
        else:
            clean_line = _strip_trailing_comment(line_for_inline)

        if entry_point in clean_line:
            if clean_line.startswith("assert "):
                stmt = clean_line[len("assert ") :].strip()
                for sep in ("==>", "==", "=>", "->", "➞"):
                    parts = _split_top_level_arrow(stmt, sep)
                    if parts:
                        ok_c, clean_c, reason_c = _validate_call(parts[0], entry_point)
                        ok_e, exp_v, reason_e = _safe_eval_expected(_clean_expected_text(parts[1]))
                        if ok_c and ok_e:
                            add_example(clean_c, exp_v, "assert_eq", stripped)
                        else:
                            skipped.append(SkippedExample(stripped, reason_c or reason_e))
                        break
                i += 1
                continue

            matched_sep = False
            separators = (
                ("==>", "inline_double_arrow"),
                ("==", "inline_eq"),
                ("=>", "inline_fat_arrow"),
                ("->", "inline_arrow"),
                ("➞", "inline_unicode_arrow"),
                ("# should return", "comment_returns"),
                ("# returns", "comment_returns"),
                ("# return", "comment_returns"),
                ("should return", "prose_returns"),
                ("returns", "prose_returns"),
                ("=", "inline_single_eq"),
            )
            for sep, fmt in separators:
                parts = _split_top_level_arrow(clean_line, sep)
                if parts:
                    lhs, rhs = parts
                    lhs = re.sub(
                        r"^(?:for\s+example|example|e\.g\.|input|for)\s*[:\-]?\s*",
                        "",
                        lhs,
                        flags=re.I,
                    )
                    # Handle expressions like `19 - 5 - 6 = 8` on RHS
                    rhs_clean = _clean_expected_text(rhs)
                    ok_c, clean_c, reason_c = _validate_call(lhs, entry_point)
                    ok_e, exp_v, reason_e = _safe_eval_expected(rhs_clean)
                    if not ok_e and "=" in rhs_clean:
                        tail = _clean_expected_text(rhs_clean.split("=")[-1])
                        ok_e, exp_v, reason_e = _safe_eval_expected(tail)
                    if ok_c and ok_e:
                        add_example(clean_c, exp_v, fmt, stripped)
                        matched_sep = True
                        break
                    elif clean_c.startswith(entry_point + "("):
                        skipped.append(SkippedExample(stripped, reason_c or reason_e))
                        matched_sep = True
                        break
            if matched_sep:
                i += 1
                continue

        i += 1

    return TaskExtractionResult(
        task_id="",
        entry_point=entry_point,
        examples=examples,
        skipped=skipped,
    )


def build_visible_manifest(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Run static visible-example extraction over all HumanEval tasks."""
    per_task: dict[str, Any] = {}
    n_vis = 0
    total_examples = 0
    format_counts: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}
    no_vis_tasks: list[str] = []

    for task in tasks:
        tid = task["task_id"]
        ep = task["entry_point"]
        res = extract_visible_examples(task["prompt"], ep)
        res.task_id = tid
        if res.has_visible:
            n_vis += 1
        else:
            no_vis_tasks.append(tid)
        total_examples += len(res.examples)
        for ex in res.examples:
            format_counts[ex.source_format] = format_counts.get(ex.source_format, 0) + 1
        for sk in res.skipped:
            skip_reasons[sk.reason] = skip_reasons.get(sk.reason, 0) + 1

        per_task[tid] = {
            "task_id": tid,
            "entry_point": ep,
            "num_examples": len(res.examples),
            "examples": [asdict(e) for e in res.examples],
            "skipped": [asdict(s) for s in res.skipped],
        }

    return {
        "total_tasks": len(tasks),
        "n_vis": n_vis,
        "coverage_ratio": round(n_vis / len(tasks), 4) if tasks else 0.0,
        "total_examples": total_examples,
        "format_counts": format_counts,
        "skip_reasons": skip_reasons,
        "no_visible_task_ids": no_vis_tasks,
        "tasks": per_task,
    }
