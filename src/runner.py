"""Execution runner interfaces and WSL2/Docker isolated sandbox runner."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ExecutionResult:
    """Normalized execution outcome for visible or hidden tests."""

    passed: bool
    error_type: str
    feedback_summary: str
    elapsed_s: float
    num_total: int
    num_passed: int


class BaseRunner(ABC):
    """Abstract interface for isolated candidate code execution."""

    @abstractmethod
    def run_visible_tests(
        self,
        candidate_code: str,
        entry_point: str,
        examples: list[dict[str, Any]],
        timeout_s: float = 3.0,
    ) -> ExecutionResult:
        """Execute candidate code against static visible examples only."""

    @abstractmethod
    def run_hidden_tests(
        self,
        candidate_code: str,
        entry_point: str,
        test_code: str,
        timeout_s: float = 3.0,
    ) -> ExecutionResult:
        """Execute candidate code against offline hidden tests."""


_CONTAINER_HARNESS = r'''
import ast, json, math, signal, sys, time

def _timeout_handler(signum, frame):
    raise TimeoutError("Execution timed out")

def _values_match(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        if isinstance(a, float) or isinstance(b, float):
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_values_match(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_values_match(a[k], b[k]) for k in a)
    return a == b

def _safe_repr(val, limit=240):
    try:
        s = repr(val)
    except Exception as exc:
        s = f"<unprintable {type(exc).__name__}>"
    return s if len(s) <= limit else s[:limit - 14] + "...[truncated]"

def _run_visible(payload):
    code = payload["candidate_code"]
    ep = payload["entry_point"]
    examples = payload["examples"]
    timeout_s = float(payload.get("timeout_s", 3.0))
    t0 = time.perf_counter()

    ns = {}
    signal.signal(signal.SIGALRM, _timeout_handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        exec(compile(code, "<candidate>", "exec"), ns)
    except SyntaxError as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": "SyntaxError",
            "feedback_summary": f"SyntaxError: {exc.msg} (line {exc.lineno})",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": len(examples),
            "num_passed": 0,
        }
    except TimeoutError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": "TimeoutError",
            "feedback_summary": f"TimeoutError: module import/definition exceeded {timeout_s:.1f}s",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": len(examples),
            "num_passed": 0,
        }
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": type(exc).__name__,
            "feedback_summary": f"{type(exc).__name__}: {str(exc)[:300]}",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": len(examples),
            "num_passed": 0,
        }
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

    if ep not in ns or not callable(ns[ep]):
        return {
            "passed": False,
            "error_type": "MissingEntryPoint",
            "feedback_summary": f"MissingEntryPoint: function '{ep}' is not defined.",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": len(examples),
            "num_passed": 0,
        }

    num_passed = 0
    for ex in examples:
        call_expr = ex["call"]
        exp_repr = ex["expected_repr"]
        try:
            exp_val = ast.literal_eval(exp_repr)
        except Exception:
            exp_val = eval(exp_repr, {"__builtins__": {}}, {"set": set})
        try:
            signal.setitimer(signal.ITIMER_REAL, timeout_s)
            actual_val = eval(compile(call_expr, "<visible_test>", "eval"), ns)
            signal.setitimer(signal.ITIMER_REAL, 0)
        except TimeoutError:
            signal.setitimer(signal.ITIMER_REAL, 0)
            return {
                "passed": False,
                "error_type": "TimeoutError",
                "feedback_summary": f"Failed on `{call_expr}`: TimeoutError (exceeded {timeout_s:.1f}s)",
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "num_total": len(examples),
                "num_passed": num_passed,
            }
        except Exception as exc:
            signal.setitimer(signal.ITIMER_REAL, 0)
            return {
                "passed": False,
                "error_type": type(exc).__name__,
                "feedback_summary": f"Failed on `{call_expr}` -> raised {type(exc).__name__}: {str(exc)[:300]}",
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "num_total": len(examples),
                "num_passed": num_passed,
            }

        if not _values_match(actual_val, exp_val):
            return {
                "passed": False,
                "error_type": "AssertionError",
                "feedback_summary": (
                    f"Failed on `{call_expr}`: "
                    f"expected {_safe_repr(exp_val)}, got {_safe_repr(actual_val)}"
                ),
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "num_total": len(examples),
                "num_passed": num_passed,
            }
        num_passed += 1

    return {
        "passed": True,
        "error_type": "",
        "feedback_summary": "",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "num_total": len(examples),
        "num_passed": num_passed,
    }

def _run_hidden(payload):
    code = payload["candidate_code"]
    ep = payload["entry_point"]
    test_code = payload["test_code"]
    timeout_s = float(payload.get("timeout_s", 3.0))
    t0 = time.perf_counter()

    full_program = f"{code}\n\n{test_code}\n\ncheck({ep})\n"
    ns = {}
    signal.signal(signal.SIGALRM, _timeout_handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        exec(compile(full_program, "<humaneval_hidden>", "exec"), ns)
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": True,
            "error_type": "",
            "feedback_summary": "",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": 1,
            "num_passed": 1,
        }
    except AssertionError as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": "AssertionError",
            "feedback_summary": f"AssertionError: {str(exc)[:300]}",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": 1,
            "num_passed": 0,
        }
    except TimeoutError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": "TimeoutError",
            "feedback_summary": f"TimeoutError: exceeded {timeout_s:.1f}s",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": 1,
            "num_passed": 0,
        }
    except SyntaxError as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": "SyntaxError",
            "feedback_summary": f"SyntaxError: {exc.msg} (line {exc.lineno})",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": 1,
            "num_passed": 0,
        }
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return {
            "passed": False,
            "error_type": type(exc).__name__,
            "feedback_summary": f"{type(exc).__name__}: {str(exc)[:300]}",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "num_total": 1,
            "num_passed": 0,
        }
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

def main():
    payload = json.load(sys.stdin)
    mode = payload["mode"]
    if mode == "visible":
        res = _run_visible(payload)
    elif mode == "hidden":
        res = _run_hidden(payload)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    sys.stdout.write(json.dumps(res, ensure_ascii=False))

if __name__ == "__main__":
    main()
'''


class DockerWSLRunner(BaseRunner):
    """Isolated Linux container runner inside WSL2 (--network=none, read-only rootfs)."""

    def __init__(
        self,
        image: str = "code-agent-sandbox:v1",
        distro: str = "Ubuntu-24.04",
    ) -> None:
        self.image = image
        self.distro = distro

    def _wsl_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["WSL_UTF8"] = "1"
        return env

    def _build_docker_cmd(self, container_name: str) -> list[str]:
        return [
            "wsl.exe",
            "-d",
            self.distro,
            "-u",
            "root",
            "--",
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp:size=64m",
            "--pids-limit=64",
            "--memory=256m",
            "--cpus=1",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "-i",
            self.image,
            "python",
            "-I",
            "-c",
            _CONTAINER_HARNESS,
        ]

    def _cleanup_container(self, container_name: str) -> None:
        subprocess.run(
            [
                "wsl.exe",
                "-d",
                self.distro,
                "-u",
                "root",
                "--",
                "docker",
                "rm",
                "-f",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            env=self._wsl_env(),
        )

    def _execute_payload(
        self, payload: dict[str, Any], host_timeout_s: float, num_total: int
    ) -> ExecutionResult:
        cname = f"sandbox_{uuid.uuid4().hex[:12]}"
        cmd = self._build_docker_cmd(cname)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=host_timeout_s,
                env=self._wsl_env(),
            )
        except subprocess.TimeoutExpired:
            self._cleanup_container(cname)
            return ExecutionResult(
                passed=False,
                error_type="TimeoutError",
                feedback_summary=f"TimeoutError: container exceeded {host_timeout_s:.1f}s wall limit",
                elapsed_s=round(time.perf_counter() - t0, 4),
                num_total=num_total,
                num_passed=0,
            )

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
            raise RuntimeError(f"Sandbox container infrastructure failure: {err_msg[:400]}")

        try:
            data = json.loads(proc.stdout.strip())
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Sandbox returned invalid JSON: {exc}; stdout={proc.stdout[:200]!r}; stderr={proc.stderr[:200]!r}"
            ) from exc

        return ExecutionResult(
            passed=bool(data["passed"]),
            error_type=str(data["error_type"]),
            feedback_summary=str(data["feedback_summary"]),
            elapsed_s=float(data["elapsed_s"]),
            num_total=int(data["num_total"]),
            num_passed=int(data["num_passed"]),
        )

    def run_visible_tests(
        self,
        candidate_code: str,
        entry_point: str,
        examples: list[dict[str, Any]],
        timeout_s: float = 3.0,
    ) -> ExecutionResult:
        payload = {
            "mode": "visible",
            "candidate_code": candidate_code,
            "entry_point": entry_point,
            "examples": examples,
            "timeout_s": timeout_s,
        }
        # Allow generous host overhead above per-test ITIMER_REAL timeout
        host_timeout = max(15.0, timeout_s * max(1, len(examples)) + 10.0)
        return self._execute_payload(payload, host_timeout_s=host_timeout, num_total=len(examples))

    def run_hidden_tests(
        self,
        candidate_code: str,
        entry_point: str,
        test_code: str,
        timeout_s: float = 3.0,
    ) -> ExecutionResult:
        payload = {
            "mode": "hidden",
            "candidate_code": candidate_code,
            "entry_point": entry_point,
            "test_code": test_code,
            "timeout_s": timeout_s,
        }
        return self._execute_payload(payload, host_timeout_s=timeout_s + 12.0, num_total=1)


class LocalSubprocessRunner(BaseRunner):
    """Disabled-by-default local subprocess runner requiring explicit Phase 2 unlock."""

    def __init__(self, allow_local_unsafe: bool = False) -> None:
        if not allow_local_unsafe:
            raise RuntimeError(
                "LocalSubprocessRunner is disabled by default for safety. "
                "Use DockerWSLRunner in Phase 2 or pass allow_local_unsafe=True after explicit user approval."
            )
        self.allow_local_unsafe = True

    def run_visible_tests(
        self,
        candidate_code: str,
        entry_point: str,
        examples: list[dict[str, Any]],
        timeout_s: float = 3.0,
    ) -> ExecutionResult:
        raise NotImplementedError("Use DockerWSLRunner.")

    def run_hidden_tests(
        self,
        candidate_code: str,
        entry_point: str,
        test_code: str,
        timeout_s: float = 3.0,
    ) -> ExecutionResult:
        raise NotImplementedError("Use DockerWSLRunner.")
