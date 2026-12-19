"""5-point container isolation self-test for code-agent-sandbox:v1."""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "code-agent-sandbox:v1"


def _wsl_env() -> dict[str, str]:
    env = os.environ.copy()
    env["WSL_UTF8"] = "1"
    return env


def _run_in_sandbox(py_code: str, name: str, timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
    cmd = [
        "wsl.exe",
        "-d",
        "Ubuntu-24.04",
        "-u",
        "root",
        "--",
        "docker",
        "run",
        "--rm",
        "--name",
        name,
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
        IMAGE,
        "python",
        "-I",
        "-c",
        py_code,
    ]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=_wsl_env(),
    )


def main() -> None:
    results: dict[str, dict[str, object]] = {}

    # 1. Non-root UID == 1000
    p1 = _run_in_sandbox("import os; print(os.getuid())", f"st_uid_{uuid.uuid4().hex[:8]}")
    uid_ok = p1.returncode == 0 and p1.stdout.strip() == "1000"
    results["1_non_root_uid"] = {"passed": uid_ok, "stdout": p1.stdout.strip(), "stderr": p1.stderr.strip()}

    # 2. Network disabled
    net_code = (
        "import socket\n"
        "try:\n"
        "    s = socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
        "    print('NETWORK_UNEXPECTED_OK')\n"
        "except Exception as e:\n"
        "    print('NETWORK_BLOCKED:', type(e).__name__)\n"
    )
    p2 = _run_in_sandbox(net_code, f"st_net_{uuid.uuid4().hex[:8]}")
    net_ok = p2.returncode == 0 and "NETWORK_BLOCKED:" in p2.stdout
    results["2_network_disabled"] = {"passed": net_ok, "stdout": p2.stdout.strip(), "stderr": p2.stderr.strip()}

    # 3. Read-only rootfs, writable /tmp
    fs_code = (
        "ro_err = ''\n"
        "try:\n"
        "    open('/ro_test', 'w').write('x')\n"
        "except Exception as e:\n"
        "    ro_err = type(e).__name__\n"
        "open('/tmp/rw_test', 'w').write('ok')\n"
        "rw_val = open('/tmp/rw_test').read()\n"
        "print(ro_err, rw_val)\n"
    )
    p3 = _run_in_sandbox(fs_code, f"st_fs_{uuid.uuid4().hex[:8]}")
    fs_ok = p3.returncode == 0 and p3.stdout.strip().endswith("ok") and bool(p3.stdout.strip().split()[0])
    results["3_readonly_rootfs"] = {"passed": fs_ok, "stdout": p3.stdout.strip(), "stderr": p3.stderr.strip()}

    # 4. Host Windows drives invisible
    host_code = "import os; print('HAS_MNTC:', os.path.exists('/mnt/c'))"
    p4 = _run_in_sandbox(host_code, f"st_host_{uuid.uuid4().hex[:8]}")
    host_ok = p4.returncode == 0 and p4.stdout.strip() == "HAS_MNTC: False"
    results["4_host_drives_invisible"] = {"passed": host_ok, "stdout": p4.stdout.strip(), "stderr": p4.stderr.strip()}

    # 5. Infinite loop killed cleanly on timeout + docker rm -f leaves zero containers
    cname = f"st_loop_{uuid.uuid4().hex[:8]}"
    timed_out = False
    t0 = time.perf_counter()
    try:
        _run_in_sandbox("while True: pass", cname, timeout_s=3.0)
    except subprocess.TimeoutExpired:
        timed_out = True
        subprocess.run(
            ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "docker", "rm", "-f", cname],
            capture_output=True,
            text=True,
            timeout=15.0,
            env=_wsl_env(),
        )
    elapsed = round(time.perf_counter() - t0, 2)
    ps = subprocess.run(
        ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "docker", "ps", "-q", "--filter", f"name={cname}"],
        capture_output=True,
        text=True,
        timeout=15.0,
        env=_wsl_env(),
    )
    loop_ok = timed_out and ps.returncode == 0 and ps.stdout.strip() == ""
    results["5_timeout_cleanup"] = {"passed": loop_ok, "elapsed_s": elapsed, "remaining": ps.stdout.strip()}

    all_passed = all(bool(v["passed"]) for v in results.values())
    manifest = {"image": IMAGE, "all_passed": all_passed, "checks": results}

    out_path = ROOT / "results" / "manifests" / "sandbox_selftest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
