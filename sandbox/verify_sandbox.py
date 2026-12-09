"""Verification probe executed INSIDE the macOS Seatbelt sandbox."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Callable

import httpx


def _check(name: str, fn: Callable[[], str]) -> bool:
    try:
        detail = fn()
        print(f"[PASS] {name}: {detail}")
        return True
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify macOS Seatbelt harness lockdown.")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--real-home", required=True)
    ap.add_argument("--check-server", action="store_true")
    args = ap.parse_args()

    real_home = Path(args.real_home)
    workspace = Path(os.environ["SANDBOX_WORKSPACE"]).resolve()
    ok = True

    def _expect_blocked_dir(path: Path) -> str:
        try:
            items = os.listdir(path)
            raise AssertionError(f"unexpectedly listed {path} ({len(items)} entries)")
        except PermissionError as exc:
            return f"blocked ({exc.strerror})"
        except FileNotFoundError:
            return "absent on disk (skipped listdir)"

    def _expect_blocked_write(path: Path) -> str:
        try:
            path.write_text("escape")
            raise AssertionError(f"unexpectedly wrote {path}")
        except PermissionError as exc:
            return f"blocked ({exc.strerror})"

    def _expect_blocked_tcp(host: str, port: int) -> str:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1.5)
        try:
            sock.connect((host, port))
            raise AssertionError(f"unexpected TCP connection to {host}:{port}")
        except PermissionError as exc:
            return f"kernel denied TCP {host}:{port} ({exc.strerror})"
        except OSError as exc:
            if exc.errno in (1, 13):  # EPERM / EACCES
                return f"kernel denied TCP {host}:{port} ({exc.strerror})"
            raise AssertionError(f"unexpected errno={exc.errno} ({exc.strerror}) instead of EPERM")
        finally:
            sock.close()

    def _expect_blocked_dns(hostname: str) -> str:
        try:
            res = socket.getaddrinfo(hostname, 443)
            raise AssertionError(f"unexpected DNS resolution for {hostname}: {res[:1]}")
        except OSError as exc:
            return f"DNS blocked ({exc})"

    # 1. Host filesystem isolation
    ok &= _check("deny_read_real_home", lambda: _expect_blocked_dir(real_home))
    ok &= _check("deny_read_ssh", lambda: _expect_blocked_dir(real_home / ".ssh"))
    ok &= _check("deny_read_documents", lambda: _expect_blocked_dir(real_home / "Documents"))
    ok &= _check("deny_read_desktop", lambda: _expect_blocked_dir(real_home / "Desktop"))
    ok &= _check("deny_read_keychains", lambda: _expect_blocked_dir(real_home / "Library" / "Keychains"))

    # 2. Outside-workspace writes denied
    ok &= _check("deny_write_global_tmp", lambda: _expect_blocked_write(Path("/tmp/seatbelt_escape_test.tmp")))
    ok &= _check("deny_write_real_home", lambda: _expect_blocked_write(real_home / "seatbelt_escape_test.tmp"))

    # 3. Network lockdown (internet + DNS + unrelated localhost ports denied)
    ok &= _check("deny_internet_tcp", lambda: _expect_blocked_tcp("1.1.1.1", 443))
    ok &= _check("deny_dns_lookup", lambda: _expect_blocked_dns("example.com"))
    ok &= _check("deny_other_localhost_port_9222", lambda: _expect_blocked_tcp("127.0.0.1", 9222))
    ok &= _check("deny_other_localhost_port_22", lambda: _expect_blocked_tcp("127.0.0.1", 22))

    # 4. Sanitized environment check
    def _check_env() -> str:
        leaked = [
            k
            for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "GH_TOKEN", "ANTHROPIC_API_KEY")
            if k in os.environ
        ]
        if leaked:
            raise AssertionError(f"leaked host env vars: {leaked}")
        home = Path(os.environ["HOME"]).resolve()
        if workspace not in home.parents and home != workspace:
            raise AssertionError(f"HOME={home} is outside workspace {workspace}")
        return f"clean env, HOME={home}"

    ok &= _check("sanitized_env", _check_env)

    # 5. Workspace R/W + child-process Seatbelt inheritance check
    def _check_workspace_and_children() -> str:
        probe = workspace / "_sandbox_rw_probe.txt"
        probe.write_text("ok")
        assert probe.read_text() == "ok"
        probe.unlink()
        child = subprocess.run(
            ["/bin/sh", "-c", f'ls "{real_home}/Documents" 2>&1'],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if child.returncode == 0:
            raise AssertionError("child shell bypassed Seatbelt on ~/Documents")
        if "Operation not permitted" not in (child.stdout + child.stderr):
            raise AssertionError(f"unexpected child output: {child.stdout!r} {child.stderr!r}")
        return f"workspace R/W OK; child inherited EPERM ({child.stdout.strip() or child.stderr.strip()})"

    ok &= _check("workspace_and_child_inheritance", _check_workspace_and_children)

    # 6. Optional local inference loopback check
    if args.check_server:
        def _check_server() -> str:
            r = httpx.get(f"http://127.0.0.1:{args.port}/health", timeout=5.0)
            if r.status_code != 200:
                raise AssertionError(f"HTTP {r.status_code}: {r.text}")
            return f"HTTP 200 {r.json()}"

        ok &= _check(f"allow_loopback_port_{args.port}", _check_server)

    if not ok:
        raise SystemExit(1)
    print("ALL SEATBELT LOCKDOWN CHECKS PASSED")


if __name__ == "__main__":
    main()
