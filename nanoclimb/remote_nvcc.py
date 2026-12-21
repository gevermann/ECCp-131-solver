#!/usr/bin/env python3
"""Lightweight remote CUDA compile & ptxas check wrapper for staged macOS workspaces.

Allows `agy` workers editing CUDA files locally on macOS to run `make` and get
real `nvcc --ptxas-options=-v` diagnostics (errors, warnings, register counts,
and spill bytes) from the remote GPU host before invoking `nanoclimb-eval`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys

HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from cost_model import validate_candidate_source  # noqa: E402


def _validate_ssh_host(ssh_host: str) -> str:
    host = ssh_host.strip()
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError(f"Invalid --ssh-host value: {ssh_host!r}")
    return host


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Remote nvcc compile & ptxas diagnostic helper")
    ap.add_argument("--track", choices=("a", "b"), required=True)
    ap.add_argument("--ssh-host", required=True)
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--ssh-key", type=str, default=None)
    ap.add_argument("--remote-repo", type=str, default="/workspace/ECCp-131-solver")
    ap.add_argument("--cuda-arch", type=str, default="sm_120")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("workdir", nargs="?", default=".")
    args = ap.parse_args(argv)

    try:
        ssh_host = _validate_ssh_host(args.ssh_host)
    except ValueError as exc:
        sys.stderr.write(f"[remote_nvcc] {exc}\n")
        return 1

    wd = Path(args.workdir).resolve()
    if args.track == "a":
        files = [wd / "native" / "eccp131_cuda.cu"]
    else:
        files = [wd / "cpu_ref.c", wd / "kernel.cu"]

    validated_files: list[Path] = []
    for f in files:
        try:
            validated_files.append(validate_candidate_source(f, allowed_root=wd))
        except ValueError as exc:
            sys.stderr.write(f"[remote_nvcc] Source validation failed: {exc}\n")
            return 1

    ssh_cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-p", str(args.ssh_port),
    ]
    scp_cmd = [
        "scp",
        "-q",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-P", str(args.ssh_port),
    ]
    if args.ssh_key:
        ssh_cmd.extend(["-o", "IdentitiesOnly=yes", "-i", args.ssh_key])
        scp_cmd.extend(["-o", "IdentitiesOnly=yes", "-i", args.ssh_key])

    remote_tmp: str | None = None
    active_proc: subprocess.Popen | None = None

    def _cleanup_remote() -> None:
        nonlocal remote_tmp
        target_tmp = remote_tmp
        remote_tmp = None
        if not target_tmp:
            return
        try:
            subprocess.run(
                [*ssh_cmd, "--", ssh_host, f"rm -rf {shlex.quote(target_tmp)}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        except Exception:
            pass

    def _handle_sig(signum, _frame):
        if active_proc is not None and active_proc.poll() is None:
            try:
                active_proc.terminate()
                active_proc.wait(timeout=5)
            except Exception:
                try:
                    active_proc.kill()
                except Exception:
                    pass
        _cleanup_remote()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        mk = subprocess.run(
            [*ssh_cmd, "--", ssh_host, f"mktemp -d /tmp/nc_compile_{args.track}_XXXXXX"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        mk_lines = [ln.strip() for ln in mk.stdout.splitlines() if ln.strip()]
        last_line = mk_lines[-1] if mk_lines else ""
        if mk.returncode != 0 or not re.fullmatch(r"/tmp/nc_compile_[ab]_[A-Za-z0-9]{6,}", last_line):
            sys.stderr.write(f"[remote_nvcc] SSH mktemp failed:\n{mk.stderr}\n")
            return 1
        remote_tmp = last_line

        up = subprocess.run(
            [*scp_cmd, "--", *(str(f) for f in validated_files), f"{ssh_host}:{remote_tmp}/"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        if up.returncode != 0:
            sys.stderr.write(f"[remote_nvcc] SCP upload failed:\n{up.stderr}\n")
            return 1

        if args.track == "a":
            build_cmd = (
                f"nvcc --threads 0 -O3 -arch={shlex.quote(args.cuda_arch)} -std=c++17 "
                f"-Xcompiler -fPIC,-Wall,-Wextra --ptxas-options=-v --shared "
                f"{shlex.quote(remote_tmp + '/eccp131_cuda.cu')} -o {shlex.quote(remote_tmp + '/lib.so')}"
            )
        else:
            hdr_dir = shlex.quote(args.remote_repo + "/nanoclimb/track_b")
            build_cmd = (
                f"cc -O3 -std=c11 -Wall -Wextra -fPIC -shared -I{hdr_dir} "
                f"{shlex.quote(remote_tmp + '/cpu_ref.c')} -o {shlex.quote(remote_tmp + '/libcpu.so')} && "
                f"nvcc --threads 0 -O3 -arch={shlex.quote(args.cuda_arch)} -std=c++17 "
                f"-Xcompiler -fPIC,-Wall,-Wextra --ptxas-options=-v --shared -I{hdr_dir} "
                f"{shlex.quote(remote_tmp + '/kernel.cu')} -o {shlex.quote(remote_tmp + '/libgpu.so')}"
            )
        compile_timeout = max(30, int(args.timeout))
        active_proc = subprocess.Popen([*ssh_cmd, "--", ssh_host, build_cmd])
        try:
            return active_proc.wait(timeout=compile_timeout)
        except subprocess.TimeoutExpired:
            active_proc.terminate()
            try:
                active_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                active_proc.kill()
            sys.stderr.write(f"[remote_nvcc] Remote compile timed out after {compile_timeout}s\n")
            return 124
    finally:
        _cleanup_remote()


if __name__ == "__main__":
    raise SystemExit(main())
