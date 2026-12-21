#!/usr/bin/env python3
"""Host-side SSH bridge evaluator for running NanoClimb + `agy` locally on macOS
while executing CUDA compilation, tests, thermal benchmarks, and compute-sanitizer
on a remote RTX 5090 host (e.g. Vast.ai).

Zero LLM / Google OAuth credentials ever touch the remote GPU host; only the
validated regular candidate source file(s) (`native/eccp131_cuda.cu` for Track A,
or `cpu_ref.c` + `kernel.cu` for Track B) are copied to a mode-0700 throwaway
directory on the GPU box.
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


def _ssh_base(ssh_key: str | None, ssh_port: int) -> list[str]:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-p", str(ssh_port),
    ]
    if ssh_key:
        cmd.extend(["-o", "IdentitiesOnly=yes", "-i", ssh_key])
    return cmd


def _scp_base(ssh_key: str | None, ssh_port: int) -> list[str]:
    cmd = [
        "scp",
        "-q",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-P", str(ssh_port),
    ]
    if ssh_key:
        cmd.extend(["-o", "IdentitiesOnly=yes", "-i", ssh_key])
    return cmd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Remote SSH GPU evaluator bridge for NanoClimb")
    ap.add_argument("--track", choices=("a", "b"), required=True)
    ap.add_argument("--ssh-host", required=True, help="Remote SSH target, e.g. root@<GPU_IP>")
    ap.add_argument("--ssh-port", type=int, default=22)
    ap.add_argument("--ssh-key", type=str, default=None)
    ap.add_argument("--remote-repo", type=str, default="/workspace/ECCp-131-solver")
    ap.add_argument("--mode", choices=("spot", "electricity"), default="spot")
    ap.add_argument("--w", type=int, default=28)
    ap.add_argument("--batches", type=str, default="10,12,14,16")
    ap.add_argument("--steps-per-call", type=int, default=4096)
    ap.add_argument("--screen-seconds", type=float, default=4.0)
    ap.add_argument("--warmup-seconds", type=float, default=15.0)
    ap.add_argument("--measure-seconds", type=float, default=30.0)
    ap.add_argument("--cuda-arch", type=str, default="sm_120")
    ap.add_argument("--gpu-pool", type=str, default="0")
    ap.add_argument("--num-gpus", type=int, default=1000)
    ap.add_argument("--spot-rate", type=float, default=0.25)
    ap.add_argument("--kwh-usd", type=float, default=0.10)
    ap.add_argument("--min-watts", type=float, default=None)
    ap.add_argument("--min-active-pct", type=float, default=95.0)
    ap.add_argument("--dp-replay-samples", type=int, default=16)
    ap.add_argument("--test-scope", choices=("cuda", "all"), default="cuda")
    ap.add_argument("--require-warpspec", action="store_true")
    ap.add_argument("--sanitizer", choices=("on-improvement", "always", "never"), default="on-improvement")
    ap.add_argument("--remote-lock-dir", type=str, default="/tmp/eccp131_nanoclimb_locks")
    ap.add_argument("--remote-best-score-file", type=str, default=None)
    ap.add_argument("--eval-timeout", type=int, default=1200)
    ap.add_argument("candidate_dir", nargs="?", default=".")
    args = ap.parse_args(argv)

    try:
        ssh_host = _validate_ssh_host(args.ssh_host)
    except ValueError as exc:
        sys.stderr.write(f"[eval_remote_ssh] {exc}\n")
        return 1

    cand_dir = Path(args.candidate_dir).resolve()
    if args.track == "a":
        local_files = [cand_dir / "native" / "eccp131_cuda.cu"]
        if not local_files[0].exists():
            alt = cand_dir / "eccp131_cuda.cu"
            if alt.exists():
                local_files = [alt]
    else:
        local_files = [cand_dir / "cpu_ref.c", cand_dir / "kernel.cu"]

    validated_files: list[Path] = []
    for lf in local_files:
        try:
            validated_files.append(validate_candidate_source(lf, allowed_root=cand_dir))
        except ValueError as exc:
            sys.stderr.write(f"[eval_remote_ssh] Candidate validation failed: {exc}\n")
            return 1

    ssh_cmd = _ssh_base(args.ssh_key, args.ssh_port)
    scp_cmd = _scp_base(args.ssh_key, args.ssh_port)
    best_file = (
        args.remote_best_score_file
        or f"/tmp/eccp131_remote_best_track_{args.track}_{args.mode}_w{args.w}.json"
    )

    remote_tmp: str | None = None
    active_proc: subprocess.Popen | None = None

    def _cleanup_remote() -> None:
        nonlocal remote_tmp
        target_tmp = remote_tmp
        remote_tmp = None
        if not target_tmp:
            return
        q_tmp = shlex.quote(target_tmp)
        cleanup_cmd = (
            f"if [ -f {q_tmp}/pid ]; then "
            f"p=$(cat {q_tmp}/pid 2>/dev/null); "
            "case \"$p\" in ''|0|1|*[!0-9]*) ;; *) "
            "if pgrep -g \"$p\" >/dev/null 2>&1; then "
            "kill -TERM -- -\"$p\" 2>/dev/null || true; "
            "sleep 1; "
            "kill -KILL -- -\"$p\" 2>/dev/null || true; "
            "elif kill -0 \"$p\" 2>/dev/null || pgrep -P \"$p\" >/dev/null 2>&1; then "
            "pkill -TERM -P \"$p\" 2>/dev/null || true; "
            "kill -TERM \"$p\" 2>/dev/null || true; "
            "sleep 1; "
            "pkill -KILL -P \"$p\" 2>/dev/null || true; "
            "kill -KILL \"$p\" 2>/dev/null || true; "
            "fi;; esac; fi; "
            f"rm -rf {q_tmp}"
        )
        try:
            subprocess.run(
                [*ssh_cmd, "--", ssh_host, cleanup_cmd],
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
        # 1. Create mode-0700 remote throwaway directory via mktemp -d
        mk = subprocess.run(
            [*ssh_cmd, "--", ssh_host, f"mktemp -d /tmp/nc_eval_{args.track}_XXXXXX"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        mk_lines = [ln.strip() for ln in mk.stdout.splitlines() if ln.strip()]
        last_line = mk_lines[-1] if mk_lines else ""
        if mk.returncode != 0 or not re.fullmatch(r"/tmp/nc_eval_[ab]_[A-Za-z0-9]{6,}", last_line):
            sys.stderr.write(f"[eval_remote_ssh] SSH mktemp failed:\n{mk.stderr}\n")
            return 1
        remote_tmp = last_line

        # 2. Upload ONLY validated candidate source file(s)
        up = subprocess.run(
            [*scp_cmd, "--", *(str(f) for f in validated_files), f"{ssh_host}:{remote_tmp}/"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        if up.returncode != 0:
            sys.stderr.write(f"[eval_remote_ssh] SCP upload failed:\n{up.stderr}\n")
            return 1

        # 3. Execute host-isolated evaluator on remote GPU host
        common_flags = (
            f"--mode {shlex.quote(args.mode)} --w {args.w} "
            f"--warmup-seconds {args.warmup_seconds:g} "
            f"--measure-seconds {args.measure_seconds:g} "
            f"--cuda-arch {shlex.quote(args.cuda_arch)} "
            f"--gpu-pool {shlex.quote(args.gpu_pool)} "
            f"--lock-dir {shlex.quote(args.remote_lock_dir)} "
            f"--num-gpus {args.num_gpus} "
            f"--spot-rate {args.spot_rate:g} --kwh-usd {args.kwh_usd:g} "
            f"--min-active-pct {args.min_active_pct:g} "
            f"--dp-replay-samples {args.dp_replay_samples} "
            f"--sanitizer {shlex.quote(args.sanitizer)} "
            f"--best-score-file {shlex.quote(best_file)} "
        )
        if args.min_watts is not None:
            common_flags += f"--min-watts {args.min_watts:g} "

        eval_timeout_sec = max(60, int(args.eval_timeout))
        if args.track == "a":
            extra_a = (
                f"--batches {shlex.quote(args.batches)} "
                f"--screen-seconds {args.screen_seconds:g} "
                f"--test-scope {shlex.quote(args.test_scope)} "
            )
            if args.require_warpspec:
                extra_a += "--require-warpspec "
            inner_cmd = (
                f"python3 -u nanoclimb/eval_track_a.py {common_flags}{extra_a}"
                f"{shlex.quote(remote_tmp + '/eccp131_cuda.cu')}"
            )
        else:
            inner_cmd = (
                f"python3 -u nanoclimb/eval_track_b.py {common_flags}"
                f"--steps-per-call {args.steps_per_call} "
                f"{shlex.quote(remote_tmp)}"
            )

        q_pid = shlex.quote(remote_tmp + "/pid")
        remote_eval = (
            f"cd {shlex.quote(args.remote_repo)} && "
            f"echo $$ > {q_pid} && "
            f"exec timeout -k 10 {eval_timeout_sec} {inner_cmd}"
        )

        active_proc = subprocess.Popen([*ssh_cmd, "--", ssh_host, remote_eval])
        try:
            return active_proc.wait(timeout=eval_timeout_sec + 30)
        except subprocess.TimeoutExpired:
            active_proc.terminate()
            try:
                active_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                active_proc.kill()
            sys.stderr.write(f"[eval_remote_ssh] Remote evaluation timed out after {eval_timeout_sec}s\n")
            return 124
    finally:
        _cleanup_remote()


if __name__ == "__main__":
    raise SystemExit(main())
