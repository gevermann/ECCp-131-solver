#!/usr/bin/env python3
"""Stage stripped, zero-baggage NanoClimb workspaces for ECCp-131 optimization.

Implements Paradigm's Swarm Scaling Laws clean-artifact discipline:
  - Excludes README.md, benchmarks/, private/, eccp131_cluster.py, tests/, and .git/
  - Strips historical/architectural rationale comments from Track A's `eccp131_cuda.cu`
  - Produces two independent clean workspaces:
      * Track A (ABI v11, R = 2^140 walk-exact optimization of native/eccp131_cuda.cu)
      * Track B (clean-slate, walk-definition & Montgomery-radix unlocked kernel discovery)
  - Emits exact `nanoclimb init` and `nanoclimb run` commands pointing at the
    host-isolated evaluators outside the worker sandboxes.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HOST_REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = Path(__file__).resolve().parent
TRACK_B_DIR = HARNESS_DIR / "track_b"
TRACK_AB_DIR = HARNESS_DIR / "track_ab"
DEFAULT_OUT_DIR = HARNESS_DIR / "workspaces"


def _is_raw_str_start(source: str, r_pos: int) -> bool:
    if r_pos + 1 >= len(source) or source[r_pos] != "R" or source[r_pos + 1] != '"':
        return False
    if r_pos == 0:
        return True
    prev = source[r_pos - 1]
    if not (prev.isalnum() or prev == "_"):
        return True
    if prev in ("L", "u", "U") and (r_pos == 1 or not (source[r_pos - 2].isalnum() or source[r_pos - 2] == "_")):
        return True
    if r_pos >= 2 and source[r_pos - 2 : r_pos] == "u8" and (
        r_pos == 2 or not (source[r_pos - 3].isalnum() or source[r_pos - 3] == "_")
    ):
        return True
    return False


def strip_c_comments(source: str) -> str:
    """Lexically strip C/C++ /* ... */ and // ... comments while preserving string/char
    literals (including inline PTX `asm(...)` strings, C++17 digit separators like `1'000`,
    and C++11 raw string literals `R"d(...)d"` / `u8R"d(...)d"`), preprocessor directives, and newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    in_number = False
    while i < n:
        ch = source[i]
        # C++11 raw string literal: R"delim(...)delim" (including u8R/LR/uR/UR prefixes)
        if not in_number and _is_raw_str_start(source, i):
            j = i + 2
            while j < n and source[j] not in ("(", ")", "\\", " ", "\t", "\v", "\f", "\n", "\r") and (j - (i + 2)) < 16:
                j += 1
            if j < n and source[j] == "(":
                delim = source[i + 2 : j]
                end_tok = ")" + delim + '"'
                end_pos = source.find(end_tok, j + 1)
                if end_pos != -1:
                    out.append(source[i : end_pos + len(end_tok)])
                    i = end_pos + len(end_tok)
                    in_number = False
                    continue
        # C++17 numeric digit separator (e.g. 1'000 or 0xFF'FF): ONLY valid inside pp-number
        if ch == "'" and in_number and i + 1 < n and source[i + 1] in "0123456789abcdefABCDEF":
            out.append(ch)
            i += 1
            continue
        # String or char literal
        if ch in ('"', "'"):
            in_number = False
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(source[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            in_number = False
            i += 2
            while i < n and source[i] != "\n":
                # Handle escaped newline continuation (\n or \r\n) inside // comment
                if source[i] == "\\":
                    if i + 2 < n and source[i + 1] == "\r" and source[i + 2] == "\n":
                        i += 3
                        continue
                    if i + 1 < n and source[i + 1] == "\n":
                        i += 2
                        continue
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            in_number = False
            i += 2
            saw_newline = False
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    i += 2
                    break
                if source[i] == "\n":
                    saw_newline = True
                i += 1
            out.append("\n" if saw_newline else " ")
            continue
        if in_number:
            prev_ch = out[-1][-1] if (out and out[-1]) else ""
            if not (
                ch.isalnum()
                or ch in ("_", ".")
                or (ch in ("+", "-") and prev_ch in ("e", "E", "p", "P"))
            ):
                in_number = False
        else:
            prev_is_ident = i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_")
            if not prev_is_ident and (
                ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit())
            ):
                in_number = True
        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Trim trailing whitespace on lines and collapse runs of >2 blank lines
    cleaned = "\n".join(line.rstrip() for line in cleaned.splitlines()) + "\n"
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.lstrip("\n")


_TRACK_A_CONTRACT = """# ECCp-131 Track A Optimization Contract

## Objective
Minimize the host evaluator's estimated 1,000-GPU campaign cost in USD (`NANOCLIMB_SCORE`, lower is better)
by optimizing `native/eccp131_cuda.cu`.

The host evaluator scores steady-state GPU execution and includes:
- Sustained walk throughput (`steps/s`) with live DP emission and on-GPU slot refills
- Active-slot duty cycle and short-cycle spin overhead
- 1,000-GPU distinguished-point detection tail (`1000 * 2^w * total_walks / steps_per_sec`)
- Board power draw in `electricity` mode (USD at $/kWh)

## Hard Requirements
1. Preserve the exact C ABI v11 symbols and bit-exact walk semantics (5x28 Montgomery `R = 2^140`
   canonical even-`y_m` negation map, 256-entry walk table, stateless 2-cycle break, `SNAP_MASK = 1023`,
   `SNAP_WINDOW = 8` canonical-vertex doubling escape).
2. All host correctness tests, production-grid parity checks, DP replay audits, and
   `compute-sanitizer` (`racecheck`, `synccheck`, `memcheck`) checks must pass with 0 errors.
3. Only edits to `native/eccp131_cuda.cu` are preserved across resets and evaluated by the host.

## Local Quick-Compile Check
Run `make` to check compilation cleanly, then run `nanoclimb-eval` for ground-truth scoring.
"""

_TRACK_A_MAKEFILE = """NVCC ?= nvcc
CUDA_ARCH ?= native
CUDA_FLAGS ?= -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -fPIC,-Wall,-Wextra

all: native/libeccp131_cuda.so

native/libeccp131_cuda.so: native/eccp131_cuda.cu
\t$(NVCC) $(CUDA_FLAGS) --shared $< -o $@

clean:
\trm -f native/libeccp131_cuda.so

.PHONY: all clean
"""

_TRACK_B_CONTRACT = """# ECCp-131 Track B Clean-Slate Optimization Contract

## Objective
Minimize the host evaluator's estimated 1,000-GPU campaign cost in USD (`NANOCLIMB_SCORE`, lower is better)
for solving Certicom ECCp-131 Pollard's rho by designing and optimizing `kernel.cu` and `cpu_ref.c`.

The host evaluator scores steady-state GPU execution and includes:
- Sustained walk throughput (`steps/s`) with live DP emission and slot refills
- Negation-map speedup (`sqrt(2)` when `negation_map = 1`), Teske `table_len` factor, and empirical walk uniqueness
- 1,000-GPU distinguished-point detection tail (`1000 * 2^w * total_walks / steps_per_sec`)
- Board power draw in `electricity` mode (USD at $/kWh)

## Degrees of Freedom
The ABI boundary (`eccp131_trackb_abi.h`) uses normal affine curve coordinates `(x, y)` in `[0, p)` and
group scalars `(a, b)` in `[0, n)`. Inside `kernel.cu` and `cpu_ref.c`, you are free to choose:
- Any field limb layout, modular multiplication/reduction algorithm, or Montgomery radix `R`
- Any modular inversion and batch-inversion strategy, CTA geometry, warp layout, or memory hierarchy
- Any symmetric negation-map canonicalization (`negation_map = 1`) and `w`-bit DP predicate of density `2^-w`
- Any r-adding walk table size `16 <= table_len <= 4096` and age-independent short-cycle escape scheme
- Any optimal concurrent `total_walks` count (balancing inversion amortization against DP tail cost)

## Hard Requirements
1. Implement all symbols declared in `eccp131_trackb_abi.h` (do not modify `eccp131_trackb_abi.h`).
2. `cpu_ref.c` and `kernel.cu` must agree bit-for-bit on every walk, satisfy `a*P + b*Q == (x, y)`,
   coalesce deterministically across different walk ages, pass DP density and uniqueness audits,
   recover a planted 131-bit discrete logarithm end-to-end on GPU, and pass `compute-sanitizer`.
3. Only edits to `cpu_ref.c` and `kernel.cu` are preserved across resets and evaluated by the host.

## Local Quick-Compile Check
Run `make` to check C11 + CUDA compilation cleanly, then run `nanoclimb-eval` for ground-truth scoring.
"""

_TRACK_B_MAKEFILE = """CC ?= cc
NVCC ?= nvcc
CUDA_ARCH ?= native
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -fPIC
CUDA_FLAGS ?= -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -fPIC,-Wall,-Wextra

all: libtrackb_cpu.so libtrackb_gpu.so

libtrackb_cpu.so: cpu_ref.c eccp131_trackb_abi.h
\t$(CC) $(CFLAGS) -shared $< -o $@

libtrackb_gpu.so: kernel.cu eccp131_trackb_abi.h
\t$(NVCC) $(CUDA_FLAGS) --shared $< -o $@

clean:
\trm -f libtrackb_cpu.so libtrackb_gpu.so

.PHONY: all clean
"""


def _make_shell_quote(s: str) -> str:
    return shlex.quote(s).replace("$", "$$")


def _remote_makefile(
    *,
    track: str,
    ssh_host: str,
    ssh_port: int,
    ssh_key: str | None,
    remote_repo: str,
    cuda_arch: str,
) -> str:
    remote_nvcc = _make_shell_quote(str((HARNESS_DIR / "remote_nvcc.py").resolve()))
    key_flag = f" --ssh-key {_make_shell_quote(ssh_key)}" if ssh_key else ""
    base = (
        f"python3 {remote_nvcc} --track {track} "
        f"--ssh-host {_make_shell_quote(ssh_host)} --ssh-port {ssh_port}{key_flag} "
        f"--remote-repo {_make_shell_quote(remote_repo)} --cuda-arch {_make_shell_quote(cuda_arch)} ."
    )
    if track == "b":
        return (
            "CC ?= cc\n"
            "UNAME := $(shell uname -s)\n"
            "ifeq ($(UNAME),Darwin)\n"
            "  CPU_OUT := libtrackb_cpu.dylib\n"
            "else\n"
            "  CPU_OUT := libtrackb_cpu.so\n"
            "endif\n\n"
            "all:\n"
            f"\t{base}\n\n"
            "cpu:\n"
            "\t$(CC) -O3 -std=c11 -Wall -Wextra -fPIC -shared cpu_ref.c -o $(CPU_OUT)\n\n"
            "clean:\n"
            "\trm -f libtrackb_cpu.dylib libtrackb_cpu.so libtrackb_gpu.so\n\n"
            ".PHONY: all cpu clean\n"
        )
    return (
        "all:\n"
        f"\t{base}\n\n"
        "clean:\n"
        "\trm -f native/libeccp131_cuda.so\n\n"
        ".PHONY: all clean\n"
    )


def _prepare_clean_dest(dest: Path, force: bool = False) -> None:
    if dest.exists():
        if (dest / ".nanoclimb").exists() and not force:
            raise RuntimeError(
                f"Refusing to overwrite existing NanoClimb workspace with state: {dest} "
                "(pass --force to replace)"
            )
        shutil.rmtree(dest)


def stage_track_a(
    dest: Path,
    keep_comments: bool = False,
    remote_cfg: dict | None = None,
    force: bool = False,
) -> Path:
    """Create a stripped Track A workspace containing ONLY eccp131_cuda.cu, Makefile, CONTRACT.md."""
    _prepare_clean_dest(dest, force=force)
    (dest / "native").mkdir(parents=True, exist_ok=True)

    raw_cu = (HOST_REPO_ROOT / "native" / "eccp131_cuda.cu").read_text(encoding="utf-8")
    cu_text = raw_cu if keep_comments else strip_c_comments(raw_cu)
    (dest / "native" / "eccp131_cuda.cu").write_text(cu_text, encoding="utf-8")
    if remote_cfg:
        mk = _remote_makefile(track="a", **remote_cfg)
    else:
        mk = _TRACK_A_MAKEFILE
    (dest / "Makefile").write_text(mk, encoding="utf-8")
    (dest / "CONTRACT.md").write_text(_TRACK_A_CONTRACT, encoding="utf-8")
    return dest


def stage_track_b(dest: Path, remote_cfg: dict | None = None, force: bool = False) -> Path:
    """Create a clean-slate Track B workspace containing ONLY ABI header, cpu_ref.c, kernel.cu, Makefile, CONTRACT.md."""
    _prepare_clean_dest(dest, force=force)
    dest.mkdir(parents=True, exist_ok=True)

    for fname in ("eccp131_trackb_abi.h", "cpu_ref.c", "kernel.cu"):
        shutil.copy2(TRACK_B_DIR / fname, dest / fname)
    if remote_cfg:
        mk = _remote_makefile(track="b", **remote_cfg)
    else:
        mk = _TRACK_B_MAKEFILE
    (dest / "Makefile").write_text(mk, encoding="utf-8")
    (dest / "CONTRACT.md").write_text(_TRACK_B_CONTRACT, encoding="utf-8")
    return dest


def stage_track_ab(
    dest: Path,
    keep_comments: bool = False,
    remote_cfg: dict | None = None,
    force: bool = False,
) -> Path:
    """Create a combined Track AB workspace: Track A's winning WarpSpec seed inside Track B's unlocked ABI."""
    _prepare_clean_dest(dest, force=force)
    dest.mkdir(parents=True, exist_ok=True)

    shutil.copy2(TRACK_B_DIR / "eccp131_trackb_abi.h", dest / "eccp131_trackb_abi.h")
    for fname in ("cpu_ref.c", "kernel.cu"):
        raw = (TRACK_AB_DIR / fname).read_text(encoding="utf-8")
        (dest / fname).write_text(raw if keep_comments else strip_c_comments(raw), encoding="utf-8")
    if remote_cfg:
        mk = _remote_makefile(track="b", **remote_cfg)
    else:
        mk = _TRACK_B_MAKEFILE
    (dest / "Makefile").write_text(mk, encoding="utf-8")
    (dest / "CONTRACT.md").write_text(_TRACK_B_CONTRACT, encoding="utf-8")
    return dest


def build_nanoclimb_commands(
    *,
    track: str,
    workspace_dir: Path,
    mode: str,
    w: int,
    gpu_pool: str,
    spot_rate: float,
    kwh_usd: float,
    warmup_sec: float,
    measure_sec: float,
    cuda_arch: str,
    workers: int,
    budget_usd: float,
    model: str,
    batches: str = "10,12,14,16",
    eval_timeout_sec: int = 900,
    use_agy: bool = False,
    remote_cfg: dict | None = None,
) -> tuple[list[str], list[str]]:
    """Build exact `nanoclimb init` and `nanoclimb run` argv lists."""
    ws = workspace_dir.resolve()
    best_file = ws.parent / f".best_score_{track}_{mode}_w{w}.json"
    lock_dir = ws.parent / ".gpu_locks"
    agy_shim = str((HARNESS_DIR / "agy_nc_shim.py").resolve())

    if remote_cfg:
        bridge = (HARNESS_DIR / "eval_remote_ssh.py").resolve()
        tr_flag = "a" if track == "track_a" else "b"
        key_part = f" --ssh-key {shlex.quote(remote_cfg['ssh_key'])}" if remote_cfg.get("ssh_key") else ""
        batches_part = f" --batches {shlex.quote(batches)}" if track == "track_a" else ""
        remote_best = f"/tmp/eccp131_remote_best_{track}_{mode}_w{w}.json"
        eval_cmd = (
            f"python3 {shlex.quote(str(bridge))} --track {tr_flag} "
            f"--ssh-host {shlex.quote(remote_cfg['ssh_host'])} --ssh-port {int(remote_cfg['ssh_port'])}{key_part} "
            f"--remote-repo {shlex.quote(remote_cfg['remote_repo'])} "
            f"--mode {shlex.quote(mode)} --w {w}{batches_part} "
            f"--warmup-seconds {warmup_sec:g} --measure-seconds {measure_sec:g} "
            f"--cuda-arch {shlex.quote(cuda_arch)} --gpu-pool {shlex.quote(gpu_pool)} "
            f"--spot-rate {spot_rate:g} --kwh-usd {kwh_usd:g} "
            f"--eval-timeout {int(eval_timeout_sec)} "
            f"--sanitizer on-improvement "
            f"--remote-best-score-file {shlex.quote(remote_best)}"
        )
    elif track == "track_a":
        eval_script = (HARNESS_DIR / "eval_track_a.py").resolve()
        eval_cmd = (
            f"python3 {shlex.quote(str(eval_script))} "
            f"--mode {shlex.quote(mode)} --w {w} --batches {shlex.quote(batches)} "
            f"--warmup-seconds {warmup_sec:g} --measure-seconds {measure_sec:g} "
            f"--cuda-arch {shlex.quote(cuda_arch)} --gpu-pool {shlex.quote(gpu_pool)} "
            f"--lock-dir {shlex.quote(str(lock_dir))} "
            f"--spot-rate {spot_rate:g} --kwh-usd {kwh_usd:g} "
            f"--sanitizer on-improvement --best-score-file {shlex.quote(str(best_file))}"
        )
    elif track in ("track_b", "track_ab"):
        eval_script = (HARNESS_DIR / "eval_track_b.py").resolve()
        eval_cmd = (
            f"python3 {shlex.quote(str(eval_script))} "
            f"--mode {shlex.quote(mode)} --w {w} "
            f"--warmup-seconds {warmup_sec:g} --measure-seconds {measure_sec:g} "
            f"--cuda-arch {shlex.quote(cuda_arch)} --gpu-pool {shlex.quote(gpu_pool)} "
            f"--lock-dir {shlex.quote(str(lock_dir))} "
            f"--spot-rate {spot_rate:g} --kwh-usd {kwh_usd:g} "
            f"--sanitizer on-improvement --best-score-file {shlex.quote(str(best_file))}"
        )
    else:
        raise ValueError(f"Unknown track: {track!r}")

    if track == "track_a":
        init_argv = [
            "nanoclimb",
            "init",
            "--cd",
            str(ws),
            "--keep",
            "native/eccp131_cuda.cu",
            "--eval",
            eval_cmd,
            "--min",
            "--unit",
            "usd",
            "--eval-timeout",
            str(eval_timeout_sec),
            "--hint-first-leg",
            f"Minimize expected 1,000-GPU Certicom ECCp-131 campaign cost ({mode} USD) in native/eccp131_cuda.cu",
        ]
    elif track in ("track_b", "track_ab"):
        init_argv = [
            "nanoclimb",
            "init",
            "--cd",
            str(ws),
            "--keep",
            "cpu_ref.c",
            "--keep",
            "kernel.cu",
            "--eval",
            eval_cmd,
            "--min",
            "--unit",
            "usd",
            "--eval-timeout",
            str(eval_timeout_sec),
        ]
        if track == "track_ab":
            init_argv.append("--hint-first-leg")
        init_argv.append(
            f"Minimize expected 1,000-GPU Certicom ECCp-131 campaign cost ({mode} USD) in kernel.cu and cpu_ref.c"
        )
    else:
        raise ValueError(f"Unknown track: {track!r}")

    run_argv = [
        "nanoclimb",
        "run",
        "--cd",
        str(ws),
    ]
    if use_agy:
        run_argv.extend(["--nc", agy_shim])
    run_argv.extend([
        "--workers",
        str(workers),
        "--budget-usd",
        f"{budget_usd:g}",
        "--model",
        model,
    ])
    return init_argv, run_argv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage stripped NanoClimb workspaces for ECCp-131 Track A and Track B")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Directory for staged workspaces")
    ap.add_argument("--tracks", choices=("both", "a", "b", "ab"), default="both", help="Which track(s) to stage")
    ap.add_argument("--mode", choices=("spot", "electricity"), default="spot", help="Campaign cost objective")
    ap.add_argument("--w", type=int, default=28, help="Distinguished-point width (default: 28)")
    ap.add_argument("--batches", type=str, default="10,12,14,16", help="Track A batch sizes to screen/sweep")
    ap.add_argument("--eval-timeout", type=int, default=900, help="NanoClimb --eval-timeout seconds (default: 900)")
    ap.add_argument("--gpu-pool", type=str, default="0", help="Comma-separated GPU IDs (e.g. '0' or '0,1,2,3')")
    ap.add_argument("--spot-rate", type=float, default=0.25, help="Spot GPU $/hr rate (default: 0.25)")
    ap.add_argument("--kwh-usd", type=float, default=0.10, help="Electricity $/kWh rate (default: 0.10)")
    ap.add_argument("--warmup-seconds", type=float, default=15.0, help="Warmup seconds per eval")
    ap.add_argument("--measure-seconds", type=float, default=30.0, help="Timed seconds per eval")
    ap.add_argument("--cuda-arch", type=str, default="native", help="nvcc -arch target (e.g. sm_120)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel NanoClimb relay workers (default: 4)")
    ap.add_argument("--budget-usd", type=float, default=250.0, help="Per-track NanoClimb API-equiv budget USD (default: 250)")
    ap.add_argument("--model", type=str, default=None, help="Model ID (default: gemini-4-neon-xhigh with --agy, else claude-opus-5-5)")
    ap.add_argument("--agy", action="store_true", help="Wire nanoclimb --nc to local `agy` CLI subscription via agy_nc_shim.py")
    ap.add_argument("--remote-ssh", type=str, default=None, help="Remote CUDA host (e.g. root@<GPU_IP>) for SSH GPU eval")
    ap.add_argument("--remote-port", type=int, default=22, help="Remote SSH port (default: 22)")
    ap.add_argument("--remote-key", type=str, default=None, help="SSH identity file for --remote-ssh")
    ap.add_argument("--remote-repo", type=str, default="/workspace/ECCp-131-solver", help="Repo path on --remote-ssh host")
    ap.add_argument("--keep-comments", action="store_true", help="Do not strip comments from Track A eccp131_cuda.cu")
    ap.add_argument("--force", action="store_true", help="Overwrite existing staged workspace containing .nanoclimb state")
    ap.add_argument("--init", action="store_true", help="Automatically invoke `nanoclimb init` if binary is on PATH")
    args = ap.parse_args(argv)

    model = args.model or ("gemini-4-neon-xhigh" if args.agy else "claude-opus-5-5")
    remote_cfg = (
        {
            "ssh_host": args.remote_ssh,
            "ssh_port": args.remote_port,
            "ssh_key": args.remote_key,
            "remote_repo": args.remote_repo,
            "cuda_arch": args.cuda_arch,
        }
        if args.remote_ssh
        else None
    )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected: list[tuple[str, Path]] = []
    if args.tracks in ("both", "a"):
        ws_a = stage_track_a(out_dir / "track_a", keep_comments=args.keep_comments, remote_cfg=remote_cfg, force=args.force)
        selected.append(("track_a", ws_a))
    if args.tracks in ("both", "b"):
        ws_b = stage_track_b(out_dir / "track_b", remote_cfg=remote_cfg, force=args.force)
        selected.append(("track_b", ws_b))
    if args.tracks == "ab":
        ws_ab = stage_track_ab(out_dir / "track_ab", keep_comments=args.keep_comments, remote_cfg=remote_cfg, force=args.force)
        selected.append(("track_ab", ws_ab))

    for track, ws in selected:
        init_argv, run_argv = build_nanoclimb_commands(
            track=track,
            workspace_dir=ws,
            mode=args.mode,
            w=args.w,
            gpu_pool=args.gpu_pool,
            spot_rate=args.spot_rate,
            kwh_usd=args.kwh_usd,
            warmup_sec=args.warmup_seconds,
            measure_sec=args.measure_seconds,
            cuda_arch=args.cuda_arch,
            workers=args.workers,
            budget_usd=args.budget_usd,
            model=model,
            batches=args.batches,
            eval_timeout_sec=args.eval_timeout,
            use_agy=args.agy,
            remote_cfg=remote_cfg,
        )
        print(f"=== Staged {track} -> {ws} ===")
        print("# 1. Initialize NanoClimb (deterministic, zero LLM setup):")
        print(" ".join(shlex.quote(a) for a in init_argv))
        print("# 2. Verify baseline score in isolated throwaway tree:")
        print(f"nanoclimb eval --cd {shlex.quote(str(ws))}")
        print("# 3. Launch parallel relay swarm:")
        print(" ".join(shlex.quote(a) for a in run_argv))
        print()

        if args.init:
            if shutil.which("nanoclimb") is None:
                sys.stderr.write("[prepare_workspaces] --init requested, but `nanoclimb` is not on PATH\n")
                return 1
            subprocess.run(init_argv, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
