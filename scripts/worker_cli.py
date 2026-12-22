#!/usr/bin/env python3
"""Standalone pre-built binary entrypoint for the Certicom ECCp-131 GPU worker.

Bundled with PyInstaller (--onedir) into ``eccp131-worker`` (Linux/macOS) and
``eccp131-worker.exe`` (Windows) alongside pre-compiled native GPU/CPU libraries.

Usage:
  eccp131-worker --coordinator=https://coord.eccp131.org --worker-id=euler --team=Blue --gpus all
  eccp131-worker --bench [--w 28] [--seconds 10]
  eccp131-worker --version
  eccp131-worker worker --help
"""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

# Ensure repo root is importable when invoked directly as a script
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if not getattr(sys, "frozen", False) and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import eccp131_cluster as c131
import eccp131_solver as s131

_CLUSTER_SUBCOMMANDS = frozenset({
    "coordinator",
    "worker",
    "status",
    "leaderboard",
})


def _build_version_string() -> str:
    ver = (os.environ.get("ECCP131_BUILD_VERSION") or "").strip()
    if not ver:
        vfile = s131.ROOT_DIR / "BUILD_VERSION"
        if vfile.is_file():
            try:
                ver = vfile.read_text(encoding="utf-8").strip()
            except OSError:
                ver = ""
    return ver or "dev"


def _probe_runtime_info() -> dict[str, object]:
    info: dict[str, object] = {
        "version": _build_version_string(),
        "platform": f"{sys.platform}/{platform.machine()}",
        "frozen": bool(getattr(sys, "frozen", False)),
        "native_dir": str(s131.NATIVE_DIR),
        "cpu_replay_abi": None,
        "radix_store_abi": None,
        "cuda_abi": None,
        "cuda_devices": 0,
        "metal_abi": None,
        "metal_devices": 0,
        "vulkan_abi": None,
        "vulkan_devices": 0,
    }
    try:
        cpu = s131.load_eccp131_cpu_replay_lib()
        if cpu is not None:
            info["cpu_replay_abi"] = int(cpu.eccp131_cpu_replay_abi_version())
    except Exception as exc:
        info["cpu_replay_error"] = str(exc)

    try:
        radix = c131.load_eccp131_radix_store_lib()
        if radix is not None:
            info["radix_store_abi"] = int(radix.eccp131_radix_store_abi_version())
    except Exception as exc:
        info["radix_store_error"] = str(exc)

    if sys.platform == "darwin":
        if s131.native_lib_path("eccp131_metal").exists():
            try:
                mlib = s131.load_eccp131_metal_lib()
                info["metal_abi"] = int(mlib.eccp131_metal_abi_version())
                info["metal_devices"] = max(0, int(mlib.eccp131_metal_device_count()))
            except Exception as exc:
                info["metal_error"] = str(exc)
    else:
        if s131.native_lib_path("eccp131_cuda").exists():
            try:
                clib = s131.load_eccp131_cuda_lib()
                info["cuda_abi"] = int(clib.eccp131_cuda_abi_version())
                info["cuda_devices"] = max(0, int(clib.eccp131_cuda_device_count()))
            except Exception as exc:
                info["cuda_error"] = str(exc)

    if s131.native_lib_path("eccp131_vulkan").exists():
        try:
            vlib = s131.load_eccp131_vulkan_lib()
            info["vulkan_abi"] = int(vlib.eccp131_vulkan_abi_version())
            info["vulkan_devices"] = max(0, int(vlib.eccp131_vulkan_device_count()))
        except Exception as exc:
            info["vulkan_error"] = str(exc)
    return info


def _print_help(prog: str) -> None:
    exe = Path(prog).name or "eccp131-worker"
    print(
        f"ECCp-131 Distributed GPU Worker ({_build_version_string()})\n"
        f"\n"
        f"Quick start (joins the public search at https://eccp131.org):\n"
        f"  {exe} --coordinator=https://coord.eccp131.org --worker-id=euler --team=Blue --gpus all\n"
        f"\n"
        f"Benchmark & self-verify your GPU:\n"
        f"  {exe} --bench\n"
        f"\n"
        f"Check native libraries & detected GPUs:\n"
        f"  {exe} --version\n"
        f"\n"
        f"All cluster subcommands ({', '.join(sorted(_CLUSTER_SUBCOMMANDS))}):\n"
        f"  {exe} worker --help\n"
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    prog = sys.argv[0] if sys.argv else "eccp131-worker"
    if not args or args[0] in ("-h", "--help"):
        _print_help(prog)
        return 0
    if args[0] in ("-V", "--version"):
        if len(args) > 1:
            print(
                f"error: unexpected arguments for {args[0]}: {' '.join(args[1:])}",
                file=sys.stderr,
            )
            return 2
        info = _probe_runtime_info()
        print(
            f"eccp131-worker {info['version']} ({info['platform']}) | "
            f"cpu_abi={info['cpu_replay_abi']} radix_abi={info['radix_store_abi']} "
            f"cuda_abi={info['cuda_abi']} (gpus={info['cuda_devices']}) "
            f"metal_abi={info['metal_abi']} (gpus={info['metal_devices']}) "
            f"vulkan_abi={info['vulkan_abi']} (gpus={info['vulkan_devices']})"
        )
        for k in ("cpu_replay_error", "radix_store_error", "cuda_error", "metal_error", "vulkan_error"):
            if k in info:
                print(f"  warning: {k}: {info[k]}", file=sys.stderr)
        return 0
    if args[0] == "--bench":
        return int(s131.main(args) or 0)
    if args[0] == "bench":
        return int(s131.main(["--bench", *args[1:]]) or 0)
    if args[0] in _CLUSTER_SUBCOMMANDS:
        return int(c131.main(args) or 0)
    if args[0].startswith("-"):
        has_coord = any(a == "--coordinator" or a.startswith("--coordinator=") for a in args)
        if "--bench" in args and not has_coord:
            return int(s131.main(args) or 0)
        return int(c131.main(["worker", *args]) or 0)
    choices = ", ".join(sorted(_CLUSTER_SUBCOMMANDS | {"bench"}))
    print(
        f"error: unknown command {args[0]!r} (choose from: {choices}; or pass --help)",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
