"""Shared cocotb + Verilator testbench runner helper (sandbox-safe, uses hw/.tools)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Sequence

from cocotb_tools.runner import get_runner

HW_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HW_DIR.parent
RTL_DIR = HW_DIR / "rtl"
TOOLS_BIN = HW_DIR / ".tools" / "oss-cad-suite" / "bin"
VENV_BIN = HW_DIR / ".venv" / "bin"
BUILD_ROOT = HW_DIR / "build" / "sim"


def ensure_eda_path() -> None:
    parts = os.environ.get("PATH", "").split(os.pathsep)
    # Keep hw/.venv/bin ahead of oss-cad-suite/bin so `python3` resolves to the
    # cocotb venv Python rather than oss-cad-suite's bundled Python 3.11.
    for d in (TOOLS_BIN, VENV_BIN):
        if d.is_dir():
            s = str(d)
            if s in parts:
                parts.remove(s)
            parts.insert(0, s)
    os.environ["PATH"] = os.pathsep.join(parts)


def run_verilator_tb(
    *,
    build_name: str,
    sources: Sequence[Path],
    hdl_toplevel: str,
    test_module: str,
    parameters: Mapping[str, int] | None = None,
    extra_env: Mapping[str, str] | None = None,
    waves: bool = False,
) -> None:
    ensure_eda_path()
    runner = get_runner("verilator")
    build_dir = BUILD_ROOT / build_name
    build_dir.mkdir(parents=True, exist_ok=True)

    runner.build(
        sources=[Path(s) for s in sources],
        hdl_toplevel=hdl_toplevel,
        parameters=dict(parameters or {}),
        build_dir=build_dir,
        build_args=["-Wall", "--Wno-TIMESCALEMOD"],
        always=False,
        waves=waves,
    )

    env = {"PYTHONPATH": str(REPO_ROOT)}
    if extra_env:
        env.update(extra_env)

    runner.test(
        hdl_toplevel=hdl_toplevel,
        test_module=test_module,
        build_dir=build_dir,
        extra_env=env,
        waves=waves,
    )
