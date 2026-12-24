#!/usr/bin/env python3
"""Run Yosys area-only standard-cell & FPGA synthesis across ECC ASIC configs.

Extracts exact Gate Equivalents (kGE), cell & DFF counts for cmos_ge, SKY130
(sky130_fd_sc_hd area subset), and ASAP7 (7.5-track FinFET area proxy), plus
Xilinx FPGA LUT/FF/DSP48 counts directly from Yosys `stat -json`.

Writes structured telemetry to hw/build/synth/results.json.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HW_DIR = Path(__file__).resolve().parents[1]
RTL_DIR = HW_DIR / "rtl"
SYNTH_DIR = HW_DIR / "synth"
OUT_DIR = HW_DIR / "build" / "synth"


def _resolve_yosys() -> str:
    env_val = os.environ.get("YOSYS")
    if env_val:
        return env_val
    local = HW_DIR / ".tools" / "oss-cad-suite" / "bin" / "yosys"
    if local.is_file():
        return str(local)
    found = shutil.which("yosys")
    if found:
        return found
    raise FileNotFoundError("Could not locate `yosys` (checked $YOSYS, hw/.tools, and $PATH)")


YOSYS = _resolve_yosys()

ALL_RTL = [
    RTL_DIR / "ecc_mod_addsub.sv",
    RTL_DIR / "ecc_mont_mul.sv",
    RTL_DIR / "ecc_mod_inv.sv",
    RTL_DIR / "ecc_rho_core.sv",
    RTL_DIR / "ecc_spi_top.sv",
    HW_DIR / "asic" / "sky130_tt" / "tt_um_eccp131_rho.sv",
]


@dataclass
class SynthResult:
    label: str
    top: str
    params: dict[str, int]
    ge: float
    kge: float
    cells: int
    dffs: int
    sky130_um2: float
    sky130_cells: int
    sky130_dffs: int
    asap7_um2: float
    asap7_cells: int
    asap7_dffs: int
    xilinx_family: str
    xilinx_luts: int
    xilinx_ffs: int
    xilinx_dsp48: int


def _run_yosys_lib(top: str, params: dict[str, int], lib: Path) -> tuple[float, int, int]:
    files_str = " ".join(str(p) for p in ALL_RTL)
    chparams = " ".join(f"-chparam {k} {v}" for k, v in params.items())
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        json_path = Path(tf.name)
    try:
        script = (
            f"read_verilog -sv {files_str}; "
            f"hierarchy -check -top {top} {chparams}; "
            f"synth -top {top} -flatten; "
            f"dfflibmap -liberty {lib}; "
            f"abc -liberty {lib}; "
            f"opt_clean -purge; "
            f"tee -q -o {json_path} stat -json -liberty {lib}"
        )
        subprocess.run(
            [YOSYS, "-q", "-p", script],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(json_path.read_text())
        design = data["design"]
        area = float(design.get("area", 0.0))
        cells = int(design.get("num_cells", 0))
        by_type = design.get("num_cells_by_type", {})
        dffs = sum(
            int(cnt)
            for name, cnt in by_type.items()
            if "DFF" in name.upper() or name.lower().startswith("sky130_fd_sc_hd__df")
        )
        return area, cells, dffs
    finally:
        json_path.unlink(missing_ok=True)


def _run_yosys_xilinx(top: str, params: dict[str, int], family: str = "xcup") -> tuple[str, int, int, int]:
    files_str = " ".join(str(p) for p in ALL_RTL)
    chparams = " ".join(f"-chparam {k} {v}" for k, v in params.items())
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        json_path = Path(tf.name)
    try:
        script = (
            f"read_verilog -sv {files_str}; "
            f"hierarchy -check -top {top} {chparams}; "
            f"synth_xilinx -family {family} -top {top} -flatten; "
            f"tee -q -o {json_path} stat -json"
        )
        subprocess.run(
            [YOSYS, "-q", "-p", script],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(json_path.read_text())
        by_type = data["design"].get("num_cells_by_type", {})
        luts = sum(int(v) for k, v in by_type.items() if k.startswith("LUT"))
        ffs = sum(int(v) for k, v in by_type.items() if k.startswith("FD"))
        dsps = sum(int(v) for k, v in by_type.items() if k.startswith("DSP48"))
        return family, luts, ffs, dsps
    finally:
        json_path.unlink(missing_ok=True)


def _synth_one(item: tuple[str, str, dict[str, int]]) -> SynthResult:
    label, top, params = item
    lib_ge = SYNTH_DIR / "cmos_ge.lib"
    lib_sky = SYNTH_DIR / "sky130_hd_subset.lib"
    lib_asap = SYNTH_DIR / "asap7_7p5t_subset.lib"

    ge, cells, dffs = _run_yosys_lib(top, params, lib_ge)
    sky_um2, sky_cells, sky_dffs = _run_yosys_lib(top, params, lib_sky)
    asap_um2, asap_cells, asap_dffs = _run_yosys_lib(top, params, lib_asap)
    xfam, luts, ffs, dsps = _run_yosys_xilinx(top, params, family="xcup")

    return SynthResult(
        label=label,
        top=top,
        params=params,
        ge=round(ge, 1),
        kge=round(ge / 1000.0, 2),
        cells=cells,
        dffs=dffs,
        sky130_um2=round(sky_um2, 1),
        sky130_cells=sky_cells,
        sky130_dffs=sky_dffs,
        asap7_um2=round(asap_um2, 2),
        asap7_cells=asap_cells,
        asap7_dffs=asap_dffs,
        xilinx_family=xfam,
        xilinx_luts=luts,
        xilinx_ffs=ffs,
        xilinx_dsp48=dsps,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets: list[tuple[str, str, dict[str, int]]] = [
        ("ecc_mod_addsub (144b)", "ecc_mod_addsub", {"MAX_BITS": 144}),
        ("ecc_mod_addsub (256b)", "ecc_mod_addsub", {"MAX_BITS": 256}),
        ("ecc_mont_mul (144b, W=16)", "ecc_mont_mul", {"MAX_BITS": 144, "LIMB_W": 16}),
        ("ecc_mont_mul (160b, W=32)", "ecc_mont_mul", {"MAX_BITS": 160, "LIMB_W": 32}),
        ("ecc_mont_mul (192b, W=64)", "ecc_mont_mul", {"MAX_BITS": 192, "LIMB_W": 64}),
        ("ecc_mont_mul (256b, W=32)", "ecc_mont_mul", {"MAX_BITS": 256, "LIMB_W": 32}),
        ("ecc_mont_mul (256b, W=64)", "ecc_mont_mul", {"MAX_BITS": 256, "LIMB_W": 64}),
        ("ecc_mod_inv (144b, 0-mul)", "ecc_mod_inv", {"MAX_BITS": 144}),
        ("ecc_mod_inv (256b, 0-mul)", "ecc_mod_inv", {"MAX_BITS": 256}),
        ("ecc_rho_core (144b, W=16)", "ecc_rho_core", {"MAX_BITS": 144, "LIMB_W": 16, "TABLE_BITS": 8}),
        ("ecc_rho_core (160b, W=32)", "ecc_rho_core", {"MAX_BITS": 160, "LIMB_W": 32, "TABLE_BITS": 8}),
        ("ecc_rho_core (192b, W=64)", "ecc_rho_core", {"MAX_BITS": 192, "LIMB_W": 64, "TABLE_BITS": 8}),
        ("ecc_rho_core (256b, W=32)", "ecc_rho_core", {"MAX_BITS": 256, "LIMB_W": 32, "TABLE_BITS": 8}),
        ("ecc_rho_core (256b, W=64)", "ecc_rho_core", {"MAX_BITS": 256, "LIMB_W": 64, "TABLE_BITS": 8}),
        ("tt_um_eccp131_rho (64b, W=16, T=3)", "tt_um_eccp131_rho", {}),
    ]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_synth_one, targets))

    print(
        f"{'Module / Config':<36} | {'kGE':>7} | {'DFFs':>6} | "
        f"{'SKY130 mm2':>10} | {'ASAP7 mm2':>10} | {'XCUP LUT/FF/DSP':>16}"
    )
    print("-" * 102)
    for res in results:
        print(
            f"{res.label:<36} | {res.kge:7.2f} | {res.dffs:6d} | "
            f"{res.sky130_um2/1e6:10.4f} | {res.asap7_um2/1e6:10.5f} | "
            f"{res.xilinx_luts:>5d}/{res.xilinx_ffs:>5d}/{res.xilinx_dsp48:>2d}"
        )

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps([asdict(r) for r in results], indent=2))
    print(f"\nSaved synthesis telemetry to {out_path}")


if __name__ == "__main__":
    main()
