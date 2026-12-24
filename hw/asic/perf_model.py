#!/usr/bin/env python3
"""Physics-calibrated Silicon Area / Power / Performance / Economics Model.

Grounded directly in:
  1. Extracted Yosys area-only synthesis telemetry (hw/build/synth/results.json)
  2. Verilator RTL measured cycles/step (hw/tb/test_rho_core.py)
  3. Measured NVIDIA Blackwell GPU benchmarks from this repository
     (benchmarks/multi_gpu_arbitrage.txt & site/src/pages/gpu.astro):
       - RTX 5090    (4nm, 170 SM, 2.688 GHz, 600.0 W): 34.21 B/s peak (34.14 B/s soak), 57.02 Mst/J
       - RTX 5070 Ti (4nm,  70 SM,            229.2 W): 13.81 B/s (w=28), 60.23 Mst/J, $0.136/hr P25 Vast spot
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

HW_DIR = Path(__file__).resolve().parents[1]
SYNTH_JSON = HW_DIR / "build" / "synth" / "results.json"

# Certicom ECCp-131: exact n = 1.1388 * 2^130 -> sqrt(pi * n / 4) = 3.49e19 raw negation-map steps
# (+1% DP/cycle overhead -> 3.524e19 total raw steps)
ECCP131_EXPECTED_STEPS = 3.524e19
SECONDS_PER_WEEK = 7 * 86400
TARGET_1WEEK_RATE = ECCP131_EXPECTED_STEPS / SECONDS_PER_WEEK  # 58.27 T raw steps/s

# Measured Verilator RTL cycles/step (hw/tb/test_rho_core.py)
RTL_CYCLES_ECCP131 = {
    (144, 16): 711.1,
    (160, 32): 363.1,
    (192, 64): 261.1,
    (256, 32): 363.1,
    (256, 64): 261.1,
}

# Measured GPU references from this repository (benchmarks/multi_gpu_arbitrage.txt)
RTX5090_RATE_BS = 34.21
RTX5090_POWER_W = 600.0
RTX5070TI_RATE_BS = 13.81
RTX5070TI_POWER_W = 229.2
RTX5070TI_SPOT_P25_HR = 0.136   # Vast.ai P25 spot ($0.110 Min / $0.136 P25 / $0.156 P50)


@dataclass(frozen=True)
class ProcessNode:
    name: str
    area_scale_vs_asap7: float  # Logic area relative to extracted ASAP7 proxy area
    util: float                 # Placement utilization (std-cell area / routed core area)
    fmax_arch_a_ghz: float      # Conservative Fmax for unpipelined ~60-FO4 Arch A RTL
    fmax_arch_b_ghz: float      # Fmax for 2-stage pipelined Arch B batched lane
    vdd_nom: float              # Nominal supply voltage (V)
    e_ge_nom_fj: float          # Active switching + clock energy per GE/cycle @ vdd_nom (fJ, Arch B duty)
    arch_a_act_ratio: float     # Idle-gated activity ratio of Arch A vs high-duty Arch B
    leak_nw_per_ge_nom: float   # Static subthreshold leakage per GE @ vdd_nom (nW/GE, indep. of f & activity)
    sram_9kb_mm2: float         # Compiled 256 x 288b (9 KB) shared walk-table SRAM macro (mm2)
    sram_5p4kb_mm2: float       # Compiled 5.4 KB per-core batch SRAM macro (mm2, 0% N3E 6T shrink!)
    sram_pj_per_step: float     # SRAM read/write energy per Pollard step (~18 accesses/step, pJ)
    full_nre_usd: float         # Full mask set + engineering + EDA + OSAT NRE ($)
    wafer_cost_usd: float       # 300mm wafer price ($)
    defect_density_cm2: float   # Defect density D0 (/cm2) for Murphy yield model


# Energy calibration anchored to Bitmain Antminer S21 (TSMC 5nm, ~15.5 pJ/2xSHA256 @ ~0.32V ->
# ~0.065 fJ/GE/cyc @ 0.32V -> scaled by (0.65/0.32)^2 = 4.1x -> ~0.24 fJ/GE/cyc @ 0.65V high-duty!).
NODES = {
    "SKY130 (130nm)": ProcessNode(
        name="SKY130 (130nm)",
        area_scale_vs_asap7=70.8,
        util=0.55,
        fmax_arch_a_ghz=0.0285,  # 35 ns period (matches hw/asic/sky130_tt/config.json)
        fmax_arch_b_ghz=0.050,
        vdd_nom=1.80,
        e_ge_nom_fj=14.0,
        arch_a_act_ratio=0.70,
        leak_nw_per_ge_nom=1.5,
        sram_9kb_mm2=0.45,
        sram_5p4kb_mm2=0.28,
        sram_pj_per_step=450.0,
        full_nre_usd=1_500.0,    # Tiny Tapeout shuttle slot (64-bit demo)
        wafer_cost_usd=0.0,
        defect_density_cm2=0.10,
    ),
    "TSMC 28nm": ProcessNode(
        name="TSMC 28nm",
        area_scale_vs_asap7=7.50,
        util=0.68,
        fmax_arch_a_ghz=0.55,
        fmax_arch_b_ghz=0.80,
        vdd_nom=0.90,
        e_ge_nom_fj=1.10,
        arch_a_act_ratio=0.70,
        leak_nw_per_ge_nom=10.0,
        sram_9kb_mm2=0.028,
        sram_5p4kb_mm2=0.018,
        sram_pj_per_step=48.0,
        full_nre_usd=4_500_000.0,
        wafer_cost_usd=3_500.0,
        defect_density_cm2=0.06,
    ),
    "ASAP7 / 7nm": ProcessNode(
        name="ASAP7 / 7nm",
        area_scale_vs_asap7=1.00,  # Direct extracted ASAP7 proxy area!
        util=0.65,
        fmax_arch_a_ghz=0.833,     # 1200 ps period (matches hw/asic/asap7_7nm/constraint.sdc)
        fmax_arch_b_ghz=1.20,
        vdd_nom=0.70,
        e_ge_nom_fj=0.31,
        arch_a_act_ratio=0.70,
        leak_nw_per_ge_nom=16.0,
        sram_9kb_mm2=0.0055,
        sram_5p4kb_mm2=0.0038,
        sram_pj_per_step=20.0,
        full_nre_usd=15_000_000.0,
        wafer_cost_usd=10_000.0,
        defect_density_cm2=0.08,
    ),
    "TSMC 5nm (N5)": ProcessNode(
        name="TSMC 5nm (N5)",
        area_scale_vs_asap7=0.60,
        util=0.65,
        fmax_arch_a_ghz=1.00,
        fmax_arch_b_ghz=1.40,
        vdd_nom=0.65,
        e_ge_nom_fj=0.22,
        arch_a_act_ratio=0.70,
        leak_nw_per_ge_nom=20.0,
        sram_9kb_mm2=0.0036,
        sram_5p4kb_mm2=0.0024,
        sram_pj_per_step=14.0,
        full_nre_usd=25_000_000.0,  # Masks + engineering + EDA + OSAT tooling
        wafer_cost_usd=16_500.0,
        defect_density_cm2=0.08,
    ),
    "TSMC 3nm (N3E)": ProcessNode(
        name="TSMC 3nm (N3E)",
        area_scale_vs_asap7=0.42,
        util=0.65,
        fmax_arch_a_ghz=1.15,
        fmax_arch_b_ghz=1.60,
        vdd_nom=0.60,
        e_ge_nom_fj=0.16,
        arch_a_act_ratio=0.70,
        leak_nw_per_ge_nom=18.0,
        sram_9kb_mm2=0.0036,        # Honest 0% 6T HD SRAM shrink on TSMC N3E vs N5!
        sram_5p4kb_mm2=0.0024,
        sram_pj_per_step=12.0,
        full_nre_usd=38_000_000.0,
        wafer_cost_usd=22_000.0,
        defect_density_cm2=0.09,
    ),
}


def load_synth() -> dict[str, dict]:
    if not SYNTH_JSON.exists():
        raise FileNotFoundError(
            f"Missing {SYNTH_JSON}. Run `make -C hw synth` first."
        )
    rows = json.loads(SYNTH_JSON.read_text())
    return {r["label"]: r for r in rows}


def good_dies_per_300mm_wafer(die_mm2: float, defect_density_cm2: float) -> float:
    """Gross dies (300mm wafer, 294mm usable diameter) x Murphy yield model."""
    r = 147.0
    gross = (math.pi * r * r) / die_mm2 - (math.pi * 2 * r) / math.sqrt(2.0 * die_mm2)
    a_cm2 = die_mm2 / 100.0
    x = defect_density_cm2 * a_cm2
    y = ((1.0 - math.exp(-x)) / x) ** 2 if x > 1e-6 else 1.0
    return max(1.0, gross * y)


def eval_die(
    *,
    node: ProcessNode,
    core_kge: float,
    core_asap7_mm2: float,
    core_sky130_mm2: float | None,
    cycles_per_step: float,
    die_mm2: float,
    tdp_w: float,
    is_arch_b: bool = False,
    dvfs_vdd: float | None = None,
    dvfs_fmax_ghz: float | None = None,
    cores_per_sram: int = 16,
) -> dict[str, float]:
    """Compute core count, thermal/DVFS-constrained Fmax, power, throughput, and 1-week chips."""
    if node.name.startswith("SKY130") and core_sky130_mm2 is not None:
        raw_cell_mm2 = core_sky130_mm2
    else:
        raw_cell_mm2 = core_asap7_mm2 * node.area_scale_vs_asap7

    sram_extra = node.sram_5p4kb_mm2 if is_arch_b else 0.0
    core_routed_mm2 = (raw_cell_mm2 / node.util) + (node.sram_9kb_mm2 / cores_per_sram) + sram_extra
    usable_mm2 = die_mm2 * 0.85  # Reserve 15% for I/O ring, PLLs, PDN, DP collector NoC
    n_cores = max(1, int(usable_mm2 // core_routed_mm2))

    f_target = dvfs_fmax_ghz if dvfs_fmax_ghz is not None else (
        node.fmax_arch_b_ghz if is_arch_b else node.fmax_arch_a_ghz
    )
    v_op = dvfs_vdd if dvfs_vdd is not None else node.vdd_nom
    v_scale = (v_op / node.vdd_nom) ** 2

    act_ratio = 1.0 if is_arch_b else node.arch_a_act_ratio
    e_ge_op = node.e_ge_nom_fj * act_ratio * v_scale

    # Dynamic logic + clock + SRAM power at f_target (scales linearly with f)
    p_dyn_per_ghz_w = n_cores * (
        core_kge * e_ge_op * 1e-3 + (node.sram_pj_per_step * 1e-3 / cycles_per_step)
    ) * 1.10  # +10% NoC/PLL/IO

    # Static subthreshold leakage depends strictly on transistor count (n_cores * core_kge) and V_op
    # (independent of dynamic switching activity and clock frequency; +15% SRAM/NoC leakage).
    total_ge = n_cores * core_kge * 1000.0
    p_leak_w = total_ge * (node.leak_nw_per_ge_nom * 1e-9) * ((v_op / node.vdd_nom) ** 1.5) * 1.15

    p_total_target = p_dyn_per_ghz_w * f_target + p_leak_w
    if p_total_target > tdp_w:
        avail_dyn = max(0.0, tdp_w - p_leak_w)
        f_eff_ghz = min(f_target, avail_dyn / max(p_dyn_per_ghz_w, 1e-9))
        p_eff_w = p_dyn_per_ghz_w * f_eff_ghz + p_leak_w
    else:
        f_eff_ghz = f_target
        p_eff_w = p_total_target

    steps_per_sec = n_cores * (f_eff_ghz * 1e9) / cycles_per_step
    pj_per_step = (p_eff_w / max(steps_per_sec, 1e-9)) * 1e12
    chips_1wk = math.ceil(TARGET_1WEEK_RATE / steps_per_sec)
    kw_1wk = chips_1wk * p_eff_w / 1000.0
    elec_1wk_usd = kw_1wk * 168.0 * 0.10 * 1.25  # Includes 1.25x datacenter PUE!

    return {
        "core_mm2": core_routed_mm2,
        "n_cores": n_cores,
        "f_eff_ghz": f_eff_ghz,
        "power_w": p_eff_w,
        "bsteps_s": steps_per_sec / 1e9,
        "pj_step": pj_per_step,
        "chips_1wk": chips_1wk,
        "kw_1wk": kw_1wk,
        "elec_1wk_usd": elec_1wk_usd,
    }


def main() -> None:
    synth = load_synth()

    c144_16 = synth["ecc_rho_core (144b, W=16)"]
    c160_32 = synth["ecc_rho_core (160b, W=32)"]
    c192_64 = synth["ecc_rho_core (192b, W=64)"]
    c256_64 = synth["ecc_rho_core (256b, W=64)"]
    mul192_64 = synth["ecc_mont_mul (192b, W=64)"]
    mul256_32 = synth["ecc_mont_mul (256b, W=32)"]
    mul256_64 = synth["ecc_mont_mul (256b, W=64)"]
    inv144 = synth["ecc_mod_inv (144b, 0-mul)"]
    add144 = synth["ecc_mod_addsub (144b)"]
    tt64 = synth["tt_um_eccp131_rho (64b, W=16, T=3)"]

    # Derive 64x64 MAC gate count DIRECTLY from our own Yosys synthesis telemetry!
    # Multiplier comb area scales as W^2 (4x from 32b -> 64b), so delta_comb = 3 * MAC32 -> MAC64 = 4/3 * delta_comb
    comb256_64 = mul256_64["kge"] - mul256_64["dffs"] * 0.005
    comb256_32 = mul256_32["kge"] - mul256_32["dffs"] * 0.005
    mac64_yosys_kge = (4.0 / 3.0) * (comb256_64 - comb256_32)

    # Architecture B: Batched 3-MAC 64-bit Lane (2-stage pipelined CIOS, 2-stream B=32 -> 64 walks in 5.4 KB SRAM)
    #   Area priced consistently from our own Yosys telemetry (conservative vs commercial Booth+FA):
    #   1x ecc_mont_mul(192b,W=64) + 2x derived mac64_yosys_kge + 1x ecc_mod_addsub(144b)
    #   + 1/8 shared ecc_mod_inv(144b) + 12 kGE batch sequencer/muxes
    batch_kge = mul192_64["kge"] + 2.0 * mac64_yosys_kge + add144["kge"] + (inv144["kge"] / 8.0) + 12.0
    batch_asap7_mm2 = (batch_kge / c192_64["kge"]) * (c192_64["asap7_um2"] / 1e6)
    # Honest latency: 6 MontMuls x 15 cyc (2-stage pipelined 3-MAC CIOS) + 185/32 inv + 12 cyc add/sub/SRAM
    batch_cyc_per_step = 108.0

    print("=" * 114)
    print("1. EXTRACTED SYNTHESIS BASELINE (Yosys Area-Only Standard-Cell + Measured Verilator RTL)")
    print("=" * 114)
    for label in (
        "ecc_rho_core (144b, W=16)",
        "ecc_rho_core (160b, W=32)",
        "ecc_rho_core (192b, W=64)",
        "ecc_rho_core (256b, W=32)",
        "ecc_rho_core (256b, W=64)",
        "tt_um_eccp131_rho (64b, W=16, T=3)",
    ):
        r = synth[label]
        p = r["params"]
        cyc_s = (
            f"{RTL_CYCLES_ECCP131[(p['MAX_BITS'], p['LIMB_W'])]:5.1f} cyc/step"
            if p and (p.get("MAX_BITS"), p.get("LIMB_W")) in RTL_CYCLES_ECCP131
            else "64-bit TT demo"
        )
        print(
            f"  {label:<36} | {r['kge']:6.2f} kGE | {r['dffs']:5d} DFFs | "
            f"SKY130={r['sky130_um2']/1e6:7.4f} mm2 | ASAP7={r['asap7_um2']/1e6:8.5f} mm2 | {cyc_s}"
        )
    print(
        f"  [Derived from Yosys] 1x 64x64 MAC = {mac64_yosys_kge:.1f} kGE -> "
        f"Arch B (Batched 3-MAC, 5.4 KB SRAM) = {batch_kge:.1f} kGE @ {batch_cyc_per_step:.0f} cyc/step"
    )
    print(
        f"  [SKY130 shuttle check] tt_um_eccp131_rho = {tt64['sky130_um2']/1e6:.4f} mm2 cells "
        f"(~{tt64['sky130_um2']/1e6/0.60:.3f} mm2 @ 60% util -> 1 mm2 SKY130 MPW; needs external table to fit TT 8x2 ~0.26 mm2)"
    )

    print("\n" + "=" * 114)
    print("2. SILICON SCALING STUDY — BREAKING ECCp-131 IN 1 WEEK (58.27 T raw steps/s = 1,704 RTX 5090s, PUE 1.25x)")
    print("=" * 114)
    print(
        f"{'Target Architecture & Node':<44} | {'Cores':>6} | {'F_eff':>5} | {'Rate':>9} | "
        f"{'Power':>6} | {'pJ/step':>7} | {'Chips(1wk)':>10} | {'1wk Elec':>8}"
    )
    print("-" * 114)

    configs = [
        ("Arch A (RTL 144b/16w) SKY130 1.2mm2 MPW", NODES["SKY130 (130nm)"], c144_16["kge"], c144_16["asap7_um2"] / 1e6, c144_16["sky130_um2"] / 1e6, 711.1, 1.2, 0.25, False, None, None),
        ("Arch A (RTL 160b/32w) 28nm   200mm2",     NODES["TSMC 28nm"],      c160_32["kge"], c160_32["asap7_um2"] / 1e6, None, 363.1, 200.0, 150.0, False, None, None),
        ("Arch A (RTL 160b/32w) 7nm    200mm2",     NODES["ASAP7 / 7nm"],    c160_32["kge"], c160_32["asap7_um2"] / 1e6, None, 363.1, 200.0, 250.0, False, None, None),
        ("Arch A (RTL 192b/64w) 7nm    200mm2",     NODES["ASAP7 / 7nm"],    c192_64["kge"], c192_64["asap7_um2"] / 1e6, None, 261.1, 200.0, 250.0, False, None, None),
        ("Arch A (RTL 256b/64w) 7nm    200mm2",     NODES["ASAP7 / 7nm"],    c256_64["kge"], c256_64["asap7_um2"] / 1e6, None, 261.1, 200.0, 250.0, False, None, None),
        ("Arch B (Batch 3-MAC)  7nm    200mm2 nom", NODES["ASAP7 / 7nm"],    batch_kge, batch_asap7_mm2, None, batch_cyc_per_step, 200.0, 250.0, True, None, None),
        ("Arch B (Batch 3-MAC)  5nm    400mm2 nom", NODES["TSMC 5nm (N5)"],  batch_kge, batch_asap7_mm2, None, batch_cyc_per_step, 400.0, 450.0, True, None, None),
        ("Arch B (Batch 3-MAC)  5nm    400mm2 DVFS",NODES["TSMC 5nm (N5)"],  batch_kge, batch_asap7_mm2, None, batch_cyc_per_step, 400.0, 450.0, True, 0.40, 0.70),
        ("Arch B (Batch 3-MAC)  3nm    400mm2 DVFS",NODES["TSMC 3nm (N3E)"], batch_kge, batch_asap7_mm2, None, batch_cyc_per_step, 400.0, 450.0, True, 0.38, 0.80),
    ]

    for label, node, kge, a7_mm2, s130_mm2, cyc, die, tdp, is_b, dvfs_v, dvfs_f in configs:
        m = eval_die(
            node=node,
            core_kge=kge,
            core_asap7_mm2=a7_mm2,
            core_sky130_mm2=s130_mm2,
            cycles_per_step=cyc,
            die_mm2=die,
            tdp_w=tdp,
            is_arch_b=is_b,
            dvfs_vdd=dvfs_v,
            dvfs_fmax_ghz=dvfs_f,
        )
        rate_str = f"{m['bsteps_s']:.2f} B/s" if m["bsteps_s"] >= 0.1 else f"{m['bsteps_s']*1e3:.2f} M/s"
        pwr_str = f"{m['power_w']*1e3:4.0f}mW" if m["power_w"] < 1.0 else f"{m['power_w']:5.1f}W"
        print(
            f"{label:<44} | {m['n_cores']:6d} | {m['f_eff_ghz']:4.2f}G | {rate_str:>9} | "
            f"{pwr_str:>6} | {m['pj_step']:7.0f} | {m['chips_1wk']:10,d} | ${m['elec_1wk_usd']:>7,.0f}"
        )

    # Fair FPGA comparisons: (a) direct unbatched RTL on VU13P, (b) DSP48E2-optimized batched upper bound
    vu13p_unbatched = min(
        int(1_728_000 * 0.70 // max(1, c160_32["xilinx_luts"])),
        int(12_288 * 0.85 // max(1, c160_32["xilinx_dsp48"])),
    )
    vu13p_unbatched_b = vu13p_unbatched * 250e6 / 363.1 / 1e9
    vu13p_batched_b = 3.50  # ~10k active DSP48E2 @ 400 MHz, Montgomery-batched in BRAM/URAM
    print("-" * 114)
    print(
        f"{'Ref: Xilinx VU13P (direct unbatched RTL)':<44} | {vu13p_unbatched:6d} | 0.25G | "
        f"{vu13p_unbatched_b:6.2f} B/s | 225.0W | {225.0/(vu13p_unbatched_b*1e9)*1e12:7.0f} | "
        f"{math.ceil(TARGET_1WEEK_RATE/(vu13p_unbatched_b*1e9)):10,d} | "
        f"${math.ceil(TARGET_1WEEK_RATE/(vu13p_unbatched_b*1e9))*225/1e3*168*0.10*1.25:>7,.0f}"
    )
    print(
        f"{'Ref: Xilinx VU13P (DSP-batched est. max)':<44} | {'10kDSP':>6} | 0.40G | "
        f"{vu13p_batched_b:6.2f} B/s | 225.0W | {225.0/(vu13p_batched_b*1e9)*1e12:7.0f} | "
        f"{math.ceil(TARGET_1WEEK_RATE/(vu13p_batched_b*1e9)):10,d} | "
        f"${math.ceil(TARGET_1WEEK_RATE/(vu13p_batched_b*1e9))*225/1e3*168*0.10*1.25:>7,.0f}"
    )
    print(
        f"{'Ref: NVIDIA RTX 5070 Ti (measured w=28)':<44} | {'70 SM':>6} | 2.60G | "
        f"{RTX5070TI_RATE_BS:6.2f} B/s | {RTX5070TI_POWER_W:5.1f}W | "
        f"{RTX5070TI_POWER_W/(RTX5070TI_RATE_BS*1e9)*1e12:7.0f} | "
        f"{math.ceil(TARGET_1WEEK_RATE/(RTX5070TI_RATE_BS*1e9)):10,d} | "
        f"${math.ceil(TARGET_1WEEK_RATE/(RTX5070TI_RATE_BS*1e9))*RTX5070TI_POWER_W/1e3*168*0.10*1.25:>7,.0f}"
    )
    print(
        f"{'Ref: NVIDIA RTX 5090 (measured w=28)':<44} | {'170 SM':>6} | 2.69G | "
        f"{RTX5090_RATE_BS:6.2f} B/s | {RTX5090_POWER_W:5.1f}W | "
        f"{RTX5090_POWER_W/(RTX5090_RATE_BS*1e9)*1e12:7.0f} | "
        f"{math.ceil(TARGET_1WEEK_RATE/(RTX5090_RATE_BS*1e9)):10,d} | "
        f"${math.ceil(TARGET_1WEEK_RATE/(RTX5090_RATE_BS*1e9))*RTX5090_POWER_W/1e3*168*0.10*1.25:>7,.0f}"
    )

    # 3. Honest Total Cost Crossover (5nm DVFS Batched ASIC vs Measured RTX 5070 Ti @ $0.136/hr P25 Vast spot)
    n5 = NODES["TSMC 5nm (N5)"]
    m5_dvfs = eval_die(
        node=n5,
        core_kge=batch_kge,
        core_asap7_mm2=batch_asap7_mm2,
        core_sky130_mm2=None,
        cycles_per_step=batch_cyc_per_step,
        die_mm2=400.0,
        tdp_w=450.0,
        is_arch_b=True,
        dvfs_vdd=0.40,
        dvfs_fmax_ghz=0.70,
    )
    dies_per_wafer = good_dies_per_300mm_wafer(400.0, n5.defect_density_cm2)
    die_cost = n5.wafer_cost_usd / dies_per_wafer
    # Packaging/test ($65) + 450W VRM/PCB/cooling/chassis ($360) = $425/deployed chip (plus wafer cost)
    pkg_board_per_chip = 425.0
    system_cost_per_chip = die_cost + pkg_board_per_chip
    # Dedicated 5nm tapeouts require a minimum 1-FOUP (25 wafers) wafer purchase, though you only
    # package and build boards for the chips actually deployed!
    min_foup_wafers = 25

    print("\n" + "=" * 114)
    print(
        f"3. TOTAL COST CROSSOVER: MEASURED RTX 5070 Ti ($0.136/hr P25) vs. 5nm DVFS BATCHED ASIC "
        f"($25M NRE, 25-wafer FOUP min, ~${system_cost_per_chip:.0f}/chip at vol, PUE 1.25x)"
    )
    print("   Note: Generic curves use 1.01 * sqrt(pi*2^bits/4) (+1% DP/cycle overhead); >138b GPU 6-limb = 0.72x, >144b ASIC = 1.25x.")
    print("=" * 114)
    print(
        f"{'Curve':<12} | {'Expected Steps':>14} | {'GPU Rental ($)':>16} | {'5nm ASIC Total ($)':>18} | "
        f"{'ASIC Fleet':>15} | {'Winner':<14}"
    )
    print("-" * 105)
    curves = [
        ("ECCp-131", ECCP131_EXPECTED_STEPS, 1.00, 1.00),
        ("ECCp-140", 1.01 * math.sqrt(math.pi * (2.0 ** 140) / 4.0), 0.72, 1.00),
        ("ECCp-146", 1.01 * math.sqrt(math.pi * (2.0 ** 146) / 4.0), 0.72, 1.25),
        ("ECCp-150", 1.01 * math.sqrt(math.pi * (2.0 ** 150) / 4.0), 0.72, 1.25),
        ("ECCp-160", 1.01 * math.sqrt(math.pi * (2.0 ** 160) / 4.0), 0.72, 1.25),
    ]
    for cname, steps, gpu_scale, asic_scale in curves:
        gpu_rate = RTX5070TI_RATE_BS * 1e9 * gpu_scale
        gpu_cost = (steps / (gpu_rate * 3600.0)) * RTX5070TI_SPOT_P25_HR

        asic_rate = (m5_dvfs["bsteps_s"] * 1e9) / asic_scale
        asic_pj = m5_dvfs["pj_step"] * asic_scale
        # Deploy enough chips to finish in <= 1 year (min 40 chips = 1 board tray)
        chips_deployed = max(40, math.ceil(steps / (asic_rate * 365 * 86400)))
        wafers_bought = max(min_foup_wafers, math.ceil(chips_deployed / dies_per_wafer))
        wafer_spend = wafers_bought * n5.wafer_cost_usd
        board_spend = chips_deployed * pkg_board_per_chip
        asic_energy_kwh = (steps * asic_pj * 1e-12) / 3.6e6 * 1.25
        # Smooth datacenter facility/colocation CapEx ($0.50/W/yr) for fleets >= 100 kW
        fleet_kw = chips_deployed * m5_dvfs["power_w"] / 1000.0
        facility_cost = max(0.0, (fleet_kw - 100.0)) * 1000.0 * 0.50
        asic_total = n5.full_nre_usd + wafer_spend + board_spend + asic_energy_kwh * 0.10 + facility_cost
        winner = "GPUs (Vast.ai)" if gpu_cost < asic_total else "5nm ASIC"
        fleet_str = f"{chips_deployed:,d} ({fleet_kw/1e3:.1f}MW)" if fleet_kw >= 1000 else f"{chips_deployed:,d} ({fleet_kw:.0f}kW)"
        print(
            f"{cname:<12} | {steps:14.2e} | ${gpu_cost:15,.0f} | ${asic_total:17,.0f} | {fleet_str:>15} | {winner:<14}"
        )


if __name__ == "__main__":
    main()
