"""Cocotb + Verilator full-walk verification for hw/rtl/ecc_rho_core.sv.

Proves 100% bit-exact parity of the RTL Pollard's rho core against:
  1. Production C11 native/libeccp131_cpu_replay.dylib (Certicom ECCp-131, R=2^140)
     across LIMB_W in {16, 32, 64}!
  2. Canonical-vertex point-doubling cycle escape (forced short cycle -> escapes >= 1)
  3. Post-escape Distinguished Point detection with DP > max_steps priority (exact C11 parity!)
  4. Synchronous abort_i mid-walk -> done_o && !busy_o + immediate clean restart
  5. Degeneracy handling (STATUS_DEGEN on rx == x) and STATUS_MAX_STEPS
  6. Generic 256-bit secp256k1 walks (R = 2^256) on the exact same hardware!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eccp131_solver as s131
from hw.model import mont_ref as mr
from hw.tb._runner import RTL_DIR, run_verilator_tb


class SyncWalkTable:
    """1-cycle synchronous SRAM model for the walk table."""

    def __init__(self, rx_m: list[int], ry_m: list[int]) -> None:
        self.rx_m = list(rx_m)
        self.ry_m = list(ry_m)

    async def run(self, dut) -> None:
        while True:
            await RisingEdge(dut.clk_i)
            addr = int(dut.tbl_addr_o.value)
            dut.tbl_rx_i.value = self.rx_m[addr]
            dut.tbl_ry_i.value = self.ry_m[addr]


async def _reset(dut) -> None:
    dut.rst_ni.value = 0
    dut.start_i.value = 0
    dut.abort_i.value = 0
    dut.p_i.value = 0
    dut.a_m_i.value = 0
    dut.r2_i.value = 0
    dut.mu_i.value = 0
    dut.num_limbs_i.value = 2
    dut.last_bits_i.value = 1
    dut.dp_w_i.value = 8
    dut.use_neg_map_i.value = 1
    dut.snap_mask_i.value = 1023
    dut.snap_window_i.value = 16
    dut.max_steps_i.value = 0
    dut.init_x_i.value = 0
    dut.init_y_i.value = 0
    dut.tbl_rx_i.value = 0
    dut.tbl_ry_i.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)


async def _run_walk_rtl(
    dut,
    cfg: mr.CurveHardwareConfig,
    init_x_m: int,
    init_y_m: int,
    max_steps: int,
) -> dict[str, int]:
    dut.p_i.value = cfg.p
    dut.a_m_i.value = cfg.a_m
    dut.r2_i.value = cfg.r2_mod_p
    dut.mu_i.value = cfg.mu
    dut.num_limbs_i.value = cfg.num_limbs
    dut.last_bits_i.value = cfg.last_bits
    dut.dp_w_i.value = cfg.dp_w
    dut.use_neg_map_i.value = 1 if cfg.use_neg_map else 0
    dut.snap_mask_i.value = cfg.snap_mask
    dut.snap_window_i.value = cfg.snap_window
    dut.max_steps_i.value = max_steps
    dut.init_x_i.value = init_x_m
    dut.init_y_i.value = init_y_m

    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0

    cycles = 0
    while True:
        await RisingEdge(dut.clk_i)
        cycles += 1
        if int(dut.done_o.value) == 1:
            assert int(dut.busy_o.value) == 0, "done_o asserted while busy_o still high!"
            return {
                "status": int(dut.status_o.value),
                "x_m": int(dut.cur_x_o.value),
                "y_m": int(dut.cur_y_o.value),
                "j": int(dut.cur_j_o.value),
                "steps": int(dut.steps_o.value),
                "escapes": int(dut.escapes_o.value),
                "cycles": cycles,
            }
        assert cycles < max(500_000, max_steps * 2000), "ecc_rho_core timed out"


@cocotb.test()
async def test_ecc_rho_core_rtl(dut):
    max_bits = int(os.environ["TB_MAX_BITS"])
    limb_w = int(os.environ["TB_LIMB_W"])

    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    await _reset(dut)

    # 1. Real Certicom ECCp-131 walks verified bit-for-bit vs BOTH mont_ref AND C11 replayer!
    table = s131.build_eccp131_table()
    r_mod_p = pow(2, 140, s131.ECCP131_P)
    table_rx_m = [(row[0] * r_mod_p) % s131.ECCP131_P for row in table]
    table_ry_m = [(row[1] * r_mod_p) % s131.ECCP131_P for row in table]

    sram = SyncWalkTable(table_rx_m, table_ry_m)
    sram_task = cocotb.start_soon(sram.run(dut))

    dp_w = 7
    cfg = mr.make_eccp131_config(limb_w=limb_w, dp_w=dp_w)

    total_steps = 0
    total_cycles = 0
    for seed in (1, 2, 3, 5):
        _a0, _b0, pt0 = s131.derive_start(seed)
        x0_m = cfg.to_mont(pt0[0])
        y0_m = cfg.to_mont(pt0[1])

        ref = mr.hw_run_walk(cfg, table_rx_m, table_ry_m, x0_m, y0_m, max_steps=1024)
        got = await _run_walk_rtl(dut, cfg, x0_m, y0_m, max_steps=1024)

        status_map = {"dp": 1, "max_steps": 2, "degenerate": 3}
        assert got["status"] == status_map[str(ref["status"])]
        assert got["steps"] == ref["steps"]
        assert got["x_m"] == ref["x_m"]
        assert got["y_m"] == ref["y_m"]
        assert got["j"] == ref["j"]
        assert got["escapes"] == ref["escapes"]

        rep = s131.replay_walk_fast(seed_t=seed, target_steps=got["steps"], table=table, w=dp_w)
        assert rep is not None
        x_c, y_c, _a_c, _b_c, j_c, _snap_c = rep
        assert cfg.from_mont(got["x_m"]) == x_c
        assert cfg.from_mont(got["y_m"]) == y_c
        assert got["j"] == j_c

        total_steps += got["steps"]
        total_cycles += got["cycles"]

    cps = total_cycles / max(1, total_steps)
    dut._log.info(
        f"ECCp-131 RTL parity PASSED (MAX_BITS={max_bits}, LIMB_W={limb_w}): "
        f"{total_steps} steps in {total_cycles} cycles ({cps:.1f} cycles/step)"
    )

    # 2. Explicit canonical-vertex point-doubling escape test!
    t0_x = table_rx_m[0]
    t0_y = table_ry_m[0]
    neg_t0_y = mr.mod_neg(t0_y, cfg.p)
    cfg_cyc = mr.CurveHardwareConfig(
        name="ECCp-131-cycle-test",
        p=cfg.p,
        a_m=cfg.a_m,
        limb_w=limb_w,
        num_limbs=cfg.num_limbs,
        last_bits=cfg.last_bits,
        dp_w=28,
        use_neg_map=False,
        snap_mask=15,
        snap_window=16,
        table_bits=8,
    )
    _a0, _b0, pt0 = s131.derive_start(7)
    x0_m = cfg_cyc.to_mont(pt0[0])
    y0_m = cfg_cyc.to_mont(pt0[1])
    j0 = mr.branch_index(x0_m, cfg_cyc.dp_w)
    ok1, _x1_m, _y1_m, j1 = mr.hw_step_one(cfg_cyc, [t0_x] * 256, [t0_y] * 256, x0_m, y0_m, j0)
    assert ok1 and j1 != j0
    cyc_rx = list(table_rx_m)
    cyc_ry = list(table_ry_m)
    cyc_rx[j0], cyc_ry[j0] = t0_x, t0_y
    cyc_rx[j1], cyc_ry[j1] = t0_x, neg_t0_y

    sram.rx_m[:] = cyc_rx
    sram.ry_m[:] = cyc_ry

    ref_cyc = mr.hw_run_walk(cfg_cyc, cyc_rx, cyc_ry, x0_m, y0_m, max_steps=25)
    assert int(ref_cyc["escapes"]) >= 1
    got_cyc = await _run_walk_rtl(dut, cfg_cyc, x0_m, y0_m, max_steps=25)
    assert got_cyc["status"] == 2  # STATUS_MAX_STEPS
    assert got_cyc["escapes"] == ref_cyc["escapes"]
    assert got_cyc["steps"] == ref_cyc["steps"]
    assert got_cyc["x_m"] == ref_cyc["x_m"]
    assert got_cyc["y_m"] == ref_cyc["y_m"]
    assert got_cyc["j"] == ref_cyc["j"]

    # 3. Post-escape DP check (with DP > max_steps priority!)
    #    Find a seed where the post-escape point has LSB == 0 (dp_w=1) while the 2-cycle
    #    vertices both have LSB == 1 so the walk doesn't stop before the escape!
    found_post_esc_dp = False
    for test_seed in range(1, 200):
        _a, _b, pt = s131.derive_start(test_seed)
        sx = cfg_cyc.to_mont(pt[0])
        sy = cfg_cyc.to_mont(pt[1])
        if (sx & 1) == 0:
            continue
        cfg_pe = mr.CurveHardwareConfig(
            name="ECCp-131-post-esc-dp",
            p=cfg.p,
            a_m=cfg.a_m,
            limb_w=limb_w,
            num_limbs=cfg.num_limbs,
            last_bits=cfg.last_bits,
            dp_w=1,
            use_neg_map=False,
            snap_mask=3,   # snapshot at step 4 -> cycle detected at step 6 (m=2)!
            snap_window=4,
            table_bits=8,
        )
        jj0 = mr.branch_index(sx, 1)
        ok_a, sx1, sy1, jj1 = mr.hw_step_one(cfg_pe, [t0_x] * 256, [t0_y] * 256, sx, sy, jj0)
        if not ok_a or jj1 == jj0 or (sx1 & 1) == 0:
            continue
        pe_rx = list(table_rx_m)
        pe_ry = list(table_ry_m)
        pe_rx[jj0], pe_ry[jj0] = t0_x, t0_y
        pe_rx[jj1], pe_ry[jj1] = t0_x, neg_t0_y
        # Set max_steps == 6 (exact escape step!) to also prove DP > max_steps priority!
        ref_pe = mr.hw_run_walk(cfg_pe, pe_rx, pe_ry, sx, sy, max_steps=6)
        if ref_pe["status"] == "dp" and int(ref_pe["escapes"]) == 1 and int(ref_pe["steps"]) == 6:
            sram.rx_m[:] = pe_rx
            sram.ry_m[:] = pe_ry
            got_pe = await _run_walk_rtl(dut, cfg_pe, sx, sy, max_steps=6)
            assert got_pe["status"] == 1, f"Post-escape DP must return STATUS_DP (1), got {got_pe}"
            assert got_pe["escapes"] == 1
            assert got_pe["steps"] == 6
            assert got_pe["x_m"] == ref_pe["x_m"]
            assert got_pe["y_m"] == ref_pe["y_m"]
            assert got_pe["j"] == ref_pe["j"]
            found_post_esc_dp = True
            dut._log.info(f"Post-escape DP (DP > max_steps priority) PASSED on seed={test_seed}")
            break
    assert found_post_esc_dp, "Could not construct post-escape DP vector"

    # 4. Degeneracy handling (STATUS_DEGEN when rx_m == x_m)
    sram.rx_m[:] = table_rx_m
    sram.ry_m[:] = table_ry_m
    deg_x, deg_y = table_rx_m[0], table_ry_m[0]
    deg_j = mr.branch_index(deg_x, cfg.dp_w)
    sram.rx_m[deg_j] = deg_x
    sram.ry_m[deg_j] = deg_y
    ref_deg = mr.hw_run_walk(cfg, sram.rx_m, sram.ry_m, deg_x, deg_y, max_steps=10)
    got_deg = await _run_walk_rtl(dut, cfg, deg_x, deg_y, max_steps=10)
    assert ref_deg["status"] == "degenerate" and got_deg["status"] == 3
    assert got_deg["steps"] == ref_deg["steps"] == 0

    # 5. Synchronous abort_i mid-walk -> immediate done_o && !busy_o, then clean immediate restart!
    sram.rx_m[:] = table_rx_m
    sram.ry_m[:] = table_ry_m
    _a0, _b0, pt0 = s131.derive_start(1)
    x0_m = cfg.to_mont(pt0[0])
    y0_m = cfg.to_mont(pt0[1])
    dut.p_i.value = cfg.p
    dut.a_m_i.value = cfg.a_m
    dut.r2_i.value = cfg.r2_mod_p
    dut.mu_i.value = cfg.mu
    dut.num_limbs_i.value = cfg.num_limbs
    dut.last_bits_i.value = cfg.last_bits
    dut.dp_w_i.value = 28
    dut.use_neg_map_i.value = 1
    dut.snap_mask_i.value = 1023
    dut.snap_window_i.value = 16
    dut.max_steps_i.value = 100
    dut.init_x_i.value = x0_m
    dut.init_y_i.value = y0_m
    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0
    for _ in range(30):
        await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 1
    dut.abort_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.abort_i.value = 0
    await RisingEdge(dut.clk_i)
    assert int(dut.done_o.value) == 1
    assert int(dut.busy_o.value) == 0, "abort_i left u_mul or u_inv busy!"
    assert int(dut.status_o.value) == 0

    # Immediately restart a real walk on the very next cycle!
    ref1 = mr.hw_run_walk(cfg, table_rx_m, table_ry_m, x0_m, y0_m, max_steps=1024)
    got1 = await _run_walk_rtl(dut, cfg, x0_m, y0_m, max_steps=1024)
    assert got1["status"] == 1 and got1["x_m"] == ref1["x_m"] and got1["steps"] == ref1["steps"]

    # 6. Generic 256-bit secp256k1 test on the exact same RTL hardware!
    if max_bits >= 256:
        cfg_secp = mr.make_secp256k1_config(limb_w=limb_w, dp_w=6)
        p = cfg_secp.p
        gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
        gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

        def _secp_add(p1, p2):
            if p1 is None:
                return p2
            if p2 is None:
                return p1
            x1, y1 = p1
            x2, y2 = p2
            if x1 == x2:
                if (y1 + y2) % p == 0:
                    return None
                lam = (3 * x1 * x1 * pow(2 * y1, -1, p)) % p
            else:
                lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
            x3 = (lam * lam - x1 - x2) % p
            y3 = (lam * (x1 - x3) - y1) % p
            return (x3, y3)

        secp_rx, secp_ry = [], []
        cur = (gx, gy)
        for _ in range(256):
            secp_rx.append(cfg_secp.to_mont(cur[0]))
            secp_ry.append(cfg_secp.to_mont(cur[1]))
            cur = _secp_add(cur, (gx, gy))

        sram.rx_m[:] = secp_rx
        sram.ry_m[:] = secp_ry

        sx0 = cfg_secp.to_mont(cur[0])
        sy0 = cfg_secp.to_mont(cur[1])
        if sy0 & 1:
            sy0 = mr.mod_neg(sy0, p)

        ref_s = mr.hw_run_walk(cfg_secp, secp_rx, secp_ry, sx0, sy0, max_steps=40)
        got_s = await _run_walk_rtl(dut, cfg_secp, sx0, sy0, max_steps=40)
        assert got_s["steps"] == ref_s["steps"]
        assert got_s["x_m"] == ref_s["x_m"]
        assert got_s["y_m"] == ref_s["y_m"]
        assert got_s["j"] == ref_s["j"]
        xn, yn = cfg_secp.from_mont(got_s["x_m"]), cfg_secp.from_mont(got_s["y_m"])
        assert (yn * yn) % p == (pow(xn, 3, p) + 7) % p
        dut._log.info(
            f"secp256k1 256-bit RTL parity PASSED (LIMB_W={limb_w}): "
            f"{got_s['steps']} steps in {got_s['cycles']} cycles "
            f"({got_s['cycles']/max(1,got_s['steps']):.1f} cycles/step)"
        )

    sram_task.cancel()


@pytest.mark.parametrize(
    "max_bits,limb_w",
    [
        (144, 16),
        (256, 32),
        (256, 64),
    ],
)
def test_rho_core_configs(max_bits: int, limb_w: int) -> None:
    run_verilator_tb(
        build_name=f"rho_core_b{max_bits}_w{limb_w}",
        sources=[
            RTL_DIR / "ecc_mod_addsub.sv",
            RTL_DIR / "ecc_mont_mul.sv",
            RTL_DIR / "ecc_mod_inv.sv",
            RTL_DIR / "ecc_rho_core.sv",
        ],
        hdl_toplevel="ecc_rho_core",
        test_module="hw.tb.test_rho_core",
        parameters={"MAX_BITS": max_bits, "LIMB_W": limb_w, "TABLE_BITS": 8},
        extra_env={"TB_MAX_BITS": str(max_bits), "TB_LIMB_W": str(limb_w)},
    )
