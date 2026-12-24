"""Cocotb + Verilator RTL verification for hw/rtl/ecc_mod_inv.sv."""
from __future__ import annotations

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
import pytest

from hw.model import mont_ref as mr
from hw.tb._runner import RTL_DIR, run_verilator_tb


async def _reset(dut) -> None:
    dut.rst_ni.value = 0
    dut.start_i.value = 0
    dut.abort_i.value = 0
    dut.a_i.value = 0
    dut.p_i.value = 0
    dut.r2_i.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 0
    assert int(dut.done_o.value) == 0
    assert int(dut.zero_err_o.value) == 0


async def _run_inv(dut, a: int, p: int, r2: int) -> tuple[int, int, int]:
    dut.a_i.value = a
    dut.p_i.value = p
    dut.r2_i.value = r2
    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0

    cycles = 0
    while True:
        await RisingEdge(dut.clk_i)
        cycles += 1
        if int(dut.done_o.value) == 1:
            assert int(dut.busy_o.value) == 0
            return int(dut.res_o.value), int(dut.zero_err_o.value), cycles
        assert int(dut.busy_o.value) == 1
        assert int(dut.zero_err_o.value) == 0
        assert cycles < 1000, "ecc_mod_inv timed out"


@cocotb.test()
async def test_ecc_mod_inv_rtl(dut):
    max_bits = int(os.environ["TB_MAX_BITS"])

    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    await _reset(dut)

    configs: list[mr.CurveHardwareConfig] = [mr.make_eccp131_config(limb_w=32)]
    if max_bits >= 256:
        configs.append(mr.make_secp256k1_config(limb_w=64))

    rng = random.Random(131256 + max_bits)
    for cfg in configs:
        # 1. Invalid inputs (a=0, p=0, p=2, even p, a>=p) -> 1-cycle zero_err_o=1
        for bad_a, bad_p in ((0, cfg.p), (5, 0), (1, 2), (3, 14), (cfg.p, cfg.p)):
            got, zerr, cyc = await _run_inv(dut, bad_a, bad_p, cfg.r2_mod_p)
            assert got == 0 and zerr == 1 and cyc == 1, f"Bad invalid-input handling for ({bad_a}, {bad_p})"

        # 2. Composite non-coprime input (gcd(a, p) > 1) -> must terminate with zero_err_o=1 (no hang!)
        got, zerr, _cyc = await _run_inv(dut, 6, 15, 1)
        assert got == 0 and zerr == 1, "Composite non-coprime gcd(6,15)=3 did not report zero_err"

        # 3. Montgomery inverse (r2 = R^2 mod p) + normal inverse (r2 = 1)
        vals = [1, 2, 3, cfg.p - 1, cfg.p - 2, cfg.r_mod_p, cfg.r2_mod_p]
        vals.extend(rng.randrange(1, cfg.p) for _ in range(30))

        for r2 in (cfg.r2_mod_p, 1):
            for a in vals:
                got, zerr, cycles = await _run_inv(dut, a, cfg.p, r2)
                exp, ref_cycles = mr.kaliski_mont_inv(a, p=cfg.p, r2_mod_p=r2)
                assert zerr == 0
                assert got == exp, f"{cfg.name}: inv({hex(a)}) got={hex(got)} exp={hex(exp)}"
                assert (a * got) % cfg.p == r2 % cfg.p
                assert cycles == ref_cycles + 2
                assert cycles <= 2 * cfg.p.bit_length() + 2

    # 4. Synchronous abort_i mid-inversion -> immediate busy_o=0 & clean restart
    cfg0 = configs[0]
    dut.a_i.value = cfg0.p - 7
    dut.p_i.value = cfg0.p
    dut.r2_i.value = cfg0.r2_mod_p
    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0
    for _ in range(10):
        await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 1
    dut.abort_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.abort_i.value = 0
    await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 0
    assert int(dut.done_o.value) == 0
    assert int(dut.zero_err_o.value) == 0

    got, zerr, _ = await _run_inv(dut, 7, cfg0.p, cfg0.r2_mod_p)
    assert zerr == 0 and (7 * got) % cfg0.p == cfg0.r2_mod_p


@pytest.mark.parametrize("max_bits", [144, 256])
def test_mod_inv_configs(max_bits: int) -> None:
    run_verilator_tb(
        build_name=f"mod_inv_b{max_bits}",
        sources=[RTL_DIR / "ecc_mod_inv.sv"],
        hdl_toplevel="ecc_mod_inv",
        test_module="hw.tb.test_mod_inv",
        parameters={"MAX_BITS": max_bits},
        extra_env={"TB_MAX_BITS": str(max_bits)},
    )
