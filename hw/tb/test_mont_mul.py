"""Cocotb + Verilator RTL verification for hw/rtl/ecc_mont_mul.sv."""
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
    dut.b_i.value = 0
    dut.p_i.value = 0
    dut.mu_i.value = 0
    dut.num_limbs_i.value = 2
    dut.last_bits_i.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 0
    assert int(dut.done_o.value) == 0


async def _run_mul(
    dut,
    cfg: mr.CurveHardwareConfig,
    a: int,
    b: int,
    *,
    inject_busy_start: bool = False,
) -> tuple[int, int]:
    dut.a_i.value = a
    dut.b_i.value = b
    dut.p_i.value = cfg.p
    dut.mu_i.value = cfg.mu
    dut.num_limbs_i.value = cfg.num_limbs
    dut.last_bits_i.value = cfg.last_bits
    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0

    cycles = 0
    while True:
        await RisingEdge(dut.clk_i)
        cycles += 1
        if cycles == 1:
            assert int(dut.busy_o.value) == 1
        if inject_busy_start and cycles == 3:
            # Spurious start_i while busy with garbage operands must be ignored!
            dut.a_i.value = 0
            dut.b_i.value = 0
            dut.start_i.value = 1
        else:
            dut.start_i.value = 0
        if int(dut.done_o.value) == 1:
            assert int(dut.busy_o.value) == 0
            return int(dut.res_o.value), cycles
        assert cycles < 2000, "ecc_mont_mul timed out"


@cocotb.test()
async def test_ecc_mont_mul_rtl(dut):
    max_bits = int(os.environ["TB_MAX_BITS"])
    limb_w = int(os.environ["TB_LIMB_W"])

    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())
    await _reset(dut)

    configs: list[mr.CurveHardwareConfig] = [
        mr.make_eccp131_config(limb_w=limb_w),
    ]
    if max_bits >= 256:
        configs.append(mr.make_secp256k1_config(limb_w=limb_w))
    if max_bits == 144 and limb_w == 16:
        # Prime right below 2^144 (tests full MAX_BITS top carry) + K=1 shift!
        configs.append(
            mr.CurveHardwareConfig(
                name="Prime-144-near-max",
                p=(1 << 144) - 213,
                a_m=0,
                limb_w=16,
                num_limbs=9,
                last_bits=16,
                dp_w=8,
            )
        )
        configs.append(
            mr.CurveHardwareConfig(
                name="Prime-129-K1",
                p=(1 << 129) - 117,
                a_m=0,
                limb_w=16,
                num_limbs=9,
                last_bits=1,
                dp_w=8,
            )
        )
    if max_bits >= 192 and limb_w == 32:
        configs.append(
            mr.CurveHardwareConfig(
                name="NIST-P192",
                p=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFFFFFFFFFF,
                a_m=0,
                limb_w=32,
                num_limbs=6,
                last_bits=32,
                dp_w=16,
            )
        )

    rng = random.Random(20261224 + max_bits * 100 + limb_w)
    for cfg in configs:
        r_inv = pow(2, -cfg.r_bits, cfg.p)
        expected_cycles = cfg.num_limbs * (2 * cfg.num_limbs + 1) + 3
        edges = [0, 1, 2, cfg.p - 1, cfg.p - 2, cfg.r_mod_p, cfg.r2_mod_p]
        pairs = [(a, b) for a in edges for b in edges]
        pairs.extend((rng.randrange(cfg.p), rng.randrange(cfg.p)) for _ in range(30))

        for idx, (a, b) in enumerate(pairs):
            got, cycles = await _run_mul(dut, cfg, a, b, inject_busy_start=(idx == 5))
            exp_ref = mr.cios_mont_mul(
                a,
                b,
                p=cfg.p,
                mu=cfg.mu,
                limb_w=cfg.limb_w,
                num_limbs=cfg.num_limbs,
                last_bits=cfg.last_bits,
            )
            exp_math = (a * b * r_inv) % cfg.p
            assert exp_ref == exp_math
            assert got == exp_math, (
                f"{cfg.name} W={limb_w}: got={hex(got)} exp={hex(exp_math)} "
                f"for a={hex(a)}, b={hex(b)}"
            )
            assert cycles == expected_cycles

    # Test synchronous abort_i mid-multiplication and immediate clean restart
    cfg0 = configs[0]
    dut.a_i.value = cfg0.r_mod_p
    dut.b_i.value = cfg0.r2_mod_p
    dut.p_i.value = cfg0.p
    dut.mu_i.value = cfg0.mu
    dut.num_limbs_i.value = cfg0.num_limbs
    dut.last_bits_i.value = cfg0.last_bits
    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 1
    dut.abort_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.abort_i.value = 0
    await RisingEdge(dut.clk_i)
    assert int(dut.busy_o.value) == 0
    assert int(dut.done_o.value) == 0

    # Immediate valid multiply right after abort
    got, _ = await _run_mul(dut, cfg0, cfg0.r_mod_p, cfg0.r2_mod_p)
    assert got == (cfg0.r_mod_p * cfg0.r2_mod_p * pow(2, -cfg0.r_bits, cfg0.p)) % cfg0.p

    # Test clamping on invalid num_limbs_i=0, last_bits_i=0 (must terminate cleanly, no hang/OOB)
    dut.num_limbs_i.value = 0
    dut.last_bits_i.value = 0
    dut.p_i.value = 17
    dut.a_i.value = 3
    dut.b_i.value = 5
    dut.start_i.value = 1
    await RisingEdge(dut.clk_i)
    dut.start_i.value = 0
    for _ in range(20):
        await RisingEdge(dut.clk_i)
        if int(dut.done_o.value) == 1:
            break
    else:
        raise AssertionError("Clamped num_limbs=0/last_bits=0 failed to complete")
    assert int(dut.busy_o.value) == 0


@pytest.mark.parametrize(
    "max_bits,limb_w",
    [
        (144, 16),
        (256, 32),
        (256, 64),
    ],
)
def test_mont_mul_configs(max_bits: int, limb_w: int) -> None:
    run_verilator_tb(
        build_name=f"mont_mul_b{max_bits}_w{limb_w}",
        sources=[RTL_DIR / "ecc_mont_mul.sv"],
        hdl_toplevel="ecc_mont_mul",
        test_module="hw.tb.test_mont_mul",
        parameters={"MAX_BITS": max_bits, "LIMB_W": limb_w},
        extra_env={"TB_MAX_BITS": str(max_bits), "TB_LIMB_W": str(limb_w)},
    )
