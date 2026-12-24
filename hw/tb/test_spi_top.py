"""End-to-end 8-pin SPI chip verification for hw/rtl/ecc_spi_top.sv and Tiny Tapeout tt_um_eccp131_rho.sv.

Tests:
  1. Full 144-bit Certicom ECCp-131 chip over compliant SPI Mode 0 (MISO sampled AT SCK rising edge,
     f_sck = f_clk / 8): chip ID, CSRs, 256-entry table load, DP IRQ, bit-exact match vs C11 replayer,
     busy-write rejection, CMD_ABORT -> CMD_START recovery, atomic CMD_READ_STAT, and >255B framing.
  2. Parameterless Tiny Tapeout 64-bit wrapper (tt_um_eccp131_rho, TABLE_BITS=3) over official
     ui_in/uo_out pins, including OOB table-index protection and real 64-bit elliptic curve DP!
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eccp131_solver as s131
from hw.model import mont_ref as mr
from hw.tb._runner import HW_DIR, RTL_DIR, run_verilator_tb

CMD_WRITE_CSR = 0x01
CMD_WRITE_TBL = 0x02
CMD_START = 0x03
CMD_ABORT = 0x04
CMD_READ_STAT = 0x05
CMD_READ_ID = 0x06


async def _wait_clks(dut, n: int, clk_sig) -> None:
    for _ in range(n):
        await RisingEdge(clk_sig)


async def _spi_xfer(dut, tx_bytes: bytes, *, tt_mode: bool = False, half_period: int = 4) -> bytes:
    """Compliant SPI Mode 0 master: samples MISO AT the SCK rising edge (f_sck = f_clk / (2*half_period))."""
    clk = dut.clk if tt_mode else dut.clk_i

    def _drive(cs_n: int, sck: int, mosi: int) -> None:
        if tt_mode:
            dut.ui_in.value = (mosi << 2) | (sck << 1) | cs_n
        else:
            dut.spi_cs_ni.value = cs_n
            dut.spi_sck_i.value = sck
            dut.spi_mosi_i.value = mosi

    def _read_miso() -> int:
        if tt_mode:
            return int(dut.uo_out.value) & 1
        return int(dut.spi_miso_o.value)

    _drive(0, 0, 0)
    await _wait_clks(dut, half_period, clk)

    rx = bytearray()
    for b in tx_bytes:
        val = 0
        for bit in range(7, -1, -1):
            mosi = (b >> bit) & 1
            _drive(0, 0, mosi)
            await _wait_clks(dut, half_period, clk)
            # Sample MISO AT the SCK rising edge (true Mode 0 timing!)
            miso_bit = _read_miso()
            val = (val << 1) | miso_bit
            _drive(0, 1, mosi)
            await _wait_clks(dut, half_period, clk)
            _drive(0, 0, mosi)
        rx.append(val)

    await _wait_clks(dut, half_period, clk)
    _drive(1, 0, 0)
    await _wait_clks(dut, half_period, clk)
    return bytes(rx)


@cocotb.test()
async def test_ecc_spi_top_end_to_end(dut):
    mode = os.environ.get("TB_SPI_MODE", "eccp131")

    if mode == "tt64":
        cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
        dut.rst_n.value = 0
        dut.ena.value = 1
        dut.ui_in.value = 0b001  # cs_n = 1
        dut.uio_in.value = 0
        await _wait_clks(dut, 5, dut.clk)
        dut.rst_n.value = 1
        await _wait_clks(dut, 5, dut.clk)

        field_bytes = 8
        mu_bytes = 2
        id_resp = await _spi_xfer(dut, bytes([CMD_READ_ID, 0, 0, 0, 0]), tt_mode=True)
        assert list(id_resp[1:]) == [0xEC, 0xC1, field_bytes, (1 << 4) | 3], f"Bad TT ID: {id_resp.hex()}"

        # Real 64-bit prime curve y^2 = x^3 + b (mod p), p = 2^64 - 59 (prime), passing through (2, 3)
        p = (1 << 64) - 59
        gx, gy = 2, 3
        b_coef = (gy * gy - pow(gx, 3, p)) % p
        cfg = mr.CurveHardwareConfig(
            name="TT-Prime64",
            p=p,
            a_m=0,
            limb_w=16,
            num_limbs=4,
            last_bits=16,
            dp_w=4,
            use_neg_map=True,
            snap_mask=63,
            snap_window=8,
            table_bits=3,
        )

        def _ec_add(p1, p2):
            x1, y1 = p1
            x2, y2 = p2
            if x1 == x2:
                lam = (3 * x1 * x1 * pow(2 * y1, -1, p)) % p
            else:
                lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
            x3 = (lam * lam - x1 - x2) % p
            y3 = (lam * (x1 - x3) - y1) % p
            return (x3, y3)

        rx_m, ry_m = [], []
        cur = (gx, gy)
        for _ in range(8):
            rx_m.append(cfg.to_mont(cur[0]))
            ry_m.append(cfg.to_mont(cur[1]))
            cur = _ec_add(cur, (gx, gy))

        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x00]) + cfg.p.to_bytes(field_bytes, "little"), tt_mode=True)
        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x01]) + cfg.a_m.to_bytes(field_bytes, "little"), tt_mode=True)
        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x02]) + cfg.r2_mod_p.to_bytes(field_bytes, "little"), tt_mode=True)
        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x03]) + cfg.mu.to_bytes(mu_bytes, "little"), tt_mode=True)
        cfg_payload = struct.pack("<BBBBHBQ", cfg.num_limbs, cfg.last_bits, cfg.dp_w, 1, cfg.snap_mask, cfg.snap_window, 256)
        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x06]) + cfg_payload, tt_mode=True)

        for idx in range(8):
            pkt = bytes([CMD_WRITE_TBL, idx]) + rx_m[idx].to_bytes(field_bytes, "little") + ry_m[idx].to_bytes(field_bytes, "little")
            await _spi_xfer(dut, pkt, tt_mode=True)

        # Write out-of-bounds table index 8 (must be ignored, must NOT alias index 0!)
        oob_pkt = bytes([CMD_WRITE_TBL, 8]) + bytes([0xAA] * (2 * field_bytes))
        await _spi_xfer(dut, oob_pkt, tt_mode=True)

        sx0, sy0 = cfg.to_mont(cur[0]), cfg.to_mont(cur[1])
        if sy0 & 1:
            sy0 = mr.mod_neg(sy0, p)
        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x04]) + sx0.to_bytes(field_bytes, "little"), tt_mode=True)
        await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x05]) + sy0.to_bytes(field_bytes, "little"), tt_mode=True)
        await _spi_xfer(dut, bytes([CMD_START]), tt_mode=True)

        waited = 0
        while ((int(dut.uo_out.value) >> 2) & 1) == 0:
            await RisingEdge(dut.clk)
            waited += 1
            assert waited < 100_000, "TT64 timed out"

        stat_len = 12 + 2 * field_bytes
        stat_resp = (await _spi_xfer(dut, bytes([CMD_READ_STAT]) + bytes(stat_len), tt_mode=True))[1:]
        status_byte, steps, escapes, cur_j = struct.unpack("<BQHB", stat_resp[:12])
        cur_x_m = int.from_bytes(stat_resp[12 : 12 + field_bytes], "little")
        cur_y_m = int.from_bytes(stat_resp[12 + field_bytes : 12 + 2 * field_bytes], "little")

        ref = mr.hw_run_walk(cfg, rx_m, ry_m, sx0, sy0, max_steps=256)
        assert (status_byte & 0x03) == 1 and ref["status"] == "dp"
        assert steps == ref["steps"] and cur_x_m == ref["x_m"] and cur_y_m == ref["y_m"] and cur_j == ref["j"]
        xn, yn = cfg.from_mont(cur_x_m), cfg.from_mont(cur_y_m)
        assert (yn * yn) % p == (pow(xn, 3, p) + b_coef) % p
        dut._log.info(f"Tiny Tapeout 64-bit chip (tt_um_eccp131_rho) PASSED: steps={steps}, x={hex(xn)}")
        return

    # Full 144-bit Certicom ECCp-131 SPI chip test
    max_bits = 144
    field_bytes = max_bits // 8  # 18 bytes
    limb_w = 16
    mu_bytes = limb_w // 8       # 2 bytes

    cocotb.start_soon(Clock(dut.clk_i, 10, unit="ns").start())

    dut.rst_ni.value = 0
    dut.spi_cs_ni.value = 1
    dut.spi_sck_i.value = 0
    dut.spi_mosi_i.value = 0
    await _wait_clks(dut, 5, dut.clk_i)
    dut.rst_ni.value = 1
    await _wait_clks(dut, 5, dut.clk_i)

    # 1. Verify silicon ID over compliant Mode 0 SPI at f_clk / 8
    id_resp = await _spi_xfer(dut, bytes([CMD_READ_ID, 0, 0, 0, 0]))
    assert list(id_resp[1:]) == [0xEC, 0xC1, field_bytes, (1 << 4) | 8], f"Bad chip ID: {id_resp.hex()}"

    # 2. Load real Certicom ECCp-131 CSRs over SPI
    dp_w = 6
    cfg = mr.make_eccp131_config(limb_w=limb_w, dp_w=dp_w)
    table = s131.build_eccp131_table()
    r_mod_p = pow(2, 140, s131.ECCP131_P)
    table_rx_m = [(row[0] * r_mod_p) % s131.ECCP131_P for row in table]
    table_ry_m = [(row[1] * r_mod_p) % s131.ECCP131_P for row in table]

    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x00]) + cfg.p.to_bytes(field_bytes, "little"))
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x01]) + cfg.a_m.to_bytes(field_bytes, "little"))
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x02]) + cfg.r2_mod_p.to_bytes(field_bytes, "little"))
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x03]) + cfg.mu.to_bytes(mu_bytes, "little"))

    cfg_payload = struct.pack(
        "<BBBBHBQ",
        cfg.num_limbs,
        cfg.last_bits,
        cfg.dp_w,
        1,
        cfg.snap_mask,
        cfg.snap_window,
        512,
    )
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x06]) + cfg_payload)

    # 3. Load all 256 ECCp-131 walk-table points over SPI
    for idx in range(256):
        pkt = (
            bytes([CMD_WRITE_TBL, idx])
            + table_rx_m[idx].to_bytes(field_bytes, "little")
            + table_ry_m[idx].to_bytes(field_bytes, "little")
        )
        await _spi_xfer(dut, pkt)

    # 4. Program seed=1 starting point & test busy CSR/table rejection + live CMD_READ_STAT + CMD_ABORT!
    #    Use dp_w=28 temporarily so the walk stays busy across all SPI test frames.
    seed = 1
    _a0, _b0, pt0 = s131.derive_start(seed)
    x0_m = cfg.to_mont(pt0[0])
    y0_m = cfg.to_mont(pt0[1])
    cfg_long = struct.pack("<BBBBHBQ", cfg.num_limbs, cfg.last_bits, 28, 1, cfg.snap_mask, cfg.snap_window, 1000)
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x06]) + cfg_long)
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x04]) + x0_m.to_bytes(field_bytes, "little"))
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x05]) + y0_m.to_bytes(field_bytes, "little"))
    await _spi_xfer(dut, bytes([CMD_START]))
    assert int(dut.busy_o.value) == 1

    # Attempt to overwrite csr_p_q AND tbl[0] while busy (BOTH must be ignored!),
    # and poll CMD_READ_STAT while busy (must return busy=1 cleanly via atomic snapshot).
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x00]) + bytes([0xFF] * field_bytes))
    await _spi_xfer(dut, bytes([CMD_WRITE_TBL, 0x00]) + bytes([0xEE] * (2 * field_bytes)))
    busy_stat = (await _spi_xfer(dut, bytes([CMD_READ_STAT]) + bytes(12 + 2 * field_bytes)))[1:]
    assert (busy_stat[0] & 0x04) != 0, f"Expected busy bit set in live CMD_READ_STAT snapshot, got {busy_stat[0]:#x}"

    # Abort mid-walk and verify busy drops immediately
    await _spi_xfer(dut, bytes([CMD_ABORT]))
    await _wait_clks(dut, 4, dut.clk_i)
    assert int(dut.busy_o.value) == 0

    # Also verify non-DP completion (STATUS_MAX_STEPS=1) asserts dp_irq_o cleanly over SPI!
    cfg_1step = struct.pack(
        "<BBBBHBQ",
        cfg.num_limbs,
        cfg.last_bits,
        28,  # dp_w=28 -> won't hit DP on step 1
        1,
        cfg.snap_mask,
        cfg.snap_window,
        1,   # max_steps = 1
    )
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x06]) + cfg_1step)
    await _spi_xfer(dut, bytes([CMD_START]))
    waited_ms = 0
    while int(dut.dp_irq_o.value) == 0:
        await RisingEdge(dut.clk_i)
        waited_ms += 1
        assert waited_ms < 10_000, "STATUS_MAX_STEPS did not raise dp_irq_o"
    ms_resp = (await _spi_xfer(dut, bytes([CMD_READ_STAT]) + bytes(12 + 2 * field_bytes)))[1:]
    ms_status, ms_steps, _ms_esc, _ms_j = struct.unpack("<BQHB", ms_resp[:12])
    assert (ms_status & 0x03) == 2 and ms_steps == 1, f"Expected STATUS_MAX_STEPS (2) at step 1, got {ms_status}, {ms_steps}"
    assert int(dut.dp_irq_o.value) == 0

    # Restore dp_w=6 / max_steps=512, then send oversized >260B CSR write (byte_idx_q saturation test)
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x06]) + cfg_payload)
    await _spi_xfer(dut, bytes([CMD_WRITE_CSR, 0x00]) + cfg.p.to_bytes(field_bytes, "little") + bytes([0xAA] * 260))

    # Restart walk immediately after abort!
    await _spi_xfer(dut, bytes([CMD_START]))

    waited = 0
    while int(dut.dp_irq_o.value) == 0:
        await RisingEdge(dut.clk_i)
        waited += 1
        assert waited < 300_000, "Timed out waiting for dp_irq_o over SPI"

    assert int(dut.busy_o.value) == 0

    stat_len = 12 + 2 * field_bytes
    stat_resp = (await _spi_xfer(dut, bytes([CMD_READ_STAT]) + bytes(stat_len)))[1:]
    status_byte, steps, escapes, cur_j = struct.unpack("<BQHB", stat_resp[:12])
    cur_x_m = int.from_bytes(stat_resp[12 : 12 + field_bytes], "little")
    cur_y_m = int.from_bytes(stat_resp[12 + field_bytes : 12 + 2 * field_bytes], "little")

    assert (status_byte & 0x03) == 1
    assert int(dut.dp_irq_o.value) == 0

    ref = mr.hw_run_walk(cfg, table_rx_m, table_ry_m, x0_m, y0_m, max_steps=512)
    assert ref["status"] == "dp"
    assert steps == ref["steps"]
    assert escapes == ref["escapes"]
    assert cur_j == ref["j"]
    assert cur_x_m == ref["x_m"]
    assert cur_y_m == ref["y_m"]

    rep = s131.replay_walk_fast(seed_t=seed, target_steps=steps, table=table, w=dp_w)
    assert rep is not None
    x_c, y_c, _a_c, _b_c, j_c, _snap_c = rep
    assert cfg.from_mont(cur_x_m) == x_c
    assert cfg.from_mont(cur_y_m) == y_c
    assert cur_j == j_c
    dut._log.info(
        f"8-pin SPI ASIC chip end-to-end DP verified vs C11 replayer! "
        f"seed={seed}, steps={steps}, dp_x={hex(x_c)}"
    )


def test_spi_top_end_to_end() -> None:
    run_verilator_tb(
        build_name="spi_top_b144_w16_t8",
        sources=[
            RTL_DIR / "ecc_mod_addsub.sv",
            RTL_DIR / "ecc_mont_mul.sv",
            RTL_DIR / "ecc_mod_inv.sv",
            RTL_DIR / "ecc_rho_core.sv",
            RTL_DIR / "ecc_spi_top.sv",
        ],
        hdl_toplevel="ecc_spi_top",
        test_module="hw.tb.test_spi_top",
        parameters={"MAX_BITS": 144, "LIMB_W": 16, "TABLE_BITS": 8},
        extra_env={"TB_SPI_MODE": "eccp131"},
    )


def test_tt_um_eccp131_rho_64bit() -> None:
    run_verilator_tb(
        build_name="tt_um_eccp131_rho_64b",
        sources=[
            RTL_DIR / "ecc_mod_addsub.sv",
            RTL_DIR / "ecc_mont_mul.sv",
            RTL_DIR / "ecc_mod_inv.sv",
            RTL_DIR / "ecc_rho_core.sv",
            RTL_DIR / "ecc_spi_top.sv",
            HW_DIR / "asic" / "sky130_tt" / "tt_um_eccp131_rho.sv",
        ],
        hdl_toplevel="tt_um_eccp131_rho",
        test_module="hw.tb.test_spi_top",
        extra_env={"TB_SPI_MODE": "tt64"},
    )
