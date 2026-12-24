# Generic Prime-Field ECC Pollard's Rho ASIC Architecture

This directory (`hw/`) contains a complete, open-source, vendor-IP-free SystemVerilog ASIC implementation of a **programmable prime-field elliptic-curve Pollard's rho accelerator** supporting arbitrary odd primes up to `MAX_BITS` (`64..256` bits), verified bit-for-bit against the production C11 Certicom ECCp-131 solver (`native/eccp131_cpu_replay.c`) and against 256-bit `secp256k1`.

---

## 1. Key Architectural Innovations

### 1.1 Variable-Shift CIOS Montgomery Multiplier (`hw/rtl/ecc_mont_mul.sv`)
Certicom ECCp-131's production CUDA and C11 solvers define the distinguished-point mask, walk-table branch index `j`, and even-$y_m$ negation map in the **$R = 2^{140}$** Montgomery domain (5 × 28-bit limbs). Standard hardware Montgomery multipliers hardwire $R = 2^{L \cdot W}$, which mismatches $2^{140}$ at every power-of-two hardware limb width ($W \in \{16, 32, 64\}$).

`ecc_mont_mul` solves this cleanly with a single programmable CSR `last_bits_i` ($K \in [1, W]$), clamped safely to `[1, LIMB_W]` (with `num_limbs_i` clamped to `[2, MAX_LIMBS]`):
- Outer iterations $i = 0 \dots L-2$: standard $W$-bit CIOS reduction ($T \leftarrow (T + a_i b + m_i p) / 2^W$).
- Final iteration $i = L-1$: $K$-bit CIOS reduction using the same precomputed $\mu = -p^{-1} \bmod 2^W$, masking $m_{L-1} = (T_0 \cdot \mu) \bmod 2^K$ and shifting right by $K$ bits.
- Effective Montgomery radix:
  $$R = 2^{(L-1)W + K}$$
- Latency from `start_i` edge to `done_o` high: $L \cdot (2L + 1) + 3$ cycles. Synchronous `abort_i` immediately returns to `ST_IDLE` with `busy_o = 0, done_o = 0`.

| Target Curve | Radix $R$ | $W=16$ (`L, K`) | $W=32$ (`L, K`) | $W=64$ (`L, K`) |
|---|---|---:|---:|---:|
| **64-bit Tiny Tapeout demo** | $2^{64}$ | `4, 16` (39 cyc) | `2, 32` (13 cyc) | — |
| **Certicom ECCp-131** (bit-exact) | $2^{140}$ | `9, 12` (174 cyc) | `5, 12` (58 cyc) | `3, 12` (24 cyc) |
| **NIST P-192** | $2^{192}$ | `12, 16` (303 cyc) | `6, 32` (81 cyc) | `3, 64` (24 cyc) |
| **secp256k1 / NIST P-256** | $2^{256}$ | `16, 16` (531 cyc) | `8, 32` (139 cyc) | `4, 64` (39 cyc) |

**Bounds proof:** Since $a < p < 2^{(L-1)W + K}$, the top limb satisfies $a_{L-1} \le 2^K - 1$, and $m_{L-1} \le 2^K - 1$. By induction $T_i \le 2p - 1$ for every $i = 0 \dots L-1$ (including primes immediately below $2^{256}$ such as `secp256k1`), so **at most one conditional subtraction** produces a canonical result in $[0, p-1]$.

### 1.2 Zero-Multiplier Kaliski Binary Modular Inverter (`hw/rtl/ecc_mod_inv.sv`)
Affine Pollard's rho requires one modular inversion per step (or one per batch of $B$ walks via Montgomery's trick). Using Fermat's Little Theorem ($a^{p-2} \bmod p$) requires ~195–380 multiplications. Instead, `ecc_mod_inv` implements a pure shift-and-add Kaliski binary extended-GCD inverter:
- Initialized with $u = a_m,\; v = p,\; x_1 = R^2 \bmod p,\; x_2 = 0$.
- Maintains invariants $a_m x_1 \equiv u R^2 \pmod p$ and $a_m x_2 \equiv v R^2 \pmod p$.
- Folds odd-odd subtraction and right-shift into a single cycle (`(u - v) >> 1`), sharing a single `MAX_BITS` subtractor and a zero-overflow modular halver:
  $$\frac{x + p}{2} = \lfloor x/2 \rfloor + \lfloor p/2 \rfloor + 1 \quad (x, p \text{ odd})$$
- **Zero multipliers**, canonical output directly in the Montgomery domain ($a_m^{-1} R^2 \bmod p$), with **universal bounded termination** in $\le 2 \lceil \log_2 p \rceil + 2$ cycles (~185 avg for ECCp-131; ~360 avg for 256-bit curves) across **all** possible inputs — invalid starts (`a == 0`, `a >= p`, `p < 3`, even `p`) complete in 1 cycle with `zero_err_o = 1`, and non-coprime composites ($\gcd(a, p) > 1$) detect `u == v != 1` and exit cleanly with `zero_err_o = 1` (zero infinite-loop states). Synchronous `abort_i` immediately returns to `ST_IDLE`.

### 1.3 Bit-Exact Pollard's Rho Core (`hw/rtl/ecc_rho_core.sv`)
Instantiates one `ecc_mod_addsub`, one `ecc_mont_mul`, and one `ecc_mod_inv` driven by a compact 26-state FSM:
- **1-cycle synchronous walk-table SRAM port** (`tbl_addr_o -> tbl_rx_i, tbl_ry_i`) so 16–64 cores can share a single compiled 9 KB (`256 × 288b`) walk-table SRAM macro.
- **Even-$y_m$ negation map** (`use_neg_map_i`): canonicalizes $y_3$ to even parity in Montgomery space, reducing expected work by $\sqrt{2}$.
- **Stateless 2-cycle escape**: detects negation-induced 2-cycles (`negated && j_new == j`), picks the canonical minimum-$x_m$ vertex, and advances $j \leftarrow (j + 1) \bmod 2^{\text{TABLE\_BITS}}$.
- **Canonical-vertex doubling escape with post-escape DP check**: periodic snapshot comparison (`snap_mask_i`, `snap_window_i`) detects general short cycles, re-scans the cycle using the same point-addition datapath to find the unique minimum-$x_m$ vertex, escapes via affine point doubling using `a_m_i`, and checks the distinguished-point mask immediately after escape (`DP > max_steps` priority, matching `native/eccp131_cpu_replay.c`).
- **64-bit step counter & `max_steps_i` limit**: overflow-safe for `dp_w_i` in `[1..63]` (`dp_w_i == 0` is clamped to `1`).
- **Full-hierarchy synchronous `abort_i`**: simultaneously halts `ecc_rho_core`, `u_mul`, and `u_inv` so `done_o => !busy_o` holds universally and subsequent `start_i` pulses are never dropped.

### 1.4 8-Pin SPI Mode 0 Chip Wrapper (`hw/rtl/ecc_spi_top.sv` & `tt_um_eccp131_rho.sv`)
Wraps `ecc_rho_core` with a single-clock-domain 2-FF synchronized SPI Mode 0 slave (`f_clk >= 8 * f_sck`, `t_CSS >= 2 * T_clk`) exposing 8 physical pins (`clk`, `rst_n`, `cs_n`, `sck`, `mosi`, `miso`, `busy`, `done_irq`):
- CSR and walk-table writes (`CMD_WRITE_CSR`, `CMD_WRITE_TBL`) are gated on `!core_busy` to prevent live walk corruption; out-of-range walk-table indices (`>= 2^TABLE_BITS`) are rejected without aliasing; `byte_idx_q` saturates at `255` to prevent wraparound clobber.
- `CMD_READ_STAT` atomically snapshots `busy`, `status`, 64-bit `steps`, `escapes`, `cur_j`, `cur_x`, and `cur_y` on command receipt so multi-byte SPI reads never tear.
- Sticky `dp_irq_o` asserts on any non-abort completion (`STATUS_DP`, `STATUS_MAX_STEPS`, or `STATUS_DEGEN`), with set taking priority over a simultaneous `CMD_READ_STAT` clear so completions are never swallowed.

---

## 2. Verification, Formal Proof & Physical Design Flow

| Layer | Tool | Coverage & Scope |
|---|---|---|
| **Golden Reference Model** (`hw/model/mont_ref.py`) | `pytest` + C11 `libeccp131_cpu_replay.dylib` | Bit-exact ECCp-131 walks across $W \in \{16,32,64\}$ + `secp256k1` + `P-192` + `Prime-64` |
| **RTL Arithmetic Testbenches** (`hw/tb/test_mont_mul.py`, `test_mod_inv.py`) | Verilator 5.055 + cocotb 2.1 | Edge cases, `p` near $2^{144}$, `K=1`, `busy_o`, `start_i`-while-busy, `abort_i`, `num_limbs=0` clamping, `gcd>1` non-hang, and random vectors across `144/16`, `256/32`, `256/64` |
| **Full-Walk Core & SPI Chip** (`hw/tb/test_rho_core.py`, `test_spi_top.py`) | Verilator 5.055 + cocotb 2.1 | Multi-seed ECCp-131 DPs vs C11 replayer, canonical doubling escape, **post-escape DP (`DP > max_steps`)**, `STATUS_DEGEN`, `abort_i` -> restart, 256-bit `secp256k1`, compliant Mode 0 rising-edge SPI at `f_clk/8`, and end-to-end 64-bit `tt_um_eccp131_rho` Tiny Tapeout chip |
| **Formal Safety & Cover Proofs** (`hw/formal/*.sby`) | SymbiYosys + Yices / Bitwuzla | **Full 256-bit** universal `bmc` + `cover` proof of `ecc_mod_addsub` (`yices`); exhaustive **scaled 6-bit** `bmc` + `cover` proofs of `ecc_mont_mul` (`L in {2,3}, K in {1,2}`, `bitwuzla`) and `ecc_mod_inv` (all 6-bit primes, composites, and invalid inputs, `bitwuzla`) |
| **Area-Only Synthesis** (`hw/synth/run_synth.py`) | Yosys 0.72 + ABC | Area-only standard-cell mapping (`cmos_ge.lib`, calibrated `sky130_hd_subset.lib` and `asap7_7p5t_subset.lib` — no timing arcs) + Xilinx UltraScale+ (`xcup`) `LUT/FF/DSP48` counts |
| **Physical Hardening Targets** (`hw/asic/`) | LibreLane (`sky130A`) & OpenROAD-flow-scripts (`asap7`) | `hw/asic/sky130_tt/config.json` (`tt_um_eccp131_rho` 64-bit Tiny Tapeout demo, 35 ns) and `hw/asic/asap7_7nm/config.mk` + `constraint.sdc` (`ecc_rho_core_256_64`, 1200 ps = 833 MHz) |
