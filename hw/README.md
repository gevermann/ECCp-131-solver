# `hw/` — Open-Source Generic Prime-Field ECC Pollard's Rho ASIC

A complete, vendor-IP-free SystemVerilog RTL, cocotb verification, SymbiYosys formal proof, Yosys area-only standard-cell/FPGA synthesis, and physical-design repository for a **programmable prime-field ECC Pollard's rho accelerator** (64-bit through 256-bit primes).

- **100% bit-exact on Certicom ECCp-131 ($R = 2^{140}$)** across `LIMB_W` $\in \{16, 32, 64\}$, verified directly against the production C11 replayer ([`native/eccp131_cpu_replay.c`](../native/eccp131_cpu_replay.c)) — including even-$y_m$ negation map, stateless 2-cycle escape, canonical-vertex point-doubling escape, and post-escape Distinguished Point checks (`DP > max_steps` priority).
- **Universal up to 256-bit primes** (`secp256k1` at $R = 2^{256}$, NIST P-192 / P-256, 64-bit `ecdlp.live` curves) via runtime CSRs (`p`, `a_m`, `r2`, `mu`, `num_limbs`, `last_bits`, `dp_w`) with zero RTL changes.
- **Zero-multiplier Kaliski binary modular inverter** (`ecc_mod_inv.sv`): pure shift-and-add datapath with guaranteed bounded termination in $\le 2 \lceil \log_2 p \rceil + 2$ cycles across **all** inputs (including invalid or composite $\gcd(a,p)>1$ inputs — zero infinite-loop states).
- **8-pin SPI Mode 0 chip wrapper** (`ecc_spi_top.sv` + parameterless Tiny Tapeout pinout `tt_um_eccp131_rho.sv`): single-clock-domain (`f_clk >= 8 * f_sck`, `t_CSS >= 2 * T_clk`), atomic status snapshots, busy-write gating, 64-bit step counters, full-hierarchy synchronous `abort_i`, and end-to-end verified DP recovery over bit-banged SPI pins.

---

## Directory Layout

```text
hw/
├── rtl/
│   ├── ecc_mod_addsub.sv      # Combinational prime-field add / sub / neg / cmp (+ formal assertions)
│   ├── ecc_mont_mul.sv        # Generic variable-shift CIOS Montgomery multiplier (R = 2^((L-1)*W + K))
│   ├── ecc_mod_inv.sv         # Zero-multiplier Kaliski binary modular inverter (universal termination)
│   ├── ecc_rho_core.sv        # Full Pollard's rho walk FSM (64-bit steps, post-escape DP, sync abort)
│   └── ecc_spi_top.sv         # 8-pin SPI Mode 0 ASIC top-level with atomic status snapshot & CSRs
├── model/
│   ├── mont_ref.py            # Bit-exact Python golden reference model
│   └── test_model_parity.py   # Parity suite vs. native/libeccp131_cpu_replay.dylib + secp256k1
├── tb/
│   ├── test_mont_mul.py       # Verilator + cocotb RTL verification (144/16, 256/32, 256/64, abort, clamp)
│   ├── test_mod_inv.py        # Verilator + cocotb RTL verification (144b, 256b, gcd>1, abort)
│   ├── test_rho_core.py       # Full-walk ECCp-131 (vs C11), post-escape DP, abort, degen, secp256k1
│   └── test_spi_top.py        # Compliant Mode 0 SPI (f_clk/8) ECCp-131 DP + 64-bit tt_um_eccp131_rho
├── formal/
│   ├── ecc_mod_addsub.sby     # SymbiYosys + Yices full 256-bit universal bmc + cover proof
│   ├── ecc_mont_mul.{sv,sby}  # Scaled 6-bit (L in {2,3}, K in {1,2}) Bitwuzla bmc + cover proof
│   └── ecc_mod_inv.{sv,sby}   # Scaled 6-bit (all primes/composites/invalid) Bitwuzla bmc + cover proof
├── synth/
│   ├── cmos_ge.lib            # Area-only Gate-Equivalent (NAND2 = 1.0 GE) Liberty model
│   ├── sky130_hd_subset.lib   # Area-only calibrated sky130_fd_sc_hd (130nm) cell-area subset
│   ├── asap7_7p5t_subset.lib  # Area-only calibrated ASAP7 7.5-track FinFET (7nm) proxy library
│   └── run_synth.py           # Automated Yosys ASIC + Xilinx UltraScale+ (xcup) synthesis
├── asic/
│   ├── sky130_tt/             # Parameterless tt_um_eccp131_rho (64b) + LibreLane sky130A config.json
│   ├── asap7_7nm/             # Universal 256b/64w core + OpenROAD-flow-scripts config.mk & constraint.sdc
│   └── perf_model.py          # Physics-calibrated silicon scaling & GPU-vs-ASIC economic crossover model
├── docs/ARCHITECTURE.md       # Mathematical proofs & microarchitectural specification
└── Makefile                   # Portable /bin/sh lint, test, formal, synth, perf, and GDS targets
```

---

## Quick Start

> **Prerequisite for `test`:** Build the C11 replay shared library at the repo root first (`native/libeccp131_cpu_replay.dylib` on macOS or `.so` on Linux) so golden-model and RTL tests cross-check directly against the production solver.

```bash
# Lint all 8 SystemVerilog modules with Verilator -Wall (0 warnings)
make -C hw lint

# Run golden model (4) + Verilator/cocotb RTL tests (10) = 14 tests total
make -C hw test

# Run all 6 SymbiYosys bmc + cover formal proofs (Yices + Bitwuzla, ~23s)
make -C hw formal

# Run Yosys area-only standard-cell (kGE, SKY130, ASAP7) + Xilinx UltraScale+ (xcup) synthesis
make -C hw synth

# Run the physics-calibrated silicon scaling & GPU-vs-ASIC economic crossover model
make -C hw perf

# Physical RTL-to-GDSII hardening:
make -C hw gds-sky130                  # LibreLane (sky130A) for tt_um_eccp131_rho
make -C hw gds-asap7 ORFS_DIR=/path/to/OpenROAD-flow-scripts
```

---

## Extracted Synthesis & Silicon Scaling Results

> **Methodology note:** `hw/synth/*.lib` are **area-only** single-output Liberty subsets (zero timing arcs, no Booth/FA arithmetic macros). Extracted `kGE` represents a conservative Yosys upper bound vs. commercial Booth+FA synthesis (~30–40% smaller multipliers), while real physical STA/P&R uses full PDK libraries in LibreLane (`sky130A`) and OpenROAD-flow-scripts (`asap7`).

### 1. Yosys Standard-Cell & Xilinx UltraScale+ (`xcup`) Synthesis + Verilator RTL Cycles/Step

| Module / Config | Area (kGE) | DFFs | SKY130 Cell Area | ASAP7 7 nm Proxy Area | Xilinx `xcup` (LUT / FF / DSP) | ECCp-131 RTL cyc/step |
|---|---:|---:|---:|---:|---:|---:|
| `ecc_mod_addsub (144b)` | 7.67 | 0 | 0.0298 mm² | 0.00042 mm² | 1,233 / 0 / 0 | — |
| `ecc_mod_inv (144b, 0-mul)` | 18.01 | 867 | 0.0726 mm² | 0.00102 mm² | 2,081 / 867 / 0 | ~185 avg |
| `ecc_mont_mul (144b, W=16)` | 17.46 | 821 | 0.0704 mm² | 0.00098 mm² | 2,559 / 821 / 1 | 174 / mul |
| `ecc_mont_mul (160b, W=32)` | 28.96 | 979 | 0.1142 mm² | 0.00161 mm² | 3,415 / 979 / 4 | 58 / mul |
| `ecc_mont_mul (192b, W=64)` | 63.20 | 1,298 | 0.2412 mm² | 0.00345 mm² | 5,283 / 1,299 / 16 | 24 / mul |
| **`ecc_rho_core (144b, W=16)`** | **68.08** | 3,153 | **0.2731 mm²** | 0.00385 mm² | 10,355 / 3,153 / 1 | **711.1** |
| **`ecc_rho_core (160b, W=32)`** | **84.27** | 3,551 | 0.3356 mm² | **0.00474 mm²** | 11,872 / 3,551 / 4 | **363.1** |
| **`ecc_rho_core (192b, W=64)`** | **129.46** | 4,350 | 0.5061 mm² | 0.00722 mm² | 15,315 / 4,351 / 16 | **261.1** |
| **`ecc_rho_core (256b, W=64)`** | **158.69** | 5,632 | 0.6257 mm² | **0.00884 mm²** | 19,433 / 5,632 / 16 | **261.1** (`483.9` secp256k1) |
| **`tt_um_eccp131_rho (64b, W=16, T=3)`** | **51.39** | 3,534 | **0.2124 mm²** | 0.00294 mm² | 5,509 / 2,510 / 1 | 64-bit SPI demo |

*Note on `tt_um_eccp131_rho` DFFs:* 1,024 of the 3,534 ASIC DFFs come from the 8-entry × 128-bit behavioral walk table (mapped to LUTRAM on Xilinx `xcup`, leaving 2,510 FFs). At ~0.35 mm² routed (60% util), it fits a 1 mm² SKY130 MPW shuttle directly; fitting Tiny Tapeout's maximum 8×2 tile (~0.26 mm² usable) requires streaming the walk table over SPI instead of storing it in flip-flops.

**Key microarchitectural findings:**
1. **For unbatched Kaliski cores (`Arch A`), `LIMB_W=32` beats `LIMB_W=64`:** Moving from `160b/32w` to `192b/64w` adds `+45.2 kGE` (`+34.2 kGE` for `ecc_mont_mul` + wider datapath registers) while Kaliski inversion (~185 cycles) stays fixed, so `160b/32w` delivers higher aggregate throughput and lower energy/step on the same die (`29.4 B/s` vs `26.5 B/s` on 7 nm, 200 mm²).
2. **Dark-silicon power density favors near-threshold DVFS (just like Bitcoin ASICs):** Packing 29,616 dense 3-MAC batched cores (`171.9 kGE` each, derived directly from our Yosys `43.4 kGE` 64×64 MAC + 5.4 KB batch SRAM @ `108 cyc/step`) onto a 400 mm² 5 nm die hits the 450 W thermal ceiling at `0.27 GHz` (`73.8 B/s`, `6,095 pJ/step`) at nominal `0.65 V`. Dropping voltage to **near-threshold DVFS (`0.40 V`, Antminer S21 regime)** unlocks **2.6× more throughput** inside the same package (**`192.0 B/s` @ `386 W`**, `2,012 pJ/step` = **8.7× more energy-efficient than an RTX 5090**; commercial Booth+FA multipliers push this further toward ~270–320 B/s).

### 2. Silicon Scaling vs. Measured GPUs (`ECCp-131` 1-Week Target: `58.27 T raw steps/s`, PUE `1.25×`)

| Target Architecture & Node | Cores / Die | `F_eff` | Rate / Chip | Power | Energy / Step | Chips (1 wk) | 1 wk Elec (`$0.10/kWh`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arch A (`RTL 144b/16w`) — **SKY130** (1.2 mm² MPW) | 1 | 28.5 MHz | 0.04 M/s | 21 mW | 525,303 pJ | 1.45B | $642,767 |
| Arch A (`RTL 160b/32w`) — **28 nm** (200 mm²) | 3,145 | 0.55 GHz | 4.76 B/s | 126.8 W | 26,609 pJ | 12,232 | $32,562 |
| Arch A (`RTL 160b/32w`) — **7 nm** (200 mm²) | 22,254 | 0.48 GHz | 29.42 B/s | 250.0 W | 8,499 pJ | 1,981 | $10,400 |
| Arch A (`RTL 192b/64w`) — **7 nm** (200 mm²) | 14,837 | 0.47 GHz | 26.53 B/s | 250.0 W | 9,423 pJ | 2,197 | $11,534 |
| Arch A (`RTL 256b/64w`, univ.) — **7 nm** (200 mm²) | 12,186 | 0.46 GHz | 21.63 B/s | 250.0 W | 11,557 pJ | 2,694 | $14,144 |
| Arch B (`Batch 3-MAC`) — **7 nm** (200 mm², nom) | 8,993 | 0.42 GHz | 34.87 B/s | 250.0 W | 7,169 pJ | 1,671 | $8,773 |
| Arch B (`Batch 3-MAC`) — **5 nm** (400 mm², nom `0.65 V`) | 29,616 | 0.27 GHz | 73.83 B/s | 450.0 W | 6,095 pJ | 790 | $7,466 |
| **Arch B (`Batch 3-MAC`) — 5 nm (400 mm², DVFS `0.40 V`)** | **29,616** | **0.70 GHz** | **191.96 B/s** | **386.1 W** | **2,012 pJ** | **304** | **$2,465** |
| **Arch B (`Batch 3-MAC`) — 3 nm (400 mm², DVFS `0.38 V`)** | **38,532** | **0.80 GHz** | **285.42 B/s** | **447.0 W** | **1,566 pJ** | **205** | **$1,924** |
| *Ref: Xilinx VU13P FPGA (direct unbatched RTL)* | *101* | *0.25 GHz* | *0.07 B/s* | *225.0 W* | *3,235,545 pJ* | *837,894* | *$3,959,049* |
| *Ref: Xilinx VU13P FPGA (DSP-batched est. max)* | *10k DSP* | *0.40 GHz* | *3.50 B/s* | *225.0 W* | *64,286 pJ* | *16,648* | *$78,662* |
| *Ref: NVIDIA RTX 5070 Ti (measured `w=28`)* | *70 SM* | *2.60 GHz* | *13.81 B/s* | *229.2 W* | *16,597 pJ* | *4,220* | *$20,312* |
| *Ref: NVIDIA RTX 5090 (measured `w=28`)* | *170 SM* | *2.69 GHz* | *34.21 B/s* | *600.0 W* | *17,539 pJ* | *1,704* | *$21,470* |

### 3. GPU vs. 5 nm DVFS ASIC Total Cost Crossover

Comparing measured **RTX 5070 Ti (`13.81 B/s` @ `$0.136/hr` Vast.ai P25 spot)** against a **5 nm DVFS Batched ASIC (`$25M` full mask/engineering/OSAT NRE, 25-wafer FOUP minimum, `~$589`/deployed chip at volume, PUE `1.25×`, 6-limb penalty above 138 bits on GPU and above 144 bits on ASIC)**:

| Curve | Expected Steps | Rented GPUs (Vast.ai P25) | 5 nm DVFS ASIC Total | ASIC Fleet (`<= 1 yr`) | Winner |
|---|---:|---:|---:|---:|---|
| **ECCp-131** | $3.52 \times 10^{19}$ | **$96,400** | $25.43M | 40 (15 kW) | **GPUs (~264× cheaper)** |
| **ECCp-140** | $1.06 \times 10^{21}$ | **$4.01M** | $25.56M | 175 (68 kW) | **GPUs (~6.4× cheaper)** |
| **ECCp-146** | $8.45 \times 10^{21}$ | $32.12M | **$27.18M** | 1,746 (674 kW) | **5 nm ASIC (crossover)** |
| **ECCp-150** | $3.38 \times 10^{22}$ | $128.48M | **$33.37M** | 6,983 (2.7 MW) | **5 nm ASIC (~3.8× cheaper)** |
| **ECCp-160** | $1.08 \times 10^{24}$ | $4.11B | **$294.25M** | 223,444 (86.3 MW) | **5 nm ASIC (~14× cheaper)** |
