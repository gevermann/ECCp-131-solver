# ECCp-131 Solver

High-throughput NVIDIA CUDA, Apple Silicon Metal, and portable AMD/Intel Vulkan 1.1 Pollard's rho engines, C11 CPU walk replayer, and multi-node distributed lease coordinator + 256-shard disk radix collision engine specialized for the unsolved [Certicom ECCp-131](https://www.certicom.com/content/certicom/en/the-certicom-ecc-challenge.html) challenge curve (`challenge-2009.pdf`, p. 48).

> **Research scope:** Certicom ECCp-131 remains unsolved. This repository provides an open-source single-GPU and multi-GPU walk engine, benchmark harness, live walk-slot and distinguished-point checkpointing, deterministic CPU collision replayer, and distributed coordinator/worker daemon; it does not contain a solution to the challenge.

## Author-Measured Performance (7 NVIDIA GPUs: Blackwell `sm_120`, Ada `sm_89`, Ampere `sm_86`)

Measured on verified GPUs (`CUDA 13.3.73` for the 7-GPU reference sweep below; `CUDA 12.8.1` / `13.0.48` for PR #34 AB/BA, `python3 -O`, CUDA ABI v11 / CPU ABI v6, `SNAP_MASK = 4095` / `M = 4096`, `SNAP_WINDOW = 16`, `DEFAULT_STEPS_PER_CALL = 4096`, `WALK_CONFIG_MAGIC = 0x100000fff10`). Raw logs, A/B ablations, sanitizer output, 7-GPU sweep logs, and a reproducible Vast.ai spot bid-ceiling calculator are archived in [benchmarks/rtx5090_600w_soak.txt](benchmarks/rtx5090_600w_soak.txt), [benchmarks/multi_gpu_arbitrage.txt](benchmarks/multi_gpu_arbitrage.txt), [benchmarks/soak_600w.py](benchmarks/soak_600w.py), and [benchmarks/spot_bid_calculator.py](benchmarks/spot_bid_calculator.py):

- **Current `main` (PR #34: branchless Pornin `BL_BASE_U30` + `SNAP_MASK = 4095` / `M = 4096`):**
  - **500 W RTX 5090 (`CUDA 12.8.1`, warm AB/BA, `B = 12`, `w = 28`):** **`30.867 → 31.42–31.48 B/s`** (**`+1.83%`** wall-clock, **`+3.55%`/clock** at `2,442 MHz`; `BL_BASE_U30` alone `+1.51%` wall-clock / `+2.73%`/clock, `M = 4096` alone `+0.79%`).
  - **600 W RTX 5090 (`CUDA 13.0.48`, two independent AB/BA hosts vs. pre-PR #34 `ad0eb18~1`):**
    - Cooler host (`65.7–77.6 °C`, `2,514–2,611 MHz`): **`33.835 B/s`** cool peak (`47.85 B eq/s`, `56.39 Mst/J` @ `65.7 °C`); AB/BA mean **`32.561 → 32.909 B/s`** (**`+1.07%`** wall-clock, **`+1.56%`** at steady `76.6 °C`, **`+2.32%`/clock**: `0.01264 → 0.01293 B/s/MHz`; 60 s soak `32.708 B/s`, `w = 30: 32.909`, `w = 32: 32.964 B/s`).
    - Warmer host (`79.2–85.6 °C`, `2,379–2,507 MHz`): **`+2.59%`/clock** (`0.01264–0.01267 → 0.01297–0.01299 B/s/MHz`; steady pair `30.620 → 30.903 B/s`, `+0.92%` wall-clock even at `-38.5 MHz` higher-IPC power-cap pullback; 60 s soak `31.170 B/s` = **`+3.72%`/MHz** vs. pre-PR #34 `CUDA 13.3` soak).
    - Projecting the measured 600 W power-capped gain (`+1.07%–+1.56%`) onto the pre-PR #34 600 W `CUDA 13.3` reference gives **`~33.4–33.5 B/s` soak / `~34.6–34.7 B/s` peak**.
  - **Live production fleet (`m57164` RTX 5080, same host):** `15.42 B/s` (pre-PR #34) → **`15.83–15.95 B/s` (`+2.7%–+3.4%`)**.
- **Pre-PR #34 reference (PR #6, `M = 1024`) NVIDIA GeForce RTX 5090 @ 600 W (`w = 28` default, `B = 12`, `979,200` walks):**
  - **34.21 billion raw steps/s** (`34.211 B/s`, **48.38 billion equiv plain steps/s** with the $\sqrt{2}$ negation-map speedup) in Track A steady-state evaluation (`600.01 W`, `2,688 MHz`, `57.02 Msteps/J`, `active = 99.999%`, `0` register spills, `compute-sanitizer` clean) and **34.14 billion raw steps/s** (`34.135 B/s`, `48.27 B equiv/s`, `600.0 W`, `71.5 °C`, `2,677 MHz`) in sustained 600 W production soak — **`+3.6%`** faster than the PR #5 baseline below (`283.9k` ideal GPU-hours expected / `266.7k` median).
- **Sustained 10-minute end-to-end production soak @ 600 W (PR #5 baseline, `w = 28`, `B = 12`, 5-minute thermal pre-warm + 5-minute timed window):**
  - **33.01 billion raw steps/s** (`33.012 B/s`, **46.69 billion equiv plain steps/s** with the $\sqrt{2}$ negation-map speedup) at `81,600` threads × `B = 12` (`979,200` genuine distinct `derive_start(t)` walks initialized on-GPU in `1.48 s`, stepped via phase-locked split Fast/Snap `EccP131CudaSolver.step(4096, auto_replace=True)` + `AsyncDpSink` 52-byte CRC-checked binary `.dpbin` persistence + on-GPU Shamir DP refills + on-GPU phase-locked cycle escape & catch-up; excludes initial `1.48 s` walk boot, DP collision matching, and post-window `79.0 ms` live `59.77 MiB` walk-slot checkpoint save / `252.3 ms` curve-validated load).
  - **Steady-state telemetry:** `avg 600.00 W` (`598.9–600.8 W`), `67.7 °C` (`66–68 °C`), `2,637 MHz` average SM clock (`2,632–2,647 MHz`), `12.517 Msteps/s/MHz`, `55.02 Msteps/J` (`77.81 Meq/J`), `active = 99.9993%`, `±0.03%` normalized 60 s half-range (`33.003–33.020 B/s`) across `9.91 trillion` measured raw steps (`72,865` binary `.dpbin` DPs = `3.61 MiB` verified on disk; `38.12M` cycle escapes in the 5-minute window; zero global prefix L2 traffic and `39.2 MB` hot L2 footprint).
- **End-to-end `--bench` configuration sweep @ 600 W (`w = 28` default, `--warmup-seconds 20 --seconds 30`):**
  - **`B = 12` (`979,200` walks):** **33.01 billion raw steps/s** (**46.68 B equiv/s**, `init = 1.50 s`, `active = 99.999%`)
  - **`B = 14` (`1,142,400` walks):** **32.66 billion raw steps/s** (**46.18 B equiv/s**, `init = 1.65 s`, `active = 99.999%`)
  - **`B = 16` (`1,305,600` walks):** **31.47 billion raw steps/s** (**44.50 B equiv/s**, `init = 1.81 s`, `active = 99.999%`)
- **End-to-end steady-state reference sweeps @ 600 W (`w = 30` & `w = 32`, `10 s` warmup + `30 s` measured):**
  - **`w = 30`, `B = 12` (`979,200` walks):** **33.19 billion raw steps/s** (**46.94 B equiv/s**, `600.06 W`, `2,626 MHz`)
  - **`w = 32`, `B = 12` (`979,200` walks):** **33.51 billion raw steps/s** (**47.40 B equiv/s**, `init = 1.30 s`, `active = 100.000%`)
  - **`w = 32`, `B = 14` (`1,142,400` walks):** **33.33 billion raw steps/s** (**47.14 B equiv/s**, `init = 1.44 s`, `active = 100.000%`)
  - **`w = 32`, `B = 16` (`1,305,600` walks):** **32.06 billion raw steps/s** (**45.33 B equiv/s**, `init = 1.59 s`, `active = 100.000%`)
- **Live 2× RTX 5090 `w = 30` Distributed Coordinator + C11 Radix Store Soak (`550 W`/GPU, `B = 14`, `k = 4096`, PR #4 build):**
  - **59.27 B raw/s (83.81 B equiv/s)** peak / **56.92 B raw/s (80.49 B equiv/s)** sustained across 120 s including aggressive 45 s rolling `69.73 MiB` slot checkpoints (`8.89 T` total steps reported, `8,246` `w = 30` DPs archived across `149` HTTP batches, `1.62 s` graceful `SIGTERM` preemption save + instant resume verified, `10/10` random archive C11 replays bit-exact, `0` errors).

### RTX 5090 Power-Efficiency Curve (`w = 28`, `k = 4096`, `CUDA 13.3.73`)

| Board Power Limit | Best Batch | Raw Steps/s | Equiv Plain/s | Avg SM Clock | Energy Efficiency | Notes |
|---:|---:|---:|---:|---:|---:|---|
| **400 W** *(PR #4)* | `B = 12` | `24.55 B/s` | `34.72 B/s` | `2,136 MHz` | `61.37 Msteps/J` (`86.79 Meq/J`) | Pre-Pornin reference curve |
| **450.1 W** *(PR #4)* | `B = 14` | `28.15 B/s` | `39.81 B/s` | `2,368 MHz` | **`62.54 Msteps/J` (`88.45 Meq/J`)** | Pre-Pornin efficiency peak |
| **550 W** *(PR #4)* | `B = 14` | `31.26 B/s` | `44.20 B/s` | `2,623 MHz` | `56.83 Msteps/J` (`80.37 Meq/J`) | Pre-Pornin reference curve |
| **600 W** *(PR #5)* | `B = 12` | `33.01 B/s` | `46.69 B/s` | `2,637 MHz` | `55.02 Msteps/J` (`77.81 Meq/J`) | `+4.6%` speed vs PR #4 600 W |
| **600 W** *(PR #6, `M = 1024`)* | `B = 12` | **`34.21 B/s`** | **`48.38 B/s`** | `2,688 MHz` | **`57.02 Msteps/J` (`80.64 Meq/J`)** | **`+3.6%` speed & `+3.6%` perf/W vs PR #5 (`34.14 B/s` soak); PR #34 adds `+2.59%`/clk (`+0.9–1.8%` @ 600 W, `+1.83%` @ 500 W)** |

### Multi-GPU Empirical Benchmarks & Spot-Market Arbitrage (`main`, `CUDA 13.3.73`)

Measured across 7 verified NVIDIA GPUs ([benchmarks/multi_gpu_arbitrage.txt](benchmarks/multi_gpu_arbitrage.txt)). `EccP131CudaSolver` and `eccp131_cluster.py worker` auto-select the empirically optimal batch size by SM architecture (`B = 12` on Blackwell `sm_120`, `B = 16` on Ada `sm_89` for `+4.7%` free speedup on RTX 4090). Because AI/LLM renters pay a 20–35% VRAM premium for 24–32 GB GPUs while ECCp-131 fits in 8–39.2 MB of L2, blending mid-tier Blackwell cards (`5070` / `5070 Ti` / `5080` / `5060 Ti`) with distressed-spot `5090`/`4090` cuts a 30-to-90-day Vast.ai spot campaign by **`12–24%` (`-$13k` to `-$38k`)** versus a 5090-only fleet *(assuming persistent off-box walk-slot checkpointing to eliminate `w = 30` spot-preemption truncation loss)*:

| GPU | Arch | SMs | L2 | Auto `B` | `w = 28` Raw B/s | `w = 30` Raw B/s | Avg Power | Efficiency (`Mst/J`) | Max Bid @ `$85k` | Max Bid @ `$95k` | Elec @ `$0.10/kWh` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RTX 5090** | `sm_120` | 170 | 96 MB | `12` | **34.21** | ~34.40 | 600.0 W | 57.02 | `$0.297/hr` | `$0.332/hr` | `$17.2k` |
| **RTX 4090** | `sm_89` | 128 | 72 MB | **`16`** | **20.55** | 20.69 | 448.7 W | 45.80 | `$0.179/hr` | `$0.200/hr` | `$21.4k` |
| **RTX 5080** | `sm_120` | 84 | 64 MB | `12` | **17.45** | 17.59 | 359.9 W | 48.48 | `$0.152/hr` | `$0.170/hr` | `$20.1k` |
| **RTX 5070 Ti** | `sm_120` | 70 | 48 MB | `12` | **13.81** | 13.92 | **229.2 W** | **60.23** | `$0.120/hr` | `$0.135/hr` | **`$16.2k`** |
| **RTX 5070** | `sm_120` | 48 | 48 MB | `12` | **10.24** | 10.35 | 232.9 W | 43.98 | `$0.089/hr` | `$0.100/hr` | `$22.1k` |
| **RTX 5060 Ti** | `sm_120` | 36 | 32 MB | `12` | **7.52** | 7.60 | 165.3 W | 45.48 | `$0.066/hr` | `$0.073/hr` | `$21.4k` |
| **RTX 3090** *(unthrottled†)* | `sm_86` | 82 | 6 MB | `12` | ~8.69† | ~8.73† | 350.0 W | ~24.8† | `$0.076/hr` | `$0.085/hr` | `$39.3k` |

*(†RTX 3090 overflows its 6 MB L2 by `2.5–3×` and aged spot hosts frequently throttle under `SW Thermal Slowdown` despite reporting 350 W TDP; pass `--min-raw-bps` to `eccp131_cluster.py worker` to fail fast with exit code `78` before leasing work. Recompute live bid ceilings and deduplicated Vast.ai fleet plans anytime via `python3 benchmarks/spot_bid_calculator.py --offers-json <offers.json>`.)*

### Apple Silicon Metal & Portable Vulkan 1.1 Benchmarks (`w = 28/30`, ABI v1, 100% Bit-Identical to CUDA & C11)

`EccP131MetalSolver` ([native/eccp131_metal.metal](native/eccp131_metal.metal) + [native/eccp131_metal.m](native/eccp131_metal.m)) and `EccP131VulkanSolver` ([native/eccp131_vulkan.comp](native/eccp131_vulkan.comp) + [native/eccp131_vulkan.c](native/eccp131_vulkan.c)) bring the same 5×28-bit Montgomery arithmetic, Pornin 2020 binary XGCD modular inversion, **workgroup-cooperative batch inversion** (2×–4× lower inversion overhead), on-chip threadgroup/LDS prefix staging, software-pipelined walk prefetching, phase-locked split Fast/Snap Ping-Pong fused single-pass walk kernels, on-GPU canonical-vertex cycle escape & catch-up, and Shamir 128-bit batch initialization to Apple Silicon Macs (`M1`–`M6`) and Windows/Linux AMD Radeon & Intel Arc GPUs with zero SDK installs:

- **Apple M6 (base 10-core GPU, Metal 3.0, `tg = 64`, 2-way cooperative XGCD, 8-slot SRAM prefix cache):**
  - **1.78 billion raw steps/s** (**2.51 billion equiv plain steps/s** with the $\sqrt{2}$ negation-map speedup) at default `32,768` threads × `B = 32` (`1,048,576` walks, `active = 99.999%`), and up to **1.80 B raw/s (2.55 B equiv/s)** at `B = 48` — **`+49%`** faster than the initial Metal port (`1.19 B/s`).
  - Auto-selected via `--backend auto` (default) on macOS: `make && python3 -O -u eccp131_cluster.py worker --work-dir ~/.eccp131_worker --coordinator https://coord.eccp131.org --worker-id <handle> --team <team> --gpus all`.
- **Apple M6 via Vulkan 1.1 / MoltenVK (`wg = 128`, 4-way cooperative XGCD, 6-slot LDS prefix cache, unrolled CIOS + software pipelining):**
  - **1.75 billion raw steps/s** (**2.48 billion equiv plain steps/s**) at `32,768` threads × `B = 32` (up to **1.77 B raw/s** at `B = 48`) — **`+38%`** faster than the initial Vulkan port (`1.27 B/s`). On Wave64 AMD GPUs (e.g. Radeon RX Vega 11), `wg = 128` automatically uses 2-way Wave64 cooperative XGCD + 6-slot LDS prefixes with Windows 2s WDDM TDR-safe command buffers.

### Theoretical Multi-GPU Campaign Projections (Extrapolated from 33.01 B raw steps/s @ 600 W; ~3% faster at PR #6 34.21 B/s)

The figures below are **analytical projections** ($n \approx 1.550 \times 10^{39}$) extrapolated from the measured PR #5 single-GPU 600 W `w = 28` steady-state rate (`33.012 B raw/s`; `33.19 B/s` at `w = 30` and `33.51 B/s` at `w = 32` trim GPU-hours a further `0.5–1.5%`; PR #6 `34.21 B/s` lowers expected effort to `~283,300` GPU-hrs / `~$70.8k` at `$0.25/hr`) assuming ideal random-walk birthday statistics, independent multi-worker seed ranges, and **persistent off-box walk-slot checkpointing**:

- **Expected (mean) first-collision effort:** $\sqrt{\pi n / 2} \approx 4.93 \times 10^{19}$ plain steps ($\sqrt{\pi n / 4} \approx 3.49 \times 10^{19}$ raw negation-map steps) $\approx$ **293,600 ideal RTX 5090 GPU-hours** (`~292,000` at `w = 30`, `~289,200` at `w = 32`; ~12.2 days on 1,000 600 W RTX 5090s, excluding DP detection delay).
- **Median (50% probability):** $\sqrt{2\ln(2)\cdot(n/2)} \approx 3.28 \times 10^{19}$ raw steps $\approx$ **275,800 ideal RTX 5090 GPU-hours** (`~274,300` at `w = 30`, `~271,700` at `w = 32`; ~11.5 days on 1,000 600 W RTX 5090s, excluding DP detection delay).
- **Distinguished-point width (`w = 28` default, `w = 30`, `w = 32`) & spot-preemption checkpointing:** At 33.01 B steps/s across `979,200` walks (`B = 12`, `~33,713 steps/s` per walk), the mean delay from a walk merge to its next DP is $2^w / 33{,}713$:
  - **`w = 28` (default):** **~2.2 hours** tail delay (`< 0.8%` / `~2.2k` GPU-hours on 1,000 GPUs), ~130 billion expected DPs = `~6.76 TB` (`6.15 TiB`) in lossless `52 B` `.dpbin` + `~2.08 TB` (`1.89 TiB`) across the 256 `16 B`/entry radix shard `.idx` files (`~6.39 MB/s` aggregate across 1,000 GPUs).
  - **`w = 30` (single-NVMe coordinator sweet spot):** **~8.9 hours** tail delay (`~3.0%` / `~8.9k` GPU-hours on 1,000 GPUs), ~32.5 billion expected DPs = `~1.69 TB` (`1.54 TiB`) `.dpbin` + `~520 GB` (`484 GiB`) across the 256 `16 B`/entry radix shard `.idx` files (`~1.60 MB/s` aggregate across 1,000 GPUs — fits on a single `4 TB` NVMe drive).
  - **`w = 32`:** **~35.4 hours (~1.5 days)** tail delay (`~12.1%` / `~35.4k` GPU-hours on 1,000 GPUs), ~8.12 billion expected DPs = `~422 GB` (`393 GiB`) `.dpbin` + `~130 GB` (`121 GiB`) across the 256 radix shard `.idx` files (`~0.40 MB/s` aggregate across 1,000 GPUs).
  For interruptible spot instances, `solver.save_slot_checkpoint()` / `load_slot_checkpoint()` snapshots all in-flight GPU walk slots (`59.77 MiB` at `B = 12` in `~79 ms`, SHA-256-checksummed and curve-validated on reload in `~252 ms`) so planned/graceful preemptions do not discard partial walk progress between DPs.

| Pricing Assumption | Rate | Expected (293.6k GPU-hrs) | Median (275.8k GPU-hrs) |
|---|---:|---:|---:|
| Electricity only (GPU 600 W @ $0.10/kWh) | $0.06/hr | ~$17,600 | ~$16,500 |
| Vast.ai spot (low-end assumption) | $0.19/hr | ~$55,800 | ~$52,400 |
| Vast.ai spot (mid-range assumption) | $0.25/hr | ~$73,400 | ~$69,000 |
| Vast.ai spot (bulk assumption) | $0.30–$0.35/hr | ~$88,100–$102,800 | ~$82,700–$96,500 |
| Vast.ai on-demand (typical assumption) | $0.70/hr | ~$205,500 | ~$193,100 |

*(Illustrative arithmetic only: assumes sustained 600 W `w = 28` throughput (`33.01 B raw/s`), ideal random-walk collision statistics, independent multi-worker seed allocation, and excludes DP detection delay, spot availability/preemption, external DP coordinator/storage, and host power overhead.)*

## Architecture

- **Hardcoded ECCp-131 5×28-bit Montgomery arithmetic** (`R = 2^140`) using PTX `mad.wide.u32`, funnel shifts, hardware borrow-flag PTX reductions (`sub.cc.u32`/`subc.cc.u32` in `sub_pre_28`, `sub_if_ge_p2`, `sub_if_ge_p`, branchless `mod_neg28_nz`), literal `p / 2p / 3p` immediates, dedicated squaring (`mont_sqr28`), fused squaring-subtraction (`mont_sqr_sub2_p3_28`), fused multiplication-subtraction (`mont_mul_sub_p_28`), compile-time `w ∈ {28, 30, 32}` kernel specialization (`is_dp28_t`, `branch_index28_t`), explicit multi-GPU `device_id` context binding (`eccp131_cuda_create_on_device`), and zero `mont_reduce` calls in the hot loop.
- **Phase-locked split Fast/Snap Double-Buffered Warp-Specialized kernel (`15+1 M=3`)**:
  - 16 warps/CTA (15 walker warps + 1 dedicated inverter warp), balanced 4 warps per SM subcore (`SC0..SC2 = 4` walkers, `SC3 = 3` walkers + `1` inverter).
  - **Phase-locked launch-aligned Fast/Snap split (`eccp131_walk_warpspec_fast_kernel` + `eccp131_escape_cycles_catchup_kernel`)**: eliminates steady-state intra-warp cycle-escape phase desync (`active = 99.9992%`), strips `warpspec_slow_bank`, `warpspec_compute_fast_rem`, `steps_buf`, `snap_buf`, `cycles`, and `max_len` from the `4,080`-step pure-fast hot loop (`SNAP_MASK = 4095 / M = 4,096` as of PR #34; updating `snap_buf` and checking `max_len` once in the epilogue at `m == 0`), catches up escaped short-cycle walks (`<= 15` steps, `SNAP_WINDOW = 16`) on-GPU with zero host sync so all active walks remain 100% phase-locked and bit-identical to age-based CPU `replay_walk()`, and runs `1 × 4,096`-step macro-cycle per default `step(4096)` host call.
  - **Single-copy unrolled ping-pong hot loop + streaming loads/stores**: fuses REVERSE + FORWARD into one pass per bank with LSU scoreboard decoupling, single-copy compile-time unrolling of the pure-fast `k`-loop (with full 30-step `#pragma unroll` on Pornin 2020 XGCD as of PR #34), coherent `ld.global.L1::no_allocate` + `L2::evict_last` streaming loads (`sm_80+`), coherent `st.global.L1::no_allocate` streaming stores (`ws_stg_stream_v4`/`v2`), precomputed SMEM prefix base indexing, and **unpacked 5-register prefix high-limb cache (`FastPrefHiRegs`)** (`0` register spills across all 233 compiled functions).
  - 5 symmetric 3-warp groups synchronized via non-aligned PTX `barrier.sync` (`0` shared-memory hazards and `0` errors verified under `compute-sanitizer --tool racecheck`, `synccheck`, and `memcheck` in [benchmarks/rtx5090_600w_soak.txt](benchmarks/rtx5090_600w_soak.txt)) with register-cached pair products and a 10-slot vectorized `uint4` staging buffer, shrinking the inverter warp's register-unrolled Montgomery batch-inversion tree to 5 elements.
  - **Unified 1-loop Pornin 2020 5×30-bit binary XGCD modular inversion (`mont_inv28_divsteps_ee`)**: exploits Blackwell `sm_120` native 64-bit `IMNMX.U64`/`SEL.64`/`IADD.64` (`add.u64` transition-matrix doubling), initializes `u = R^2 mod p` to eliminate the trailing Montgomery multiply, switches warp-synchronously into an exact 60-bit tail with `xa == 0` early break (~7 rounds = 210 steps vs. 10 rounds = 300 divsteps, `-31%` inverter latency removing 12% walker idle at `B = 12`), and stays compact (full 30-step `#pragma unroll` with branchless `extract_pornin62` as of PR #34, 0 register spills, 0 stack frame) to avoid SM L1 I-cache contention with the 15 walker warps.
  - Unpacked 40 B/walk hot point state (`uint4 x_lo`, `uint4 y_lo`, `uint2 xy4` embedding 8-bit `branch_j` and 1-bit `active`), 256-entry pre-added `(rx+p, ry+p)` SMEM walk table (10 KiB) + 5 vectorized `uint4` (`LDS.128`/`STS.128`) SMEM prefix slots/bank (`WS_SH_PREF = 5`, `97.5 KiB <= 99 KiB` SMEM; **100% SMEM-resident prefix buffer and `39.2 MB` hot L2 footprint at default `B = 12`**, `~40.8%` of RTX 5090's 96 MB L2).
- **Scalar-free GPU walk loop, binary `.dpbin` sink & live walk-slot checkpointing**: the GPU walk loop maintains no per-step `(a, b)` scalar state (initial `(a_0, b_0)` are passed to GPU staging memory once per walk start); distinguished points can be persisted in lossless `52 B` CRC-checked binary format (`.dpbin`, ~2.8× smaller and faster to stream-validate than JSONL) or JSONL, colliding walks are replayed bit-exactly on CPU via [eccp131_cpu_replay.c](native/eccp131_cpu_replay.c), and `save_slot_checkpoint()` / `load_slot_checkpoint()` atomically persist and restore all live GPU walk slots across preemptions.
- **Negation map & age-independent cycle escape**: Canonicalizes `{P, -P}` to even Montgomery `y`, breaks 2-cycles with local, age-independent branch stepping, snapshots the 64-bit partial fingerprint `(x_m_lo56 << 8) | branch_j` so short cycles containing 2-cycle transitions are detected, and escapes them on-GPU via canonical minimum-`x_m` vertex doubling (`eccp131_escape_cycles_kernel` / `eccp131_escape_cycles_catchup_kernel`), preserving walk coalescence across walk ages without false-triggering on 2-cycle bounces.
- **On-GPU Shamir batch initialization & refills**: `eccp131_cuda_init_slots_batch` computes `a_0*P + b_0*Q` in Jacobian Montgomery coordinates directly on the GPU (bit-exact with `derive_start(t)`), booting all `979,200–1,142,400` genuine distinct walks in `~1.2–1.6 seconds` instead of ~35 minutes on CPU, and refilling DP-completed slots on-GPU.
- **General fallback kernel, Apple Silicon Metal & Portable Vulkan 1.1 backends**: On CUDA, arbitrary small/custom grids or GPUs with `< 99 KiB` SMEM automatically use the bit-identical General fallback kernel. On macOS (`M1`–`M6` / `MTLGPUFamilyApple7+` or `Mac2`), [native/eccp131_metal.metal](native/eccp131_metal.metal) + [native/eccp131_metal.m](native/eccp131_metal.m) run phase-locked split Fast/Snap Ping-Pong fused single-pass Metal 3.0 kernels with 2-way workgroup-cooperative batch inversion (`tg_size = 64`), 8-slot threadgroup SRAM prefix caching, software-pipelined prefetching, watchdog-safe command-buffer chunking, and zero 64-bit device atomics. On Windows/Linux AMD Radeon & Intel Arc GPUs, [native/eccp131_vulkan.comp](native/eccp131_vulkan.comp) + [native/eccp131_vulkan.c](native/eccp131_vulkan.c) embed validated SPIR-V 1.3 shaders with 2-way/4-way cooperative batch inversion, LDS prefix staging, software pipelining, and zero compile-time or link-time Vulkan SDK dependencies.

## Distributed Coordinator & Multi-GPU Fleet / Public Worker

[eccp131_cluster.py](eccp131_cluster.py) and [native/eccp131_radix_store.c](native/eccp131_radix_store.c) provide a zero-dependency distributed campaign coordinator and multi-GPU worker daemon supporting **both** private spot/on-demand GPU fleets and untrusted public contributors:

- **256-shard C11 LSD-radix collision engine (`RadixDpStore`):** Validates incoming `52 B` `.dpbin` batches in C11 (`eccp131_verify_dpbin_batch`: upper 26 bits of IEEE CRC-32, lease seed bounds, step bounds, `< p`, canonical even Montgomery `y_m`, Weierstrass curve membership, and `w`-mask), `fsync`-appends lossless records to `archive.dpbin`, probes a fixed `16 MiB` (`1,048,576`-slot) 4-way set-associative hot collision cache in steady-state RAM, and indexes `80`-bit `x_m >> w` fingerprints + `48`-bit record IDs (`16 B`/entry) across 256 NVMe shard files (`shards/shard_00.idx`..`shard_ff.idx`). Dirty shards compact on a geometric LSM growth schedule (`Theta(N log N)` total disk writes; `2 × single-shard size` transient buffer during compaction, e.g. `~4.1 GB` peak at the end of a full `32.5B`-DP `w = 30` campaign) via non-recursive 16-pass C11 LSD radix sort (`eccp131_sort_and_scan_shard`), and candidate pairs are replay-verified on a lock-free background worker thread (`pread` + cancelable `eccp131_cpu_audit_dp_walk`), writing any recovered discrete log to `0o600` `solution.json`.
- **Dual-mode security (private fleet + public crowdsourced contributors):** Separates worker principals strictly by trust domain (`trusted:<id>` vs. `public:<id>`) with dedicated lease pools and reserved authenticated handler concurrency (cap unauthenticated requests to half of `CoordinatorHTTPServer` worker threads so public Sybil traffic cannot ban private principals or exhaust private-fleet lease quotas; front public deployments with reverse-proxy per-IP connection/rate limiting to protect raw TCP accept slots, and pass `--trust-proxy-headers` behind a local TLS reverse proxy so per-IP public lease quotas use forwarded client IPs rather than `127.0.0.1`). Leases carry unguessable per-lease capability tokens (stored SHA-256-hashed on the coordinator in `coordinator_state.json`; worker local `0o600` spool/resume metadata files in `--work-dir` retain active lease capability tokens for retry/resume, so `--data-dir` and `--work-dir` should live in `0700` directories outside the Git checkout and public backups). All remote workers, `status`, and `leaderboard` clients require `https://` by default (refusing HTTP redirects to prevent credential/capability leakage or TLS downgrade; terminate TLS via Caddy/Nginx/Cloudflare Tunnel in front of `--host 127.0.0.1`), and `solution_hex` is exposed over HTTP `GET /api/v1/status` only when an explicit `--admin-token` (`ECCP131_ADMIN_TOKEN`, enforced distinct from worker `--auth-token`) is configured. Untrusted batches undergo two-tier (fast synchronous + multi-worker Algorithm-R reservoir background pool) C11 first-DP walk-replay spot-auditing (`--audit-workers`, `--async-audit-queue-max`, `--audit-samples-untrusted`, `--audit-rate-untrusted`, `--sync-audit-max-steps`) — revoking all active leases of caught cheaters, reclaiming their seed ranges, strike-banning cheating public principals, and durably tombstoning/pruning forged records without blocking HTTP ingestion at `w >= 28`.
- **Multi-GPU spot supervisor & preemption-aware spooling (`DistributedLeaseWorker`):** Spawns one worker process per local GPU (`--gpus all` or `--gpus 0,1,2,3`, auto-selecting CUDA, Apple Silicon Metal, or AMD/Intel Vulkan via `--backend auto|cuda|metal|vulkan`), auto-selects optimal batch size per GPU architecture (`B = 12` on `sm_120`, `B = 16` on `sm_89`, `B = 16–32` on Vulkan by VRAM tier, `B = 32` on Apple Silicon Metal), verifies GPU bit-exactness against C11 replay plus optional board power limits (`--min-power-limit-watts 580` on CUDA) and sustained full-GPU throughput floors (`--min-raw-bps 32.0`, exiting with code `78` before leasing work if a host is power-capped or thermally throttled), emits live periodic status & throughput lines to `stderr` (`--status-interval-sec`, default `30`s, `0` to disable, leaving `stdout` clean for the final JSON summary), rotates across exhausted leases seamlessly with transient retry backoff without resetting in-flight GPU walks (`MultiLeaseSeedAllocator`), spools `.dpbin` segments locally across coordinator restarts (`StoreAndForwardSpooler`), and traps `SIGTERM`/`SIGINT` to checkpoint live GPU walk slots during orderly shutdowns (assuming sufficient preemption grace time before hard `SIGKILL`).

- **Verified Public Leaderboard, Team Attribution & Live Web Dashboard (`GET /`, `GET /api/v1/leaderboard`):** Tracks individual contributor and `--team` / sponsor totals strictly from cryptographically verified non-tombstoned DPs (never self-reported `steps_delta`), reconciles duplicate-tombstoned DPs automatically and scrubs caught cheaters from both individual and team scoreboards, serves cached 15-minute verified throughput and exact birthday collision probability $1 - \exp(-S^2/n)$, serves a zero-dependency live dashboard ([web/index.html](web/index.html)) with strict CSP headers (`--no-dashboard` to disable, optional `--cors-origin` for read-only cross-origin dashboards), and ships a portable `linux/amd64` multi-arch CUDA fatbin worker image ([docker/Dockerfile.worker](docker/Dockerfile.worker)) covering `sm_61` through `sm_120` (CUDA 12.8 base for broad `R570+` host driver compatibility).

```bash
# Load ECCP131_AUTH_TOKEN and ECCP131_ADMIN_TOKEN from a mode-0600 file outside the repo
# (or a service manager EnvironmentFile=) so secrets never enter process argv or shell history:
#   set -a; . /etc/eccp131/coordinator.env; set +a

# 1. Start coordinator on loopback (front with an https:// TLS reverse proxy for remote nodes;
#    serves live dashboard on GET / and public leaderboard JSON on GET /api/v1/leaderboard)
python3 -O -u eccp131_cluster.py coordinator \
  --data-dir /var/lib/eccp131/campaign --host 127.0.0.1 --port 13100 \
  --w 30 --public-workers --trust-proxy-headers

# 2. Run multi-GPU private spot fleet node over HTTPS (reads ECCP131_AUTH_TOKEN from environment;
#    auto-selects B=12 on sm_120 / B=16 on sm_89 and exits 78 on throttled hosts)
python3 -O -u eccp131_cluster.py worker \
  --coordinator https://coord.example.com --work-dir /var/lib/eccp131/worker \
  --team MySponsorTeam --gpus all --min-power-limit-watts 580 --min-raw-bps 32.0

# 3. Run public contributor worker via pre-built standalone binaries (zero Python/compiler/CUDA/Vulkan SDK —
#    Windows x64 CUDA+Vulkan, macOS Apple Silicon Metal, Linux x64 CUDA+Vulkan; see GitHub Releases & SHA256SUMS.txt):
#    - Windows (PowerShell — NVIDIA GTX 10/16 & RTX 20-50 Driver 572.61+, AMD Radeon RX Vega / RX 5000-9000, or Intel Arc):
#      .\eccp131-worker\eccp131-worker.exe --coordinator=https://coord.eccp131.org --worker-id=alice --team=TeamHN --gpus all
#    - macOS (Apple Silicon Metal) / Linux (NVIDIA Driver R570+ or AMD/Intel Mesa Vulkan 1.1, glibc 2.35+):
#      ./eccp131-worker/eccp131-worker --coordinator=https://coord.eccp131.org --worker-id=alice --team=TeamHN --gpus all
#    Or via prebuilt linux/amd64 multi-arch Docker (Linux / Vast.ai / RunPod / Windows WSL2;
#    requires NVIDIA host driver R570+; named volume inherits UID 10001 ownership automatically, or pass --user "$(id -u):$(id -g)" for bind mounts):
docker run --gpus all --rm -v eccp131_work:/work ghcr.io/gevermann/eccp131-worker:latest \
  --coordinator=https://coord.example.com --worker-id=alice --team=TeamHN --gpus all

# 4. Query campaign progress or verified leaderboard from CLI
python3 -u eccp131_cluster.py status --coordinator https://coord.example.com
python3 -u eccp131_cluster.py leaderboard --coordinator https://coord.example.com --limit 25
```

## Requirements & Scope

- **Windows Desktop App (Microsoft Store):** One-click signed MSIX install for Windows 10/11 64-bit — [ECCp-131 Solver on Microsoft Store](https://apps.microsoft.com/detail/9MVJFZFTZF99) *(update `v0.2.9` pending Store review for live coordinator compatibility; use the CLI ZIP below meanwhile)*.
- **Pre-Built Standalone Binaries (GitHub Releases):** Zero Python, compiler, CUDA Toolkit, or Vulkan SDK required — download `eccp131-worker-windows-x86_64.zip` (Windows 10/11 + NVIDIA GTX 10/16, RTX 20–50 Driver 572.61+ OR AMD Radeon RX Vega / RX 5000–9000 Adrenalin OR Intel Arc), `eccp131-worker-macos-arm64.tar.gz` (Apple Silicon M1–M6 + macOS 13+), or `eccp131-worker-linux-x86_64.tar.gz` (Linux glibc 2.35+ + NVIDIA Driver R570+ OR AMD/Intel Vulkan 1.1), verify against `SHA256SUMS.txt`, and run directly.
- **Building from source:**
  - **Python:** Python `3.9+` (standard library only; zero third-party packages).
  - **CPU replayer & radix collision store (macOS, Linux, Windows MSVC):** Portable 64-bit C11 compiler (`clang`, `gcc`, or MSVC `cl /std:c11`).
  - **CUDA GPU solver (Linux & Windows):** NVIDIA CUDA Toolkit `12.8+` or `13.x` (`nvcc`). The `15+1` WarpSpec fast path requires `sm_80+` and `>= 97.5 KiB` dynamic shared memory per block (e.g., `sm_80` / `sm_89` / `sm_90` / `sm_120`); older or smaller-SMEM CUDA devices (`sm_61` / `sm_70` / `sm_75`, e.g. GTX 1080 Ti, V100, RTX 20xx) automatically use the bit-identical General fallback kernel.
  - **Vulkan 1.1 GPU solver (Windows & Linux AMD / Intel):** Zero compile-time or link-time Vulkan SDK required (`native/eccp131_vulkan.c` embeds pre-validated SPIR-V 1.3 shaders and dynamically loads `vulkan-1.dll` / `libvulkan.so.1` from stock Adrenalin / Mesa drivers). Rebuilding SPIR-V from `native/eccp131_vulkan.comp` (`make vulkan-shaders`) requires `glslangValidator` (or `glslc`) and `spirv-val`.
  - **Metal GPU solver (macOS Apple Silicon):** macOS `13+` with Apple Command Line Tools (`xcode-select --install`, no full Xcode app required) and an Apple Silicon (`M1`–`M6`, `MTLGPUFamilyApple7+`) or Metal 3.0 Mac GPU.

## Build & Verify

```bash
# Build CPU replayer, C11 radix collision store (macOS/Linux), Metal solver (macOS), Vulkan solver (Linux), and CUDA solver (Linux with nvcc)
make
# For cross-compilation or GPU-less CI containers, pass CUDA_ARCH explicitly or build the portable multi-arch fatbin:
# make cuda CUDA_ARCH=sm_120
# make cuda-fatbin ARCH_FLAGS=""

# Run CPU, cluster, Metal, Vulkan, worker-CLI & harness tests (65/84 run live on Apple Silicon Macs with 9 CUDA + 10 Vulkan skips, or 75/84 with MoltenVK + `make vulkan`; 55/84 run on GPU-less Linux with 29 GPU skips, or 65/84 with Mesa Lavapipe)
make test

# Require all 10/10 Apple Silicon Metal GPU & live distributed-worker tests on macOS
ECCP131_REQUIRE_METAL=1 python3 -u tests/test_eccp131_metal.py -v

# Require all 12/12 Vulkan 1.1 Compute GPU & live distributed-worker tests (AMD/Intel GPU, MoltenVK, or Mesa Lavapipe with ECCP131_VULKAN_ALLOW_CPU=1)
ECCP131_REQUIRE_VULKAN=1 python3 -u tests/test_eccp131_vulkan.py -v

# Run all 32/32 solver, CUDA GPU & distributed cluster tests on a CUDA host (requires CUDA + >=97.5 KiB SMEM)
ECCP131_REQUIRE_CUDA=1 ECCP131_REQUIRE_WARPSPEC=1 python3 -u tests/test_eccp131_solver.py -v && python3 -u tests/test_eccp131_cluster.py -v

# Run bit-exact validation + end-to-end GPU throughput sweep (auto-detects CUDA, Apple Silicon Metal, or Vulkan)
make bench

# Run the 10-minute sustained production soak with live nvidia-smi telemetry & slot checkpoint check
python3 -O -u benchmarks/soak_600w.py
```

> **Note on test suite & benchmark scope:**
> - **CPU vs. GPU test coverage:** `make test` runs 84 test methods across six suites: [tests/test_eccp131_solver.py](tests/test_eccp131_solver.py) (9 host/CPU tests with optional GPU parity/slot-checkpoint sub-checks + 9 dedicated CUDA GPU tests that skip cleanly without CUDA unless `ECCP131_REQUIRE_CUDA=1` is set), [tests/test_eccp131_cluster.py](tests/test_eccp131_cluster.py) (14 host/CPU distributed coordinator, radix store, worker progress logging, backend-routing, security/audit, throughput-watchdog, team-leaderboard/dashboard, crash-recovery, and simulated multi-worker tests), [tests/test_eccp131_metal.py](tests/test_eccp131_metal.py) (10 dedicated Apple Silicon Metal GPU conformance tests that skip cleanly without Metal unless `ECCP131_REQUIRE_METAL=1` is set), [tests/test_eccp131_vulkan.py](tests/test_eccp131_vulkan.py) (12 portable Vulkan 1.1 Compute GPU conformance, Pornin 2020 boundary, SPIR-V header SHA-256 sync, backend-priority, multi-CB TDR chunking, checkpoint, planted 131-bit DL recovery, and live C11-audited distributed-worker tests verified on MoltenVK and CI Mesa Lavapipe), [tests/test_worker_cli.py](tests/test_worker_cli.py) (18 cross-platform Windows/frozen runtime, isolated non-`pread` `RadixDpStore`, bundled HTTPS CA store, standalone CLI/packager dispatch, hardware/OS/version telemetry & Sybil-resistant `hardware_summary`, `sm_61..sm_120` + Vulkan packaging sync, and `web/index.html` tests), and [tests/test_nanoclimb_harness.py](tests/test_nanoclimb_harness.py) (12 NanoClimb cost-model, workspace, and security-hardening tests).
> - **Synthetic planted-collision DL tests:** Discrete-log recovery tests use known 131-bit test scalars (`Q_test = l_test * P`) and deliberately planted walk collisions on the ECCp-131 curve to validate end-to-end DP emission, C11 seed replay, and modular scalar recovery; they do not demonstrate a solution to the Certicom challenge.
> - **Production benchmark path:** `--bench` and [benchmarks/soak_600w.py](benchmarks/soak_600w.py) exercise the full single-GPU production loop — initializing `total_walks` genuine distinct `derive_start(t)` walks on-GPU, stepping in default `DEFAULT_STEPS_PER_CALL = max(4096, SNAP_MASK + 1)` (`4096`, `SNAP_MASK = 4095`) batches via `EccP131CudaSolver.step(..., auto_replace=True)`, `EccP131MetalSolver.step(..., auto_replace=True)`, or `EccP131VulkanSolver.step(..., auto_replace=True)`, persisting DPs to lossless `52 B` binary `.dpbin` (or JSONL) via `AsyncDpSink(..., track_collisions=False, max_queue_batches=64)`, and refilling DP-completed slots on-GPU (`--bench` sweeps `B = 12, 14, 16` on CUDA, `B = 24, 32, 48` on Apple Silicon Metal, and `B = 16, 24, 32` on Vulkan; [benchmarks/soak_600w.py](benchmarks/soak_600w.py) additionally exercises `save_slot_checkpoint()` / `load_slot_checkpoint()` round-trip restoration across sampled slots and post-recovery DP file verification). `AsyncDpSink` enforces exclusive per-file locking (`flock`), auto-detects `.dpbin` headers/extensions, stream-validates persisted records in bounded 64 KiB chunks (`< 1 MB` peak traced Python memory when `track_collisions=False`, enforcing a 64 KiB per-line JSONL cap including newline), repairs torn trailing crash records while preserving non-checkpoint files (rejecting any file that is not a valid checkpoint or a canonical `'{"t": ...'` DP prefix), reloads DPs into `dp_table` when `track_collisions=True`, and exposes `solver.solution` live after `sink.flush()`. Default solver instances draw a random 64-bit seed offset (`secrets.randbits(64)`) to avoid accidental duplicate walks.

## Layout

- `eccp131_solver.py` — Standalone Python driver, inline `ShortWeierstrassCurve`, binary `.dpbin` + JSONL `AsyncDpSink`, atomic GPU walk-slot checkpointing, reference replayer, and `--bench`.
- `eccp131_cluster.py` — Distributed lease coordinator HTTP server/client, `RadixDpStore`, store-and-forward `.dpbin` spooler, spot GPU health watchdog, and multi-GPU worker supervisor.
- `native/eccp131_cuda.cu` — CUDA phase-locked split Fast/Snap WarpSpec (`15+1 M=3`, `w ∈ {28, 30, 32}` specialized), General fallback, cycle-escape & catch-up, Shamir batch-init, multi-GPU device selection, and bulk slot export/import kernels & C ABI (ABI v11).
- `native/eccp131_metal.metal` & `native/eccp131_metal.m` — Apple Silicon Metal 3.0 phase-locked split Fast/Snap Ping-Pong walk, cycle-escape & catch-up, and Shamir batch-init shaders plus Objective-C ARC host bridge & C ABI (ABI v1, runtime MSL compilation).
- `native/eccp131_vulkan.comp`, `native/eccp131_vulkan_spv.h` & `native/eccp131_vulkan.c` — Portable Vulkan 1.1 Compute shaders (SPIR-V 1.3, compiled via `scripts/compile_vulkan_shaders.py`) and zero-SDK dynamic-loader C11 host bridge & C ABI (ABI v1) unlocking Windows & Linux AMD GPUs (GCN/Vega, RDNA 1/2/3/4) and Intel Arc GPUs without any SDK install.
- `native/eccp131_cpu_replay.c` — Fast C11 CPU walk replayer, cancelable first-DP walk auditor, and incremental slot stepper (ABI v6).
- `native/eccp131_radix_store.c` — Fast C11 `.dpbin` batch curve/CRC-32/mask verifier, 4-way set-associative hot collision cache, and non-recursive 16-pass LSD radix shard scanner (ABI v1).
- `tests/test_eccp131_solver.py` — 9 CPU/hybrid + 9 CUDA tests covering conformance, architecture-aware batch sizing, Metal helper validation, `mont_mul_sub_p_28` & Pornin 2020 binary XGCD edge cases, unrolled pure-fast `B = 10..18` / `w = 28..32` boundaries, cycle coalescence, streaming `.dpbin`/JSONL `AsyncDpSink` recovery, atomic GPU slot checkpointing, phase-locked split Fast/Snap & catch-up invariants, ABI checks, and planted-collision 131-bit DL recovery.
- `tests/test_eccp131_metal.py` — 10 Apple Silicon Metal tests covering bit-exactness across `w ∈ {1, 12, 28, 30, 32, 63}`, `B = 1` / `B = 65`, `FC_USE_TG_TBL=1`, multi-CB chunking, all 21 Pornin 2020 boundary denominators, degeneracy/overflow/ABI checks, slot checkpoints, context isolation, planted 131-bit DL recovery, and live C11-audited distributed worker integration.
- `tests/test_eccp131_vulkan.py` — 12 portable Vulkan 1.1 Compute tests covering embedded SPIR-V SHA-256 sync, CUDA > Metal > Vulkan auto-resolution priority, bit-exactness across `w ∈ {1, 12, 28, 30, 32, 63}`, `B = 1` / `B = 65`, multi-CB TDR chunking, all 21 Pornin 2020 boundary denominators, degeneracy/overflow/ABI checks, slot checkpoints, context isolation, planted 131-bit DL recovery, and live C11-audited distributed worker integration.
- `tests/test_eccp131_cluster.py` — 14 distributed cluster tests covering C11 batch verification, hot-cache and cold-shard 256-way LSD-radix 131-bit DL recovery, crash/tombstone/pending-collision rebuild, star-anchor forged-record pruning, trust-domain & multi-header proxy-IP isolation, cross-batch duplicate replay & decoy-padding audit protection, lossless spool sequence-gap recovery, two-tier async C11 spot-audit cheater banning, seamless multi-lease rotation & expired-lease slot eviction, simulated orderly worker interruption/resume over HTTP, `--min-raw-bps` throughput watchdog fail-fast, auto/CUDA/Metal backend routing & supervisor forwarding, live `stderr` worker progress logging, `benchmarks/spot_bid_calculator.py` deduplication, and team/verified leaderboard, anti-farm reconciliation & dashboard/CORS guardrails.
- `tests/test_worker_cli.py` — 18 standalone-binary and cross-platform tests covering Windows/macOS/Linux native library discovery, Windows `os.add_dll_directory` retention & deduplication, frozen `LD_LIBRARY_PATH_ORIG` restoration, isolated non-`pread` `RadixDpStore` collision replay, bundled Mozilla CA store HTTPS wiring, `scripts/worker_cli.py` routing, frozen Windows multi-GPU supervisor spawn/shutdown, `scripts/package_binary.py` smoke-env sanitization, Linux `libstdc++` stripping for Mesa Vulkan compatibility, target-spec Vulkan bundling, worker hardware/OS/version telemetry & Sybil-resistant `hardware_summary` aggregation, `sm_61..sm_120` fatbin parity, and `web/index.html` release links, PowerShell quoting, and mobile/desktop OS detection.
- `web/index.html`, `web/math.html`, `web/gpu.html` — Zero-dependency live campaign dashboard (plain-English verified step progress & RTX 5090-hour equivalents, SVG birthday probability curve, live fleet throughput, Teams & Individual leaderboards, copyable 1-liner join commands, and `?demo=1` preview), `/math` ECC & Pollard's rho explainer, and `/gpu` solver architecture & speed/cost improvement curve.
- `docker/Dockerfile.worker` — Two-stage portable `linux/amd64` multi-arch CUDA fatbin worker container (`sm_61`–`sm_120` + PTX) built on minimal CUDA 12.8 base (~200 MB, `R570+` host drivers) for fast cloud/WSL2 deployment.
- `scripts/worker_cli.py` & `scripts/package_binary.py` — Standalone PyInstaller (`--onedir`) binary entrypoint and cross-platform packager/smoke-tester used by `.github/workflows/release-worker.yml` to publish Windows x64 (CUDA + Vulkan), Linux x64 (CUDA + Vulkan), and macOS arm64 (Metal) release archives + `SHA256SUMS.txt`.
- `benchmarks/soak_600w.py` — Reproducible 10-minute sustained production soak harness with background `nvidia-smi` telemetry and live slot-checkpoint verification.
- `benchmarks/rtx5090_600w_soak.txt` — Author-measured RTX 5090 (`CUDA 13.3.73`, ABI v11 / CPU ABI v6) 600 W 10-minute `w = 28` soak, `w = 28`/`w = 30`/`w = 32` sweeps, same-GPU 600 W speed progression, `compute-sanitizer` (`racecheck` + `synccheck` + `memcheck`), `400/450/550/600 W` power-efficiency curve, and 2× RTX 5090 `w = 30` coordinator soak logs.
- `benchmarks/multi_gpu_arbitrage.txt` — Empirical 7-GPU cross-architecture (`sm_120`, `sm_89`, `sm_86`) benchmark logs (`RTX 5090`, `5080`, `5070 Ti`, `5070`, `5060 Ti`, `4090`, `3090`) and deduplicated Vast.ai spot-market arbitrage snapshot.
- `benchmarks/spot_bid_calculator.py` — Zero-dependency CLI calculator for per-GPU all-in spot bid ceilings (`$/GPU-hr`), recommended `--min-raw-bps` floors, and live deduplicated Vast.ai heterogeneous fleet supply curves.
- `Makefile` — Build, test, and benchmark targets.
- `LICENSE` — MIT License.

## Contributing & Issues

Bug reports, benchmark reproductions on additional GPUs, and pull requests are welcome via GitHub Issues and Pull Requests. Please run `make test` (plus `ECCP131_REQUIRE_CUDA=1 python3 -u tests/test_eccp131_solver.py -v` on CUDA changes, `ECCP131_REQUIRE_METAL=1 python3 -u tests/test_eccp131_metal.py -v` on Metal changes, and `ECCP131_REQUIRE_VULKAN=1 python3 -u tests/test_eccp131_vulkan.py -v` on Vulkan changes) before submitting.

## Acknowledgments

Inspired by [RhoNet](https://rhonet.dev) (`iotexproject/rhonet`) and its crowdsourced effort to tackle the Certicom ECCp-131 challenge. Independent MIT-licensed implementation.
