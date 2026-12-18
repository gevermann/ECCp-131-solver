# ECCp-131 Solver

High-throughput standalone single-GPU NVIDIA CUDA Pollard's rho engine and C11 CPU replayer specialized for the unsolved [Certicom ECCp-131](https://www.certicom.com/content/certicom/en/the-certicom-ecc-challenge.html) challenge curve (`challenge-2009.pdf`, p. 48).

> **Research scope:** Certicom ECCp-131 remains unsolved. This repository provides an open-source single-GPU walk engine, benchmark harness, and deterministic CPU collision replayer; it does not contain a solution to the challenge or a multi-node distributed coordinator.

## Author-Measured Single-GPU Performance (NVIDIA GeForce RTX 5090, `sm_120`)

Measured on single RTX 5090 instances (`CUDA 13.3.73`, `driver 610.57.04`, `python3 -O`). Raw per-minute logs and exact reproduction commands are archived in [benchmarks/rtx5090_600w_soak.txt](benchmarks/rtx5090_600w_soak.txt) and [benchmarks/soak_600w.py](benchmarks/soak_600w.py):

- **Sustained 10-minute end-to-end production soak @ 600 W (5-minute thermal pre-warm + 5-minute timed steady-state window):**
  - **29.99 billion raw steps/s** (`29.987 B/s`, **42.41 billion equiv plain steps/s** with the $\sqrt{2}$ negation-map speedup) at `81,600` threads × `B = 12` (`979,200` genuine distinct `derive_start(t)` walks initialized on-GPU in `3.17 s`, stepped via `EccP131CudaSolver.step(4096, auto_replace=True)` + `AsyncDpSink` JSONL persistence + on-GPU Shamir DP refills + on-GPU canonical cycle escapes; excludes initial `3.17 s` walk boot and DP collision matching).
  - **Steady-state telemetry:** `avg 599.95 W` (`598.1–601.4 W`), `70.4 °C` (`68–72 °C`), `2,661 MHz` average SM clock (`2,647–2,670 MHz`), `active = 99.980%`, `±0.13%` normalized 60 s half-range (`29.94–30.02 B/s`) across `9.00 trillion` measured raw steps (`17.98 trillion` total raw steps across the 10-minute run; `4,144` JSONL DPs verified on disk vs `4,185.4` expected across prewarm + measure; `34.43M` cycle escapes in the 5-minute window).
- **End-to-end `--bench` configuration sweep @ 600 W (`--warmup-seconds 20 --seconds 30`):**
  - **`B = 12` (`979,200` walks, default):** **30.44 billion raw steps/s** (**43.05 B equiv/s**, `init = 2.88 s`, `active = 99.981%`)
  - **`B = 14` (`1,142,400` walks):** **30.24 billion raw steps/s** (**42.77 B equiv/s**, `init = 3.15 s`, `active = 99.981%`)
  - **`B = 16` (`1,305,600` walks):** **29.81 billion raw steps/s** (**42.16 B equiv/s**, `init = 3.45 s`, `active = 99.981%`)
- **Earlier pre-L1-bypass stock 575 W RTX 5090 reference (`--warmup-seconds 15 --seconds 20`, Ryzen 9 9900X):**
  - **`B = 12` (`979,200` walks):** **28.30 billion raw steps/s** (**40.02 B equiv/s**, `init = 1.00 s`, `active = 99.981%`)

### Theoretical Multi-GPU Campaign Projections (Extrapolated from 29.99 B raw steps/s @ 600 W)

The figures below are **analytical projections** ($n \approx 1.550 \times 10^{39}$) extrapolated from the measured single-GPU 600 W steady-state rate assuming ideal random-walk birthday statistics and independent multi-worker seed ranges (not measured multi-GPU runs):

- **Expected (mean) first-collision effort:** $\sqrt{\pi n / 2} \approx 4.93 \times 10^{19}$ plain steps ($\sqrt{\pi n / 4} \approx 3.49 \times 10^{19}$ raw negation-map steps) $\approx$ **323,000 ideal RTX 5090 GPU-hours** (~13.5 days on 1,000 600 W RTX 5090s, excluding DP detection delay).
- **Median (50% probability):** $\sqrt{2\ln(2)\cdot(n/2)} \approx 3.28 \times 10^{19}$ raw steps $\approx$ **304,000 ideal RTX 5090 GPU-hours** (~12.7 days on 1,000 600 W RTX 5090s, excluding DP detection delay).
- **Distinguished-point detection latency:** At 29.99 B steps/s across `979,200` walks (`~30,620 steps/s` per walk), the mean delay from a walk merge to its next DP is $2^w / 30{,}620$ — **~1.6 days at `w = 32`** (versus 104 days at `w = 38` or 416 days at `w = 40`). Distributed runs should keep `w` small enough for the target campaign duration (e.g., `w = 30–32` with compact binary DP storage rather than JSONL).

| Pricing Assumption | Rate | Expected (323k GPU-hrs) | Median (304k GPU-hrs) |
|---|---:|---:|---:|
| Electricity only (GPU 600 W @ $0.10/kWh) | $0.06/hr | ~$19,400 | ~$18,200 |
| Vast.ai spot (low-end assumption) | $0.19/hr | ~$61,400 | ~$57,800 |
| Vast.ai spot (mid-range assumption) | $0.25/hr | ~$80,800 | ~$76,000 |
| Vast.ai spot (bulk assumption) | $0.30–$0.35/hr | ~$96,900–$113,000 | ~$91,200–$106,000 |
| Vast.ai on-demand (typical assumption) | $0.70/hr | ~$226,000 | ~$213,000 |

*(Illustrative arithmetic only: assumes sustained 600 W throughput, ideal random-walk collision statistics, independent multi-worker seed allocation, and excludes DP detection delay, spot availability/preemption, external DP coordinator/storage, and host power overhead.)*

## Architecture

- **Hardcoded ECCp-131 5×28-bit Montgomery arithmetic** (`R = 2^140`) using PTX `mad.wide.u32`, funnel shifts, and carry chains with literal `p / 2p / 3p` immediates, dedicated squaring (`mont_sqr28`) plus fused squaring-subtraction (`mont_sqr_sub2_p3_28`, folding `3p - x1 - rxp` via excess-borrow decomposition directly into `mont_sqr28`'s free high-column accumulators), and zero `mont_reduce` calls in the hot loop.
- **Double-buffered Warp-Specialized producer-consumer kernel (`15+1 M=3`)**:
  - 16 warps/CTA (15 walker warps + 1 dedicated inverter warp), balanced 4 warps per SM subcore (`SC0..SC2 = 4` walkers, `SC3 = 3` walkers + `1` inverter).
  - Ping-pong fused single-pass bank stepping with LSU scoreboard decoupling (issuing global `x_lo`/`y_lo`/`xy4` loads ahead of SMEM prefix reads; fuses reverse + forward passes in place with zero coordinate reloads) and coherent `ld.global.L1::no_allocate` + `L2::evict_last` streaming loads (`sm_80+`), avoiding L1D thrash power while prioritizing L2 residency via the `L2::evict_last` eviction-priority hint.
  - 5 symmetric 3-warp groups synchronized via non-aligned PTX `barrier.sync` (`0` shared-memory hazards and `0` barrier errors verified under `compute-sanitizer --tool racecheck` and `--tool synccheck`) with register-cached pair products and a 10-slot vectorized `uint4` staging buffer, shrinking the inverter warp's register-unrolled Montgomery batch-inversion tree to 5 elements.
  - Early-exit Bernstein-Yang 5×30-bit modular inversion (`mont_inv28_divsteps_ee`, native `sm_120` `IADD.64` packed 2×32-bit `divsteps30` transition matrix, warp-synchronous `g == 0` break at `round >= 9`, `123` registers at `B = 12`, zero register spills, zero stack frame).
  - Unpacked 40 B/walk hot point state (`uint4 x_lo`, `uint4 y_lo`, `uint2 xy4` embedding 8-bit `branch_j` and 1-bit `active`), 256-entry pre-added `(rx+p, ry+p)` SMEM walk table (10 KiB) + 5 vectorized `uint4` (`LDS.128`/`STS.128`) SMEM prefix slots/bank with 2-register high-limb packing (`WS_SH_PREF = 5`, `97.5 KiB <= 99 KiB` SMEM). At `B = 12`, **100% of Montgomery prefix slots reside in SMEM + registers** (`0` bytes of global prefix L2 traffic; `39.2 MB` hot L2 point state across `979,200` walks — `< 41%` of RTX 5090's 96 MB L2, sustaining `~2,661 MHz` SM clocks at 600 W; cold `t`/`steps`/`snap`/event buffers are touched only outside the fast window).
- **Scalar-free GPU walk loop & deterministic replay**: the GPU walk loop maintains no per-step `(a, b)` scalar state (initial `(a_0, b_0)` are passed to GPU staging memory once per walk start); only distinguished points are emitted, and colliding walks are replayed bit-exactly on CPU via [eccp131_cpu_replay.c](native/eccp131_cpu_replay.c).
- **Negation map & age-independent cycle escape**: Canonicalizes `{P, -P}` to even Montgomery `y`, breaks 2-cycles statelessly, snapshots the 64-bit partial fingerprint `(x_m_lo56 << 8) | branch_j` so short cycles containing 2-cycle transitions are detected, and escapes them on-GPU via canonical minimum-`x_m` vertex doubling (`eccp131_escape_cycles_kernel`), preserving walk coalescence across walk ages without false-triggering on 2-cycle bounces.
- **On-GPU Shamir batch initialization & refills**: `eccp131_cuda_init_slots_batch` computes `a_0*P + b_0*Q` in Jacobian Montgomery coordinates directly on the GPU (bit-exact with `derive_start(t)`), booting all `979,200` genuine distinct walks in `~1.0–3.2 seconds` instead of ~35 minutes on CPU, and refilling DP-completed slots with `<0.2%` overhead.
- **General fallback kernel**: Automatically used for arbitrary small/custom grids or GPUs with `< 99 KiB` SMEM, sharing identical device state and bit-exact walk semantics.

## Requirements & Scope

- **Python:** Python `3.10+` (standard library only; zero third-party packages).
- **CPU replayer (macOS & Linux):** 64-bit C11 compiler (`clang` or `gcc` supporting `__uint128_t`).
- **CUDA GPU solver (Linux):** NVIDIA CUDA Toolkit `12.8+` or `13.x` (`nvcc`). The `15+1` WarpSpec fast path requires `>= 97.5 KiB` dynamic shared memory per block (e.g., `sm_80` / `sm_89` / `sm_90` / `sm_120`); smaller-SMEM CUDA devices automatically use the bit-identical General fallback kernel.

## Build & Verify

```bash
# Build CPU replayer (macOS/Linux) and CUDA solver (Linux with nvcc)
make
# For cross-compilation or GPU-less CI containers, pass CUDA_ARCH explicitly:
# make cuda CUDA_ARCH=sm_120

# Run CPU-only tests (6/12 run on macOS or GPU-less Linux; 6 CUDA tests skip cleanly)
make test

# Run all 12/12 unit & GPU tests on a CUDA host (requires CUDA + >=97.5 KiB SMEM)
ECCP131_REQUIRE_CUDA=1 ECCP131_REQUIRE_WARPSPEC=1 python3 -u tests/test_eccp131_solver.py -v

# Run bit-exact validation + end-to-end production RTX throughput sweep (B=12, 14, 16)
make bench

# Run the 10-minute sustained production soak with live nvidia-smi telemetry
python3 -O -u benchmarks/soak_600w.py
```

> **Note on test suite & benchmark scope:**
> - **CPU vs. GPU test coverage:** [tests/test_eccp131_solver.py](tests/test_eccp131_solver.py) contains 12 test methods — 6 host/CPU tests (runnable anywhere, with optional GPU parity sub-checks inside 2 hybrid tests when CUDA is present) and 6 dedicated CUDA GPU tests (which skip cleanly when no CUDA device is available unless `ECCP131_REQUIRE_CUDA=1` is set).
> - **Synthetic planted-collision DL tests:** Discrete-log recovery tests use known 131-bit test scalars (`Q_test = l_test * P`) and deliberately planted walk collisions on the ECCp-131 curve to validate end-to-end DP emission, C11 seed replay, and modular scalar recovery; they do not demonstrate a solution to the Certicom challenge.
> - **Production benchmark path:** `--bench` and [benchmarks/soak_600w.py](benchmarks/soak_600w.py) exercise the full single-GPU production loop — initializing `total_walks` genuine distinct `derive_start(t)` walks on-GPU, stepping in `SNAP_MASK + 1` (`4096`) batches via `EccP131CudaSolver.step(..., auto_replace=True)`, persisting DPs to JSONL via `AsyncDpSink(..., track_collisions=False, max_queue_batches=64)`, and refilling DP-completed slots on-GPU (`--bench` sweeps `B = 12, 14, 16` sequentially). `AsyncDpSink` enforces exclusive per-file locking (`flock`), stream-validates persisted records in bounded 64 KiB chunks, repairs torn crash tails, normalizes valid newline-less trailing DPs, reloads DPs into `dp_table` when `track_collisions=True`, and exposes `solver.solution` live after `sink.flush()`. Default solver instances draw a random 64-bit seed offset (`secrets.randbits(64)`) to avoid accidental duplicate walks.

## Layout

- `eccp131_solver.py` — Standalone Python driver, inline `ShortWeierstrassCurve`, `AsyncDpSink`, reference replayer, and `--bench`.
- `native/eccp131_cuda.cu` — CUDA WarpSpec (`15+1 M=3`), General fallback, cycle-escape, and Shamir batch-init kernels (ABI v8).
- `native/eccp131_cpu_replay.c` — Fast C11 CPU walk replayer (ABI v4).
- `tests/test_eccp131_solver.py` — 6 CPU + 6 CUDA tests covering conformance, cycle coalescence, streaming `AsyncDpSink` recovery, ABI checks, and planted-collision 131-bit DL recovery.
- `benchmarks/soak_600w.py` — Reproducible 10-minute sustained production soak harness with background `nvidia-smi` telemetry.
- `benchmarks/rtx5090_600w_soak.txt` — Author-measured RTX 5090 (`CUDA 13.3.73`) 600 W 10-minute soak, `--bench` sweep, 575 W reference, and `compute-sanitizer` (`racecheck` + `synccheck`) logs.
- `Makefile` — Build, test, and benchmark targets.
- `LICENSE` — MIT License.

## Contributing & Issues

Bug reports, benchmark reproductions on additional GPUs, and pull requests are welcome via GitHub Issues and Pull Requests. Please run `make test` (and `ECCP131_REQUIRE_CUDA=1 python3 -u tests/test_eccp131_solver.py -v` on CUDA changes) before submitting.

## Acknowledgments

Inspired by [RhoNet](https://rhonet.dev) (`iotexproject/rhonet`) and its crowdsourced effort to tackle the Certicom ECCp-131 challenge. Independent MIT-licensed implementation.
