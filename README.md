# ECCp-131 Solver

High-throughput NVIDIA CUDA Pollard's rho engine, C11 CPU walk replayer, and multi-node distributed lease coordinator + 256-shard disk radix collision engine specialized for the unsolved [Certicom ECCp-131](https://www.certicom.com/content/certicom/en/the-certicom-ecc-challenge.html) challenge curve (`challenge-2009.pdf`, p. 48).

> **Research scope:** Certicom ECCp-131 remains unsolved. This repository provides an open-source single-GPU and multi-GPU walk engine, benchmark harness, live walk-slot and distinguished-point checkpointing, deterministic CPU collision replayer, and distributed coordinator/worker daemon; it does not contain a solution to the challenge.

## Author-Measured Single-GPU Performance (NVIDIA GeForce RTX 5090, `sm_120`)

Measured on single RTX 5090 instances (`CUDA 13.3.73`, `driver 610.57.04`, `python3 -O`, recorded on CUDA ABI v9 / CPU ABI v5 — identical `w = 28` and `w = 32` walk kernel loops to ABI v10 / v6). Raw per-minute logs and exact reproduction commands are archived in [benchmarks/rtx5090_600w_soak.txt](benchmarks/rtx5090_600w_soak.txt) and [benchmarks/soak_600w.py](benchmarks/soak_600w.py):

- **Sustained 10-minute end-to-end production soak @ 600 W (`w = 28` default, 5-minute thermal pre-warm + 5-minute timed steady-state window):**
  - **30.37 billion raw steps/s** (`30.371 B/s`, **42.95 billion equiv plain steps/s** with the $\sqrt{2}$ negation-map speedup) at `81,600` threads × `B = 12` (`979,200` genuine distinct `derive_start(t)` walks initialized on-GPU in `3.55 s`, stepped via `EccP131CudaSolver.step(4096, auto_replace=True)` + `AsyncDpSink` 52-byte CRC-checked binary `.dpbin` persistence + on-GPU Shamir DP refills + on-GPU canonical cycle escapes; excludes initial `3.55 s` walk boot, DP collision matching, and post-window `128.4 ms` live `59.77 MiB` walk-slot checkpoint save / `206.1 ms` curve-validated load).
  - **Steady-state telemetry:** `avg 599.95 W` (`598.6–601.3 W`), `67.8 °C` (`65–68 °C`), `2,678 MHz` average SM clock (`2,662–2,692 MHz`), `active = 99.978%`, `±0.32%` normalized 60 s half-range (`30.25–30.44 B/s`) across `9.11 trillion` measured raw steps (`18.24 trillion` total raw steps across the 10-minute run; `67,550` binary `.dpbin` DPs = `3.35 MiB` verified on disk vs `67,953.8` expected across prewarm + measure; `34.87M` cycle escapes in the 5-minute window).
- **End-to-end `--bench` configuration sweep @ 600 W (`w = 28` default, `--warmup-seconds 20 --seconds 30`):**
  - **`B = 12` (`979,200` walks, default):** **30.48 billion raw steps/s** (**43.10 B equiv/s**, `init = 2.86 s`, `active = 99.979%`)
  - **`B = 14` (`1,142,400` walks):** **30.45 billion raw steps/s** (**43.07 B equiv/s**, `init = 3.14 s`, `active = 99.979%`)
  - **`B = 16` (`1,305,600` walks):** **30.25 billion raw steps/s** (**42.79 B equiv/s**, `init = 3.44 s`, `active = 99.979%`)
- **End-to-end `--bench` reference sweep @ 600 W (`w = 32`, `--w 32 --warmup-seconds 10 --seconds 30`):**
  - **`B = 12` (`979,200` walks):** **30.53 billion raw steps/s** (**43.18 B equiv/s**, `init = 2.87 s`, `active = 99.981%`)
  - **`B = 14` (`1,142,400` walks):** **30.52 billion raw steps/s** (**43.16 B equiv/s**, `init = 3.14 s`, `active = 99.982%`)
  - **`B = 16` (`1,305,600` walks):** **30.36 billion raw steps/s** (**42.93 B equiv/s**, `init = 3.44 s`, `active = 99.982%`)

### Theoretical Multi-GPU Campaign Projections (Extrapolated from 30.37 B raw steps/s @ 600 W)

The figures below are **analytical projections** ($n \approx 1.550 \times 10^{39}$) extrapolated from the measured single-GPU 600 W steady-state rate assuming ideal random-walk birthday statistics and independent multi-worker seed ranges (not measured multi-GPU runs):

- **Expected (mean) first-collision effort:** $\sqrt{\pi n / 2} \approx 4.93 \times 10^{19}$ plain steps ($\sqrt{\pi n / 4} \approx 3.49 \times 10^{19}$ raw negation-map steps) $\approx$ **319,000 ideal RTX 5090 GPU-hours** (~13.3 days on 1,000 600 W RTX 5090s, excluding DP detection delay).
- **Median (50% probability):** $\sqrt{2\ln(2)\cdot(n/2)} \approx 3.28 \times 10^{19}$ raw steps $\approx$ **300,000 ideal RTX 5090 GPU-hours** (~12.5 days on 1,000 600 W RTX 5090s, excluding DP detection delay).
- **Distinguished-point width (`w = 28` default, `w = 30`, `w = 32`) & spot-preemption checkpointing:** At 30.37 B steps/s across `979,200` walks (`~31,016 steps/s` per walk), the mean delay from a walk merge to its next DP is $2^w / 31{,}016$:
  - **`w = 28` (default):** **~2.4 hours** tail delay (`< 0.8%` / `~2.4k` GPU-hours on 1,000 GPUs), ~130 billion expected DPs = `~6.76 TB` (`6.15 TiB`) in lossless `52 B` `.dpbin` + `~2.08 TB` (`1.89 TiB`) across the 256 `16 B`/entry radix shard `.idx` files (`~5.88 MB/s` aggregate across 1,000 GPUs).
  - **`w = 30` (single-NVMe coordinator sweet spot):** **~9.6 hours** tail delay (`~3.0%` / `~9.6k` GPU-hours on 1,000 GPUs), ~32.5 billion expected DPs = `~1.69 TB` (`1.54 TiB`) `.dpbin` + `~520 GB` (`484 GiB`) across the 256 `16 B`/entry radix shard `.idx` files (`~1.47 MB/s` aggregate across 1,000 GPUs — fits on a single `4 TB` NVMe drive).
  - **`w = 32`:** **~38.5 hours (~1.6 days)** tail delay (`~12%` / `~38.5k` GPU-hours on 1,000 GPUs), ~8.12 billion expected DPs = `~422 GB` (`393 GiB`) `.dpbin` + `~130 GB` (`121 GiB`) across the 256 radix shard `.idx` files (`~0.37 MB/s` aggregate across 1,000 GPUs).
  For interruptible spot instances, `solver.save_slot_checkpoint()` / `load_slot_checkpoint()` snapshots all `979,200` in-flight GPU walk slots (`59.77 MiB` in `~128 ms`, SHA-256-checksummed for corruption detection and curve-validated on reload in `~206 ms`) so planned/graceful preemptions do not discard partial walk progress between DPs.

| Pricing Assumption | Rate | Expected (319k GPU-hrs) | Median (300k GPU-hrs) |
|---|---:|---:|---:|
| Electricity only (GPU 600 W @ $0.10/kWh) | $0.06/hr | ~$19,100 | ~$18,000 |
| Vast.ai spot (low-end assumption) | $0.19/hr | ~$60,600 | ~$57,000 |
| Vast.ai spot (mid-range assumption) | $0.25/hr | ~$79,800 | ~$75,000 |
| Vast.ai spot (bulk assumption) | $0.30–$0.35/hr | ~$95,700–$112,000 | ~$90,000–$105,000 |
| Vast.ai on-demand (typical assumption) | $0.70/hr | ~$223,000 | ~$210,000 |

*(Illustrative arithmetic only: assumes sustained 600 W throughput, ideal random-walk collision statistics, independent multi-worker seed allocation, and excludes DP detection delay, spot availability/preemption, external DP coordinator/storage, and host power overhead.)*

## Architecture

- **Hardcoded ECCp-131 5×28-bit Montgomery arithmetic** (`R = 2^140`) using PTX `mad.wide.u32`, funnel shifts, and carry chains with literal `p / 2p / 3p` immediates, dedicated squaring (`mont_sqr28`), fused squaring-subtraction (`mont_sqr_sub2_p3_28`, folding `3p - x1 - rxp` into `mont_sqr28`'s free high-column accumulators), fused multiplication-subtraction (`mont_mul_sub_p_28`, folding `R * (p - y1)` into `mont_mul28`'s four free `t4` high-column addends with `0` extra `IMAD.WIDE`s), compile-time `w ∈ {28, 30, 32}` kernel specialization (`is_dp28_t`, `branch_index28_t`), explicit multi-GPU `device_id` context binding (`eccp131_cuda_create_on_device`), and zero `mont_reduce` calls in the hot loop.
- **Double-buffered Warp-Specialized producer-consumer kernel (`15+1 M=3`)**:
  - 16 warps/CTA (15 walker warps + 1 dedicated inverter warp), balanced 4 warps per SM subcore (`SC0..SC2 = 4` walkers, `SC3 = 3` walkers + `1` inverter).
  - Ping-pong fused single-pass bank stepping with LSU scoreboard decoupling (issuing global `x_lo`/`y_lo`/`xy4` loads ahead of SMEM prefix reads in both fast and slow banks; fuses reverse + forward passes in place with zero coordinate reloads) and coherent `ld.global.L1::no_allocate` + `L2::evict_last` streaming loads (`sm_80+`), avoiding L1D thrash power while prioritizing L2 residency via the `L2::evict_last` eviction-priority hint.
  - 5 symmetric 3-warp groups synchronized via non-aligned PTX `barrier.sync` (`0` shared-memory hazards and `0` barrier errors verified under `compute-sanitizer --tool racecheck` and `--tool synccheck` in [benchmarks/rtx5090_600w_soak.txt](benchmarks/rtx5090_600w_soak.txt)) with register-cached pair products and a 10-slot vectorized `uint4` staging buffer, shrinking the inverter warp's register-unrolled Montgomery batch-inversion tree to 5 elements.
  - Early-exit Bernstein-Yang 5×30-bit modular inversion (`mont_inv28_divsteps_ee`, native `sm_120` `IADD.64` packed 2×32-bit `divsteps30` transition matrix, warp-synchronous `g == 0` break at `round >= 9`, `123` registers on the WarpSpec fast path, zero register spills, zero stack frame).
  - Unpacked 40 B/walk hot point state (`uint4 x_lo`, `uint4 y_lo`, `uint2 xy4` embedding 8-bit `branch_j` and 1-bit `active`), 256-entry pre-added `(rx+p, ry+p)` SMEM walk table (10 KiB) + 5 vectorized `uint4` (`LDS.128`/`STS.128`) SMEM prefix slots/bank with 2-register high-limb packing (`WS_SH_PREF = 5`, `97.5 KiB <= 99 KiB` SMEM). At `B = 12`, **100% of Montgomery prefix slots reside in SMEM + registers** (`0` bytes of global prefix L2 traffic; `39.2 MB` hot L2 point state across `979,200` walks — `< 41%` of RTX 5090's 96 MB L2, sustaining `~2,678 MHz` SM clocks at 600 W; cold `t`/`steps`/`snap`/event buffers are touched only outside the fast window).
- **Scalar-free GPU walk loop, binary `.dpbin` sink & live walk-slot checkpointing**: the GPU walk loop maintains no per-step `(a, b)` scalar state (initial `(a_0, b_0)` are passed to GPU staging memory once per walk start); distinguished points can be persisted in lossless `52 B` CRC-checked binary format (`.dpbin`, ~2.8× smaller and faster to stream-validate than JSONL) or JSONL, colliding walks are replayed bit-exactly on CPU via [eccp131_cpu_replay.c](native/eccp131_cpu_replay.c), and `save_slot_checkpoint()` / `load_slot_checkpoint()` atomically persist and restore all live GPU walk slots across preemptions.
- **Negation map & age-independent cycle escape**: Canonicalizes `{P, -P}` to even Montgomery `y`, breaks 2-cycles statelessly, snapshots the 64-bit partial fingerprint `(x_m_lo56 << 8) | branch_j` so short cycles containing 2-cycle transitions are detected, and escapes them on-GPU via canonical minimum-`x_m` vertex doubling (`eccp131_escape_cycles_kernel`), preserving walk coalescence across walk ages without false-triggering on 2-cycle bounces.
- **On-GPU Shamir batch initialization & refills**: `eccp131_cuda_init_slots_batch` computes `a_0*P + b_0*Q` in Jacobian Montgomery coordinates directly on the GPU (bit-exact with `derive_start(t)`), booting all `979,200` genuine distinct walks in `~2.9–3.6 seconds` instead of ~35 minutes on CPU, and refilling DP-completed slots on-GPU.
- **General fallback kernel**: Automatically used for arbitrary small/custom grids or GPUs with `< 99 KiB` SMEM, sharing identical device state and bit-exact walk semantics.

## Distributed Coordinator & Multi-GPU Fleet / Public Worker

[eccp131_cluster.py](eccp131_cluster.py) and [native/eccp131_radix_store.c](native/eccp131_radix_store.c) provide a zero-dependency distributed campaign coordinator and multi-GPU worker daemon supporting **both** private spot/on-demand GPU fleets and untrusted public contributors:

- **256-shard C11 LSD-radix collision engine (`RadixDpStore`):** Validates incoming `52 B` `.dpbin` batches in C11 (`eccp131_verify_dpbin_batch`: upper 26 bits of IEEE CRC-32, lease seed bounds, step bounds, `< p`, canonical even Montgomery `y_m`, Weierstrass curve membership, and `w`-mask), `fsync`-appends lossless records to `archive.dpbin`, probes a fixed `16 MiB` (`1,048,576`-slot) 4-way set-associative hot collision cache in steady-state RAM, and indexes `80`-bit `x_m >> w` fingerprints + `48`-bit record IDs (`16 B`/entry) across 256 NVMe shard files (`shards/shard_00.idx`..`shard_ff.idx`). Dirty shards compact on a geometric LSM growth schedule (`Theta(N log N)` total disk writes; `2 × single-shard size` transient buffer during compaction, e.g. `~4.1 GB` peak at the end of a full `32.5B`-DP `w = 30` campaign) via non-recursive 16-pass C11 LSD radix sort (`eccp131_sort_and_scan_shard`), and candidate pairs are replay-verified on a lock-free background worker thread (`pread` + cancelable `eccp131_cpu_audit_dp_walk`), writing any recovered discrete log to `0o600` `solution.json`.
- **Dual-mode security (private fleet + public crowdsourced contributors):** Separates worker principals strictly by trust domain (`trusted:<id>` vs. `public:<id>`) with dedicated lease pools and reserved authenticated handler concurrency (cap unauthenticated requests to half of `CoordinatorHTTPServer` worker threads so public Sybil traffic cannot ban private principals or exhaust private-fleet lease quotas; front public deployments with reverse-proxy per-IP connection/rate limiting to protect raw TCP accept slots, and pass `--trust-proxy-headers` behind a local TLS reverse proxy so per-IP public lease quotas use forwarded client IPs rather than `127.0.0.1`). Leases carry unguessable per-lease capability tokens (stored SHA-256-hashed on the coordinator in `coordinator_state.json`; worker local `0o600` spool/resume metadata files in `--work-dir` retain active lease capability tokens for retry/resume, so `--data-dir` and `--work-dir` should live in `0700` directories outside the Git checkout and public backups). All remote workers and `status` clients require `https://` by default (refusing HTTP redirects to prevent credential/capability leakage or TLS downgrade; terminate TLS via Caddy/Nginx/Cloudflare Tunnel in front of `--host 127.0.0.1`), and `solution_hex` is exposed over HTTP `GET /api/v1/status` only when an explicit `--admin-token` (`ECCP131_ADMIN_TOKEN`, enforced distinct from worker `--auth-token`) is configured. Untrusted batches undergo two-tier (fast synchronous + bounded background queue) C11 first-DP walk-replay spot-auditing (`--audit-samples-untrusted`, `--audit-rate-untrusted`, `--sync-audit-max-steps`) — revoking all active leases of caught cheaters, reclaiming their seed ranges, strike-banning cheating public principals, and durably tombstoning/pruning forged records without blocking HTTP ingestion at `w >= 28`.
- **Multi-GPU spot supervisor & preemption-aware spooling (`DistributedLeaseWorker`):** Spawns one worker process per local GPU (`--gpus all` or `--gpus 0,1,2,3`), verifies GPU bit-exactness against C11 replay and optional board power limits (`--min-power-limit-watts 580`) before leasing work, rotates across exhausted leases seamlessly with transient retry backoff without resetting in-flight GPU walks (`MultiLeaseSeedAllocator`), spools `.dpbin` segments locally across coordinator restarts (`StoreAndForwardSpooler`), and traps `SIGTERM`/`SIGINT` to checkpoint live GPU walk slots during orderly shutdowns (assuming sufficient preemption grace time before hard `SIGKILL`).

```bash
# Load ECCP131_AUTH_TOKEN and ECCP131_ADMIN_TOKEN from a mode-0600 file outside the repo
# (or a service manager EnvironmentFile=) so secrets never enter process argv or shell history:
#   set -a; . /etc/eccp131/coordinator.env; set +a

# 1. Start coordinator on loopback (front with an https:// TLS reverse proxy for remote nodes)
python3 -O -u eccp131_cluster.py coordinator \
  --data-dir /var/lib/eccp131/campaign --host 127.0.0.1 --port 13100 \
  --w 30 --public-workers --trust-proxy-headers

# 2. Run multi-GPU private spot fleet node over HTTPS (reads ECCP131_AUTH_TOKEN from environment)
python3 -O -u eccp131_cluster.py worker \
  --coordinator https://coord.example.com --work-dir /var/lib/eccp131/worker \
  --gpus all --min-power-limit-watts 580

# 3. Run public contributor worker over HTTPS (no auth token needed when --public-workers is enabled)
python3 -O -u eccp131_cluster.py worker \
  --coordinator https://coord.example.com --work-dir /var/lib/eccp131/public_worker --gpus 0

# 4. Query campaign progress (export ECCP131_ADMIN_TOKEN from a mode-0600 env file to view solution_hex)
python3 -u eccp131_cluster.py status --coordinator https://coord.example.com
```

## Requirements & Scope

- **Python:** Python `3.9+` (standard library only; zero third-party packages).
- **CPU replayer & radix collision store (macOS & Linux):** 64-bit C11 compiler (`clang` or `gcc` supporting `__uint128_t`).
- **CUDA GPU solver (Linux):** NVIDIA CUDA Toolkit `12.8+` or `13.x` (`nvcc`). The `15+1` WarpSpec fast path requires `>= 97.5 KiB` dynamic shared memory per block (e.g., `sm_80` / `sm_89` / `sm_90` / `sm_120`); smaller-SMEM CUDA devices automatically use the bit-identical General fallback kernel.

## Build & Verify

```bash
# Build CPU replayer, C11 radix collision store (macOS/Linux), and CUDA solver (Linux with nvcc)
make
# For cross-compilation or GPU-less CI containers, pass CUDA_ARCH explicitly:
# make cuda CUDA_ARCH=sm_120

# Run CPU & cluster tests (16/22 run on macOS or GPU-less Linux; 6 CUDA-only tests skip cleanly)
make test

# Run all 22/22 solver, GPU & distributed cluster tests on a CUDA host (requires CUDA + >=97.5 KiB SMEM)
ECCP131_REQUIRE_CUDA=1 ECCP131_REQUIRE_WARPSPEC=1 python3 -u tests/test_eccp131_solver.py -v && python3 -u tests/test_eccp131_cluster.py -v

# Run bit-exact validation + end-to-end production RTX throughput sweep (w=28 default, B=12, 14, 16)
make bench

# Run the 10-minute sustained production soak with live nvidia-smi telemetry & slot checkpoint check
python3 -O -u benchmarks/soak_600w.py
```

> **Note on test suite & benchmark scope:**
> - **CPU vs. GPU test coverage:** `make test` runs 22 test methods across two suites: [tests/test_eccp131_solver.py](tests/test_eccp131_solver.py) (7 host/CPU tests with optional GPU parity/slot-checkpoint sub-checks + 6 dedicated CUDA GPU tests that skip cleanly without a GPU unless `ECCP131_REQUIRE_CUDA=1` is set) and [tests/test_eccp131_cluster.py](tests/test_eccp131_cluster.py) (9 host/CPU distributed coordinator, radix store, security/audit, crash-recovery, and simulated multi-worker tests).
> - **Synthetic planted-collision DL tests:** Discrete-log recovery tests use known 131-bit test scalars (`Q_test = l_test * P`) and deliberately planted walk collisions on the ECCp-131 curve to validate end-to-end DP emission, C11 seed replay, and modular scalar recovery; they do not demonstrate a solution to the Certicom challenge.
> - **Production benchmark path:** `--bench` and [benchmarks/soak_600w.py](benchmarks/soak_600w.py) exercise the full single-GPU production loop — initializing `total_walks` genuine distinct `derive_start(t)` walks on-GPU, stepping in default `SNAP_MASK + 1` (`4096`) batches via `EccP131CudaSolver.step(..., auto_replace=True)`, persisting DPs to lossless `52 B` binary `.dpbin` (or JSONL) via `AsyncDpSink(..., track_collisions=False, max_queue_batches=64)`, and refilling DP-completed slots on-GPU (`--bench` sweeps `B = 12, 14, 16`; [benchmarks/soak_600w.py](benchmarks/soak_600w.py) additionally exercises `save_slot_checkpoint()` / `load_slot_checkpoint()` round-trip restoration across sampled slots and post-recovery DP file verification). `AsyncDpSink` enforces exclusive per-file locking (`flock`), auto-detects `.dpbin` headers/extensions, stream-validates persisted records in bounded 64 KiB chunks (`< 1 MB` peak traced Python memory when `track_collisions=False`, enforcing a 64 KiB per-line JSONL cap including newline), repairs torn trailing crash records while preserving non-checkpoint files (rejecting any file that is not a valid checkpoint or a canonical `'{"t": ...'` DP prefix), reloads DPs into `dp_table` when `track_collisions=True`, and exposes `solver.solution` live after `sink.flush()`. Default solver instances draw a random 64-bit seed offset (`secrets.randbits(64)`) to avoid accidental duplicate walks.

## Layout

- `eccp131_solver.py` — Standalone Python driver, inline `ShortWeierstrassCurve`, binary `.dpbin` + JSONL `AsyncDpSink`, atomic GPU walk-slot checkpointing, reference replayer, and `--bench`.
- `eccp131_cluster.py` — Distributed lease coordinator HTTP server/client, `RadixDpStore`, store-and-forward `.dpbin` spooler, spot GPU health watchdog, and multi-GPU worker supervisor.
- `native/eccp131_cuda.cu` — CUDA WarpSpec (`15+1 M=3`, `w ∈ {28, 30, 32}` specialized), General fallback, cycle-escape, Shamir batch-init, multi-GPU device selection, and bulk slot export/import kernels & C ABI (ABI v10).
- `native/eccp131_cpu_replay.c` — Fast C11 CPU walk replayer, cancelable first-DP walk auditor, and incremental slot stepper (ABI v6).
- `native/eccp131_radix_store.c` — Fast C11 `.dpbin` batch curve/CRC-32/mask verifier, 4-way set-associative hot collision cache, and non-recursive 16-pass LSD radix shard scanner (ABI v1).
- `tests/test_eccp131_solver.py` — 7 CPU/hybrid + 6 CUDA tests covering conformance, `mont_mul_sub_p_28` boundary cases, cycle coalescence, streaming `.dpbin`/JSONL `AsyncDpSink` recovery, atomic GPU slot checkpointing, ABI checks, and planted-collision 131-bit DL recovery.
- `tests/test_eccp131_cluster.py` — 9 distributed cluster tests covering C11 batch verification, hot-cache and cold-shard 256-way LSD-radix 131-bit DL recovery, crash/tombstone/pending-collision rebuild, star-anchor forged-record pruning, trust-domain & multi-header proxy-IP isolation, cross-batch duplicate replay & decoy-padding audit protection, lossless spool sequence-gap recovery, two-tier async C11 spot-audit cheater banning, seamless multi-lease rotation & expired-lease slot eviction, and simulated orderly worker interruption/resume over HTTP.
- `benchmarks/soak_600w.py` — Reproducible 10-minute sustained production soak harness with background `nvidia-smi` telemetry and live slot-checkpoint verification.
- `benchmarks/rtx5090_600w_soak.txt` — Author-measured RTX 5090 (`CUDA 13.3.73`, ABI v9 / CPU ABI v5) 600 W 10-minute `w = 28` soak, `w = 28` and `w = 32` `--bench` sweeps, and `compute-sanitizer` (`racecheck` + `synccheck`) logs.
- `Makefile` — Build, test, and benchmark targets.
- `LICENSE` — MIT License.

## Contributing & Issues

Bug reports, benchmark reproductions on additional GPUs, and pull requests are welcome via GitHub Issues and Pull Requests. Please run `make test` (and `ECCP131_REQUIRE_CUDA=1 python3 -u tests/test_eccp131_solver.py -v` on CUDA changes) before submitting.

## Acknowledgments

Inspired by [RhoNet](https://rhonet.dev) (`iotexproject/rhonet`) and its crowdsourced effort to tackle the Certicom ECCp-131 challenge. Independent MIT-licensed implementation.
