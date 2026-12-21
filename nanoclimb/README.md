# ECCp-131 NanoClimb Relay Swarm Harness

Host-isolated evaluation and clean-workspace staging harness for running Paradigm's [`nanoclimb`](https://github.com/paradigmxyz/nanoclimb) clean-reset relay swarms against `ECCp-131-solver` to minimize expected 1,000-GPU campaign cost (USD).

## Why Two Tracks?

Paradigm's *Swarm Scaling Laws* showed that long-running sessions suffer severe architectural lock-in, and carrying prose rationale or tuning scripts across resets collapses structural breakthroughs (`27.8% -> 0%`). Both tracks therefore stage **minimal, stripped workspaces** outside the host evaluators:

| Track | Seed | Degrees of Freedom | Host Evaluator | Best Use |
|---|---|---|---|---|
| **Track A** (`track_a`) | Stripped [native/eccp131_cuda.cu](../native/eccp131_cuda.cu) (comments removed) | Any CUDA implementation preserving ABI v11 & `R = 2^140` walk semantics | [eval_track_a.py](eval_track_a.py) | Drop-in speedups & power-efficiency wins compatible with existing `eccp131_cluster.py` / `.dpbin` archives |
| **Track B** (`track_b`) | Clean-slate textbook `5x32` `R = 2^160` starter ([track_b/cpu_ref.c](track_b/cpu_ref.c) + [track_b/kernel.cu](track_b/kernel.cu)) | **Walk definition & Montgomery radix unlocked** (`4x32+3` `R = 2^132`, `R = 2^128` + Barrett, Karatsuba, any `table_len >= 16`, any CTA/inversion topology) | [eval_track_b.py](eval_track_b.py) | Pre-campaign structural discovery before locking the production walk graph |
| **Track AB** (`track_ab`, `--tracks ab`) | Production `5x28` WarpSpec kernel wrapped in the unlocked Track B ABI ([track_ab/cpu_ref.c](track_ab/cpu_ref.c) + [track_ab/kernel.cu](track_ab/kernel.cu)) | Starts at production speed while keeping walk definition, table size, and radix unlocked | [eval_track_b.py](eval_track_b.py) | Breaking past ABI-v11 ceilings starting from the current WarpSpec optimum |

## Anti-Reward-Hacking Cost Objective (`NANOCLIMB_SCORE`, minimize USD)

Both evaluators share [cost_model.py](cost_model.py) and minimize expected 1,000-GPU campaign cost in USD rather than raw single-GPU `B/s`:

- **Spot mode (`--mode spot`, default):** `total_gpu_hours * spot_rate_usd_hr` (default `$0.25/hr`), where:
  - `core_gpu_hours` divides expected first-collision steps ($\sqrt{\pi n / 4}$ with negation map, $\sqrt{\pi n / 2}$ without) by **effective** step rate after deducting short-cycle spin waste, immediate-repeat waste, and Teske `table_len` overhead (normalized to `256`).
  - `tail_gpu_hours = num_gpus * (2^w * total_walks / (raw_steps_per_sec * unique_eff)) / 3600` prices the 1,000-GPU DP detection tail — preventing agents from inflating batch size `B` to game raw throughput at the expense of real campaign cost.
- **Electricity mode (`--mode electricity`):** `total_gpu_hours * (avg_watts / 1000) * kwh_usd` (default `$0.10/kWh`), optimizing `Msteps/J` for owned/colocated GPUs (e.g. `400–500 W` power limits).

## Hard Verification Gates (Disqualify on Failure)

1. **Host-isolated build & source validation:** Candidate files are verified as regular non-symlink files inside the workspace with no `#include` traversal or constructor/exec hooks, then copied into a fresh throwaway directory alongside the host's immutable ABI/replayer/test suite; edits outside `--keep` are ignored. Track B compiles and audits candidate `cpu_ref.c` strictly inside an isolated timed subprocess after `nm -u` symbol vetting.
2. **Bit-exactness & planted 131-bit DL recovery:** Track A runs all 11 CUDA-exercising tests in `tests/test_eccp131_solver.py` (pass `--test-scope all` for all 16) + pre/post-benchmark production-grid parity + C11 replay of 16 reservoir-sampled production DPs. Track B audits `a*P + b*Q == (x, y)`, negation symmetry and `-P` coalescence, empirical branch-table diversity, DP density (`2^-w`), walk uniqueness, production-`w` coalescence, and end-to-end GPU planted 131-bit discrete-log recovery.
3. **Thermal steady-state + physical-GPU lock pool (`GpuEvalLock`):** Evaluations acquire an exclusive POSIX `flock` keyed by physical GPU target from `--gpu-pool` (failing closed if foreign GPU processes remain busy) and run a thermal pre-warm before timing with background `nvidia-smi` telemetry.
4. **Fail-closed compute sanitizers on improvements:** `compute-sanitizer` (`racecheck`, `synccheck`, `memcheck`) runs automatically whenever a candidate beats the per-track/mode/width host incumbent best (`--sanitizer on-improvement`), failing closed if `compute-sanitizer` is unavailable or reports any hazard/error.

> **Trust boundary note:** Option A runs `agy --dangerously-skip-permissions` locally against your staged workspace (and `prepare_workspaces.py` refuses to wipe an existing `.nanoclimb/` workspace without `--force`). Treat remote Vast.ai evaluation hosts as dedicated throwaway GPU boxes without unrelated secrets, and only run Option A against trusted local workspaces.

## Quick Start — Option A: Local `agy` Subscription + Remote Vast.ai RTX 5090 (Recommended)

Runs `nanoclimb` + [`agy_nc_shim.py`](agy_nc_shim.py) + `agy` **locally on your Mac** (using your existing Antigravity subscription — zero Google OAuth credentials ever leave your Mac) while delegating `make` ([`remote_nvcc.py`](remote_nvcc.py)) and ground-truth GPU evaluation + `compute-sanitizer` ([`eval_remote_ssh.py`](eval_remote_ssh.py)) to a remote RTX 5090 over SSH:

```bash
# 1. Stage & deterministically initialize both workspaces wired to `agy` + remote RTX 5090
PATH="$HOME/.cargo/bin:$PATH" python3 nanoclimb/prepare_workspaces.py \
  --agy --mode spot --w 28 --cuda-arch sm_120 \
  --remote-ssh root@<GPU_IP> --remote-port <PORT> --remote-key ~/.ssh/id_ed25519 \
  --workers 4 --budget-usd 250 --model gemini-4-neon-xhigh --init

# 2. Launch a 4-worker relay swarm on Track A or Track B using your `agy` subscription
#    (supports any `agy models` slug, e.g. gemini-4-neon-xhigh, claude-opus-5-5-high,
#    or repeat --model to alternate across Gemini and Claude quota pools!)
nanoclimb run --cd nanoclimb/workspaces/track_a \
  --nc "$(pwd)/nanoclimb/agy_nc_shim.py" \
  --workers 4 --budget-usd 250 --model gemini-4-neon-xhigh
```

## Quick Start — Option B: Direct on a CUDA Host (`nanocode`)

```bash
# 1. Stage stripped Track A & clean-slate Track B workspaces (gitignored under nanoclimb/workspaces/)
python3 nanoclimb/prepare_workspaces.py \
  --mode spot --w 28 --cuda-arch sm_120 \
  --gpu-pool 0 --workers 4 --budget-usd 250 --model claude-opus-5-5

# (For electricity-only optimization at a 450 W power cap on owned GPUs:)
# sudo nvidia-smi -pl 450
# python3 nanoclimb/prepare_workspaces.py --mode electricity --kwh-usd 0.10 --gpu-pool 0 --workers 4 --budget-usd 200

# 2. Run the printed `nanoclimb init` + `nanoclimb eval` + `nanoclimb run` commands
#    (or pass `--init` above if `nanoclimb` is already installed on PATH).

# 3. Verify Track B CPU starter on any machine (macOS or Linux, no GPU required):
python3 nanoclimb/eval_track_b.py --cpu-only nanoclimb/track_b
```

## Promoting a Winning Artifact Back Into the Repo

- **Track A winner:** Copy `nanoclimb/workspaces/track_a/.nanoclimb/best/native/eccp131_cuda.cu` to `native/eccp131_cuda.cu`, run full `ECCP131_REQUIRE_CUDA=1 make test`, `compute-sanitizer`, and a 10-minute `python3 -O -u benchmarks/soak_600w.py` soak.
- **Track B winner:** Verify the winning `kernel.cu` + `cpu_ref.c` with `python3 nanoclimb/eval_track_b.py --sanitizer always --warmup-seconds 60 --measure-seconds 300 <best_dir>`, then port the winning walk/arithmetic design into `native/eccp131_cuda.cu`, `native/eccp131_cpu_replay.c`, `native/eccp131_radix_store.c`, and `eccp131_solver.py` **before** starting production DP collection so the entire fleet shares one locked walk graph.
