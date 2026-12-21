#!/usr/bin/env python3
"""Host-isolated ground-truth evaluator for NanoClimb Track A (ABI v11, R = 2^140
walk-exact optimization of native/eccp131_cuda.cu).

Runs strictly from the host repository outside the worker sandbox:
  1. Stages an isolated throwaway copy of host immutable solver/replayer/tests
     plus ONLY the candidate's `native/eccp131_cuda.cu`.
  2. Compiles C11 replayer and CUDA solver with host nvcc flags + ptxas telemetry.
  3. Acquires an exclusive GPU lease from `--gpu-pool` (serializing concurrent
     NanoClimb workers so power/thermal/throughput readings never contend).
  4. Runs the host's immutable CUDA test suite (`ECCP131_REQUIRE_CUDA=1`).
  5. Runs a production-grid bit-exact check + steady-state warmed benchmark across
     `--batches`, spot-replays emitted production DPs via host C11 replay, checks
     DP/escape/duty invariants, and scores expected 1,000-GPU campaign cost (USD).
  6. Runs `compute-sanitizer` (`racecheck`, `synccheck`, `memcheck`) on new bests
     (`--sanitizer on-improvement`, or `always`) before emitting `NANOCLIMB_SCORE=`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

HOST_REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = Path(__file__).resolve().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

from cost_model import (  # noqa: E402
    BestScoreTracker,
    GpuEvalLock,
    SmiTelemetrySampler,
    _smi_target_for_logical_gpu,
    compute_campaign_cost,
    ensure_gpu_exclusive,
    find_compute_sanitizer,
    parse_gpu_pool,
    validate_candidate_source,
)


def parse_ptxas_telemetry(stderr_text: str) -> dict[str, int]:
    """Extract max register count and total spill bytes from `nvcc --ptxas-options=-v`."""
    max_regs = 0
    total_spill_stores = 0
    total_spill_loads = 0
    for m in re.finditer(r"Used\s+(\d+)\s+registers", stderr_text):
        max_regs = max(max_regs, int(m.group(1)))
    for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", stderr_text):
        total_spill_stores += int(m.group(1))
        total_spill_loads += int(m.group(2))
    return {
        "max_regs": max_regs,
        "total_spill_stores_bytes": total_spill_stores,
        "total_spill_loads_bytes": total_spill_loads,
    }


def _stage_host_eval_tree(eval_dir: Path, candidate_cuda: Path) -> None:
    """Create a clean host-controlled build/test tree containing ONLY the candidate's .cu."""
    (eval_dir / "native").mkdir(parents=True, exist_ok=True)
    (eval_dir / "tests").mkdir(parents=True, exist_ok=True)
    (eval_dir / "benchmarks").mkdir(parents=True, exist_ok=True)

    for rel in (
        "Makefile",
        "eccp131_solver.py",
        "native/eccp131_cpu_replay.c",
        "native/eccp131_radix_store.c",
        "tests/test_eccp131_solver.py",
        "benchmarks/soak_600w.py",
    ):
        src = HOST_REPO_ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing immutable host file: {src}")
        shutil.copy2(src, eval_dir / rel)

    shutil.copy2(candidate_cuda, eval_dir / "native" / "eccp131_cuda.cu")


def _build_eval_tree(eval_dir: Path, cuda_arch: str) -> dict[str, int]:
    """Compile C11 libs and candidate CUDA solver using host compiler flags."""
    subprocess.run(
        ["make", "-C", str(eval_dir), "native/libeccp131_cpu_replay.so", "native/libeccp131_radix_store.so"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    nvcc_cmd = [
        "nvcc",
        "-O3",
        f"-arch={cuda_arch}",
        "-std=c++17",
        "-Xcompiler",
        "-fPIC,-Wall,-Wextra",
        "--ptxas-options=-v",
        "--shared",
        str(eval_dir / "native" / "eccp131_cuda.cu"),
        "-o",
        str(eval_dir / "native" / "libeccp131_cuda.so"),
    ]
    proc = subprocess.run(nvcc_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write("[eval_track_a] nvcc compilation failed:\n")
        sys.stderr.write(proc.stderr[-8000:] + "\n")
        raise RuntimeError(f"nvcc exited with code {proc.returncode}")
    return parse_ptxas_telemetry(proc.stderr)


_CUDA_TEST_CASES = (
    "tests.test_eccp131_solver.EccP131SolverTests.test_binary_dp_sink_and_live_gpu_slot_checkpoint",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_bit_exact_vs_reference_and_fast_window",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_large_batch_multiblock_global_pref",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_phase_locked_split_fast_catchup_dp_and_maxlen",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_pornin_inversion_boundaries",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_two_contexts_distinct_tables_isolated",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_warpspec_bit_exact_partial_degen_and_dl_recovery",
    "tests.test_eccp131_solver.EccP131SolverTests.test_cuda_warpspec_unrolled_fast_boundaries",
    "tests.test_eccp131_solver.EccP131SolverTests.test_edge_cases_replay_sink_and_gpu_parity",
    "tests.test_eccp131_solver.EccP131SolverTests.test_end_to_end_dl_recovery_on_real_eccp131",
    "tests.test_eccp131_solver.EccP131SolverTests.test_validation_and_c_abi_rejection",
)


_OPTIONAL_WARPSPEC_480_TESTS = frozenset({
    "test_cuda_phase_locked_split_fast_catchup_dp_and_maxlen",
    "test_cuda_warpspec_bit_exact_partial_degen_and_dl_recovery",
    "test_cuda_warpspec_unrolled_fast_boundaries",
})


def _run_host_tests(
    eval_dir: Path,
    env: dict[str, str],
    require_warpspec: bool,
    test_scope: str = "cuda",
) -> None:
    test_env = dict(env)
    test_env["ECCP131_REQUIRE_CUDA"] = "1"
    if require_warpspec:
        test_env["ECCP131_REQUIRE_WARPSPEC"] = "1"
    else:
        test_env.pop("ECCP131_REQUIRE_WARPSPEC", None)

    if test_scope == "cuda":
        cmd = [sys.executable, "-u", "-m", "unittest", "-v", *_CUDA_TEST_CASES]
        expected_min = len(_CUDA_TEST_CASES)
    else:
        cmd = [sys.executable, "-u", str(eval_dir / "tests" / "test_eccp131_solver.py"), "-v"]
        expected_min = 16

    proc = subprocess.run(
        cmd,
        cwd=str(eval_dir),
        env=test_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        sys.stderr.write("[eval_track_a] Host test_eccp131_solver.py FAILED:\n")
        sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
        raise RuntimeError(f"test_eccp131_solver.py exited with code {proc.returncode}")
    m_ran = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+", proc.stderr)
    tail_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    if not m_ran or int(m_ran.group(1)) < expected_min or not tail_lines:
        sys.stderr.write("[eval_track_a] Host unittest summary missing or truncated:\n")
        sys.stderr.write(proc.stderr[-4000:] + "\n")
        raise RuntimeError(
            f"test_eccp131_solver.py did not complete expected >= {expected_min} tests cleanly"
        )
    final_line = tail_lines[-1]
    if final_line == "OK":
        return
    m_skip = re.fullmatch(r"OK \(skipped=(\d+)\)", final_line)
    if not require_warpspec and m_skip is not None:
        # Permit skips ONLY on the 3 hardcoded-480 WarpSpec tests when --require-warpspec is False.
        # Note: unittest -v splits tests with docstrings across 2 lines (name line + docstring ... skipped).
        expected_skips = int(m_skip.group(1))
        skipped_names = re.findall(
            r"^(test_[A-Za-z0-9_]+)\s+\([^)]+\)(?:\r?\n[^\r\n]*)?\s+\.\.\.\s+skipped\b",
            proc.stderr,
            re.MULTILINE,
        )
        unexpected = [nm for nm in skipped_names if nm not in _OPTIONAL_WARPSPEC_480_TESTS]
        if len(skipped_names) == expected_skips and skipped_names and not unexpected:
            return
    sys.stderr.write("[eval_track_a] Host unittest had disallowed skipped tests:\n")
    sys.stderr.write(proc.stderr[-4000:] + "\n")
    raise RuntimeError(f"test_eccp131_solver.py reported disallowed skips: {final_line!r}")


_BENCH_SUBPROCESS_CODE = r"""
import ctypes, itertools, json, math, os, random, sys, tempfile, time
from pathlib import Path

eval_dir = Path(sys.argv[1])
cfg = json.loads(sys.stdin.read())
sys.path.insert(0, str(eval_dir))
sys.path.insert(0, cfg["harness_dir"])

import eccp131_solver as m
from cost_model import SmiTelemetrySampler, compute_campaign_cost

w = int(cfg["w"])
batches = [int(b) for b in cfg["batches"]]
screen_sec = float(cfg["screen_sec"])
warmup_sec = float(cfg["warmup_sec"])
measure_sec = float(cfg["measure_sec"])
min_active_pct = float(cfg["min_active_pct"])
dp_replay_samples = int(cfg["dp_replay_samples"])
mode = cfg["mode"]
num_gpus = int(cfg["num_gpus"])
spot_rate = float(cfg["spot_rate"])
kwh_usd = float(cfg["kwh_usd"])
min_watts = cfg["min_watts"]
smi_logical_gpu = 0  # child has CUDA_VISIBLE_DEVICES pinned to single locked GPU

table = m.build_eccp131_table()
lib = m.load_eccp131_cuda_lib()
rec_thr = int(lib.eccp131_cuda_recommended_threads())
k_steps = m.DEFAULT_STEPS_PER_CALL

# Stage 0: When sweeping multiple B values, run a fast screening pass so full
# thermal warmup + steady-state timing runs only on the winning batch size.
target_batches = list(batches)
need_live_power = (mode == "electricity") or (min_watts is not None)
if len(batches) > 1 and screen_sec > 0.0:
    screen_scores = []
    for b_thr in batches:
        try:
            with m.EccP131CudaSolver(
                w=w, num_threads=rec_thr, batch_per_thread=b_thr,
                init_walks=True, track_collisions=False,
            ) as s_scr:
                with SmiTelemetrySampler(logical_gpu_id=smi_logical_gpu, interval_sec=1) as mon:
                    s_scr.step(k_steps, auto_replace=True)
                    mon.drain()
                    st0 = s_scr.steps_done
                    es0 = s_scr.cycle_escapes
                    t0 = time.perf_counter()
                    while (time.perf_counter() - t0) < screen_sec:
                        s_scr.step(k_steps, auto_replace=True)
                    dt = max(1e-9, time.perf_counter() - t0)
                    smi = mon.summarize(allow_fallback=not need_live_power)
                steps = s_scr.steps_done - st0
                if steps <= 0:
                    continue
                avg_w = smi["avg_watts"]
                if mode == "electricity" and avg_w is None:
                    continue
                bd = compute_campaign_cost(
                    raw_steps_per_sec=steps / dt,
                    total_walks=s_scr.total_walks,
                    w=w,
                    negation_map=True,
                    table_len=m.TABLE_LEN,
                    cycle_escapes=s_scr.cycle_escapes - es0,
                    measured_steps=steps,
                    snap_mask=m.SNAP_MASK,
                    num_gpus=num_gpus,
                    spot_rate_usd_hr=spot_rate,
                    avg_watts=avg_w,
                    kwh_usd=kwh_usd,
                    mode=mode,
                )
                screen_scores.append((bd.score_usd, b_thr))
        except Exception:
            continue
    if screen_scores:
        screen_scores.sort()
        target_batches = [screen_scores[0][1]]

results = []
errors = []

for b_thr in target_batches:
    try:
        # 1) Production-grid bit-exact spot check (catches CTA-geometry or grid-size bugs)
        with m.EccP131CudaSolver(
            w=w,
            num_threads=rec_thr,
            batch_per_thread=b_thr,
            rng_t=itertools.count(100000 * b_thr + 7).__next__,
            init_walks=True,
        ) as s_chk:
            s_chk.step(200, auto_replace=False)
            total_w = s_chk.total_walks
            probe_ids = sorted({
                0, 1, 31, 32,
                min(479, total_w - 1),
                min(480, total_w - 1),
                min(511, total_w - 1),
                min(rec_thr - 1, total_w - 1),
                min(rec_thr, total_w - 1),
                total_w // 2,
                max(0, total_w - 32),
                total_w - 1,
            })
            for idx in probe_ids:
                st = s_chk.get_walk_state(idx)
                exp_sd = 100000 * b_thr + 7 + idx
                if st["t"] != exp_sd:
                    raise RuntimeError(f"prod parity slot {idx}: unexpected seed {st['t']} != {exp_sd}")
                k = st["steps"]
                if not (1 <= k <= 200):
                    raise RuntimeError(f"prod parity slot {idx}: unexpected steps={k}")
                ref = m.replay_walk_fast(st["t"], k, table, w)
                if ref is None or (st["x"], st["y"], st["branch_j"], st["snap_x"]) != (ref[0], ref[1], ref[4], ref[5]):
                    raise RuntimeError(f"prod parity mismatch on B={b_thr} slot {idx} step {k}")
                is_dp_pt = (m._to_mont(st["x"]) & ((1 << w) - 1)) == 0
                if not is_dp_pt and (k != 200 or st["active"] != 1):
                    raise RuntimeError(
                        f"prod parity slot {idx} under-stepped or inactive without DP: steps={k}/200 active={st['active']}"
                    )

        # 2) Steady-state thermal production benchmark with lossless .dpbin sink
        with tempfile.TemporaryDirectory(prefix=f"tracka_b{b_thr}_") as tmpdir:
            ckpt_path = os.path.join(tmpdir, f"bench_b{b_thr}.dpbin")
            collected_dps = []
            seen_dp_keys = set()
            seen_dp_total = 0
            res_rng = random.Random(13107 + b_thr)

            seed_base = 1000000 * b_thr + 1
            next_seed_ref = [seed_base]
            initial_done = [False]
            cur_refill_cum = [0]
            refill_init_cum = {}

            def _next_seed():
                val = next_seed_ref[0]
                next_seed_ref[0] = val + 1
                if initial_done[0]:
                    refill_init_cum[val] = cur_refill_cum[0]
                return val

            t_init0 = time.perf_counter()
            with m.AsyncDpSink(
                table, w, checkpoint_path=ckpt_path, track_collisions=False,
                checkpoint_format="binary",
            ) as sink:
                with m.EccP131CudaSolver(
                    w=w, num_threads=rec_thr, batch_per_thread=b_thr,
                    rng_t=_next_seed, init_walks=True, dp_sink=sink,
                ) as s:
                    initial_end_seed = next_seed_ref[0]
                    initial_done[0] = True
                    cum_steps = 0
                    init_dt = time.perf_counter() - t_init0
                    with SmiTelemetrySampler(logical_gpu_id=smi_logical_gpu, interval_sec=1) as mon:
                        if warmup_sec > 0.0:
                            t_w0 = time.perf_counter()
                            while (time.perf_counter() - t_w0) < warmup_sec:
                                cur_refill_cum[0] = cum_steps + k_steps
                                w_dps = s.step(k_steps, auto_replace=True)
                                cum_steps += k_steps
                                for wdp in w_dps:
                                    if len(seen_dp_keys) < 200000:
                                        seen_dp_keys.add(int(wdp["t"]))
                            sink.flush()
                        mon.drain()
                        steps0 = s.steps_done
                        esc0 = s.cycle_escapes
                        exp_steps = 0
                        meas_dps = 0
                        iters = 0
                        t0 = time.perf_counter()
                        while True:
                            prev_st = s.steps_done
                            call_start_cum = cum_steps
                            call_end_cum = cum_steps + k_steps
                            cur_refill_cum[0] = call_end_cum
                            dps_batch = s.step(k_steps, auto_replace=True)
                            cum_steps = call_end_cum
                            delta_st = s.steps_done - prev_st
                            max_call_steps = s.total_walks * k_steps
                            if delta_st < 0 or delta_st > max_call_steps:
                                raise RuntimeError(
                                    f"B={b_thr} impossible step delta {delta_st} > {max_call_steps}"
                                )
                            exp_steps += max_call_steps
                            meas_dps += len(dps_batch)
                            for dp in dps_batch:
                                dp_seed = int(dp["t"])
                                dp_steps = int(dp["steps"])
                                if dp_steps < 1:
                                    raise RuntimeError(f"B={b_thr} emitted DP with invalid steps={dp_steps}")
                                if not (seed_base <= dp_seed < next_seed_ref[0]):
                                    raise RuntimeError(
                                        f"B={b_thr} emitted DP with unissued seed_t={dp_seed} "
                                        f"(expected [{seed_base}, {next_seed_ref[0]}))"
                                    )
                                init_c = 0 if dp_seed < initial_end_seed else refill_init_cum.get(dp_seed)
                                if init_c is None:
                                    raise RuntimeError(f"B={b_thr} emitted DP seed missing issuance timestamp: {dp_seed}")
                                min_st = call_start_cum - init_c + 1
                                max_st = call_end_cum - init_c
                                if not (min_st <= dp_steps <= max_st):
                                    raise RuntimeError(
                                        f"B={b_thr} DP age out of call budget: seed={dp_seed} steps={dp_steps} "
                                        f"expected [{min_st}, {max_st}]"
                                    )
                                if dp_seed in seen_dp_keys:
                                    raise RuntimeError(f"B={b_thr} duplicate DP seed emitted: {dp_seed}")
                                if len(seen_dp_keys) < 200000:
                                    seen_dp_keys.add(dp_seed)
                                # Algorithm R uniform reservoir sampling over the entire window
                                seen_dp_total += 1
                                if len(collected_dps) < 64:
                                    collected_dps.append(dp)
                                else:
                                    r_idx = res_rng.randrange(seen_dp_total)
                                    if r_idx < 64:
                                        collected_dps[r_idx] = dp
                            iters += 1
                            if (time.perf_counter() - t0) >= measure_sec:
                                break
                        sink.flush()
                        dt = max(1e-9, time.perf_counter() - t0)
                        smi = mon.summarize(allow_fallback=not need_live_power)

                    steps = s.steps_done - steps0
                    escapes = s.cycle_escapes - esc0
                    active_pct = 100.0 * steps / max(1, exp_steps)
                    if steps <= 0 or steps > exp_steps or active_pct < min_active_pct:
                        raise RuntimeError(
                            f"B={b_thr} failed active duty gate: steps={steps}/{exp_steps}, "
                            f"active={active_pct:.3f}% (min {min_active_pct}%)"
                        )

                    exp_dps = steps / float(1 << w)
                    if exp_dps >= 50.0:
                        z = abs(meas_dps - exp_dps) / math.sqrt(exp_dps)
                        if z > 6.5:
                            raise RuntimeError(
                                f"B={b_thr} DP count out of Poisson bounds: got {meas_dps}, expected {exp_dps:.1f} (z={z:.2f})"
                            )
                    min_exp_esc_f = float(steps) / (16.0 * float(m.TABLE_LEN * m.TABLE_LEN))
                    if min_exp_esc_f >= 25.0 and escapes < int(min_exp_esc_f):
                        raise RuntimeError(
                            f"B={b_thr} implausibly low cycle escapes: {escapes} < {int(min_exp_esc_f)} over {steps:,} steps"
                        )

                    # Independent C11 first-DP audit of reservoir-sampled production DPs (fail-closed)
                    if exp_dps >= 10.0 and not collected_dps:
                        raise RuntimeError(f"B={b_thr} emitted 0 DPs despite expected {exp_dps:.1f}")
                    cpu_lib = m.load_eccp131_cpu_replay_lib()
                    if cpu_lib is None or not hasattr(cpu_lib, "eccp131_cpu_audit_dp_walk"):
                        raise RuntimeError(f"B={b_thr} C11 first-DP audit library unavailable")
                    table_key = tuple(tuple(row) for row in table)
                    t_arr = m._marshal_cpu_replay_table(table_key)
                    rng = random.Random(13100 + b_thr)
                    sample_n = min(dp_replay_samples, len(collected_dps))
                    for dp in rng.sample(collected_dps, sample_n):
                        a0, b0, pt0 = m.derive_start(dp["t"])
                        ix = m.U160.from_int_28(m._to_mont(pt0[0]))
                        iy = m.U160.from_int_28(m._to_mont(pt0[1]))
                        ia = m._int_to_u192_c(a0 % m.ECCP131_N)
                        ib = m._int_to_u192_c(b0 % m.ECCP131_N)
                        ox = (ctypes.c_uint32 * 5)()
                        oy = (ctypes.c_uint32 * 5)()
                        oa = (ctypes.c_uint64 * 3)()
                        ob = (ctypes.c_uint64 * 3)()
                        rc_aud = int(cpu_lib.eccp131_cpu_audit_dp_walk(
                            t_arr, w, int(dp["steps"]),
                            ix.v, iy.v, ia, ib,
                            1, None, ox, oy, oa, ob,
                        ))
                        rx_n = sum(int(ox[k]) << (32 * k) for k in range(5))
                        ry_n = sum(int(oy[k]) << (32 * k) for k in range(5))
                        if rc_aud != 0 or (rx_n, ry_n) != (dp["x"], dp["y"]):
                            raise RuntimeError(
                                f"B={b_thr} emitted DP failed C11 first-DP audit (rc={rc_aud}): t={dp['t']} steps={dp['steps']}"
                            )

                    # Live post-timed-loop slot age audit before overwriting post_probes
                    tw_post = s.total_walks
                    post_probes = sorted({0, min(479, tw_post - 1), tw_post // 2, tw_post - 1})
                    for idx_live in post_probes:
                        st_live = s.get_walk_state(idx_live)
                        sd_live = int(st_live["t"])
                        if not (seed_base <= sd_live < next_seed_ref[0]):
                            raise RuntimeError(
                                f"B={b_thr} post-timed live slot {idx_live} has out-of-range seed {sd_live} "
                                f"(expected [{seed_base}, {next_seed_ref[0]}))"
                            )
                        if sd_live < initial_end_seed:
                            if sd_live != seed_base + idx_live:
                                raise RuntimeError(
                                    f"B={b_thr} post-timed live slot {idx_live} initial seed mismatch: "
                                    f"got {sd_live}, expected {seed_base + idx_live}"
                                )
                            init_live = 0
                        else:
                            init_live = refill_init_cum.get(sd_live)
                            if init_live is None:
                                raise RuntimeError(
                                    f"B={b_thr} post-timed live slot {idx_live} has unissued seed {sd_live}"
                                )
                        exp_age = cum_steps - init_live
                        if int(st_live["active"]) != 1 or int(st_live["steps"]) != exp_age:
                            raise RuntimeError(
                                f"B={b_thr} post-timed live slot {idx_live} age/active mismatch: "
                                f"steps={int(st_live['steps'])} (exp {exp_age}) active={int(st_live['active'])}"
                            )

                    # Post-benchmark k_steps parity check on the actual timed solver
                    post_seeds = [900_000_000 + b_thr * 1000 + p for p in range(len(post_probes))]
                    for idx_p, sd_p in zip(post_probes, post_seeds):
                        _, _, (x0, y0) = m.derive_start(sd_p)
                        s.set_slot_raw(idx_p, x0, y0, seed_t=sd_p, steps=0, active=1)
                    s.step(k_steps, auto_replace=False)
                    for idx_p, sd_p in zip(post_probes, post_seeds):
                        st_p = s.get_walk_state(idx_p)
                        if st_p["t"] != sd_p or not (1 <= st_p["steps"] <= k_steps):
                            raise RuntimeError(f"B={b_thr} post-bench k_steps parity invalid state on slot {idx_p}")
                        ref_p = m.replay_walk_fast(sd_p, st_p["steps"], table, w)
                        if ref_p is None or (st_p["x"], st_p["y"], st_p["branch_j"], st_p["snap_x"]) != (
                            ref_p[0], ref_p[1], ref_p[4], ref_p[5]
                        ):
                            raise RuntimeError(
                                f"B={b_thr} post-bench k_steps parity mismatch slot {idx_p} step {st_p['steps']}"
                            )
                        is_dp_p = (m._to_mont(st_p["x"]) & ((1 << w) - 1)) == 0
                        if not is_dp_p and (st_p["steps"] != k_steps or st_p["active"] != 1):
                            raise RuntimeError(
                                f"B={b_thr} post-bench k_steps under-stepped or inactive without DP on slot {idx_p}: "
                                f"steps={st_p['steps']}/{k_steps} active={st_p['active']}"
                            )

                    avg_w = smi["avg_watts"]
                    if need_live_power and (smi["samples"] < 1 or avg_w is None):
                        raise RuntimeError(f"B={b_thr} collected 0 live nvidia-smi power samples")
                    if min_watts is not None and avg_w < float(min_watts):
                        raise RuntimeError(f"B={b_thr} avg_watts={avg_w} below --min-watts {min_watts}")

                    rate = steps / dt
                    breakdown = compute_campaign_cost(
                        raw_steps_per_sec=rate,
                        total_walks=s.total_walks,
                        w=w,
                        negation_map=True,
                        table_len=m.TABLE_LEN,
                        cycle_escapes=escapes,
                        measured_steps=steps,
                        snap_mask=m.SNAP_MASK,
                        num_gpus=num_gpus,
                        spot_rate_usd_hr=spot_rate,
                        avg_watts=avg_w,
                        kwh_usd=kwh_usd,
                        mode=mode,
                    )
                    results.append({
                        "batch_per_thread": b_thr,
                        "num_threads": rec_thr,
                        "total_walks": s.total_walks,
                        "is_warpspec": bool(s.is_warpspec),
                        "device_name": s.device_name,
                        "init_sec": init_dt,
                        "measure_sec": dt,
                        "iters": iters,
                        "steps": steps,
                        "dps": meas_dps,
                        "expected_dps": exp_dps,
                        "replayed_dps": sample_n,
                        "escapes": escapes,
                        "active_pct": active_pct,
                        "smi": smi,
                        "cost": breakdown.to_dict(),
                    })
    except Exception as exc:
        errors.append(f"B={b_thr}: {exc}")

if not results:
    sys.stderr.write("All benchmark batches failed:\n" + "\n".join(errors) + "\n")
    sys.exit(2)

best = min(results, key=lambda r: r["cost"]["score_usd"])
payload = {"nonce": cfg["result_nonce"], "best": best, "all": results, "errors": errors}
Path(cfg["result_file"]).write_text(json.dumps(payload), encoding="utf-8")
"""


def _run_production_benchmark(
    eval_dir: Path,
    env: dict[str, str],
    cfg: dict,
) -> dict:
    result_file = eval_dir / f".bench_res_{secrets.token_hex(8)}.json"
    nonce = secrets.token_hex(16)
    run_cfg = dict(cfg, result_file=str(result_file), result_nonce=nonce)
    timeout_s = max(
        300,
        int((cfg["screen_sec"] + cfg["warmup_sec"] + cfg["measure_sec"]) * len(cfg["batches"]) * 3 + 180),
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-u", "-c", _BENCH_SUBPROCESS_CODE, str(eval_dir)],
        input=json.dumps(run_cfg),
        cwd=str(eval_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        sys.stderr.write("[eval_track_a] Production benchmark FAILED:\n")
        sys.stderr.write(proc.stderr[-6000:] + "\n")
        raise RuntimeError(f"benchmark subprocess exited with code {proc.returncode}")
    if not result_file.is_file():
        raise RuntimeError("benchmark subprocess did not produce authenticated result file")
    data = json.loads(result_file.read_text(encoding="utf-8"))
    if data.get("nonce") != nonce:
        raise RuntimeError("benchmark result nonce mismatch")
    return data


_PREFERRED_SANITIZER_THREADS = (480, 512, 384, 448, 256, 320, 224, 192, 640, 768, 960, 1024, 128)


def _sanitizer_thread_candidates(rec_thr: int) -> list[int]:
    """Return ordered 1-CTA-sized thread counts dividing rec_thr for compute-sanitizer."""
    if rec_thr <= 0:
        raise ValueError(f"rec_thr must be positive, got {rec_thr}")
    if rec_thr <= 1024:
        return [rec_thr]

    out: list[int] = []
    seen: set[int] = set()
    for t in _PREFERRED_SANITIZER_THREADS:
        if rec_thr % t == 0 and t not in seen:
            out.append(t)
            seen.add(t)
    # Next prefer any other warp-aligned (multiple of 32) divisor in [128, 1024], largest first
    for t in range(1024, 127, -32):
        if rec_thr % t == 0 and t not in seen:
            out.append(t)
            seen.add(t)
    # Finally fall back to any divisor in [128, 1024], largest first
    for t in range(1024, 127, -1):
        if rec_thr % t == 0 and t not in seen:
            out.append(t)
            seen.add(t)
    return out or [min(rec_thr, 512)]


def _select_sanitizer_threads(rec_thr: int) -> int:
    return _sanitizer_thread_candidates(rec_thr)[0]


def _probe_warpspec_sanitizer_threads(
    eval_dir: Path,
    env: dict[str, str],
    best_b: int,
    candidates: list[int],
    w: int,
) -> tuple[int, bool]:
    probe_script = (
        "import json, sys; "
        f"sys.path.insert(0, {str(eval_dir)!r}); "
        "import eccp131_solver as m; "
        f"cands = {candidates!r}; "
        "chosen = None\n"
        "for t in cands:\n"
        "    try:\n"
        f"        with m.EccP131CudaSolver(w={w}, num_threads=t, batch_per_thread={best_b}, init_walks=False) as s:\n"
        "            if s.is_warpspec:\n"
        "                chosen = t\n"
        "                break\n"
        "    except Exception:\n"
        "        continue\n"
        "print(json.dumps({'chosen': chosen}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-u", "-c", probe_script],
        cwd=str(eval_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    if proc.returncode == 0:
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if lines:
            chosen = json.loads(lines[-1]).get("chosen")
            if isinstance(chosen, int) and chosen > 0:
                return chosen, True
    return candidates[0], False


def _build_tracka_sanitizer_code(
    eval_dir: Path,
    w: int,
    test_threads: int,
    best_b: int,
    require_ws_in_san: bool,
) -> str:
    lines = [
        "import itertools, sys",
        f"sys.path.insert(0, {str(eval_dir)!r})",
        "import eccp131_solver as m",
        (
            f"s = m.EccP131CudaSolver(w={w}, num_threads={test_threads}, "
            f"batch_per_thread={best_b}, rng_t=itertools.count(12345).__next__)"
        ),
        "try:",
    ]
    if require_ws_in_san:
        lines.append(
            f"    if not s.is_warpspec: raise RuntimeError('sanitizer expected WarpSpec at num_threads={test_threads}')"
        )
    lines.extend([
        "    s.step(20, auto_replace=True)",
        "    s.step(1012, auto_replace=True)",
        "    if s.steps_done <= 0: raise RuntimeError('sanitizer executed 0 steps')",
        "finally:",
        "    s.close()",
    ])
    return "\n".join(lines) + "\n"


def _run_compute_sanitizer(
    eval_dir: Path,
    env: dict[str, str],
    best_b: int,
    rec_thr: int,
    w: int,
    expect_warpspec: bool = False,
) -> None:
    san_bin = find_compute_sanitizer()
    if san_bin is None:
        raise RuntimeError(
            "compute-sanitizer binary not found on PATH or /usr/local/cuda/bin; "
            "pass --sanitizer never to explicitly disable sanitizer verification"
        )

    candidates = _sanitizer_thread_candidates(rec_thr)
    if expect_warpspec:
        # Also allow scaled-up divisors up to rec_thr if a candidate requires >1024 threads for WarpSpec
        extended = list(candidates)
        for mult in (2, 4, 8):
            t = candidates[0] * mult
            if t <= rec_thr and rec_thr % t == 0 and t not in extended:
                extended.append(t)
        if rec_thr not in extended:
            extended.append(rec_thr)
        test_threads, require_ws_in_san = _probe_warpspec_sanitizer_threads(
            eval_dir, env, best_b=best_b, candidates=extended, w=w
        )
        if not require_ws_in_san:
            raise RuntimeError(
                f"compute-sanitizer could not activate WarpSpec at any probed thread count (rec_thr={rec_thr})"
            )
    else:
        test_threads = candidates[0]
        require_ws_in_san = False

    san_script = _build_tracka_sanitizer_code(
        eval_dir=eval_dir,
        w=w,
        test_threads=test_threads,
        best_b=best_b,
        require_ws_in_san=require_ws_in_san,
    )
    for tool in ("racecheck", "synccheck", "memcheck"):
        proc = subprocess.run(
            [
                san_bin,
                "--tool",
                tool,
                "--error-exitcode",
                "1",
                sys.executable,
                "-u",
                "-c",
                san_script,
            ],
            cwd=str(eval_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            sys.stderr.write(f"[eval_track_a] compute-sanitizer --tool {tool} FAILED:\n")
            sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
            raise RuntimeError(f"compute-sanitizer {tool} failed with code {proc.returncode}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Host-isolated NanoClimb evaluator for Track A (ABI v11)")
    ap.add_argument(
        "candidate",
        nargs="?",
        default="native/eccp131_cuda.cu",
        help="Path to candidate eccp131_cuda.cu or candidate workspace dir (default: ./native/eccp131_cuda.cu)",
    )
    ap.add_argument("--mode", choices=("spot", "electricity"), default="spot", help="Cost objective (default: spot)")
    ap.add_argument("--w", type=int, default=28, help="Distinguished-point bit width (default: 28)")
    ap.add_argument("--batches", type=str, default="10,12,14,16", help="Comma-separated B values to screen/sweep (default: 10,12,14,16)")
    ap.add_argument("--screen-seconds", type=float, default=4.0, help="Fast screen seconds per B when >1 batch given (0 disables screening, default: 4)")
    ap.add_argument("--warmup-seconds", type=float, default=15.0, help="Thermal pre-warm seconds on winning B (default: 15)")
    ap.add_argument("--measure-seconds", type=float, default=30.0, help="Steady-state timed seconds on winning B (default: 30)")
    ap.add_argument("--test-scope", choices=("cuda", "all"), default="cuda", help="Host test scope: 'cuda' (11 CUDA/ABI tests) or 'all' (all 16 tests)")
    ap.add_argument("--cuda-arch", type=str, default="native", help="nvcc -arch target (default: native)")
    ap.add_argument("--gpu-pool", type=str, default=None, help="Comma-separated logical GPU IDs to lock/share")
    ap.add_argument("--lock-dir", type=str, default=None, help="Directory for GPU flock lockfiles")
    ap.add_argument("--num-gpus", type=int, default=1000, help="Campaign fleet size for DP tail cost (default: 1000)")
    ap.add_argument("--spot-rate", type=float, default=0.25, help="Spot GPU $/hr rate (default: 0.25)")
    ap.add_argument("--kwh-usd", type=float, default=0.10, help="Electricity $/kWh rate (default: 0.10)")
    ap.add_argument("--min-watts", type=float, default=None, help="Optional minimum average board power draw gate")
    ap.add_argument("--min-active-pct", type=float, default=95.0, help="Minimum active slot duty pct (default: 95.0)")
    ap.add_argument("--dp-replay-samples", type=int, default=16, help="Production DPs to C11-replay verify (default: 16)")
    ap.add_argument("--require-warpspec", action="store_true", help="Also require ECCP131_REQUIRE_WARPSPEC=1")
    ap.add_argument(
        "--sanitizer",
        choices=("on-improvement", "always", "never"),
        default="on-improvement",
        help="When to run compute-sanitizer racecheck/synccheck/memcheck (default: on-improvement)",
    )
    ap.add_argument(
        "--best-score-file",
        type=str,
        default=None,
        help="Host-side incumbent best score file used by --sanitizer on-improvement",
    )
    args = ap.parse_args(argv)

    raw_cand = Path(args.candidate)
    if raw_cand.is_dir():
        allowed_root = raw_cand
        cand_path = raw_cand / "native" / "eccp131_cuda.cu"
    else:
        allowed_root = Path.cwd() if not raw_cand.is_absolute() else raw_cand.parent
        cand_path = raw_cand
    try:
        cand_path = validate_candidate_source(cand_path, allowed_root=allowed_root)
    except ValueError as exc:
        sys.stderr.write(f"[eval_track_a] Candidate source validation failed: {exc}\n")
        return 1

    batches = [int(tok.strip()) for tok in args.batches.split(",") if tok.strip()]
    if not batches or any(b < 2 for b in batches):
        sys.stderr.write(f"[eval_track_a] Invalid --batches: {args.batches!r}\n")
        return 1

    gpu_pool = parse_gpu_pool(args.gpu_pool)
    best_score_file = args.best_score_file or os.path.join(
        tempfile.gettempdir(), f"eccp131_nanoclimb_best_track_a_{args.mode}_w{args.w}.json"
    )
    tracker = BestScoreTracker(best_score_file)

    with tempfile.TemporaryDirectory(prefix="eccp131_eval_track_a_") as td:
        eval_dir = Path(td)
        _stage_host_eval_tree(eval_dir, cand_path)
        t_build0 = time.perf_counter()
        ptxas = _build_eval_tree(eval_dir, args.cuda_arch)
        build_sec = time.perf_counter() - t_build0

        with GpuEvalLock(gpu_pool, lock_dir=args.lock_dir) as logical_gpu:
            ensure_gpu_exclusive(logical_gpu, grace_sec=12.0)
            child_env = dict(os.environ)
            child_env["CUDA_VISIBLE_DEVICES"] = _smi_target_for_logical_gpu(logical_gpu)

            _run_host_tests(
                eval_dir,
                child_env,
                require_warpspec=args.require_warpspec,
                test_scope=args.test_scope,
            )

            ensure_gpu_exclusive(logical_gpu, grace_sec=12.0)
            bench_cfg = {
                "harness_dir": str(HARNESS_DIR),
                "w": args.w,
                "batches": batches,
                "screen_sec": args.screen_seconds,
                "warmup_sec": args.warmup_seconds,
                "measure_sec": args.measure_seconds,
                "min_active_pct": args.min_active_pct,
                "dp_replay_samples": args.dp_replay_samples,
                "mode": args.mode,
                "num_gpus": args.num_gpus,
                "spot_rate": args.spot_rate,
                "kwh_usd": args.kwh_usd,
                "min_watts": args.min_watts,
            }
            bench = _run_production_benchmark(eval_dir, child_env, bench_cfg)
            best = bench["best"]
            score_usd = float(best["cost"]["score_usd"])

            need_sanitizer = (
                args.sanitizer == "always"
                or (args.sanitizer == "on-improvement" and tracker.is_improvement(score_usd))
            )
            sanitizer_ran = False
            if need_sanitizer:
                _run_compute_sanitizer(
                    eval_dir,
                    child_env,
                    best_b=int(best["batch_per_thread"]),
                    rec_thr=int(best["num_threads"]),
                    w=args.w,
                    expect_warpspec=bool(best.get("is_warpspec", False)),
                )
                sanitizer_ran = True

            improved = False
            if args.sanitizer != "never":
                improved = tracker.record_if_better(
                    score_usd,
                    meta={
                        "mode": args.mode,
                        "batch_per_thread": best["batch_per_thread"],
                        "raw_b_per_s": best["cost"]["raw_steps_per_sec"] / 1e9,
                        "avg_watts": best["smi"]["avg_watts"],
                        "ptxas": ptxas,
                        "sanitizer_ran": sanitizer_ran,
                    },
                )

    c = best["cost"]
    smi = best["smi"]
    print(
        f"[Track A | {args.mode}] {best['device_name']} | B={best['batch_per_thread']} "
        f"({best['num_threads']}t = {best['total_walks']:,} walks) | "
        f"raw={c['raw_steps_per_sec']/1e9:.3f} B/s (equiv={c['equiv_plain_steps_per_sec']/1e9:.3f} B/s, "
        f"eff={c['effective_steps_per_sec']/1e9:.3f} B/s) | "
        f"active={best['active_pct']:.3f}% | tail={c['tail_delay_hours']:.2f}h | "
        f"pwr={smi['avg_watts']}W clk={smi['avg_sm_mhz']}MHz | "
        f"regs<={ptxas['max_regs']} spills={ptxas['total_spill_stores_bytes']}B/{ptxas['total_spill_loads_bytes']}B | "
        f"build={build_sec:.1f}s san={sanitizer_ran} new_best={improved}",
        flush=True,
    )
    print(f"NANOCLIMB_SCORE={score_usd:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
