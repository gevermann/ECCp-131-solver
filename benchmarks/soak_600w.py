#!/usr/bin/env python3
"""10-minute sustained production soak harness for ECCp-131 on CUDA GPUs.

Runs 5 minutes of thermal pre-warm followed by 5 minutes of timed steady-state
production walking (default: 81,600 x B=14 = 1,142,400 distinct derive_start walks
on RTX 5090) with live on-GPU Shamir DP refills, on-GPU canonical cycle escapes,
and AsyncDpSink binary .dpbin (or JSONL) checkpointing plus live GPU walk-slot
checkpoint round-trip verification, while streaming continuous in-flight
nvidia-smi telemetry (-l 2) from a background reader thread so GPU dispatch is
never stalled.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eccp131_solver as m


def _default_smi_gpu_target() -> str:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first = vis.split(",")[0].strip()
        if first and first != "-1":
            return first
    return "0"


def _parse_smi_csv_row(row: str) -> tuple[float, int, int, str]:
    parts = [p.strip() for p in row.split(",")]
    if len(parts) < 4:
        raise ValueError(f"Incomplete nvidia-smi CSV row: {row!r}")
    pwr = float(parts[0])
    if not math.isfinite(pwr) or pwr < 0.0:
        raise ValueError(f"Non-finite or negative GPU power reading: {parts[0]!r}")
    temp_f = float(parts[1])
    clk_f = float(parts[2])
    if not math.isfinite(temp_f) or not math.isfinite(clk_f) or temp_f < -273.15 or clk_f < 0.0:
        raise ValueError(f"Non-finite or out-of-range GPU telemetry reading: {row!r}")
    return pwr, int(round(temp_f)), int(round(clk_f)), parts[3]


def sample_smi_once(gpu_target: str | None = None) -> tuple[float, int, int, str]:
    target = _default_smi_gpu_target() if gpu_target is None else str(gpu_target)
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            target,
            "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,pstate",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    if not out:
        raise RuntimeError("nvidia-smi returned empty output")
    return _parse_smi_csv_row(out.splitlines()[0])


class SmiMonitor:
    def __init__(self, interval_sec: int = 2, gpu_target: str | None = None):
        target = _default_smi_gpu_target() if gpu_target is None else str(gpu_target)
        self._lock = threading.Lock()
        self._samples: list[tuple[float, int, int, str]] = []
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                target,
                "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,pstate",
                "--format=csv,noheader,nounits",
                "-l",
                str(interval_sec),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._thr = threading.Thread(target=self._reader, daemon=True)
        self._thr.start()

    def _reader(self) -> None:
        if self._proc.stdout is None:
            return
        try:
            for line in self._proc.stdout:
                s = line.strip()
                if not s:
                    continue
                try:
                    sample = _parse_smi_csv_row(s)
                except ValueError:
                    continue
                with self._lock:
                    self._samples.append(sample)
        except (ValueError, OSError):
            return

    def drain(self) -> list[tuple[float, int, int, str]]:
        with self._lock:
            out = list(self._samples)
            self._samples.clear()
            return out

    def close(self) -> None:
        try:
            self._proc.terminate()
            self._proc.wait(timeout=3)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1)
            except Exception:
                pass
        finally:
            self._thr.join(timeout=1)
            if self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except Exception:
                    pass


def _format_window_label(sec: float, upper: bool = False) -> str:
    mins = sec / 60.0
    if abs(mins - round(mins)) < 1e-6 and round(mins) >= 1:
        unit = "MINUTE" if upper else "Minute"
        return f"{int(round(mins))}-{unit}"
    unit = "SECOND" if upper else "Second"
    return f"{sec:g}-{unit}"


def run_soak(prewarm_sec: float = 300.0, measure_sec: float = 300.0,
             batch_per_thread: int = 14, w: int = m.DEFAULT_DP_WIDTH,
             dp_format: str = "binary", gpu_target: str | None = None) -> None:
    if (isinstance(prewarm_sec, bool) or not isinstance(prewarm_sec, (int, float)) or
            isinstance(measure_sec, bool) or not isinstance(measure_sec, (int, float))):
        raise ValueError("prewarm_sec and measure_sec must be finite numbers > 0")
    try:
        prewarm_f = float(prewarm_sec)
        measure_f = float(measure_sec)
    except OverflowError as exc:
        raise ValueError("prewarm_sec and measure_sec must be finite numbers > 0") from exc
    if not math.isfinite(prewarm_f) or not math.isfinite(measure_f) or prewarm_f <= 0.0 or measure_f <= 0.0:
        raise ValueError("prewarm_sec and measure_sec must be finite numbers > 0")
    prewarm_sec = prewarm_f
    measure_sec = measure_f
    if dp_format not in ("binary", "jsonl"):
        raise ValueError("dp_format must be 'binary' or 'jsonl'")
    table = m.build_eccp131_table()
    k_steps = m.DEFAULT_STEPS_PER_CALL
    ext = "dpbin" if dp_format == "binary" else "jsonl"
    total_label = _format_window_label(prewarm_sec + measure_sec, upper=False)
    meas_label = _format_window_label(measure_sec, upper=True)

    with tempfile.TemporaryDirectory(prefix="eccp131_soak_") as tmpdir:
        ckpt_path = os.path.join(tmpdir, f"production_soak_dps.{ext}")
        slot_ckpt_path = os.path.join(tmpdir, "production_soak_slots.ckpt")
        p0, temp0, clk0, pst0 = sample_smi_once(gpu_target=gpu_target)
        t_init0 = time.perf_counter()
        with m.AsyncDpSink(table, w, checkpoint_path=ckpt_path,
                           track_collisions=False, checkpoint_format=dp_format) as sink:
            with m.EccP131CudaSolver(w=w, batch_per_thread=batch_per_thread,
                                     init_walks=True, dp_sink=sink) as s:
                init_dt = time.perf_counter() - t_init0
                print(f"=== ECCp-131 {total_label} Sustained 600 W Production Soak ===", flush=True)
                print(
                    f"Device: {s.device_name} | Mode: {'WarpSpec 15+1 M=3' if s.is_warpspec else 'General'} | "
                    f"w={w} ({dp_format}) | Grid: {s.num_threads}t x B={s.batch_per_thread} = {s.total_walks:,} distinct walks | "
                    f"Init: {init_dt:.2f}s | Pre-run: {p0:.1f}W, {temp0}C, {clk0}MHz ({pst0})",
                    flush=True,
                )
                # Start directly at phase 0 so split Fast/Snap + catch-up escapes + DP refills
                # keep 100% of active slots phase-locked at steps % (SNAP_MASK + 1) == 0.
                mon = SmiMonitor(interval_sec=2, gpu_target=gpu_target)
                try:
                    def run_phase(phase_name: str, total_sec: float) -> dict:
                        n_mins = max(1, int(round(total_sec / 60.0)))
                        min_sec = total_sec / n_mins
                        mon.drain()
                        phase_t0 = time.perf_counter()
                        phase_steps0 = s.steps_done
                        phase_esc0 = s.cycle_escapes
                        phase_expected = 0
                        phase_dps = 0
                        all_pwrs, all_temps, all_clks, min_rates = [], [], [], []

                        for m_idx in range(1, n_mins + 1):
                            m_t0 = time.perf_counter()
                            m_steps0 = s.steps_done
                            m_esc0 = s.cycle_escapes
                            m_exp = 0
                            m_dps = 0
                            target_end = phase_t0 + m_idx * min_sec

                            while True:
                                dps_batch = s.step(k_steps, auto_replace=True)
                                m_exp += s.total_walks * k_steps
                                m_dps += len(dps_batch)
                                if time.perf_counter() >= target_end:
                                    break

                            samples = mon.drain()
                            if not samples:
                                samples = [sample_smi_once(gpu_target=gpu_target)]
                            sink.flush()
                            m_dt = max(1e-9, time.perf_counter() - m_t0)
                            m_steps = s.steps_done - m_steps0
                            m_esc = s.cycle_escapes - m_esc0
                            rate_b = (m_steps / m_dt) / 1e9
                            equiv_b = rate_b * (2.0 ** 0.5)
                            act_pct = 100.0 * m_steps / max(1, m_exp)

                            pwrs = [x[0] for x in samples]
                            temps = [x[1] for x in samples]
                            clks = [x[2] for x in samples]
                            avg_pw = sum(pwrs) / len(pwrs)
                            avg_tp = sum(temps) / len(temps)
                            avg_ck = sum(clks) / len(clks)

                            phase_expected += m_exp
                            phase_dps += m_dps
                            all_pwrs.extend(pwrs)
                            all_temps.extend(temps)
                            all_clks.extend(clks)
                            min_rates.append(rate_b)

                            print(
                                f"[{phase_name} min {m_idx}/{n_mins}] "
                                f"{rate_b:6.3f} B raw/s ({equiv_b:6.3f} B equiv/s) | "
                                f"active={act_pct:.3f}% | DPs={m_dps:5d} (exp {m_steps / (1 << w):.1f}) | "
                                f"escapes={m_esc:,} | {avg_pw:6.2f} W | {avg_tp:4.1f} C | {avg_ck:6.1f} MHz",
                                flush=True,
                            )

                        sink.flush()
                        tot_dt = max(1e-9, time.perf_counter() - phase_t0)
                        tot_steps = s.steps_done - phase_steps0
                        tot_esc = s.cycle_escapes - phase_esc0
                        tot_rate_b = (tot_steps / tot_dt) / 1e9
                        tot_equiv_b = tot_rate_b * (2.0 ** 0.5)
                        tot_act = 100.0 * tot_steps / max(1, phase_expected)
                        return {
                            "dt": tot_dt,
                            "steps": tot_steps,
                            "rate_b": tot_rate_b,
                            "equiv_b": tot_equiv_b,
                            "min_rate_b": min(min_rates),
                            "max_rate_b": max(min_rates),
                            "act_pct": tot_act,
                            "dps": phase_dps,
                            "exp_dps": tot_steps / float(1 << w),
                            "escapes": tot_esc,
                            "avg_pwr": sum(all_pwrs) / len(all_pwrs),
                            "min_pwr": min(all_pwrs),
                            "max_pwr": max(all_pwrs),
                            "avg_temp": sum(all_temps) / len(all_temps),
                            "min_temp": min(all_temps),
                            "max_temp": max(all_temps),
                            "avg_clk": sum(all_clks) / len(all_clks),
                            "min_clk": min(all_clks),
                            "max_clk": max(all_clks),
                        }

                    pre = run_phase("PREWARM", prewarm_sec)
                    print(
                        f"--- Prewarm Summary ({pre['dt']:.1f}s): {pre['rate_b']:.3f} B raw/s "
                        f"({pre['equiv_b']:.3f} B equiv/s), {pre['avg_pwr']:.2f}W, "
                        f"{pre['min_temp']}..{pre['max_temp']}C, {pre['avg_clk']:.1f}MHz ---",
                        flush=True,
                    )
                    meas = run_phase("MEASURE", measure_sec)
                    sink.flush()
                    t_ck0 = time.perf_counter()
                    s.save_slot_checkpoint(slot_ckpt_path)
                    save_ms = (time.perf_counter() - t_ck0) * 1000.0
                    probe_ids = sorted({0, 1, min(31, s.total_walks - 1),
                                        min(479, s.total_walks - 1), min(480, s.total_walks - 1),
                                        s.total_walks // 2, s.total_walks - 1})
                    st_probes = {idx: s.get_walk_state(idx) for idx in probe_ids}
                    pre_steps = s.steps_done
                    pre_abandoned = s.abandoned
                    pre_esc = s.cycle_escapes
                    # Advance 1 GPU step (dirtying live GPU device buffers & counters, without emitting
                    # post-checkpoint DPs to sink) AND queue a host slot patch so load_slot_checkpoint
                    # verifies both pending-patch clearing and true H2D device buffer restoration.
                    s.dp_sink = None
                    try:
                        s.step(1, auto_replace=False)
                        s.set_slot_raw(probe_ids[0], m.ECCP131_P_POINT[0], m.ECCP131_P_POINT[1],
                                       seed_t=st_probes[probe_ids[0]]["t"] ^ 1, steps=0, active=0)
                        t_ld0 = time.perf_counter()
                        s.load_slot_checkpoint(slot_ckpt_path)
                        load_ms = (time.perf_counter() - t_ld0) * 1000.0
                    finally:
                        s.dp_sink = sink
                    if (s.steps_done, s.abandoned, s.cycle_escapes) != (pre_steps, pre_abandoned, pre_esc):
                        raise RuntimeError("Slot checkpoint round-trip counter mismatch")
                    for idx in probe_ids:
                        if s.get_walk_state(idx) != st_probes[idx]:
                            raise RuntimeError(f"Slot checkpoint round-trip mismatch on slot {idx}")
                    slot_ckpt_mb = os.path.getsize(slot_ckpt_path) / (1024.0 * 1024.0)
                    total_produced_dps = pre["dps"] + meas["dps"]
                finally:
                    mon.close()

        pre_dp_bytes = os.path.getsize(ckpt_path)
        # Reopen via AsyncDpSink to stream-verify every record & curve point on disk,
        # and verify post-recovery file size matches pre-recovery byte-for-byte (0 discarded tails).
        with m.AsyncDpSink(table, w, checkpoint_path=ckpt_path,
                           track_collisions=False, checkpoint_format=dp_format) as ver_sink:
            recovered_recs = ver_sink.recovered_records
        dp_file_bytes = os.path.getsize(ckpt_path)
        if dp_file_bytes != pre_dp_bytes:
            raise RuntimeError(
                f"DP checkpoint truncated during verification ({pre_dp_bytes} -> {dp_file_bytes} B)"
            )
        if dp_format == "binary":
            hdr_sz = m._DPBIN_HDR_STRUCT.size
            rec_sz = m._DPBIN_REC_STRUCT.size
            if dp_file_bytes < hdr_sz or (dp_file_bytes - hdr_sz) % rec_sz != 0:
                raise RuntimeError(f"Invalid binary DP checkpoint byte size: {dp_file_bytes}")
            valid_recs = (dp_file_bytes - hdr_sz) // rec_sz
        else:
            valid_recs = recovered_recs
        if valid_recs != recovered_recs or valid_recs != sink.processed or valid_recs != total_produced_dps:
            raise RuntimeError(
                f"DP record count mismatch: size_recs={valid_recs}, recovered={recovered_recs}, "
                f"processed={sink.processed}, produced={total_produced_dps}"
            )

        var_pct = (
            50.0 * (meas["max_rate_b"] - meas["min_rate_b"]) / meas["rate_b"]
            if meas["rate_b"] > 0.0 else 0.0
        )
        print(f"\n=== STEADY-STATE {meas_label} PRODUCTION SUMMARY ===", flush=True)
        print(
            f"Sustained raw rate  : {meas['rate_b']:.3f} B steps/s "
            f"(per-min range {meas['min_rate_b']:.3f}..{meas['max_rate_b']:.3f} B/s, +/-{var_pct:.2f}% half-range)",
            flush=True,
        )
        print(
            f"Sustained equiv rate: {meas['equiv_b']:.3f} B plain steps/s (sqrt(2) negation speedup)",
            flush=True,
        )
        print(
            f"Measured window     : {meas['dt']:.2f} s | Total raw steps: {meas['steps']:,}",
            flush=True,
        )
        print(
            f"Active slot duty    : {meas['act_pct']:.4f}% | Cycle escapes: {meas['escapes']:,}",
            flush=True,
        )
        print(
            f"Measured DPs (w={w:2d}) : {meas['dps']} (expected {meas['exp_dps']:.1f}) | "
            f"Total {dp_format} records verified on disk: {valid_recs} ({dp_file_bytes / (1024.0 * 1024.0):.2f} MiB)",
            flush=True,
        )
        print(
            f"Live slot ckpt      : {slot_ckpt_mb:.2f} MiB | save={save_ms:.1f} ms | validated load={load_ms:.1f} ms",
            flush=True,
        )
        print(
            f"Board power / clocks: avg {meas['avg_pwr']:.2f} W ({meas['min_pwr']:.1f}..{meas['max_pwr']:.1f} W) | "
            f"temp avg {meas['avg_temp']:.1f} C ({meas['min_temp']}..{meas['max_temp']} C) | "
            f"SM clock avg {meas['avg_clk']:.1f} MHz ({meas['min_clk']}..{meas['max_clk']} MHz)",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="10-minute sustained production soak harness for ECCp-131")
    ap.add_argument("--prewarm-seconds", type=float, default=300.0, help="Thermal pre-warm duration (default: 300s)")
    ap.add_argument("--seconds", type=float, default=300.0, help="Steady-state timed measurement duration (default: 300s)")
    ap.add_argument("--batch-per-thread", type=int, default=14, help="Walks per GPU walker thread (default: 14)")
    ap.add_argument("--w", type=int, default=m.DEFAULT_DP_WIDTH, help=f"Distinguished-point width (default: {m.DEFAULT_DP_WIDTH})")
    ap.add_argument("--dp-format", choices=("binary", "jsonl"), default="binary", help="DP sink checkpoint format (default: binary)")
    ap.add_argument("--smi-gpu", type=str, default=None, help="Explicit nvidia-smi -i target index or UUID (default: first CUDA_VISIBLE_DEVICES entry or 0)")
    args = ap.parse_args()
    run_soak(prewarm_sec=args.prewarm_seconds, measure_sec=args.seconds,
             batch_per_thread=args.batch_per_thread, w=args.w,
             dp_format=args.dp_format, gpu_target=args.smi_gpu)
