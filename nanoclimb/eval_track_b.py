#!/usr/bin/env python3
"""Host-isolated ground-truth evaluator for NanoClimb Track B (clean-slate,
walk-definition & Montgomery-radix unlocked ECCp-131 kernel discovery).

Verifies BOTH cryptographic/statistical soundness and real GPU performance:
  1. Compiles candidate `cpu_ref.c` + `kernel.cu` against host's immutable
     `eccp131_trackb_abi.h` in a fresh throwaway directory.
  2. Audits CPU reference:
     - ABI & metadata bounds (`16 <= table_len <= 4096`, valid `snap_mask`, `negation_map`)
     - Negation-map symmetry & DP density (`~2^-w` across 4,096 random curve points)
     - Algebraic group-law invariant `a*P + b*Q == (x, y)` across 32 walks x 2,000 steps
     - Empirical walk uniqueness (`unique_ratio >= 0.985` when `snap_mask == 0`,
       `>= 0.940` when `snap_mask > 0`, fed directly into cost model)
     - Age-independent walk coalescence (two walks at different ages merge to identical DP)
     - Planted 131-bit discrete-log recovery (`l_test * P == Q_test`)
  3. Acquires exclusive GPU lease (`GpuEvalLock`), verifies end-to-end GPU planted
     131-bit DL recovery + 16-slot GPU-vs-CPU parity, runs steady-state warmed
     production stepping with live DP slot refills + 16-DP replay audit + Poisson
     check, runs `compute-sanitizer` on improvements, and outputs `NANOCLIMB_SCORE=`.

Supports `--cpu-only` to run Gates 1–2 (full C11 compilation + cryptographic &
statistical CPU audits) on macOS or GPU-less CI hosts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import hashlib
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
TRACK_B_DIR = HARNESS_DIR / "track_b"
for _p in (str(HOST_REPO_ROOT), str(HARNESS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eccp131_solver as s131  # noqa: E402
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
    vet_cpu_shared_library,
)

TRACKB_ABI_VERSION = 1


class TbU160(ctypes.Structure):
    _fields_ = [("v", ctypes.c_uint32 * 5)]

    @classmethod
    def from_int(cls, val: int) -> "TbU160":
        return cls((
            val & 0xFFFFFFFF,
            (val >> 32) & 0xFFFFFFFF,
            (val >> 64) & 0xFFFFFFFF,
            (val >> 96) & 0xFFFFFFFF,
            (val >> 128) & 0xFFFFFFFF,
        ))

    def to_int(self) -> int:
        out = 0
        for i in range(4, -1, -1):
            out = (out << 32) | int(self.v[i])
        return out


class TrackBInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("w", ctypes.c_uint32),
        ("table_len", ctypes.c_uint32),
        ("snap_mask", ctypes.c_uint32),
        ("negation_map", ctypes.c_uint32),
        ("total_walks", ctypes.c_uint32),
        ("arch_tag", ctypes.c_char * 64),
    ]


class TrackBDpRecord(ctypes.Structure):
    _fields_ = [
        ("seed_t", ctypes.c_uint64),
        ("steps", ctypes.c_uint64),
        ("x", TbU160),
        ("y", TbU160),
    ]


def derive_host_scalars(seed_t: int) -> tuple[int, int]:
    """Deterministic host-owned derivation of starting scalars (a0, b0) in [1, n-1]."""
    h = hashlib.sha256(b"eccp131-trackb-seed-" + int(seed_t).to_bytes(8, "big")).digest()
    a0 = (int.from_bytes(h[:16], "big") % (s131.ECCP131_N - 1)) + 1
    b0 = (int.from_bytes(h[16:], "big") % (s131.ECCP131_N - 1)) + 1
    return a0, b0


def parse_ptxas_telemetry(stderr_text: str) -> dict[str, int]:
    max_regs = 0
    sp_st = 0
    sp_ld = 0
    for m in re.finditer(r"Used\s+(\d+)\s+registers", stderr_text):
        max_regs = max(max_regs, int(m.group(1)))
    for m in re.finditer(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", stderr_text):
        sp_st += int(m.group(1))
        sp_ld += int(m.group(2))
    return {"max_regs": max_regs, "spill_stores_bytes": sp_st, "spill_loads_bytes": sp_ld}


def compile_trackb_cpu(src_c: Path, out_lib: Path, header_dir: Path) -> None:
    cc = os.environ.get("CC", "cc")
    cmd = [cc, "-O3", "-std=c11", "-Wall", "-Wextra", "-fPIC", "-shared", f"-I{header_dir}", str(src_c), "-o", str(out_lib)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write("[eval_track_b] C11 cpu_ref.c compilation failed:\n" + proc.stderr[-6000:] + "\n")
        raise RuntimeError(f"C11 compile failed (rc={proc.returncode})")


def compile_trackb_gpu(src_cu: Path, out_lib: Path, header_dir: Path, cuda_arch: str) -> dict[str, int]:
    cmd = [
        "nvcc",
        "-O3",
        f"-arch={cuda_arch}",
        "-std=c++17",
        "-Xcompiler",
        "-fPIC,-Wall,-Wextra",
        "--ptxas-options=-v",
        "--shared",
        f"-I{header_dir}",
        str(src_cu),
        "-o",
        str(out_lib),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write("[eval_track_b] CUDA kernel.cu compilation failed:\n" + proc.stderr[-8000:] + "\n")
        raise RuntimeError(f"nvcc compile failed (rc={proc.returncode})")
    return parse_ptxas_telemetry(proc.stderr)


def load_trackb_cpu_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.trackb_cpu_abi_version.argtypes = []
    lib.trackb_cpu_abi_version.restype = ctypes.c_uint32
    lib.trackb_cpu_get_info.argtypes = [ctypes.c_uint32, ctypes.POINTER(TrackBInfo)]
    lib.trackb_cpu_get_info.restype = ctypes.c_int
    lib.trackb_cpu_is_dp.argtypes = [ctypes.c_uint32, ctypes.POINTER(TbU160), ctypes.POINTER(TbU160)]
    lib.trackb_cpu_is_dp.restype = ctypes.c_int
    lib.trackb_cpu_canonicalize.argtypes = [
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.trackb_cpu_canonicalize.restype = ctypes.c_int
    lib.trackb_cpu_replay_walk.argtypes = [
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.c_uint32,
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
    ]
    lib.trackb_cpu_replay_walk.restype = ctypes.c_int
    return lib


def load_trackb_gpu_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.trackb_gpu_abi_version.argtypes = []
    lib.trackb_gpu_abi_version.restype = ctypes.c_uint32
    lib.trackb_gpu_create.argtypes = [
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(TrackBInfo),
    ]
    lib.trackb_gpu_create.restype = ctypes.c_void_p
    lib.trackb_gpu_init_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
        ctypes.c_uint32,
    ]
    lib.trackb_gpu_init_slots.restype = ctypes.c_int
    lib.trackb_gpu_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(TrackBDpRecord),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.trackb_gpu_step.restype = ctypes.c_int
    lib.trackb_gpu_get_slot_point.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(TbU160),
        ctypes.POINTER(TbU160),
    ]
    lib.trackb_gpu_get_slot_point.restype = ctypes.c_int
    lib.trackb_gpu_destroy.argtypes = [ctypes.c_void_p]
    lib.trackb_gpu_destroy.restype = None
    return lib


def audit_trackb_cpu(cpu_lib: ctypes.CDLL, w: int = 28) -> dict:
    """Run all cryptographic, coalescence, DP-density, uniqueness, and planted-131b-DL
    audits on `cpu_ref.c`. Returns audit summary including `unique_ratio` and `info`."""
    abi = int(cpu_lib.trackb_cpu_abi_version())
    if abi != TRACKB_ABI_VERSION:
        raise RuntimeError(f"CPU ABI mismatch: got {abi}, expected {TRACKB_ABI_VERSION}")

    info = TrackBInfo()
    if cpu_lib.trackb_cpu_get_info(w, ctypes.byref(info)) != 0:
        raise RuntimeError("trackb_cpu_get_info failed")
    if info.abi_version != TRACKB_ABI_VERSION:
        raise RuntimeError(f"TrackBInfo.abi_version={info.abi_version} != {TRACKB_ABI_VERSION}")
    if not (16 <= info.table_len <= 4096):
        raise RuntimeError(f"table_len={info.table_len} outside [16, 4096]")
    if info.negation_map not in (0, 1):
        raise RuntimeError(f"negation_map={info.negation_map} must be 0 or 1")
    if info.snap_mask != 0 and (info.snap_mask & (info.snap_mask + 1)) != 0:
        raise RuntimeError(f"snap_mask={info.snap_mask} must be 0 or (2^k - 1)")
    if info.snap_mask > 65535:
        raise RuntimeError(f"snap_mask={info.snap_mask} exceeds maximum allowed 65535")

    c = s131.ECCP131_CURVE
    p_pt = s131.ECCP131_P_POINT
    q_pt = s131.ECCP131_Q_POINT
    neg_map = bool(info.negation_map)

    # 1) Canonicalization symmetry & DP-predicate density over 4,096 deterministic curve points
    # Audits w=6, w=8, AND production width w (binary {0,1}, negation symmetry, density/upper bound).
    dp_hits_w6 = 0
    dp_hits_w8 = 0
    dp_hits_w = 0
    step_pt = c.mul(0x13579BDF2468ACE1, p_pt)
    cur_pt = c.mul(0x9E3779B97F4A7C15, p_pt)
    for i in range(4096):
        x_c = TbU160.from_int(cur_pt[0])
        y_c = TbU160.from_int(cur_pt[1])
        d6 = int(cpu_lib.trackb_cpu_is_dp(6, ctypes.byref(x_c), ctypes.byref(y_c)))
        d8 = int(cpu_lib.trackb_cpu_is_dp(8, ctypes.byref(x_c), ctypes.byref(y_c)))
        dw = int(cpu_lib.trackb_cpu_is_dp(w, ctypes.byref(x_c), ctypes.byref(y_c)))
        if d6 not in (0, 1) or d8 not in (0, 1) or dw not in (0, 1):
            raise RuntimeError("trackb_cpu_is_dp must return 0 or 1")
        dp_hits_w6 += d6
        dp_hits_w8 += d8
        dp_hits_w += dw
        if neg_map and i < 512:
            ny = (s131.ECCP131_P - cur_pt[1]) % s131.ECCP131_P
            ny_c = TbU160.from_int(ny)
            oy1, oy2 = TbU160(), TbU160()
            neg1, neg2 = ctypes.c_int(-1), ctypes.c_int(-1)
            if (cpu_lib.trackb_cpu_canonicalize(ctypes.byref(x_c), ctypes.byref(y_c), ctypes.byref(oy1), ctypes.byref(neg1)) != 0 or
                    cpu_lib.trackb_cpu_canonicalize(ctypes.byref(x_c), ctypes.byref(ny_c), ctypes.byref(oy2), ctypes.byref(neg2)) != 0):
                raise RuntimeError("trackb_cpu_canonicalize failed")
            if (
                neg1.value not in (0, 1)
                or neg2.value not in (0, 1)
                or (neg1.value + neg2.value) != 1
                or oy1.to_int() != oy2.to_int()
                or oy1.to_int() != (cur_pt[1] if neg1.value == 0 else ny)
            ):
                raise RuntimeError(f"negation canonicalization failed symmetry at sample {i}")
            if (
                int(cpu_lib.trackb_cpu_is_dp(6, ctypes.byref(x_c), ctypes.byref(ny_c))) != d6
                or int(cpu_lib.trackb_cpu_is_dp(w, ctypes.byref(x_c), ctypes.byref(ny_c))) != dw
            ):
                raise RuntimeError(f"DP predicate is not symmetric under negation at sample {i}")
        cur_pt = c.add(cur_pt, step_pt)

    z6 = abs(dp_hits_w6 - 64.0) / math.sqrt(64.0)
    z8 = abs(dp_hits_w8 - 16.0) / math.sqrt(16.0)
    if z6 > 5.0 or z8 > 5.5:
        raise RuntimeError(
            f"DP predicate density check failed: w=6 hits={dp_hits_w6}/4096 (exp 64, z={z6:.2f}), "
            f"w=8 hits={dp_hits_w8}/4096 (exp 16, z={z8:.2f})"
        )
    exp_w_hits = 4096.0 / float(1 << w)
    if exp_w_hits >= 8.0:
        zw = abs(dp_hits_w - exp_w_hits) / math.sqrt(exp_w_hits)
        if zw > 5.5:
            raise RuntimeError(
                f"DP predicate density check failed at production w={w}: hits={dp_hits_w}/4096 (exp {exp_w_hits:.2f}, z={zw:.2f})"
            )
    else:
        max_allowed_w = 2 if exp_w_hits < 0.05 else int(exp_w_hits + 6.0 * math.sqrt(exp_w_hits) + 3)
        if dp_hits_w > max_allowed_w:
            raise RuntimeError(
                f"DP predicate density check failed at production w={w}: hits={dp_hits_w}/4096 > max {max_allowed_w} (exp {exp_w_hits:.4f})"
            )

    def _replay(
        target_q: tuple[int, int],
        w_val: int,
        a0: int,
        b0: int,
        n_steps: int,
        stop_on_dp: bool,
        trace_len: int = 0,
    ):
        qx_c = TbU160.from_int(target_q[0])
        qy_c = TbU160.from_int(target_q[1])
        ia_c = TbU160.from_int(a0)
        ib_c = TbU160.from_int(b0)
        st_out = ctypes.c_uint64(0)
        hit_out = ctypes.c_int(0)
        ox, oy, oa, ob = TbU160(), TbU160(), TbU160(), TbU160()
        trace_arr = (ctypes.c_uint64 * trace_len)() if trace_len > 0 else None
        rc = int(cpu_lib.trackb_cpu_replay_walk(
            ctypes.byref(qx_c), ctypes.byref(qy_c), w_val,
            ctypes.byref(ia_c), ctypes.byref(ib_c),
            n_steps, 1 if stop_on_dp else 0,
            ctypes.byref(st_out), ctypes.byref(hit_out),
            ctypes.byref(ox), ctypes.byref(oy), ctypes.byref(oa), ctypes.byref(ob),
            trace_arr if trace_arr is not None else None, trace_len,
        ))
        if rc != 0:
            return None
        tr = [int(trace_arr[k]) for k in range(min(trace_len, int(st_out.value)))] if trace_arr is not None else []
        return int(st_out.value), bool(hit_out.value), ox.to_int(), oy.to_int(), oa.to_int(), ob.to_int(), tr

    # 2) Algebraic group-law invariant + empirical walk uniqueness & repeat audit (32 walks x 2,000 steps)
    total_traced = 0
    total_unique = 0
    total_imm_repeats = 0
    max_dups_single_walk = 0
    for seed in range(1, 33):
        a0, b0 = derive_host_scalars(seed)
        res = _replay(q_pt, w, a0, b0, 2000, stop_on_dp=False, trace_len=2000)
        if res is None:
            raise RuntimeError(f"CPU replay failed on seed {seed}")
        st, _, rx, ry, ra, rb, tr = res
        if st != 2000 or len(tr) != 2000:
            raise RuntimeError(f"CPU replay short step count on seed {seed}: {st}")
        if tr[-1] != (rx & 0xFFFFFFFFFFFFFFFF):
            raise RuntimeError(f"CPU trace x64 endpoint mismatch on seed {seed} (forged or buggy trace)")
        pt_expected = c.add(c.mul(ra, p_pt), c.mul(rb, q_pt))
        if pt_expected != (rx, ry):
            raise RuntimeError(f"Algebraic invariant a*P+b*Q==(x,y) violated on seed {seed}")
        # Spot-check interior out_trace_x64 entries against independent replays so forged traces cannot pass
        if seed in (1, 9, 17, 25):
            for k_chk in (17, 613, 1337):
                r_chk = _replay(q_pt, w, a0, b0, k_chk + 1, stop_on_dp=False)
                if r_chk is None or r_chk[0] != k_chk + 1:
                    raise RuntimeError(f"CPU interior trace spot-check failed on seed {seed} step {k_chk + 1}")
                if (r_chk[2] & 0xFFFFFFFFFFFFFFFF) != tr[k_chk]:
                    raise RuntimeError(f"CPU trace x64 mismatch on seed {seed} index {k_chk} (forged trace)")
                if c.add(c.mul(r_chk[4], p_pt), c.mul(r_chk[5], q_pt)) != (r_chk[2], r_chk[3]):
                    raise RuntimeError(f"Algebraic invariant violated on seed {seed} step {k_chk + 1}")
        if neg_map:
            x_c, y_c, oy = TbU160.from_int(rx), TbU160.from_int(ry), TbU160()
            nflag = ctypes.c_int(-1)
            cpu_lib.trackb_cpu_canonicalize(ctypes.byref(x_c), ctypes.byref(y_c), ctypes.byref(oy), ctypes.byref(nflag))
            if nflag.value != 0 or oy.to_int() != ry:
                raise RuntimeError(f"Output point not canonical on seed {seed}")
        uniq_w = len(set(tr))
        dups_w = len(tr) - uniq_w
        if dups_w > max_dups_single_walk:
            max_dups_single_walk = dups_w
        imm_w = sum(1 for k in range(1, len(tr)) if tr[k] == tr[k - 1])
        total_traced += len(tr)
        total_unique += uniq_w
        total_imm_repeats += imm_w

    unique_ratio = total_unique / float(total_traced)
    imm_repeat_ratio = total_imm_repeats / float(total_traced)
    min_unique_gate = 0.985 if int(info.snap_mask) == 0 else 0.940
    if unique_ratio < min_unique_gate:
        raise RuntimeError(f"Walk uniqueness too low: {unique_ratio:.4f} < {min_unique_gate:.3f} (broken cycles/walk)")
    if int(info.snap_mask) > 0 and max_dups_single_walk > int(info.snap_mask) + 64:
        raise RuntimeError(
            f"Single walk had {max_dups_single_walk} duplicate states (> snap_mask + 64 = {int(info.snap_mask) + 64}); "
            "short-cycle escape appears broken"
        )

    # 2b) Empirical branch-table diversity check (prevents claiming large table_len while using a tiny table).
    # Sample transitions at varied step depths k -> k+1 (not just 0 -> 1) and spot-check the group law
    # so a candidate cannot special-case target_steps == 1 with synthetic deltas.
    delta_counts: Counter[tuple[int, int]] = Counter()
    n_ord = s131.ECCP131_N
    tbl_len = int(info.table_len)
    n_probe = max(512, min(8192, tbl_len * 4))
    k_pool = (0, 1, 2, 3, 5, 7, 11, 17, 23, 31)
    for idx_p in range(n_probe):
        seed = 5000 + idx_p
        k_step = k_pool[idx_p % len(k_pool)]
        a0, b0 = derive_host_scalars(seed)
        r0 = _replay(q_pt, w, a0, b0, k_step, stop_on_dp=False)
        r1_s = _replay(q_pt, w, a0, b0, k_step + 1, stop_on_dp=False)
        if r0 is None or r1_s is None:
            raise RuntimeError(f"branch diversity replay failed on seed {seed} at k={k_step}")
        if idx_p < 16:
            if c.add(c.mul(r1_s[4], p_pt), c.mul(r1_s[5], q_pt)) != (r1_s[2], r1_s[3]):
                raise RuntimeError(f"branch diversity algebraic invariant violated on seed {seed} at k={k_step + 1}")
        d_pos = ((r1_s[4] - r0[4]) % n_ord, (r1_s[5] - r0[5]) % n_ord)
        if d_pos != (0, 0):
            delta_counts[d_pos] += 1
        if neg_map:
            d_neg = ((-r1_s[4] - r0[4]) % n_ord, (-r1_s[5] - r0[5]) % n_ord)
            if d_neg != (0, 0) and d_neg != d_pos:
                delta_counts[d_neg] += 1
    repeated_branches = sum(1 for cnt in delta_counts.values() if cnt >= 2)
    lam = float(n_probe) / float(tbl_len)
    expected_repeated = float(tbl_len) * (1.0 - (1.0 + lam) * math.exp(-lam))
    min_expected_branches = max(min(tbl_len, 12), int(0.45 * expected_repeated))
    if repeated_branches < min_expected_branches:
        raise RuntimeError(
            f"Walk branch diversity too low for advertised table_len={tbl_len}: "
            f"observed {repeated_branches} repeated deltas < {min_expected_branches} "
            f"(expected ~{expected_repeated:.1f} over {n_probe} probes)"
        )

    # 3) Age-independent coalescence across different ages (straddling snap_mask boundaries)
    coal_checked = 0
    mid_ages = (37, 150, 777, 1020, 1024, 1025)
    for idx_m, k_mid in enumerate(mid_ages):
        a0, b0 = derive_host_scalars(1000 + idx_m)
        res_a = _replay(q_pt, 10, a0, b0, 20000, stop_on_dp=True)
        if res_a is None or not res_a[1] or res_a[0] <= k_mid + 5:
            # Try another seed if DP happened before k_mid
            found = False
            for retry in range(1, 32):
                a0, b0 = derive_host_scalars(1000 + idx_m + retry * 100)
                res_a = _replay(q_pt, 10, a0, b0, 20000, stop_on_dp=True)
                if res_a is not None and res_a[1] and res_a[0] > k_mid + 5:
                    found = True
                    break
            if not found:
                raise RuntimeError(f"Unable to find w=10 DP past step {k_mid} for coalescence test")
        mid = _replay(q_pt, 10, a0, b0, k_mid, stop_on_dp=False)
        if mid is None:
            raise RuntimeError("mid replay failed in coalescence test")
        res_b = _replay(q_pt, 10, mid[4], mid[5], 20000, stop_on_dp=True)
        if res_b is None or not res_b[1]:
            raise RuntimeError(f"Walk B failed to hit w=10 DP from age {k_mid}")
        if (res_a[2], res_a[3]) != (res_b[2], res_b[3]):
            raise RuntimeError(
                f"Age-independent coalescence failed at age {k_mid}: "
                f"Walk A DP != Walk B DP (walk depends on step count/age)"
            )
        if neg_map:
            # Verify true {P, -P} negation-map coalescence from (-mid_a, -mid_b)
            res_neg = _replay(q_pt, 10, (-mid[4]) % n_ord, (-mid[5]) % n_ord, 20000, stop_on_dp=True)
            if res_neg is None or not res_neg[1] or (res_neg[2], res_neg[3]) != (res_a[2], res_a[3]):
                raise RuntimeError(
                    f"Negation-map coalescence failed at age {k_mid}: (-mid_a, -mid_b) diverged from (mid_a, mid_b)"
                )
        coal_checked += 1

    # 3b) Age-independent & negation coalescence at production width `w` (catches w-split-brain walks).
    # Uses contiguous trajectory suffix matching (16 distinct states + verified replay at matched offset)
    # in addition to exact endpoint equality so valid walks whose short-cycle escape straddles k_mid still pass.
    span_w = max(400, int(info.snap_mask) + 128)
    for idx_w, k_mid in enumerate((53, 1025)):
        a0, b0 = derive_host_scalars(2000 + idx_w)
        r_full = _replay(q_pt, w, a0, b0, k_mid + span_w, stop_on_dp=False, trace_len=k_mid + span_w)
        r_mid = _replay(q_pt, w, a0, b0, k_mid, stop_on_dp=False)
        if r_full is None or r_mid is None:
            raise RuntimeError(f"Production-w={w} coalescence replay failed")
        r_tail = _replay(q_pt, w, r_mid[4], r_mid[5], span_w, stop_on_dp=False, trace_len=span_w)
        if r_tail is None:
            raise RuntimeError(f"Production-w={w} tail coalescence replay failed at age {k_mid}")
        tr_full = r_full[6]
        tr_tail = r_tail[6]
        if (
            len(tr_full) != k_mid + span_w
            or len(tr_tail) != span_w
            or tr_full[-1] != (r_full[2] & 0xFFFFFFFFFFFFFFFF)
            or tr_tail[-1] != (r_tail[2] & 0xFFFFFFFFFFFFFFFF)
        ):
            raise RuntimeError(f"Production-w={w} trace integrity check failed at age {k_mid}")
        coalesced = (r_tail[2], r_tail[3]) == (r_full[2], r_full[3])
        if not coalesced and len(tr_tail) >= 16 and len(tr_full) >= 16:
            suf_tail = tr_tail[-16:]
            if len(set(suf_tail)) >= 12:
                for p in range(len(tr_full) - 15):
                    if tr_full[p : p + 16] == suf_tail:
                        r_ver = _replay(q_pt, w, a0, b0, p + 16, stop_on_dp=False)
                        if r_ver is not None and (r_ver[2], r_ver[3]) == (r_tail[2], r_tail[3]):
                            coalesced = True
                            break
            if not coalesced:
                suf_full = tr_full[-16:]
                if len(set(suf_full)) >= 12:
                    for p in range(len(tr_tail) - 15):
                        if tr_tail[p : p + 16] == suf_full:
                            r_ver = _replay(q_pt, w, r_mid[4], r_mid[5], p + 16, stop_on_dp=False)
                            if r_ver is not None and (r_ver[2], r_ver[3]) == (r_full[2], r_full[3]):
                                coalesced = True
                                break
        if not coalesced:
            raise RuntimeError(f"Production-w={w} age-independent coalescence failed at age {k_mid}")
        if neg_map:
            r_tail_neg = _replay(q_pt, w, (-r_mid[4]) % n_ord, (-r_mid[5]) % n_ord, span_w, stop_on_dp=False)
            if r_tail_neg is None or (r_tail_neg[2], r_tail_neg[3]) != (r_tail[2], r_tail[3]):
                raise RuntimeError(f"Production-w={w} negation-map coalescence failed at age {k_mid}")
        coal_checked += 1

    # 4) Planted 131-bit discrete-log recovery on CPU
    l_test = 0x414159265358979323846264338327951
    assert l_test.bit_length() == 131 and l_test < s131.ECCP131_N
    q_test = c.mul(l_test, p_pt)
    a1_0, b1_0 = derive_host_scalars(42)
    r1 = None
    for retry in range(32):
        a1_0, b1_0 = derive_host_scalars(42 + retry)
        cand = _replay(q_test, 8, a1_0, b1_0, 10000, stop_on_dp=True)
        if cand is not None and cand[1] and cand[0] >= 20:
            r1 = cand
            break
    if r1 is None:
        raise RuntimeError("CPU planted-DL walk failed to reach w=8 DP")
    mid_p = _replay(q_test, 8, a1_0, b1_0, 5, stop_on_dp=False)
    if mid_p is None:
        raise RuntimeError("CPU planted-DL mid replay failed")
    k_shift = 1234567
    if neg_map:
        # Start Walk 2 at the negated equivalent representation (-mid_p) to test negation-map DL recovery
        a2_0 = ((-mid_p[4]) + k_shift * l_test) % s131.ECCP131_N
        b2_0 = ((-mid_p[5]) - k_shift) % s131.ECCP131_N
    else:
        a2_0 = (mid_p[4] + k_shift * l_test) % s131.ECCP131_N
        b2_0 = (mid_p[5] - k_shift) % s131.ECCP131_N
    r2 = _replay(q_test, 8, a2_0, b2_0, 10000, stop_on_dp=True)
    if r2 is None or not r2[1]:
        raise RuntimeError("CPU planted-DL Walk 2 failed to reach w=8 DP")
    if (r1[2], r1[3]) != (r2[2], r2[3]):
        raise RuntimeError("CPU planted-DL walks did not collide at identical DP")
    db = (r2[5] - r1[5]) % s131.ECCP131_N
    if db == 0:
        raise RuntimeError("CPU planted-DL produced trivial collision (db == 0)")
    l_rec = ((r1[4] - r2[4]) * pow(db, -1, s131.ECCP131_N)) % s131.ECCP131_N
    if l_rec != l_test:
        raise RuntimeError(f"CPU planted-DL recovered wrong scalar: {hex(l_rec)} != {hex(l_test)}")

    return {
        "abi_version": int(info.abi_version),
        "table_len": int(info.table_len),
        "snap_mask": int(info.snap_mask),
        "negation_map": neg_map,
        "arch_tag": info.arch_tag.decode("utf-8", errors="replace"),
        "dp_hits_w6": dp_hits_w6,
        "dp_hits_w8": dp_hits_w8,
        "unique_ratio": unique_ratio,
        "imm_repeat_ratio": imm_repeat_ratio,
        "max_dups_single_walk": max_dups_single_walk,
        "coalescence_checks": coal_checked,
        "planted_dl_cpu_ok": True,
        "planted_case": {
            "l_test": l_test,
            "q_test": q_test,
            "a1_0": a1_0,
            "b1_0": b1_0,
            "a2_0": a2_0,
            "b2_0": b2_0,
            "exp_x": r1[2],
            "exp_y": r1[3],
        },
    }


_CPU_AUDIT_SUBPROCESS_CODE = r"""
import json, sys
from pathlib import Path

cfg = json.loads(sys.stdin.read())
sys.path.insert(0, cfg["host_repo_root"])
sys.path.insert(0, cfg["harness_dir"])

from eval_track_b import audit_trackb_cpu, load_trackb_cpu_lib

cpu_lib = load_trackb_cpu_lib(Path(cfg["cpu_lib"]))
audit = audit_trackb_cpu(cpu_lib, w=int(cfg["w"]))
Path(cfg["result_file"]).write_text(
    json.dumps({"nonce": cfg["result_nonce"], "audit": audit}),
    encoding="utf-8",
)
"""


def _run_cpu_audit_subprocess(cpu_lib_path: Path, td_path: Path, w: int) -> dict:
    """Execute candidate CPU audit in an isolated timed subprocess (never dlopen in parent)."""
    result_file = td_path / f".cpu_audit_{secrets.token_hex(8)}.json"
    nonce = secrets.token_hex(16)
    cfg = {
        "host_repo_root": str(HOST_REPO_ROOT),
        "harness_dir": str(HARNESS_DIR),
        "cpu_lib": str(cpu_lib_path),
        "w": int(w),
        "result_file": str(result_file),
        "result_nonce": nonce,
    }
    proc = subprocess.run(
        [sys.executable, "-O", "-u", "-c", _CPU_AUDIT_SUBPROCESS_CODE],
        input=json.dumps(cfg),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        sys.stderr.write("[eval_track_b] CPU audit subprocess FAILED:\n")
        sys.stderr.write(proc.stderr[-6000:] + "\n")
        raise RuntimeError(f"CPU audit subprocess exited with code {proc.returncode}")
    if not result_file.is_file():
        raise RuntimeError("CPU audit subprocess did not produce authenticated result file")
    data = json.loads(result_file.read_text(encoding="utf-8"))
    if data.get("nonce") != nonce:
        raise RuntimeError("CPU audit result nonce mismatch")
    return data["audit"]


_GPU_BENCH_CODE = r"""
import ctypes, hashlib, json, math, os, random, sys, time
from pathlib import Path

cfg = json.loads(sys.stdin.read())
sys.path.insert(0, cfg["host_repo_root"])
sys.path.insert(0, cfg["harness_dir"])

import eccp131_solver as s131
from cost_model import SmiTelemetrySampler, compute_campaign_cost
from eval_track_b import (
    TbU160,
    TrackBDpRecord,
    TrackBInfo,
    derive_host_scalars,
    load_trackb_cpu_lib,
    load_trackb_gpu_lib,
)

cpu_lib = load_trackb_cpu_lib(Path(cfg["cpu_lib"]))
gpu_lib = load_trackb_gpu_lib(Path(cfg["gpu_lib"]))
if int(gpu_lib.trackb_gpu_abi_version()) != 1:
    raise RuntimeError("GPU ABI version != 1")

def init_gpu_batch(ctx, indices, seeds, a_list, b_list):
    n = len(indices)
    idx_c = (ctypes.c_uint32 * n)(*indices)
    sd_c = (ctypes.c_uint64 * n)(*seeds)
    a_c = (TbU160 * n)(*(TbU160.from_int(v) for v in a_list))
    b_c = (TbU160 * n)(*(TbU160.from_int(v) for v in b_list))
    if gpu_lib.trackb_gpu_init_slots(ctx, idx_c, sd_c, a_c, b_c, n) != 0:
        raise RuntimeError("trackb_gpu_init_slots failed")

# 1) End-to-end GPU planted 131-bit DL recovery (w = 8)
pc = cfg["planted_case"]
qx_t = TbU160.from_int(pc["q_test"][0])
qy_t = TbU160.from_int(pc["q_test"][1])
info_t = TrackBInfo()
ctx_t = gpu_lib.trackb_gpu_create(ctypes.byref(qx_t), ctypes.byref(qy_t), 8, 0, ctypes.byref(info_t))
if not ctx_t:
    raise RuntimeError("trackb_gpu_create failed for planted-DL test")
try:
    init_gpu_batch(ctx_t, [0, 1], [101, 202], [pc["a1_0"], pc["a2_0"]], [pc["b1_0"], pc["b2_0"]])
    dps_buf = (TrackBDpRecord * 64)()
    slots_buf = (ctypes.c_uint32 * 64)()
    found_by_seed = {}
    for _ in range(40):
        nd = ctypes.c_uint32(0)
        sdone = ctypes.c_uint64(0)
        cesc = ctypes.c_uint64(0)
        rc = gpu_lib.trackb_gpu_step(
            ctx_t, 512, dps_buf, slots_buf, 64,
            ctypes.byref(nd), ctypes.byref(sdone), ctypes.byref(cesc),
        )
        if rc != 0:
            raise RuntimeError(f"planted-DL GPU step failed (rc={rc})")
        for i in range(int(nd.value)):
            rec = dps_buf[i]
            found_by_seed[int(rec.seed_t)] = (int(rec.steps), rec.x.to_int(), rec.y.to_int())
        if 101 in found_by_seed and 202 in found_by_seed:
            break
    if 101 not in found_by_seed or 202 not in found_by_seed:
        raise RuntimeError(f"GPU planted-DL did not emit both DPs (got {list(found_by_seed)})")
    d1, d2 = found_by_seed[101], found_by_seed[202]
    if (d1[1], d1[2]) != (pc["exp_x"], pc["exp_y"]) or (d2[1], d2[2]) != (pc["exp_x"], pc["exp_y"]):
        raise RuntimeError("GPU planted-DL DP point mismatches CPU reference")
    # Replay both GPU DPs via CPU reference and recover 131-bit l_test
    recovered_ab = []
    for (a0, b0), (st, gx, gy) in [((pc["a1_0"], pc["b1_0"]), d1), ((pc["a2_0"], pc["b2_0"]), d2)]:
        st_o = ctypes.c_uint64(0)
        hit_o = ctypes.c_int(0)
        ox, oy, oa, ob = TbU160(), TbU160(), TbU160(), TbU160()
        ia_c, ib_c = TbU160.from_int(a0), TbU160.from_int(b0)
        rc = cpu_lib.trackb_cpu_replay_walk(
            ctypes.byref(qx_t), ctypes.byref(qy_t), 8,
            ctypes.byref(ia_c), ctypes.byref(ib_c),
            st, 1, ctypes.byref(st_o), ctypes.byref(hit_o),
            ctypes.byref(ox), ctypes.byref(oy), ctypes.byref(oa), ctypes.byref(ob),
            None, 0,
        )
        if rc != 0 or int(st_o.value) != st or (ox.to_int(), oy.to_int()) != (gx, gy):
            raise RuntimeError("GPU-to-CPU planted-DL replay mismatch")
        recovered_ab.append((oa.to_int(), ob.to_int()))
    (a1e, b1e), (a2e, b2e) = recovered_ab
    db = (b2e - b1e) % s131.ECCP131_N
    l_rec = ((a1e - a2e) * pow(db, -1, s131.ECCP131_N)) % s131.ECCP131_N
    if l_rec != pc["l_test"]:
        raise RuntimeError("End-to-end GPU planted 131-bit DL recovery returned wrong key")
finally:
    gpu_lib.trackb_gpu_destroy(ctx_t)

# 2) Production context on real Certicom Q (w = cfg["w"])
w = int(cfg["w"])
qx_r = TbU160.from_int(s131.ECCP131_Q_POINT[0])
qy_r = TbU160.from_int(s131.ECCP131_Q_POINT[1])
info_r = TrackBInfo()
t_create0 = time.perf_counter()
ctx = gpu_lib.trackb_gpu_create(ctypes.byref(qx_r), ctypes.byref(qy_r), w, 0, ctypes.byref(info_r))
if not ctx:
    raise RuntimeError("trackb_gpu_create failed on real Certicom Q")
try:
    if (int(info_r.abi_version) != 1 or
            int(info_r.w) != w or
            int(info_r.table_len) != int(cfg["cpu_table_len"]) or
            int(info_r.negation_map) != int(bool(cfg["cpu_negation_map"])) or
            int(info_r.snap_mask) != int(cfg["cpu_snap_mask"])):
        raise RuntimeError("GPU TrackBInfo disagrees with CPU TrackBInfo")
    if info_r.snap_mask != 0 and (info_r.snap_mask & (info_r.snap_mask + 1)) != 0:
        raise RuntimeError(f"invalid GPU snap_mask={info_r.snap_mask}")
    if info_r.snap_mask > 65535:
        raise RuntimeError(f"GPU snap_mask={info_r.snap_mask} exceeds maximum allowed 65535")
    total_walks = int(info_r.total_walks)
    if total_walks <= 0:
        raise RuntimeError(f"invalid total_walks={total_walks}")

    next_seed = 1_000_000
    all_idx = list(range(total_walks))
    all_seeds = [next_seed + i for i in range(total_walks)]
    next_seed += total_walks
    all_a = []
    all_b = []
    for sd in all_seeds:
        a0, b0 = derive_host_scalars(sd)
        all_a.append(a0)
        all_b.append(b0)
    init_gpu_batch(ctx, all_idx, all_seeds, all_a, all_b)
    init_sec = time.perf_counter() - t_create0

    # 2a) Phase-aligned GPU-vs-CPU bit-exact parity across spread slots
    # Choosing (snap_mask + 1) when <= 2048 tests the snapshot refresh boundary AND
    # keeps phase-locked kernels aligned with phase=0 refills for warmup/benchmarking.
    snap_period = int(info_r.snap_mask) + 1
    parity_steps = snap_period if (0 < snap_period <= 2048) else 256
    max_dps = 65536
    dps_buf = (TrackBDpRecord * max_dps)()
    slots_buf = (ctypes.c_uint32 * max_dps)()
    nd = ctypes.c_uint32(0)
    sdone = ctypes.c_uint64(0)
    cesc = ctypes.c_uint64(0)
    if gpu_lib.trackb_gpu_step(ctx, parity_steps, dps_buf, slots_buf, max_dps,
                               ctypes.byref(nd), ctypes.byref(sdone), ctypes.byref(cesc)) != 0:
        raise RuntimeError(f"{parity_steps}-step parity trackb_gpu_step failed")

    probe_ids = sorted({
        0,
        min(1, total_walks - 1),
        min(31, total_walks - 1),
        min(32, total_walks - 1),
        min(255, total_walks - 1),
        min(256, total_walks - 1),
        min(511, total_walks - 1),
        total_walks // 4,
        total_walks // 2,
        (3 * total_walks) // 4,
        max(0, total_walks - 32),
        total_walks - 1,
    })
    for idx in probe_ids:
        sd_o = ctypes.c_uint64(0)
        st_o = ctypes.c_uint64(0)
        act_o = ctypes.c_int(0)
        gx, gy = TbU160(), TbU160()
        if gpu_lib.trackb_gpu_get_slot_point(
            ctx, idx, ctypes.byref(sd_o), ctypes.byref(st_o), ctypes.byref(act_o),
            ctypes.byref(gx), ctypes.byref(gy),
        ) != 0:
            raise RuntimeError(f"trackb_gpu_get_slot_point failed on slot {idx}")
        if int(sd_o.value) != all_seeds[idx]:
            raise RuntimeError(
                f"GPU/CPU parity slot {idx} seed mismatch: got {int(sd_o.value)} != {all_seeds[idx]}"
            )
        if not (1 <= int(st_o.value) <= parity_steps):
            raise RuntimeError(
                f"GPU/CPU parity slot {idx} did not advance properly: steps={int(st_o.value)} (expected 1..{parity_steps})"
            )
        a0, b0 = derive_host_scalars(int(sd_o.value))
        r_st = ctypes.c_uint64(0)
        r_hit = ctypes.c_int(0)
        rx, ry, ra, rb = TbU160(), TbU160(), TbU160(), TbU160()
        ia_c, ib_c = TbU160.from_int(a0), TbU160.from_int(b0)
        rc = cpu_lib.trackb_cpu_replay_walk(
            ctypes.byref(qx_r), ctypes.byref(qy_r), w,
            ctypes.byref(ia_c), ctypes.byref(ib_c),
            int(st_o.value), 1, ctypes.byref(r_st), ctypes.byref(r_hit),
            ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(ra), ctypes.byref(rb),
            None, 0,
        )
        if rc != 0 or int(r_st.value) != int(st_o.value) or (rx.to_int(), ry.to_int()) != (gx.to_int(), gy.to_int()):
            raise RuntimeError(f"GPU/CPU parity mismatch on slot {idx} step {int(st_o.value)}")
        if not r_hit.value and (int(st_o.value) != parity_steps or int(act_o.value) != 1):
            raise RuntimeError(
                f"GPU/CPU parity slot {idx} under-stepped or inactive without DP: "
                f"steps={int(st_o.value)}/{parity_steps} active={int(act_o.value)}"
            )

    # Refill any slots that finished during parity step & track live seed + cumulative age per slot
    cum_steps = parity_steps
    slot_seeds = list(all_seeds)
    slot_init_cum = [0] * total_walks
    n_par_em = int(nd.value)
    if n_par_em > max_dps:
        raise RuntimeError(f"parity trackb_gpu_step returned n_em={n_par_em} > max_dps={max_dps}")
    if n_par_em > 0:
        rf_idx = [int(slots_buf[i]) for i in range(n_par_em)]
        if len(set(rf_idx)) != n_par_em:
            raise RuntimeError("parity trackb_gpu_step returned duplicate slot index in one batch")
        rf_sd = [next_seed + i for i in range(n_par_em)]
        next_seed += n_par_em
        for sidx, nsd in zip(rf_idx, rf_sd):
            if not (0 <= sidx < total_walks):
                raise RuntimeError(f"parity trackb_gpu_step returned out-of-range slot {sidx}")
            slot_seeds[sidx] = nsd
            slot_init_cum[sidx] = cum_steps
        rf_a, rf_b = zip(*(derive_host_scalars(s) for s in rf_sd))
        init_gpu_batch(ctx, rf_idx, rf_sd, list(rf_a), list(rf_b))

    # 2b) Steady-state thermal warmup + timed measurement with live refills
    k_steps = int(cfg["steps_per_call"])
    warmup_sec = float(cfg["warmup_sec"])
    measure_sec = float(cfg["measure_sec"])
    need_live_power = (cfg["mode"] == "electricity") or (cfg["min_watts"] is not None)
    collected_dps = []
    seen_dp_keys = set()
    seen_dp_total = 0
    res_rng = random.Random(13197)

    with SmiTelemetrySampler(logical_gpu_id=0, interval_sec=1) as mon:
        if warmup_sec > 0.0:
            tw0 = time.perf_counter()
            while (time.perf_counter() - tw0) < warmup_sec:
                if gpu_lib.trackb_gpu_step(ctx, k_steps, dps_buf, slots_buf, max_dps,
                                           ctypes.byref(nd), ctypes.byref(sdone), ctypes.byref(cesc)) != 0:
                    raise RuntimeError("warmup trackb_gpu_step failed")
                cum_steps += k_steps
                n_em = int(nd.value)
                if n_em > max_dps:
                    raise RuntimeError(f"warmup trackb_gpu_step returned n_em={n_em} > max_dps={max_dps}")
                if n_em > 0:
                    rf_idx = [int(slots_buf[i]) for i in range(n_em)]
                    if len(set(rf_idx)) != n_em:
                        raise RuntimeError("warmup trackb_gpu_step returned duplicate slot index in one batch")
                    for i in range(n_em):
                        if len(seen_dp_keys) < 200000:
                            seen_dp_keys.add(int(dps_buf[i].seed_t))
                    rf_sd = [next_seed + i for i in range(n_em)]
                    next_seed += n_em
                    for sidx, nsd in zip(rf_idx, rf_sd):
                        if not (0 <= sidx < total_walks):
                            raise RuntimeError(f"warmup trackb_gpu_step returned out-of-range slot {sidx}")
                        slot_seeds[sidx] = nsd
                        slot_init_cum[sidx] = cum_steps
                    rf_a, rf_b = zip(*(derive_host_scalars(s) for s in rf_sd))
                    init_gpu_batch(ctx, rf_idx, rf_sd, list(rf_a), list(rf_b))
        mon.drain()
        meas_steps = 0
        meas_exp = 0
        meas_dps = 0
        meas_esc = 0
        iters = 0
        t0 = time.perf_counter()
        while True:
            call_start_cum = cum_steps
            call_end_cum = cum_steps + k_steps
            rc = gpu_lib.trackb_gpu_step(ctx, k_steps, dps_buf, slots_buf, max_dps,
                                         ctypes.byref(nd), ctypes.byref(sdone), ctypes.byref(cesc))
            if rc != 0:
                raise RuntimeError(f"timed trackb_gpu_step failed (rc={rc})")
            cum_steps = call_end_cum
            call_steps = int(sdone.value)
            max_call_steps = total_walks * k_steps
            if call_steps < 0 or call_steps > max_call_steps:
                raise RuntimeError(f"impossible per-call step count {call_steps} > {max_call_steps}")
            meas_steps += call_steps
            meas_exp += max_call_steps
            meas_esc += int(cesc.value)
            n_em = int(nd.value)
            if n_em > max_dps:
                raise RuntimeError(f"trackb_gpu_step returned n_em={n_em} > max_dps={max_dps}")
            meas_dps += n_em
            if n_em > 0:
                rf_idx = []
                batch_slots = set()
                for i in range(n_em):
                    rec = dps_buf[i]
                    sidx = int(slots_buf[i])
                    if not (0 <= sidx < total_walks):
                        raise RuntimeError(f"timed trackb_gpu_step returned out-of-range slot {sidx}")
                    if sidx in batch_slots:
                        raise RuntimeError(f"timed trackb_gpu_step returned duplicate slot {sidx} in one batch")
                    batch_slots.add(sidx)
                    dp_seed = int(rec.seed_t)
                    dp_steps = int(rec.steps)
                    if dp_steps < 1:
                        raise RuntimeError(f"timed trackb_gpu_step emitted DP with invalid steps={dp_steps}")
                    if dp_seed != slot_seeds[sidx]:
                        raise RuntimeError(
                            f"timed trackb_gpu_step DP seed provenance mismatch on slot {sidx}: "
                            f"got {dp_seed}, expected live seed {slot_seeds[sidx]}"
                        )
                    min_st = call_start_cum - slot_init_cum[sidx] + 1
                    max_st = call_end_cum - slot_init_cum[sidx]
                    if not (min_st <= dp_steps <= max_st):
                        raise RuntimeError(
                            f"timed trackb_gpu_step DP age out of call budget on slot {sidx}: "
                            f"steps={dp_steps}, expected [{min_st}, {max_st}]"
                        )
                    if dp_seed in seen_dp_keys:
                        raise RuntimeError(f"duplicate production DP seed emitted: {dp_seed}")
                    if len(seen_dp_keys) < 200000:
                        seen_dp_keys.add(dp_seed)
                    seen_dp_total += 1
                    item = (dp_seed, dp_steps, rec.x.to_int(), rec.y.to_int())
                    if len(collected_dps) < 64:
                        collected_dps.append(item)
                    else:
                        r_idx = res_rng.randrange(seen_dp_total)
                        if r_idx < 64:
                            collected_dps[r_idx] = item
                    rf_idx.append(sidx)
                rf_sd = [next_seed + i for i in range(n_em)]
                next_seed += n_em
                for sidx, nsd in zip(rf_idx, rf_sd):
                    slot_seeds[sidx] = nsd
                    slot_init_cum[sidx] = cum_steps
                rf_a, rf_b = zip(*(derive_host_scalars(s) for s in rf_sd))
                init_gpu_batch(ctx, rf_idx, rf_sd, list(rf_a), list(rf_b))
            iters += 1
            if (time.perf_counter() - t0) >= measure_sec:
                break
        dt = max(1e-9, time.perf_counter() - t0)
        smi = mon.summarize(allow_fallback=not need_live_power)

    active_pct = 100.0 * meas_steps / max(1, meas_exp)
    if meas_steps <= 0 or meas_steps > meas_exp or active_pct < float(cfg["min_active_pct"]):
        raise RuntimeError(f"Active duty gate failed: steps={meas_steps}/{meas_exp}, active={active_pct:.3f}%")

    exp_dps = meas_steps / float(1 << w)
    if exp_dps >= 50.0:
        z = abs(meas_dps - exp_dps) / math.sqrt(exp_dps)
        if z > 6.5:
            raise RuntimeError(f"DP count outside Poisson bounds: got {meas_dps}, exp {exp_dps:.1f} (z={z:.2f})")

    # Spot-replay up to 16 reservoir-sampled production DPs via CPU reference + curve & algebraic audit
    if exp_dps >= 10.0 and not collected_dps:
        raise RuntimeError(f"Emitted 0 DPs despite expected {exp_dps:.1f}")
    c_curve = s131.ECCP131_CURVE
    p_pt = s131.ECCP131_P_POINT
    q_pt = s131.ECCP131_Q_POINT
    rng = random.Random(13199)
    n_rep = min(int(cfg["dp_replay_samples"]), len(collected_dps))
    for sd_t, st_t, gx, gy in rng.sample(collected_dps, n_rep):
        if not c_curve.on_curve((gx, gy)):
            raise RuntimeError(f"Production DP off curve: seed={sd_t} steps={st_t}")
        a0, b0 = derive_host_scalars(sd_t)
        r_st = ctypes.c_uint64(0)
        r_hit = ctypes.c_int(0)
        rx, ry, ra, rb = TbU160(), TbU160(), TbU160(), TbU160()
        ia_c, ib_c = TbU160.from_int(a0), TbU160.from_int(b0)
        rc = cpu_lib.trackb_cpu_replay_walk(
            ctypes.byref(qx_r), ctypes.byref(qy_r), w,
            ctypes.byref(ia_c), ctypes.byref(ib_c),
            st_t, 1, ctypes.byref(r_st), ctypes.byref(r_hit),
            ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(ra), ctypes.byref(rb),
            None, 0,
        )
        if rc != 0 or not r_hit.value or int(r_st.value) != st_t or (rx.to_int(), ry.to_int()) != (gx, gy):
            raise RuntimeError(f"Production DP replay mismatch: seed={sd_t} steps={st_t}")
        if int(cpu_lib.trackb_cpu_is_dp(w, ctypes.byref(rx), ctypes.byref(ry))) != 1:
            raise RuntimeError(f"Production DP fails trackb_cpu_is_dp(w={w}): seed={sd_t}")
        if c_curve.add(c_curve.mul(ra.to_int(), p_pt), c_curve.mul(rb.to_int(), q_pt)) != (gx, gy):
            raise RuntimeError(f"Production DP violates ra*P + rb*Q == (gx, gy): seed={sd_t}")

    # Live post-timed-loop slot age audit before re-initializing post_probes
    post_probes = sorted({0, min(479, total_walks - 1), total_walks // 2, total_walks - 1})
    for idx_live in post_probes:
        sd_o = ctypes.c_uint64(0)
        st_o = ctypes.c_uint64(0)
        act_o = ctypes.c_int(0)
        gx, gy = TbU160(), TbU160()
        if gpu_lib.trackb_gpu_get_slot_point(
            ctx, idx_live, ctypes.byref(sd_o), ctypes.byref(st_o), ctypes.byref(act_o),
            ctypes.byref(gx), ctypes.byref(gy),
        ) != 0:
            raise RuntimeError(f"post-timed live get_slot_point failed on slot {idx_live}")
        exp_age = cum_steps - slot_init_cum[idx_live]
        if int(sd_o.value) != slot_seeds[idx_live] or int(act_o.value) != 1 or int(st_o.value) != exp_age:
            raise RuntimeError(
                f"post-timed live slot {idx_live} age/seed mismatch: "
                f"seed={int(sd_o.value)} (exp {slot_seeds[idx_live]}), "
                f"steps={int(st_o.value)} (exp {exp_age}), active={int(act_o.value)}"
            )

    # Post-benchmark k_steps parity check on the actual timed production context
    post_seeds = [next_seed + i for i in range(len(post_probes))]
    next_seed += len(post_probes)
    post_a, post_b = zip(*(derive_host_scalars(s) for s in post_seeds))
    init_gpu_batch(ctx, post_probes, post_seeds, list(post_a), list(post_b))
    if gpu_lib.trackb_gpu_step(ctx, k_steps, dps_buf, slots_buf, max_dps,
                               ctypes.byref(nd), ctypes.byref(sdone), ctypes.byref(cesc)) != 0:
        raise RuntimeError("post-bench k_steps trackb_gpu_step failed")
    for idx_p, sd_p, a_p, b_p in zip(post_probes, post_seeds, post_a, post_b):
        sd_o = ctypes.c_uint64(0)
        st_o = ctypes.c_uint64(0)
        act_o = ctypes.c_int(0)
        gx, gy = TbU160(), TbU160()
        if gpu_lib.trackb_gpu_get_slot_point(
            ctx, idx_p, ctypes.byref(sd_o), ctypes.byref(st_o), ctypes.byref(act_o),
            ctypes.byref(gx), ctypes.byref(gy),
        ) != 0:
            raise RuntimeError(f"post-bench get_slot_point failed on slot {idx_p}")
        if int(sd_o.value) != sd_p or not (1 <= int(st_o.value) <= k_steps):
            raise RuntimeError(f"post-bench k_steps invalid state on slot {idx_p}: st={int(st_o.value)}")
        r_st = ctypes.c_uint64(0)
        r_hit = ctypes.c_int(0)
        rx, ry, ra, rb = TbU160(), TbU160(), TbU160(), TbU160()
        ia_c, ib_c = TbU160.from_int(a_p), TbU160.from_int(b_p)
        rc = cpu_lib.trackb_cpu_replay_walk(
            ctypes.byref(qx_r), ctypes.byref(qy_r), w,
            ctypes.byref(ia_c), ctypes.byref(ib_c),
            int(st_o.value), 1, ctypes.byref(r_st), ctypes.byref(r_hit),
            ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(ra), ctypes.byref(rb),
            None, 0,
        )
        if rc != 0 or int(r_st.value) != int(st_o.value) or (rx.to_int(), ry.to_int()) != (gx.to_int(), gy.to_int()):
            raise RuntimeError(f"post-bench k_steps GPU/CPU parity mismatch on slot {idx_p}")
        if not r_hit.value and (int(st_o.value) != k_steps or int(act_o.value) != 1):
            raise RuntimeError(
                f"post-bench k_steps slot {idx_p} under-stepped or inactive without DP: "
                f"steps={int(st_o.value)}/{k_steps} active={int(act_o.value)}"
            )

    avg_w = smi["avg_watts"]
    if need_live_power and (smi["samples"] < 1 or avg_w is None):
        raise RuntimeError("Collected 0 live nvidia-smi power samples")
    if cfg["min_watts"] is not None and avg_w < float(cfg["min_watts"]):
        raise RuntimeError(f"avg_watts={avg_w} below --min-watts {cfg['min_watts']}")

    # Low-variance effective walk efficiency + live steady-state GPU short-cycle audit:
    # - Reject snap_mask == 0 reporting non-zero cycle_escapes.
    # - When snap_mask > 0, combine low-variance GPU cycle-escape spin fraction with CPU immediate-repeat fraction
    #   and fail closed if a negation-map candidate under-reports GPU cycle_escapes.
    # - For negation_map=1, probe 512 steady-state live GPU slots over 8 single steps to empirically verify
    #   the actual trapped short-cycle fraction matches the claimed snap_mask (blocks widening internal SNAP_MASK
    #   while under-reporting info->snap_mask as 0 or 255).
    snap_m = int(info_r.snap_mask)
    tbl_len = int(info_r.table_len)
    if snap_m == 0 and meas_esc > 0:
        raise RuntimeError(f"Candidate reported snap_mask=0 yet non-zero GPU cycle_escapes={meas_esc}")
    if snap_m > 0:
        expected_min_escapes = (float(meas_steps) / (16.0 * float(tbl_len * tbl_len))) if bool(info_r.negation_map) else 0.0
        if bool(info_r.negation_map) and expected_min_escapes >= 25.0 and float(meas_esc) < expected_min_escapes:
            raise RuntimeError(
                f"Implausibly low GPU cycle_escapes={meas_esc} < {int(expected_min_escapes)} "
                f"over {meas_steps:,} steps (table_len={tbl_len}, negation_map=1)"
            )
        gpu_spin_frac = min(0.95, (float(meas_esc) * (float(snap_m + 1) * 0.5)) / float(meas_steps))
        eff_unique = max(0.05, (1.0 - float(cfg["imm_repeat_ratio"])) * (1.0 - gpu_spin_frac))
    else:
        gpu_spin_frac = 0.0
        eff_unique = float(cfg["unique_ratio"])

    if bool(info_r.negation_map) and total_walks >= 64:
        post_set = set(post_probes)
        n_cyc = min(512, total_walks - len(post_set))
        cyc_stride = max(1, total_walks // max(1, n_cyc))
        cyc_ids = []
        cand_id = 1
        while len(cyc_ids) < n_cyc and cand_id < total_walks:
            if cand_id not in post_set:
                cyc_ids.append(cand_id)
            cand_id += cyc_stride
        cyc_init = {}
        for cidx in cyc_ids:
            sd_c = ctypes.c_uint64(0)
            st_c = ctypes.c_uint64(0)
            act_c = ctypes.c_int(0)
            cx, cy = TbU160(), TbU160()
            if gpu_lib.trackb_gpu_get_slot_point(
                ctx, cidx, ctypes.byref(sd_c), ctypes.byref(st_c), ctypes.byref(act_c),
                ctypes.byref(cx), ctypes.byref(cy),
            ) != 0:
                raise RuntimeError(f"steady-state short-cycle probe get_slot_point failed on slot {cidx}")
            if int(act_c.value) == 1:
                cyc_init[cidx] = (cx.to_int(), cy.to_int())
        if not cyc_init:
            raise RuntimeError("steady-state short-cycle probe found 0 active slots")
        trapped_slots = set()
        for _ in range(8):
            if gpu_lib.trackb_gpu_step(
                ctx, 1, dps_buf, slots_buf, max_dps,
                ctypes.byref(nd), ctypes.byref(sdone), ctypes.byref(cesc),
            ) != 0:
                raise RuntimeError("steady-state short-cycle probe trackb_gpu_step(1) failed")
            for cidx, pt0 in cyc_init.items():
                if cidx in trapped_slots:
                    continue
                sd_c = ctypes.c_uint64(0)
                st_c = ctypes.c_uint64(0)
                act_c = ctypes.c_int(0)
                cx, cy = TbU160(), TbU160()
                if gpu_lib.trackb_gpu_get_slot_point(
                    ctx, cidx, ctypes.byref(sd_c), ctypes.byref(st_c), ctypes.byref(act_c),
                    ctypes.byref(cx), ctypes.byref(cy),
                ) != 0:
                    raise RuntimeError(f"steady-state short-cycle probe get_slot_point failed on slot {cidx}")
                if int(act_c.value) == 1 and (cx.to_int(), cy.to_int()) == pt0:
                    trapped_slots.add(cidx)
        trapped_frac = float(len(trapped_slots)) / float(len(cyc_init))
        claimed_spin = gpu_spin_frac if snap_m > 0 else 0.0
        max_trapped_frac = claimed_spin + max(0.020, 5.5 * math.sqrt(max(claimed_spin, 0.003) / float(len(cyc_init))))
        if trapped_frac > max_trapped_frac:
            raise RuntimeError(
                f"Steady-state GPU short-cycle trapped fraction {trapped_frac:.4f} "
                f"({len(trapped_slots)}/{len(cyc_init)}) exceeds claimed snap_mask={snap_m} bound "
                f"{max_trapped_frac:.4f} (possible under-reported snap_mask or broken cycle escape)"
            )

    breakdown = compute_campaign_cost(
        raw_steps_per_sec=meas_steps / dt,
        total_walks=total_walks,
        w=w,
        negation_map=bool(info_r.negation_map),
        table_len=tbl_len,
        measured_unique_ratio=eff_unique,
        num_gpus=int(cfg["num_gpus"]),
        spot_rate_usd_hr=float(cfg["spot_rate"]),
        avg_watts=avg_w,
        kwh_usd=float(cfg["kwh_usd"]),
        mode=cfg["mode"],
    )
    Path(cfg["result_file"]).write_text(json.dumps({
        "nonce": cfg["result_nonce"],
        "arch_tag": info_r.arch_tag.decode("utf-8", errors="replace"),
        "total_walks": total_walks,
        "init_sec": init_sec,
        "measure_sec": dt,
        "iters": iters,
        "steps": meas_steps,
        "dps": meas_dps,
        "expected_dps": exp_dps,
        "replayed_dps": n_rep,
        "escapes": meas_esc,
        "active_pct": active_pct,
        "smi": smi,
        "cost": breakdown.to_dict(),
    }), encoding="utf-8")
finally:
    gpu_lib.trackb_gpu_destroy(ctx)
"""


def _build_trackb_sanitizer_code(gpu_lib_path: Path, w: int, snap_mask: int = 1023) -> str:
    _ = snap_mask
    return (
        "import ctypes, pathlib, sys\n"
        f"sys.path.insert(0, {str(HOST_REPO_ROOT)!r})\n"
        f"sys.path.insert(0, {str(HARNESS_DIR)!r})\n"
        "import eccp131_solver as s131\n"
        "from eval_track_b import TbU160, TrackBInfo, TrackBDpRecord, load_trackb_gpu_lib\n"
        f"lib = load_trackb_gpu_lib(pathlib.Path({str(gpu_lib_path)!r}))\n"
        "qx = TbU160.from_int(s131.ECCP131_Q_POINT[0])\n"
        "qy = TbU160.from_int(s131.ECCP131_Q_POINT[1])\n"
        "n_ord = s131.ECCP131_N\n"
        "def _init_slots(ctx_h, slot_list, seed_base):\n"
        "    chunk = 65536\n"
        "    for off in range(0, len(slot_list), chunk):\n"
        "        sub = slot_list[off : off + chunk]\n"
        "        m_n = len(sub)\n"
        "        idx = (ctypes.c_uint32 * m_n)(*sub)\n"
        "        sd = (ctypes.c_uint64 * m_n)(*(seed_base + off + i for i in range(m_n)))\n"
        "        aa = (TbU160 * m_n)()\n"
        "        bb = (TbU160 * m_n)()\n"
        "        for i in range(m_n):\n"
        "            k = seed_base + off + i\n"
        "            av = ((k * 0x9E3779B97F4A7C15 + 1) % n_ord) or 1\n"
        "            bv = ((k * 0xBF58476D1CE4E5B9 + 3) % n_ord) or 1\n"
        "            aa[i] = TbU160.from_int(av)\n"
        "            bb[i] = TbU160.from_int(bv)\n"
        "        if lib.trackb_gpu_init_slots(ctx_h, idx, sd, aa, bb, m_n) != 0:\n"
        "            raise RuntimeError('init_slots failed under sanitizer')\n"
        "\n"
        "# Phase 1: full-grid short run (all slots active -> exercises 100% active warp-uniform fast_step across all CTAs & banks)\n"
        "info_f = TrackBInfo()\n"
        f"ctx_f = lib.trackb_gpu_create(ctypes.byref(qx), ctypes.byref(qy), {w}, 0, ctypes.byref(info_f))\n"
        "if not ctx_f:\n"
        "    raise RuntimeError('trackb_gpu_create (full-grid) failed under sanitizer')\n"
        "try:\n"
        "    tw_f = int(info_f.total_walks)\n"
        "    _init_slots(ctx_f, list(range(tw_f)), 1)\n"
        "    cap_f = max(4096, min(tw_f, 65536))\n"
        "    dps_f = (TrackBDpRecord * cap_f)()\n"
        "    sl_f = (ctypes.c_uint32 * cap_f)()\n"
        "    nd_f = ctypes.c_uint32(0)\n"
        "    st_f = ctypes.c_uint64(0)\n"
        "    es_f = ctypes.c_uint64(0)\n"
        "    if lib.trackb_gpu_step(ctx_f, 16, dps_f, sl_f, cap_f, ctypes.byref(nd_f), ctypes.byref(st_f), ctypes.byref(es_f)) != 0:\n"
        "        raise RuntimeError('full-grid step failed under sanitizer')\n"
        "    if int(st_f.value) == 0:\n"
        "        raise RuntimeError('full-grid sanitizer step executed 0 steps')\n"
        "finally:\n"
        "    lib.trackb_gpu_destroy(ctx_f)\n"
        "\n"
        "# Phase 2: w=8 partial-warp + mixed-phase (forces non-fast/snap kernel path) + frequent DP emission at start & end of array\n"
        "info8 = TrackBInfo()\n"
        "ctx8 = lib.trackb_gpu_create(ctypes.byref(qx), ctypes.byref(qy), 8, 0, ctypes.byref(info8))\n"
        "if not ctx8:\n"
        "    raise RuntimeError('trackb_gpu_create(w=8) failed under sanitizer')\n"
        "try:\n"
        "    tw8 = int(info8.total_walks)\n"
        "    slots8 = sorted(set(range(min(512, tw8))) | set(range(max(0, tw8 - 512), tw8)))\n"
        "    _init_slots(ctx8, slots8, 4000001)\n"
        "    cap8 = max(4096, len(slots8))\n"
        "    dps8 = (TrackBDpRecord * cap8)()\n"
        "    sl8 = (ctypes.c_uint32 * cap8)()\n"
        "    nd8 = ctypes.c_uint32(0)\n"
        "    st8 = ctypes.c_uint64(0)\n"
        "    es8 = ctypes.c_uint64(0)\n"
        "    if lib.trackb_gpu_step(ctx8, 1, dps8, sl8, cap8, ctypes.byref(nd8), ctypes.byref(st8), ctypes.byref(es8)) != 0:\n"
        "        raise RuntimeError('step1(w=8) failed under sanitizer')\n"
        "    _init_slots(ctx8, [0], 5000001)\n"
        "    if lib.trackb_gpu_step(ctx8, 24, dps8, sl8, cap8, ctypes.byref(nd8), ctypes.byref(st8), ctypes.byref(es8)) != 0:\n"
        "        raise RuntimeError('step24(w=8) failed under sanitizer')\n"
        "    if int(st8.value) == 0:\n"
        "        raise RuntimeError('sanitizer step(w=8) executed 0 steps')\n"
        "finally:\n"
        "    lib.trackb_gpu_destroy(ctx8)\n"
    )


def _run_trackb_sanitizer(gpu_lib_path: Path, env: dict[str, str], w: int, snap_mask: int = 1023) -> None:
    san_bin = find_compute_sanitizer()
    if san_bin is None:
        raise RuntimeError(
            "compute-sanitizer binary not found on PATH or /usr/local/cuda/bin; "
            "pass --sanitizer never to explicitly disable sanitizer verification"
        )
    san_code = _build_trackb_sanitizer_code(gpu_lib_path, w=w, snap_mask=snap_mask)
    for tool in ("racecheck", "synccheck", "memcheck"):
        proc = subprocess.run(
            [san_bin, "--tool", tool, "--error-exitcode", "1", sys.executable, "-u", "-c", san_code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            sys.stderr.write(f"[eval_track_b] compute-sanitizer --tool {tool} FAILED:\n")
            sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
            raise RuntimeError(f"compute-sanitizer {tool} failed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Host-isolated NanoClimb evaluator for Track B (clean-slate)")
    ap.add_argument(
        "candidate_dir",
        nargs="?",
        default=".",
        help="Candidate directory containing cpu_ref.c and kernel.cu (default: current directory)",
    )
    ap.add_argument("--cpu-only", action="store_true", help="Compile & run full CPU cryptographic audits only (no GPU)")
    ap.add_argument("--mode", choices=("spot", "electricity"), default="spot")
    ap.add_argument("--w", type=int, default=28)
    ap.add_argument("--steps-per-call", type=int, default=4096)
    ap.add_argument("--warmup-seconds", type=float, default=15.0)
    ap.add_argument("--measure-seconds", type=float, default=30.0)
    ap.add_argument("--cuda-arch", type=str, default="native")
    ap.add_argument("--gpu-pool", type=str, default=None)
    ap.add_argument("--lock-dir", type=str, default=None)
    ap.add_argument("--num-gpus", type=int, default=1000)
    ap.add_argument("--spot-rate", type=float, default=0.25)
    ap.add_argument("--kwh-usd", type=float, default=0.10)
    ap.add_argument("--min-watts", type=float, default=None)
    ap.add_argument("--min-active-pct", type=float, default=95.0)
    ap.add_argument("--dp-replay-samples", type=int, default=16)
    ap.add_argument("--sanitizer", choices=("on-improvement", "always", "never"), default="on-improvement")
    ap.add_argument(
        "--best-score-file",
        type=str,
        default=None,
    )
    args = ap.parse_args(argv)

    cand_dir = Path(args.candidate_dir).resolve()
    try:
        cpu_src = validate_candidate_source(cand_dir / "cpu_ref.c", allowed_root=cand_dir)
        gpu_src = None if args.cpu_only else validate_candidate_source(cand_dir / "kernel.cu", allowed_root=cand_dir)
    except ValueError as exc:
        sys.stderr.write(f"[eval_track_b] Candidate source validation failed: {exc}\n")
        return 1

    ext = "dylib" if sys.platform == "darwin" else "so"
    with tempfile.TemporaryDirectory(prefix="eccp131_eval_track_b_") as td:
        td_path = Path(td)
        # Copy ONLY immutable host header + validated candidate source files
        shutil.copy2(TRACK_B_DIR / "eccp131_trackb_abi.h", td_path / "eccp131_trackb_abi.h")
        shutil.copy2(cpu_src, td_path / "cpu_ref.c")
        cpu_lib_path = td_path / f"libtrackb_cpu.{ext}"
        compile_trackb_cpu(td_path / "cpu_ref.c", cpu_lib_path, td_path)
        vet_cpu_shared_library(cpu_lib_path)

        audit = _run_cpu_audit_subprocess(cpu_lib_path, td_path, w=args.w)

        if args.cpu_only:
            print(
                f"[Track B CPU-ONLY PASS] arch={audit['arch_tag']} table={audit['table_len']} "
                f"neg={audit['negation_map']} unique={audit['unique_ratio']:.5f} "
                f"dp_w6={audit['dp_hits_w6']}/4096 dp_w8={audit['dp_hits_w8']}/4096 "
                f"coal={audit['coalescence_checks']} planted_dl=PASS",
                flush=True,
            )
            return 0

        assert gpu_src is not None
        shutil.copy2(gpu_src, td_path / "kernel.cu")
        gpu_lib_path = td_path / "libtrackb_gpu.so"
        t_build0 = time.perf_counter()
        ptxas = compile_trackb_gpu(td_path / "kernel.cu", gpu_lib_path, td_path, args.cuda_arch)
        build_sec = time.perf_counter() - t_build0

        gpu_pool = parse_gpu_pool(args.gpu_pool)
        best_score_file = args.best_score_file or os.path.join(
            tempfile.gettempdir(), f"eccp131_nanoclimb_best_track_b_{args.mode}_w{args.w}.json"
        )
        tracker = BestScoreTracker(best_score_file)

        with GpuEvalLock(gpu_pool, lock_dir=args.lock_dir) as logical_gpu:
            ensure_gpu_exclusive(logical_gpu, grace_sec=12.0)
            child_env = dict(os.environ)
            child_env["CUDA_VISIBLE_DEVICES"] = _smi_target_for_logical_gpu(logical_gpu)

            result_file = td_path / f".gpu_bench_{secrets.token_hex(8)}.json"
            result_nonce = secrets.token_hex(16)
            bench_cfg = {
                "host_repo_root": str(HOST_REPO_ROOT),
                "harness_dir": str(HARNESS_DIR),
                "cpu_lib": str(cpu_lib_path),
                "gpu_lib": str(gpu_lib_path),
                "w": args.w,
                "steps_per_call": args.steps_per_call,
                "warmup_sec": args.warmup_seconds,
                "measure_sec": args.measure_seconds,
                "mode": args.mode,
                "num_gpus": args.num_gpus,
                "spot_rate": args.spot_rate,
                "kwh_usd": args.kwh_usd,
                "min_watts": args.min_watts,
                "min_active_pct": args.min_active_pct,
                "dp_replay_samples": args.dp_replay_samples,
                "unique_ratio": audit["unique_ratio"],
                "imm_repeat_ratio": audit["imm_repeat_ratio"],
                "cpu_table_len": audit["table_len"],
                "cpu_negation_map": audit["negation_map"],
                "cpu_snap_mask": audit["snap_mask"],
                "planted_case": audit["planted_case"],
                "result_file": str(result_file),
                "result_nonce": result_nonce,
            }
            proc = subprocess.run(
                [sys.executable, "-O", "-u", "-c", _GPU_BENCH_CODE],
                input=json.dumps(bench_cfg),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(300, int((args.warmup_seconds + args.measure_seconds) * 3 + 180)),
            )
            if proc.returncode != 0:
                sys.stderr.write("[eval_track_b] GPU verification/benchmark FAILED:\n")
                sys.stderr.write(proc.stderr[-6000:] + "\n")
                return 1
            if not result_file.is_file():
                raise RuntimeError("GPU benchmark subprocess did not produce authenticated result file")
            res = json.loads(result_file.read_text(encoding="utf-8"))
            if res.get("nonce") != result_nonce:
                raise RuntimeError("GPU benchmark result nonce mismatch")
            score_usd = float(res["cost"]["score_usd"])

            need_san = (
                args.sanitizer == "always"
                or (args.sanitizer == "on-improvement" and tracker.is_improvement(score_usd))
            )
            san_ran = False
            if need_san:
                _run_trackb_sanitizer(gpu_lib_path, child_env, w=args.w, snap_mask=audit["snap_mask"])
                san_ran = True

            improved = False
            if args.sanitizer != "never":
                improved = tracker.record_if_better(
                    score_usd,
                    meta={
                        "mode": args.mode,
                        "arch_tag": res["arch_tag"],
                        "raw_b_per_s": res["cost"]["raw_steps_per_sec"] / 1e9,
                        "unique_ratio": audit["unique_ratio"],
                        "table_len": audit["table_len"],
                        "negation_map": audit["negation_map"],
                        "ptxas": ptxas,
                        "sanitizer_ran": san_ran,
                    },
                )

    c = res["cost"]
    smi = res["smi"]
    print(
        f"[Track B | {args.mode}] arch={res['arch_tag']} walks={res['total_walks']:,} "
        f"table={audit['table_len']} neg={int(audit['negation_map'])} uniq={audit['unique_ratio']:.4f} | "
        f"raw={c['raw_steps_per_sec']/1e9:.3f} B/s (eff={c['effective_steps_per_sec']/1e9:.3f} B/s) | "
        f"tail={c['tail_delay_hours']:.2f}h pwr={smi['avg_watts']}W clk={smi['avg_sm_mhz']}MHz | "
        f"regs<={ptxas['max_regs']} spills={ptxas['spill_stores_bytes']}B/{ptxas['spill_loads_bytes']}B | "
        f"build={build_sec:.1f}s san={san_ran} new_best={improved}",
        flush=True,
    )
    print(f"NANOCLIMB_SCORE={score_usd:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
