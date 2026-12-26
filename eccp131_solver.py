"""Specialized standalone CUDA solver & reference replayer for Certicom ECCp-131
(challenge-2009.pdf, p. 48).

Architecture highlights:
  - Hardcoded ECCp-131 prime p with 5x28-bit IMAD.WIDE deferred-carry Montgomery
    arithmetic (R = 2^140) and ZERO mont_reduce calls in the hot loop
  - No per-step (a, b) scalar state in the GPU walk loop (initial (a_0, b_0) are
    staged once per walk start for Shamir init; walk scalars are recovered on CPU
    via deterministic seed replay only on a DP collision)
  - Negation map ({P, -P} canonicalized to even y_m) for sqrt(2) fewer steps,
    with stateless 2-cycle escape + canonical-vertex cycle escape (preserving
    walk coalescence across walk ages)
  - Phase-locked split Fast/Snap double-buffered warp-specialized kernel (15 walker
    warps + 1 inverter warp per CTA, single-copy unrolled Ping-Pong fused single-pass,
    unpacked 5-reg FastPrefHiRegs, PTX sub.cc/subc.cc reductions & branchless
    mod_neg28_nz, 3-warp symmetric barrier.sync pre-merge, compact unified 1-loop
    Pornin 2020 binary XGCD mont_inv28_divsteps_ee with sm_120 IMNMX.U64/IADD.64 +
    u = R^2 mod p init, mont_sqr_sub2_p3_28 + mont_mul_sub_p_28 + L1::no_allocate /
    L2::evict_last streaming loads + L1::no_allocate streaming stores + compile-time
    w in {28, 30, 32} specialization) delivering 33.01 B raw / 46.69 B equiv plain
    steps/s sustained (10m soak @ 600 W, B=12, CUDA 13.3.73; 33.19 B / 46.94 B equiv
    at w=30 and 33.51 B / 47.40 B equiv at w=32 in 30 s bench) on NVIDIA RTX 5090
  - Per-context 256-entry SMEM walk table (10 KiB) + 5 vectorized uint4 SMEM prefix
    slots/bank (unpacked 5-reg FastPrefHiRegs on the pure-fast kernel, retaining
    high-limb packing for B >= 14 global slot 5 and the Snap/unified kernel; 97.5 KiB
    SMEM <= 99 KiB, 0 global prefix traffic at B = 12); DP-only emission
"""
from __future__ import annotations

from collections import deque
import argparse
import array
import ctypes
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
import functools
import hashlib
import hmac
import itertools
import json
import math
import os
import queue
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import weakref
import zlib
from pathlib import Path

if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    ROOT_DIR = Path(sys._MEIPASS).resolve()
else:
    ROOT_DIR = Path(__file__).resolve().parent
NATIVE_DIR = ROOT_DIR / "native"

_DLL_DIR_LOCK = threading.Lock()
_DLL_DIR_HANDLES: list[object] = []
_DLL_DIRS_REGISTERED: set[str] = set()


def native_lib_path(stem: str, native_dir: Path | None = None) -> Path:
    """Resolve platform-native shared library path for ``stem`` (e.g. ``eccp131_cuda``).

    - Windows (win32): ``<stem>.dll`` (falling back to ``lib<stem>.dll`` if present)
    - macOS (darwin):  ``lib<stem>.dylib``
    - Linux / POSIX:   ``lib<stem>.so``
    """
    base = NATIVE_DIR if native_dir is None else Path(native_dir)
    if sys.platform == "win32":
        cand = base / f"{stem}.dll"
        if cand.is_file():
            return cand
        alt = base / f"lib{stem}.dll"
        if alt.is_file():
            return alt
        return cand
    ext = "dylib" if sys.platform == "darwin" else "so"
    return base / f"lib{stem}.{ext}"


def _load_cdll(path: Path) -> ctypes.CDLL:
    """Load a native shared library cleanly on POSIX and Windows (registering sibling DLL dir)."""
    resolved = path.resolve()
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        dirs = [resolved.parent]
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            dirs.append(Path(cuda_path) / "bin")
        with _DLL_DIR_LOCK:
            for d in dirs:
                try:
                    ds = os.path.normcase(str(d.resolve()))
                    if ds not in _DLL_DIRS_REGISTERED and d.is_dir():
                        _DLL_DIR_HANDLES.append(os.add_dll_directory(ds))
                        _DLL_DIRS_REGISTERED.add(ds)
                except OSError:
                    pass
    return ctypes.CDLL(str(resolved))


def _sanitized_external_env() -> dict[str, str]:
    """Build a sanitized environment for external host tools (e.g. ``nvidia-smi``),
    stripping ECCP131_* secrets and restoring pre-PyInstaller ``LD_LIBRARY_PATH`` on Linux."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ECCP131_")}
    if getattr(sys, "frozen", False) and sys.platform != "win32":
        orig = env.get("LD_LIBRARY_PATH_ORIG")
        if orig:
            env["LD_LIBRARY_PATH"] = orig
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def _find_nvidia_smi() -> str:
    """Locate the ``nvidia-smi`` executable on Linux and Windows."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        sys_root = os.environ.get("SystemRoot") or r"C:\Windows"
        prog_files = os.environ.get("ProgramFiles") or r"C:\Program Files"
        candidates = [
            Path(sys_root) / "System32" / "nvidia-smi.exe",
            Path(prog_files) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return "nvidia-smi"


class ShortWeierstrassCurve:
    """Minimal self-contained prime-field elliptic curve y^2 = x^3 + a*x + b (mod p)."""

    def __init__(self, p: int, a: int, b: int, n: int, gx: int, gy: int):
        self.p = p
        self.a = a % p
        self.b = b % p
        self.n = n
        self.g = (gx % p, gy % p)

    def on_curve(self, pt: tuple[int, int] | None) -> bool:
        if pt is None:
            return True
        x, y = pt
        if not (0 <= x < self.p and 0 <= y < self.p):
            return False
        return (y * y - (x * x * x + self.a * x + self.b)) % self.p == 0

    def neg(self, pt: tuple[int, int] | None) -> tuple[int, int] | None:
        if pt is None:
            return None
        x, y = pt
        return (x, (-y) % self.p)

    def add(self, p1: tuple[int, int] | None,
            p2: tuple[int, int] | None) -> tuple[int, int] | None:
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        x1, y1 = p1
        x2, y2 = p2
        p = self.p
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = ((3 * x1 * x1 + self.a) * pow((2 * y1) % p, -1, p)) % p
        else:
            lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        y3 = (lam * (x1 - x3) - y1) % p
        return (x3, y3)

    def mul_unreduced(self, k: int, pt: tuple[int, int] | None) -> tuple[int, int] | None:
        """Scalar multiplication without reducing k mod n (allows group-order checks)."""
        if pt is None or k == 0:
            return None
        if k < 0:
            k = -k
            pt = self.neg(pt)
        acc = None
        addend = pt
        while k:
            if k & 1:
                acc = self.add(acc, addend)
            k >>= 1
            if k:
                addend = self.add(addend, addend)
        return acc

    def mul(self, k: int, pt: tuple[int, int] | None) -> tuple[int, int] | None:
        return self.mul_unreduced(k % self.n, pt)


# Exact Certicom ECCp-131 parameters (challenge-2009.pdf, p. 48)
ECCP131_P = 0x048E1D43F293469E33194C43186B3ABC0B
ECCP131_A = 0x041CB121CE2B31F608A76FC8F23D73CB66
ECCP131_B = 0x02F74F717E8DEC90991E5EA9B2FF03DA58
ECCP131_N = 0x048E1D43F293469E317F7ED728F6B8E6F1
ECCP131_P_POINT = (
    0x03DF84A96B5688EF574FA91A32E197198A,
    0x014721161917A44FB7B4626F36F0942E71,
)
ECCP131_Q_POINT = (
    0x03AA6F004FC62E2DA1ED0BFB62C3FFB568,
    0x009C21C284BA8A445BB2701BF55E3A67ED,
)

ECCP131_CURVE = ShortWeierstrassCurve(
    p=ECCP131_P, a=ECCP131_A, b=ECCP131_B, n=ECCP131_N,
    gx=ECCP131_P_POINT[0], gy=ECCP131_P_POINT[1],
)

ECCP131_R_BITS = 140
ECCP131_R_INV = pow(1 << ECCP131_R_BITS, -1, ECCP131_P)
DEFAULT_DP_WIDTH = 28
DEFAULT_BATCH_PER_THREAD = 12
ADA_SM89_BATCH_PER_THREAD = 16
TABLE_LEN = 256
TABLE_MASK = 255
SNAP_MASK = 4095
SNAP_WINDOW = 16
DEFAULT_MAX_LEN_MULT = 10
DEFAULT_STEPS_PER_CALL = max(4096, SNAP_MASK + 1)
WALK_CONFIG_MAGIC = (TABLE_LEN << 32) | (SNAP_MASK << 8) | SNAP_WINDOW

EVENT_DP = 2
EVENT_ABANDONED = 3
UINT32_MAX = 0xFFFFFFFF
INT32_MAX = 0x7FFFFFFF
UINT64_MAX = 0xFFFFFFFFFFFFFFFF


class U160(ctypes.Structure):
    _fields_ = [("v", ctypes.c_uint32 * 5)]

    @classmethod
    def from_int(cls, val: int) -> "U160":
        return cls((
            val & 0xFFFFFFFF,
            (val >> 32) & 0xFFFFFFFF,
            (val >> 64) & 0xFFFFFFFF,
            (val >> 96) & 0xFFFFFFFF,
            (val >> 128) & 0xFFFFFFFF,
        ))

    @classmethod
    def from_int_28(cls, val: int) -> "U160":
        m = 0x0FFFFFFF
        return cls((
            val & m,
            (val >> 28) & m,
            (val >> 56) & m,
            (val >> 84) & m,
            (val >> 112) & m,
        ))

    def to_int_28(self) -> int:
        out = 0
        for i in range(4, -1, -1):
            out = (out << 28) | int(self.v[i])
        return out

    def to_int(self) -> int:
        out = 0
        for i in range(4, -1, -1):
            out = (out << 32) | int(self.v[i])
        return out


class TableEntry131(ctypes.Structure):
    _fields_ = [("rx_m", U160), ("ry_m", U160)]


class SlotInitReq131(ctypes.Structure):
    _fields_ = [
        ("idx", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("t", ctypes.c_uint64),
        ("a_lo", ctypes.c_uint64),
        ("a_hi", ctypes.c_uint64),
        ("b_lo", ctypes.c_uint64),
        ("b_hi", ctypes.c_uint64),
    ]


class EccP131Params(ctypes.Structure):
    _fields_ = [
        ("w", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("dp_mask", ctypes.c_uint64),
        ("max_len", ctypes.c_uint64),
        ("num_threads", ctypes.c_uint32),
        ("batch_per_thread", ctypes.c_uint32),
        ("num_steps", ctypes.c_uint32),
        ("max_events", ctypes.c_uint32),
    ]


class EccP131Event(ctypes.Structure):
    _fields_ = [
        ("walk_idx", ctypes.c_uint32),
        ("kind", ctypes.c_uint32),
        ("t", ctypes.c_uint64),
        ("steps", ctypes.c_uint64),
        ("cycle_len", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("x", U160),
        ("y", U160),
    ]


def _to_mont(x: int) -> int:
    return (x << ECCP131_R_BITS) % ECCP131_P


def _snap_tag(xm: int, branch_j: int) -> int:
    """Pack low 56 bits of Montgomery x_m with 8-bit branch_j for cycle snapshots."""
    return ((xm << 8) | (branch_j & TABLE_MASK)) & UINT64_MAX


def canonicalize_point(pt: tuple[int, int]) -> tuple[tuple[int, int], bool]:
    """Negation map canonicalization on even Montgomery y_m (zero mont_reduce on GPU)."""
    x, y = pt
    ym = _to_mont(y)
    if ym & 1:
        return (x, ECCP131_P - y), True
    return (x, y), False


def _validate_q_point(q_point: tuple[int, int]) -> None:
    if (not isinstance(q_point, tuple) or len(q_point) != 2 or
            type(q_point[0]) is not int or type(q_point[1]) is not int or
            not ECCP131_CURVE.on_curve(q_point)):
        raise ValueError("q_point must be a valid affine (x, y) point on ECCp-131")


def build_eccp131_table(q_point: tuple[int, int] = ECCP131_Q_POINT, tag: bytes = b"eccp131-v1"):
    """Build deterministic 256-entry walk table [(rx, ry, cj, dj), ...]."""
    _validate_q_point(q_point)
    c = ECCP131_CURVE
    out = []
    for j in range(TABLE_LEN):
        suffix = b""
        ctr = 0
        while True:
            h = hashlib.sha256(tag + b"-table-" + j.to_bytes(4, "big") + suffix).digest()
            cj = (int.from_bytes(h[:16], "big") % (ECCP131_N - 1)) + 1
            dj = (int.from_bytes(h[16:], "big") % (ECCP131_N - 1)) + 1
            pt = c.add(c.mul(cj, ECCP131_P_POINT), c.mul(dj, q_point))
            if pt is not None:
                out.append((pt[0], pt[1], cj, dj))
                break
            ctr += 1
            suffix = b"-retry-" + ctr.to_bytes(4, "big")
    return out


def derive_start(seed_t: int, q_point: tuple[int, int] = ECCP131_Q_POINT,
                 tag: bytes = b"eccp131-v1") -> tuple[int, int, tuple[int, int]]:
    """Derive canonicalized starting state (a, b, (x, even_y)) from 64-bit seed_t."""
    if type(seed_t) is not int or not (0 <= seed_t <= UINT64_MAX):
        raise ValueError(f"seed_t must be an int in [0, {UINT64_MAX}]")
    _validate_q_point(q_point)
    c = ECCP131_CURVE
    suffix = b""
    ctr = 0
    while True:
        h = hashlib.sha256(tag + b"-start-" + seed_t.to_bytes(8, "big") + suffix).digest()
        a = (int.from_bytes(h[:16], "big") % (ECCP131_N - 1)) + 1
        b = (int.from_bytes(h[16:], "big") % (ECCP131_N - 1)) + 1
        pt = c.add(c.mul(a, ECCP131_P_POINT), c.mul(b, q_point))
        if pt is not None:
            break
        ctr += 1
        suffix = b"-retry-" + ctr.to_bytes(4, "big")
    pt, neg = canonicalize_point(pt)
    if neg:
        a = (-a) % ECCP131_N
        b = (-b) % ECCP131_N
    return a, b, pt


def _step_one_point(pt: tuple[int, int], a: int, b: int, j: int, table, w: int):
    """Advance one canonical negation-map step with stateless 2-cycle escape.
    Returns (pt_out, a_out, b_out, j_new, was_2c) or None on degeneracy.
    """
    c = ECCP131_CURVE
    rx, ry, cj, dj = table[j]
    if rx == pt[0]:
        return None
    nxt = c.add(pt, (rx, ry))
    if nxt is None:
        return None
    a_nxt = (a + cj) % ECCP131_N
    b_nxt = (b + dj) % ECCP131_N
    ptn, neg = canonicalize_point(nxt)
    if neg:
        a_nxt = (-a_nxt) % ECCP131_N
        b_nxt = (-b_nxt) % ECCP131_N

    xm_cur = _to_mont(pt[0])
    xm_nxt = _to_mont(ptn[0])
    j_new = (xm_nxt >> w) & TABLE_MASK
    if neg and j_new == j:
        if xm_nxt < xm_cur:
            return ptn, a_nxt, b_nxt, (j + 1) & TABLE_MASK, True
        return pt, a, b, (j + 1) & TABLE_MASK, True
    return ptn, a_nxt, b_nxt, j_new, False


def canonical_cycle_escape(pt: tuple[int, int], a: int, b: int, j: int,
                           cycle_len: int, table, w: int):
    """Walk cycle_len steps around a detected short cycle to find its unique
    canonical minimum-x_m vertex, then escape via a deterministic, age-independent
    point doubling (best_pt -> canon(2 * best_pt)).
    """
    best_pt, best_a, best_b = pt, a, b
    best_xm = _to_mont(pt[0])
    cur_pt, cur_a, cur_b, cur_j = pt, a, b, j
    for _ in range(cycle_len):
        res = _step_one_point(cur_pt, cur_a, cur_b, cur_j, table, w)
        if res is None:
            return None
        cur_pt, cur_a, cur_b, cur_j, _ = res
        cxm = _to_mont(cur_pt[0])
        if cxm < best_xm:
            best_pt, best_a, best_b, best_xm = cur_pt, cur_a, cur_b, cxm
    dbl = ECCP131_CURVE.add(best_pt, best_pt)
    if dbl is None:
        return None
    esc_a = (2 * best_a) % ECCP131_N
    esc_b = (2 * best_b) % ECCP131_N
    esc_pt, neg = canonicalize_point(dbl)
    if neg:
        esc_a = (-esc_a) % ECCP131_N
        esc_b = (-esc_b) % ECCP131_N
    esc_xm = _to_mont(esc_pt[0])
    esc_j = (esc_xm >> w) & TABLE_MASK
    esc_snap = _snap_tag(esc_xm, esc_j)
    return esc_pt, esc_a, esc_b, esc_j, esc_snap


@functools.lru_cache(maxsize=8)
def _validate_table_tuple(table_key: tuple) -> tuple:
    for i, row in enumerate(table_key):
        if len(row) != 4:
            raise ValueError(f"table[{i}] must have 4 elements (rx, ry, cj, dj)")
        rx, ry, cj, dj = row
        if type(rx) is not int or type(ry) is not int or not (0 <= rx < ECCP131_P and 0 <= ry < ECCP131_P):
            raise ValueError(f"table[{i}] coordinates out of field range")
        if type(cj) is not int or type(dj) is not int or not (0 <= cj < ECCP131_N and 0 <= dj < ECCP131_N):
            raise ValueError(f"table[{i}] scalars out of group-order range")
    return table_key


def _normalize_replay_table(table) -> tuple:
    if len(table) != TABLE_LEN:
        raise ValueError(f"table must have exactly {TABLE_LEN} entries, got {len(table)}")
    table_key = tuple(tuple(row) for row in table)
    return _validate_table_tuple(table_key)


def _validate_start_override(start_override: tuple[int, int, tuple[int, int]]) -> tuple[int, int, tuple[int, int]]:
    if not isinstance(start_override, (tuple, list)) or len(start_override) != 3:
        raise ValueError("start_override must be a 3-tuple (a, b, (x, y))")
    a, b, pt = start_override
    if type(a) is not int or not (0 <= a < ECCP131_N):
        raise ValueError("start_override scalar a out of group-order range")
    if type(b) is not int or not (0 <= b < ECCP131_N):
        raise ValueError("start_override scalar b out of group-order range")
    if (not isinstance(pt, (tuple, list)) or len(pt) != 2 or
            type(pt[0]) is not int or type(pt[1]) is not int or
            not (0 <= pt[0] < ECCP131_P and 0 <= pt[1] < ECCP131_P)):
        raise ValueError("start_override point coordinates out of field range")
    return a, b, (pt[0], pt[1])


def _validate_replay_args(target_steps: int, w: int, table) -> tuple:
    if type(target_steps) is not int or not (0 <= target_steps <= UINT64_MAX):
        raise ValueError(f"target_steps must be an int in [0, {UINT64_MAX}]")
    if type(w) is not int or not (1 <= w <= 63):
        raise ValueError("w must be an int in [1, 63]")
    return _normalize_replay_table(table)


def replay_walk(seed_t: int, target_steps: int, table, w: int,
                q_point: tuple[int, int] = ECCP131_Q_POINT,
                tag: bytes = b"eccp131-v1",
                start_override: tuple[int, int, tuple[int, int]] | None = None):
    """Exact Python reference step function matching eccp131_cuda.cu bit-for-bit.

    Returns (x, y, a, b, branch_j, snap_x) after target_steps steps (or None on degeneracy).
    """
    table_key = _validate_replay_args(target_steps, w, table)
    if start_override is not None:
        a, b, pt = _validate_start_override(start_override)
    else:
        a, b, pt = derive_start(seed_t, q_point=q_point, tag=tag)
    xm = _to_mont(pt[0])
    j = (xm >> w) & TABLE_MASK
    snap_x = _snap_tag(xm, j)
    dp_mask = (1 << w) - 1

    for step in range(1, target_steps + 1):
        res = _step_one_point(pt, a, b, j, table_key, w)
        if res is None:
            return None
        pt, a, b, j, _ = res

        m = step & SNAP_MASK
        xm_cur = _to_mont(pt[0])
        x64 = xm_cur & UINT64_MAX
        stag = _snap_tag(xm_cur, j)
        if m == 0:
            snap_x = stag
        elif m <= SNAP_WINDOW and stag == snap_x:
            # Match GPU terminal priority: if the target step is already a DP,
            # terminate on the pre-escape DP rather than escaping the cycle.
            if not (step == target_steps and (x64 & dp_mask) == 0):
                esc = canonical_cycle_escape(pt, a, b, j, m, table_key, w)
                if esc is None:
                    return None
                pt, a, b, j, snap_x = esc

    return pt[0], pt[1], a, b, j, snap_x


class CpuReplayTableEntry(ctypes.Structure):
    _fields_ = [
        ("rx_m", ctypes.c_uint32 * 5),
        ("ry_m", ctypes.c_uint32 * 5),
        ("cj", ctypes.c_uint64 * 3),
        ("dj", ctypes.c_uint64 * 3),
    ]


_LIB_LOAD_LOCK = threading.Lock()
_CPU_REPLAY_LIB = None
_CPU_REPLAY_TRIED = False


def load_eccp131_cpu_replay_lib():
    """Load the optional fast C11 CPU replayer (libeccp131_cpu_replay.{dylib,so} / eccp131_cpu_replay.dll)."""
    global _CPU_REPLAY_LIB, _CPU_REPLAY_TRIED
    if _CPU_REPLAY_TRIED:
        return _CPU_REPLAY_LIB
    with _LIB_LOAD_LOCK:
        if _CPU_REPLAY_TRIED:
            return _CPU_REPLAY_LIB
        path = native_lib_path("eccp131_cpu_replay")
        if not path.exists():
            _CPU_REPLAY_TRIED = True
            return None
        try:
            lib = _load_cdll(path)
            lib.eccp131_cpu_replay_abi_version.argtypes = []
            lib.eccp131_cpu_replay_abi_version.restype = ctypes.c_uint32
            lib.eccp131_cpu_replay_walk_config.argtypes = []
            lib.eccp131_cpu_replay_walk_config.restype = ctypes.c_uint64
            abi = lib.eccp131_cpu_replay_abi_version()
            wcfg = lib.eccp131_cpu_replay_walk_config()
            if abi != 6 or wcfg != WALK_CONFIG_MAGIC:
                warnings.warn(
                    f"{path.name} ABI/config mismatch (got abi={abi}, walk_config={wcfg:#x}; "
                    f"expected abi=6, walk_config={WALK_CONFIG_MAGIC:#x}); "
                    "falling back to pure-Python replay (rebuild with `make`)",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _CPU_REPLAY_TRIED = True
                return None
            lib.eccp131_cpu_replay_walk.argtypes = [
                ctypes.POINTER(CpuReplayTableEntry),
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.eccp131_cpu_replay_walk.restype = ctypes.c_int
            lib.eccp131_cpu_step_slot.argtypes = [
                ctypes.POINTER(CpuReplayTableEntry),
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.eccp131_cpu_step_slot.restype = ctypes.c_int
            lib.eccp131_cpu_audit_dp_walk.argtypes = [
                ctypes.POINTER(CpuReplayTableEntry),
                ctypes.c_uint32,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.eccp131_cpu_audit_dp_walk.restype = ctypes.c_int
            _CPU_REPLAY_LIB = lib
            _CPU_REPLAY_TRIED = True
        except (OSError, AttributeError) as exc:
            warnings.warn(
                f"failed to load {path.name} ({exc}); falling back to pure-Python replay",
                RuntimeWarning,
                stacklevel=2,
            )
            _CPU_REPLAY_LIB = None
            _CPU_REPLAY_TRIED = True
        return _CPU_REPLAY_LIB


def _int_to_u192_c(v: int):
    return (ctypes.c_uint64 * 3)(
        v & 0xFFFFFFFFFFFFFFFF,
        (v >> 64) & 0xFFFFFFFFFFFFFFFF,
        (v >> 128) & 0xFFFFFFFFFFFFFFFF,
    )


def _u192_c_to_int(arr) -> int:
    return int(arr[0]) | (int(arr[1]) << 64) | (int(arr[2]) << 128)


@functools.lru_cache(maxsize=8)
def _marshal_cpu_replay_table(table_key: tuple):
    _validate_table_tuple(table_key)
    t_arr = (CpuReplayTableEntry * TABLE_LEN)()
    for i, (rx, ry, cj, dj) in enumerate(table_key):
        rxm = U160.from_int_28(_to_mont(rx))
        rym = U160.from_int_28(_to_mont(ry))
        for k in range(5):
            t_arr[i].rx_m[k] = rxm.v[k]
            t_arr[i].ry_m[k] = rym.v[k]
        t_arr[i].cj = _int_to_u192_c(cj)
        t_arr[i].dj = _int_to_u192_c(dj)
    return t_arr


def replay_walk_fast(seed_t: int, target_steps: int, table, w: int,
                     q_point: tuple[int, int] = ECCP131_Q_POINT,
                     tag: bytes = b"eccp131-v1",
                     start_override: tuple[int, int, tuple[int, int]] | None = None):
    """Fast C11 CPU walk replayer (~100x faster than Python), bit-identical to
    replay_walk() and eccp131_cuda.cu. Falls back to Python if native lib is absent."""
    table_key = _validate_replay_args(target_steps, w, table)
    if start_override is not None:
        a, b, pt = _validate_start_override(start_override)
    else:
        a, b, pt = derive_start(seed_t, q_point=q_point, tag=tag)
    lib = load_eccp131_cpu_replay_lib()
    if lib is None:
        return replay_walk(seed_t, target_steps, table_key, w,
                           q_point=q_point, tag=tag, start_override=(a, b, pt))

    t_arr = _marshal_cpu_replay_table(table_key)

    ix = U160.from_int_28(_to_mont(pt[0]))
    iy = U160.from_int_28(_to_mont(pt[1]))
    ia = _int_to_u192_c(a % ECCP131_N)
    ib = _int_to_u192_c(b % ECCP131_N)
    ox = (ctypes.c_uint32 * 5)()
    oy = (ctypes.c_uint32 * 5)()
    oa = (ctypes.c_uint64 * 3)()
    ob = (ctypes.c_uint64 * 3)()
    oj = ctypes.c_uint32(0)
    osnap = ctypes.c_uint64(0)

    rc = lib.eccp131_cpu_replay_walk(
        t_arr, w, target_steps,
        ix.v, iy.v, ia, ib,
        ox, oy, oa, ob,
        ctypes.byref(oj), ctypes.byref(osnap),
    )
    if rc != 0:
        return None
    x_norm = sum(int(ox[k]) << (32 * k) for k in range(5))
    y_norm = sum(int(oy[k]) << (32 * k) for k in range(5))
    return x_norm, y_norm, _u192_c_to_int(oa), _u192_c_to_int(ob), int(oj.value), int(osnap.value)


def solve_collision(dp1: dict, dp2: dict, table, w: int,
                    q_point: tuple[int, int] = ECCP131_Q_POINT,
                    tag: bytes = b"eccp131-v1",
                    start_overrides: dict | None = None) -> int | None:
    """Replay two colliding DP walks from their seeds and recover l with l*P == Q."""
    ov1 = start_overrides.get(dp1["t"]) if start_overrides else None
    ov2 = start_overrides.get(dp2["t"]) if start_overrides else None
    r1 = replay_walk_fast(dp1["t"], dp1["steps"], table, w, q_point=q_point, tag=tag, start_override=ov1)
    r2 = replay_walk_fast(dp2["t"], dp2["steps"], table, w, q_point=q_point, tag=tag, start_override=ov2)
    if r1 is None or r2 is None:
        return None
    x1, y1, a1, b1, _, _ = r1
    x2, y2, a2, b2, _, _ = r2
    if (x1, y1) != (dp1["x"], dp1["y"]) or (x2, y2) != (dp2["x"], dp2["y"]):
        raise RuntimeError("Replay mismatch against GPU distinguished point")
    if (x1, y1) != (x2, y2):
        return None
    db = (b2 - b1) % ECCP131_N
    if db == 0:
        return None
    secret = ((a1 - a2) * pow(db, -1, ECCP131_N)) % ECCP131_N
    if ECCP131_CURVE.mul(secret, ECCP131_P_POINT) == q_point:
        return secret
    return None


def _write_all_unbuffered(fh, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = fh.write(view[written:])
        if n is None or n <= 0:
            raise OSError("short write to checkpoint file")
        written += n


def _read_exact(fh, n: int) -> bytes:
    """Looping read of up to n bytes from raw/buffered streams so partial syscalls
    (e.g. on network filesystems or pipes) cannot masquerade as premature EOF."""
    if n <= 0:
        return b""
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        part = fh.read(rem)
        if part is None:
            raise BlockingIOError(errno.EAGAIN, "non-blocking stream returned None during checkpoint read")
        if part == b"":
            break
        chunks.append(part)
        rem -= len(part)
    return b"".join(chunks)


def _read_into_exact(fh, dst: bytearray) -> int:
    """Looping read covering the entire destination buffer (including buffers >2 GiB)
    until full or true EOF."""
    mv = memoryview(dst)
    off = 0
    total = len(mv)
    while off < total:
        step = min(total - off, 1 << 28)
        if hasattr(fh, "readinto"):
            n = fh.readinto(mv[off:off + step])
            if n is None:
                raise BlockingIOError(errno.EAGAIN, "non-blocking stream returned None during checkpoint readinto")
            if n < 0:
                raise OSError("negative byte count from checkpoint readinto")
        else:
            part = fh.read(step)
            if part is None:
                raise BlockingIOError(errno.EAGAIN, "non-blocking stream returned None during checkpoint read")
            n = len(part)
            if n:
                mv[off:off + n] = part
        if n == 0:
            break
        off += n
    return off


_IGNORED_DIR_FSYNC_ERRNOS = frozenset(
    code
    for name in ("EINVAL", "ENOTSUP", "EOPNOTSUPP", "EBADF", "EISDIR", "EACCES", "EPERM")
    if (code := getattr(errno, name, None)) is not None
)
_IGNORED_FILE_FSYNC_ERRNOS = frozenset(
    code
    for name in ("EINVAL", "ENOTSUP", "EOPNOTSUPP")
    if (code := getattr(errno, name, None)) is not None
)


def _fsync_parent_dir(path: Path) -> None:
    """Synchronize the parent directory after atomic os.replace(), tolerating only
    filesystems/permissions that disallow directory fsync while propagating storage I/O errors."""
    if sys.platform == "win32" or not hasattr(os, "O_RDONLY"):
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dfd = None
    try:
        dfd = os.open(str(path.parent), flags)
        os.fsync(dfd)
    except OSError as exc:
        if exc.errno not in _IGNORED_DIR_FSYNC_ERRNOS:
            raise
    finally:
        if dfd is not None:
            try:
                os.close(dfd)
            except OSError:
                pass


def _is_torn_dp_json_prefix(raw: bytes) -> bool:
    """Return True iff ``raw`` (at least 5 bytes starting with ``b'{\"t\":'``) is a strict
    canonical ASCII prefix of ``{\"t\": <uint64>, \"steps\": <uint64>, \"x\": <fp>, \"y\": <fp>}``
    interrupted mid-write (rejecting leading zeros and out-of-range integer prefixes)."""
    if len(raw) < 5 or not raw.startswith(b'{"t":') or not all(0x20 <= b <= 0x7E for b in raw):
        return False
    s = raw.decode("ascii")
    n = len(s)
    pos = 0

    def _match_lit(lit: str) -> tuple[bool, bool]:
        nonlocal pos
        rem = n - pos
        if rem <= len(lit):
            ok = lit.startswith(s[pos:])
            pos = n
            return ok, True
        if not s.startswith(lit, pos):
            return False, True
        pos += len(lit)
        return True, False

    def _match_opt_space_and_bounded_uint(max_val: int) -> tuple[bool, bool]:
        nonlocal pos
        if pos < n and s[pos] == " ":
            pos += 1
        if pos == n:
            return True, True
        start = pos
        while pos < n and "0" <= s[pos] <= "9":
            pos += 1
        digits_len = pos - start
        if digits_len == 0:
            return False, True
        if s[start] == "0" and digits_len > 1:
            return False, True
        if digits_len > 40 or int(s[start:pos]) > max_val:
            return False, True
        return True, (pos == n)

    field_specs = (
        ('{"t":', UINT64_MAX),
        (',"steps":', UINT64_MAX),
        (',"x":', ECCP131_P - 1),
        (',"y":', ECCP131_P - 1),
    )
    for idx_key, (lit, max_val) in enumerate(field_specs):
        if idx_key > 0:
            if s[pos] != ",":
                return False
            pos += 1
            if pos == n:
                return True
            if s[pos] == " ":
                pos += 1
                if pos == n:
                    return True
            lit = lit[1:]
        ok, done = _match_lit(lit)
        if not ok or done:
            return ok
        ok, done = _match_opt_space_and_bounded_uint(max_val)
        if not ok or done:
            return ok
    return False


def _solver_config_digest(
    w: int,
    q_point: tuple[int, int],
    tag: bytes,
    table: tuple,
    walk_config_magic: int | None = None,
) -> bytes:
    """Deterministic 32-byte SHA-256 digest binding walk parameters, target Q, tag, and walk table."""
    magic = WALK_CONFIG_MAGIC if walk_config_magic is None else int(walk_config_magic)
    tag_b = bytes(tag)
    h = hashlib.sha256()
    h.update(struct.pack("<QI", magic, w))
    h.update(q_point[0].to_bytes(20, "little"))
    h.update(q_point[1].to_bytes(20, "little"))
    h.update(struct.pack("<I", len(tag_b)))
    h.update(tag_b)
    for rx, ry, cj, dj in table:
        h.update(rx.to_bytes(20, "little"))
        h.update(ry.to_bytes(20, "little"))
        h.update(cj.to_bytes(20, "little"))
        h.update(dj.to_bytes(20, "little"))
    return h.digest()


_DPBIN_MAGIC = b"ECCP131DP\x01"
_DPBIN_HDR_STRUCT = struct.Struct("<10sHQ8sI")   # 32-byte header
_DPBIN_REC_STRUCT = struct.Struct("<QQQQQQI")    # 52-byte lossless CRC-checked DP record
_DPBIN_CRC_INPUT = struct.Struct("<QQQQQQB")

_SLOT_CKPT_MAGIC = b"ECCP131SLOTS\x01\x00\x00\x00"
_SLOT_CKPT_HDR_STRUCT = struct.Struct("<16sQIIIIQQQQ32s")  # 104-byte header


class AsyncDpSink:
    """Background CPU worker thread for non-blocking DP persistence, callbacks,
    and collision replay so the GPU dispatch loop never stalls on host I/O."""

    _ACTIVE_CHECKPOINTS_LOCK = threading.Lock()
    _ACTIVE_CHECKPOINT_PATHS: set[Path] = set()
    _ACTIVE_CHECKPOINT_INODES: set[tuple[int, int]] = set()
    _ACTIVE_SLOT_SAVES: set[Path] = set()

    def __init__(self, table, w: int = DEFAULT_DP_WIDTH, q_point: tuple[int, int] = ECCP131_Q_POINT,
                 tag: bytes = b"eccp131-v1", checkpoint_path: str | Path | None = None,
                 on_dp=None, start_overrides: dict | None = None,
                 track_collisions: bool = True, max_queue_batches: int = 64,
                 checkpoint_format: str = "auto"):
        if type(w) is not int or not (1 <= w <= 63):
            raise ValueError("w must be an int in [1, 63]")
        if type(max_queue_batches) is not int or max_queue_batches < 0:
            raise ValueError("max_queue_batches must be an int >= 0")
        if on_dp is not None and not callable(on_dp):
            raise TypeError("on_dp must be callable")
        if checkpoint_format not in ("auto", "jsonl", "binary"):
            raise ValueError("checkpoint_format must be 'auto', 'jsonl', or 'binary'")
        if not isinstance(tag, (bytes, bytearray)):
            raise TypeError("tag must be bytes")
        _validate_q_point(q_point)
        self.table = _normalize_replay_table(table)
        self.w = w
        self.q_point = q_point
        self.tag = bytes(tag)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        if checkpoint_format == "auto":
            if self.checkpoint_path is not None and self.checkpoint_path.suffix.lower() in (".dpbin", ".bin"):
                self.checkpoint_format = "binary"
            else:
                self.checkpoint_format = "jsonl"
        else:
            self.checkpoint_format = checkpoint_format
        self._cfg_digest = _solver_config_digest(self.w, self.q_point, self.tag, self.table)
        self.on_dp = on_dp
        self.start_overrides = start_overrides
        self.track_collisions = bool(track_collisions)
        self.dp_table: dict[int, dict] = {}
        self.solution: int | None = None
        self.error: BaseException | None = None
        self.processed = 0
        self.recovered_records = 0
        self.rollback_failed = False
        self.rollback_state_unknown = False
        self.unprocessed_dps: list[dict] = []
        self.persisted_unprocessed_dps: list[dict] = []
        self._q: queue.Queue = queue.Queue(maxsize=max_queue_batches)
        self._submit_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._fsync_lock = threading.Lock()
        self._closed = False
        self._failed = False
        self._registered_path: Path | None = None
        self._registered_inode: tuple[int, int] | None = None
        # Open checkpoint synchronously, exclusively locked, and unbuffered so
        # path/permission/contention errors fail fast, torn crash tails are repaired,
        # and failed writes leave no userspace buffer to flush on close().
        self._fh = None
        if self.checkpoint_path is not None:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            res_path = self.checkpoint_path.resolve(strict=False)
            fh = open(self.checkpoint_path, "a+b", buffering=0)
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                inode_key: tuple[int, int] | None = None
                if hasattr(fh, "fileno"):
                    try:
                        st_fh = os.fstat(fh.fileno())
                        if st_fh.st_ino != 0:
                            inode_key = (int(st_fh.st_dev), int(st_fh.st_ino))
                    except OSError:
                        inode_key = None
                with self._ACTIVE_CHECKPOINTS_LOCK:
                    if (res_path in self._ACTIVE_CHECKPOINT_PATHS or
                            res_path in self._ACTIVE_SLOT_SAVES or
                            (inode_key is not None and inode_key in self._ACTIVE_CHECKPOINT_INODES)):
                        raise BlockingIOError(errno.EAGAIN, f"Checkpoint {self.checkpoint_path} is already in use")
                    self._ACTIVE_CHECKPOINT_PATHS.add(res_path)
                    self._registered_path = res_path
                    if inode_key is not None:
                        self._ACTIVE_CHECKPOINT_INODES.add(inode_key)
                        self._registered_inode = inode_key
                if checkpoint_format == "auto" and self.checkpoint_format == "jsonl":
                    fh.seek(0)
                    if _read_exact(fh, len(_DPBIN_MAGIC)) == _DPBIN_MAGIC:
                        self.checkpoint_format = "binary"
                if self.checkpoint_format == "binary":
                    self._recover_and_load_binary_checkpoint(fh)
                else:
                    self._recover_and_load_checkpoint(fh)
            except BaseException:
                self._unregister_active_checkpoint()
                fh.close()
                raise
            self._fh = fh
        self._gc_state: list = [self._fh, self._registered_path, self._registered_inode]
        self._finalizer = weakref.finalize(
            self, AsyncDpSink._finalize_gc, self._q, self._fsync_lock, self._gc_state
        )
        self._thread = threading.Thread(
            target=AsyncDpSink._worker_entry,
            args=(weakref.ref(self), self._q, self._fsync_lock, self._gc_state),
            name="eccp131-dp-sink",
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            self._finalizer.detach()
            self._gc_state[0] = None
            self._gc_state[1] = None
            self._gc_state[2] = None
            self._unregister_active_checkpoint()
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            raise

    @staticmethod
    def _finalize_gc(q: queue.Queue, fsync_lock: threading.Lock, gc_state: list) -> None:
        with fsync_lock:
            fh, reg_path, reg_inode = gc_state
            gc_state[0] = None
            gc_state[1] = None
            gc_state[2] = None
            with AsyncDpSink._ACTIVE_CHECKPOINTS_LOCK:
                if reg_path is not None:
                    AsyncDpSink._ACTIVE_CHECKPOINT_PATHS.discard(reg_path)
                if reg_inode is not None:
                    AsyncDpSink._ACTIVE_CHECKPOINT_INODES.discard(reg_inode)
            if fh is not None:
                try:
                    fh.close()
                except BaseException:
                    pass
        while True:
            try:
                q.put_nowait(None)
                break
            except queue.Full:
                try:
                    q.get_nowait()
                    q.task_done()
                except queue.Empty:
                    pass

    def _unregister_active_checkpoint(self) -> None:
        with self._ACTIVE_CHECKPOINTS_LOCK:
            if self._registered_path is not None:
                self._ACTIVE_CHECKPOINT_PATHS.discard(self._registered_path)
                self._registered_path = None
            if self._registered_inode is not None:
                self._ACTIVE_CHECKPOINT_INODES.discard(self._registered_inode)
                self._registered_inode = None

    def _make_dpbin_header(self) -> bytes:
        body = struct.pack("<10sHQ8s", _DPBIN_MAGIC, self.w, WALK_CONFIG_MAGIC, self._cfg_digest[:8])
        crc = zlib.crc32(body) & UINT32_MAX
        return _DPBIN_HDR_STRUCT.pack(_DPBIN_MAGIC, self.w, WALK_CONFIG_MAGIC, self._cfg_digest[:8], crc)

    @staticmethod
    def _pack_validated_dpbin_record(dp: dict) -> bytes:
        t = dp["t"]
        steps = dp["steps"]
        x = dp["x"]
        y = dp["y"]
        x_lo = x & UINT64_MAX
        x_mid = (x >> 64) & UINT64_MAX
        y_lo = y & UINT64_MAX
        y_mid = (y >> 64) & UINT64_MAX
        hi6 = ((x >> 128) & 0x7) | (((y >> 128) & 0x7) << 3)
        crc26 = (zlib.crc32(_DPBIN_CRC_INPUT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6)) & UINT32_MAX) >> 6
        return _DPBIN_REC_STRUCT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6 | (crc26 << 6))

    def _pack_dpbin_record(self, rec: object) -> bytes:
        return self._pack_validated_dpbin_record(self._validate_checkpoint_dp(rec))

    @staticmethod
    def _unpack_dpbin_record(raw52: bytes) -> tuple[bool, dict | None]:
        t, steps, x_lo, x_mid, y_lo, y_mid, meta = _DPBIN_REC_STRUCT.unpack(raw52)
        hi6 = meta & 0x3F
        crc_stored = meta >> 6
        crc_calc = (zlib.crc32(_DPBIN_CRC_INPUT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6)) & UINT32_MAX) >> 6
        if crc_calc != crc_stored:
            return False, None
        x = x_lo | (x_mid << 64) | ((hi6 & 0x7) << 128)
        y = y_lo | (y_mid << 64) | (((hi6 >> 3) & 0x7) << 128)
        return True, {"t": t, "steps": steps, "x": x, "y": y}

    def _recover_and_load_binary_checkpoint(self, fh) -> None:
        """Stream-validate a binary .dpbin checkpoint in bounded chunks, truncate
        any torn trailing crash record, reject foreign/incompatible headers without
        modifying existing bytes, and reload DPs when track_collisions=True."""
        exp_hdr = self._make_dpbin_header()
        hdr_sz = _DPBIN_HDR_STRUCT.size
        rec_sz = _DPBIN_REC_STRUCT.size

        fh.seek(0, os.SEEK_END)
        file_sz = fh.tell()
        if file_sz == 0:
            _write_all_unbuffered(fh, exp_hdr)
            fh.flush()
            return

        fh.seek(0)
        hdr_raw = _read_exact(fh, hdr_sz)
        if len(hdr_raw) < hdr_sz:
            if (file_sz < hdr_sz and len(hdr_raw) == file_sz and
                    len(hdr_raw) >= len(_DPBIN_MAGIC) and hdr_raw == exp_hdr[:len(hdr_raw)]):
                fh.truncate(0)
                fh.seek(0)
                _write_all_unbuffered(fh, exp_hdr)
                fh.flush()
                return
            raise ValueError(f"Invalid or foreign binary DP header in {self.checkpoint_path}")

        if hdr_raw != exp_hdr:
            magic, fw, fcfg, fhash, fcrc = _DPBIN_HDR_STRUCT.unpack(hdr_raw)
            body_crc = zlib.crc32(hdr_raw[:hdr_sz - 4]) & UINT32_MAX
            if magic != _DPBIN_MAGIC or fcrc != body_crc:
                raise ValueError(f"Invalid or corrupt binary DP header in {self.checkpoint_path}")
            raise ValueError(
                f"Binary DP checkpoint config mismatch in {self.checkpoint_path} "
                f"(file w={fw}, walk_cfg={fcfg:#x}, cfg={fhash.hex()}; "
                f"solver w={self.w}, walk_cfg={WALK_CONFIG_MAGIC:#x}, cfg={self._cfg_digest[:8].hex()})"
            )

        valid_end = hdr_sz
        bytes_read = hdr_sz
        rec_no = 0
        collisions: list[tuple[dict, dict]] = []
        buf = bytearray()
        chunk_bytes = rec_sz * 1024

        def _record_valid_dp(rec: dict) -> None:
            self.recovered_records += 1
            if not self.track_collisions:
                return
            prev = self.dp_table.get(rec["x"])
            if prev is not None and prev["t"] != rec["t"]:
                collisions.append((prev, rec))
            else:
                self.dp_table[rec["x"]] = rec

        while True:
            chunk = fh.read(chunk_bytes)
            if chunk is None:
                raise BlockingIOError(
                    errno.EAGAIN, f"Non-blocking stream returned None while reading {self.checkpoint_path}"
                )
            if chunk:
                bytes_read += len(chunk)
                buf.extend(chunk)
            elif bytes_read != file_sz:
                raise OSError(
                    f"Premature EOF while reading {self.checkpoint_path} (read {bytes_read} of {file_sz} bytes)"
                )
            # Keep at most the final full record in buf until EOF is confirmed so a
            # torn 52-byte trailing sector write can be distinguished from mid-file corruption.
            limit = len(buf) - rec_sz if chunk else len(buf)
            off = 0
            while off + rec_sz <= limit:
                raw_rec = bytes(buf[off:off + rec_sz])
                off += rec_sz
                rec_no += 1
                is_last_at_eof = (not chunk) and (valid_end + rec_sz == file_sz) and (off == len(buf))
                crc_ok, rec_obj = self._unpack_dpbin_record(raw_rec)
                if not crc_ok:
                    if is_last_at_eof:
                        fh.truncate(valid_end)
                        buf.clear()
                        off = 0
                        break
                    raise ValueError(
                        f"Corrupt binary DP record (CRC mismatch) at record {rec_no} of {self.checkpoint_path}"
                    )
                try:
                    rec = self._validate_checkpoint_dp(rec_obj)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid binary DP record at record {rec_no} of {self.checkpoint_path}: {exc}"
                    ) from exc
                valid_end += rec_sz
                _record_valid_dp(rec)
            if off:
                del buf[:off]
            if not chunk:
                if buf:
                    # Partial trailing crash record (1..51 bytes): truncate cleanly to valid_end
                    buf.clear()
                    fh.truncate(valid_end)
                break

        fh.seek(0, os.SEEK_END)
        for prev, dp in collisions:
            sol = solve_collision(
                prev, dp, self.table, self.w,
                q_point=self.q_point, tag=self.tag,
                start_overrides=self.start_overrides,
            )
            if sol is not None:
                self.solution = sol

    def _validate_checkpoint_dp(self, rec: object) -> dict:
        if not isinstance(rec, dict) or len(rec) != 4 or not {"t", "steps", "x", "y"}.issubset(rec):
            raise ValueError("missing or unexpected DP fields")
        t = rec["t"]
        steps = rec["steps"]
        x = rec["x"]
        y = rec["y"]
        if (type(t) is not int or type(steps) is not int or
                type(x) is not int or type(y) is not int):
            raise ValueError("DP fields must be exact ints")
        if not (0 <= t <= UINT64_MAX and 0 <= steps <= UINT64_MAX):
            raise ValueError("DP t/steps out of uint64 range")
        if not (0 <= x < ECCP131_P and 0 <= y < ECCP131_P):
            raise ValueError("DP x/y out of field range")
        if not ECCP131_CURVE.on_curve((x, y)) or (_to_mont(y) & 1) != 0:
            raise ValueError("DP point is not a canonical even-y_m ECCp-131 curve point")
        if (_to_mont(x) & ((1 << self.w) - 1)) != 0:
            raise ValueError(f"DP record does not satisfy w={self.w} distinguished-point mask")
        return rec

    @staticmethod
    def _check_json_delimiter_budget(raw_line: bytes) -> None:
        """Bound JSON token fanout in O(1) memory before json.loads() so malformed
        <=64 KiB inputs (e.g. arrays of thousands of empty dicts) cannot allocate >1 MB."""
        if (raw_line.count(b"{") > 1 or raw_line.count(b"}") > 1 or
                b"[" in raw_line or b"]" in raw_line or raw_line.count(b",") > 3):
            raise ValueError("JSONL line exceeds flat 4-field DP delimiter budget")

    def _recover_and_load_checkpoint(self, fh) -> None:
        """Stream-validate persisted JSONL records in bounded 64 KiB chunks (<1 MB peak
        traced Python memory, 64 KiB per-line cap including newline), repair torn trailing
        crash records while preserving non-checkpoint files, normalize a complete newline-less
        final DP, and when track_collisions=True, reload valid DPs into dp_table."""
        fh.seek(0, os.SEEK_END)
        file_sz = fh.tell()
        fh.seek(0)
        buf = bytearray()
        valid_end = 0
        bytes_read = 0
        line_no = 0
        max_record_bytes = 65536
        collisions: list[tuple[dict, dict]] = []

        def _record_valid_dp(rec: dict) -> None:
            self.recovered_records += 1
            if not self.track_collisions:
                return
            prev = self.dp_table.get(rec["x"])
            if prev is not None and prev["t"] != rec["t"]:
                collisions.append((prev, rec))
            else:
                self.dp_table[rec["x"]] = rec

        while True:
            chunk = fh.read(65536)
            if chunk is None:
                raise BlockingIOError(
                    errno.EAGAIN, f"Non-blocking stream returned None while reading {self.checkpoint_path}"
                )
            if chunk:
                bytes_read += len(chunk)
                buf.extend(chunk)
            elif bytes_read != file_sz:
                raise OSError(
                    f"Premature EOF while reading {self.checkpoint_path} (read {bytes_read} of {file_sz} bytes)"
                )
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                if nl + 1 > max_record_bytes:
                    raise ValueError(
                        f"Oversized JSONL record (>64 KiB) at line {line_no + 1} of {self.checkpoint_path}"
                    )
                raw_line = bytes(buf[:nl + 1])
                del buf[:nl + 1]
                line_no += 1
                if not raw_line.strip():
                    if self.recovered_records == 0:
                        raise ValueError(
                            f"Corrupt or foreign JSONL checkpoint in {self.checkpoint_path}"
                        )
                    valid_end += len(raw_line)
                    continue
                self._check_json_delimiter_budget(raw_line)
                try:
                    rec_obj = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"Corrupt JSONL record at line {line_no} of {self.checkpoint_path}"
                    ) from exc
                try:
                    rec = self._validate_checkpoint_dp(rec_obj)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid DP record at line {line_no} of {self.checkpoint_path}: {exc}"
                    ) from exc
                valid_end += len(raw_line)
                _record_valid_dp(rec)

            # A newline-terminated line of <= 65536 bytes has at most 65535 non-newline bytes.
            if len(buf) + 1 > max_record_bytes:
                raise ValueError(
                    f"Oversized JSONL record (>64 KiB) at line {line_no + 1} of {self.checkpoint_path}"
                )
            if not chunk:
                if buf:
                    raw_line = bytes(buf)
                    buf.clear()
                    line_no += 1
                    if not raw_line.strip():
                        if self.recovered_records > 0:
                            fh.truncate(valid_end)
                        else:
                            raise ValueError(
                                f"Corrupt or foreign JSONL checkpoint in {self.checkpoint_path}"
                            )
                    else:
                        try:
                            text = raw_line.decode("utf-8")
                            if (raw_line.count(b"{") != raw_line.count(b"}") or
                                    raw_line.count(b"[") != raw_line.count(b"]")):
                                raise json.JSONDecodeError(
                                    "unbalanced JSON delimiters in trailing fragment", text, 0
                                )
                            self._check_json_delimiter_budget(raw_line)
                            rec_obj = json.loads(text)
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            if self.recovered_records > 0 or (
                                    valid_end == 0 and _is_torn_dp_json_prefix(raw_line)):
                                fh.truncate(valid_end)
                            else:
                                raise ValueError(
                                    f"Corrupt or foreign JSONL checkpoint in {self.checkpoint_path}"
                                ) from exc
                        else:
                            try:
                                rec = self._validate_checkpoint_dp(rec_obj)
                            except ValueError as exc:
                                raise ValueError(
                                    f"Invalid DP record at line {line_no} of {self.checkpoint_path}: {exc}"
                                ) from exc
                            fh.seek(valid_end + len(raw_line))
                            _write_all_unbuffered(fh, b"\n")
                            fh.flush()
                            valid_end += len(raw_line) + 1
                            _record_valid_dp(rec)
                break

        fh.seek(0, os.SEEK_END)
        for prev, dp in collisions:
            sol = solve_collision(
                prev, dp, self.table, self.w,
                q_point=self.q_point, tag=self.tag,
                start_overrides=self.start_overrides,
            )
            if sol is not None:
                self.solution = sol

    def submit(self, dps: list[dict]) -> None:
        if threading.current_thread() is self._thread:
            raise RuntimeError("Cannot call submit() from AsyncDpSink worker thread")
        with self._submit_lock:
            with self._lifecycle_lock:
                if self._closed:
                    raise RuntimeError("AsyncDpSink is closed")
                if self._failed:
                    raise self.error if self.error is not None else RuntimeError("AsyncDpSink failed")
            if not dps:
                return
            item = [dict(dp) for dp in dps]
            while True:
                try:
                    self._q.put(item, timeout=0.05)
                    return
                except queue.Full:
                    with self._lifecycle_lock:
                        if self._closed:
                            raise RuntimeError("AsyncDpSink is closed")
                        if self._failed:
                            raise self.error if self.error is not None else RuntimeError("AsyncDpSink failed")

    @staticmethod
    def _try_file_end(fh) -> int | None:
        try:
            fh.seek(0, os.SEEK_END)
            return int(fh.tell())
        except BaseException:
            pass
        if hasattr(fh, "fileno"):
            try:
                return int(os.fstat(fh.fileno()).st_size)
            except BaseException:
                pass
        return None

    def _apply_dp_in_memory(self, dp: dict) -> None:
        if self.on_dp is not None:
            self.on_dp(dict(dp))
        if self.track_collisions:
            prev = self.dp_table.get(dp["x"])
            if prev is not None and prev["t"] != dp["t"]:
                sol = solve_collision(
                    prev, dp, self.table, self.w,
                    q_point=self.q_point, tag=self.tag,
                    start_overrides=self.start_overrides,
                )
                if sol is not None:
                    self.solution = sol
            else:
                self.dp_table[dp["x"]] = dp

    def _close_fh_under_fsync_lock(self) -> None:
        with self._fsync_lock:
            fh = self._fh
            self._fh = None
            gc_state = getattr(self, "_gc_state", None)
            if gc_state is not None:
                gc_state[0] = None
                gc_state[1] = None
                gc_state[2] = None
            self._unregister_active_checkpoint()
            if fh is not None:
                try:
                    fh.close()
                except BaseException as exc:
                    with self._lifecycle_lock:
                        if self.error is None:
                            self.error = exc
                        self._failed = True
        fin = getattr(self, "_finalizer", None)
        if fin is not None:
            fin.detach()

    @staticmethod
    def _worker_entry(self_ref: weakref.ReferenceType, q: queue.Queue,
                      fsync_lock: threading.Lock, gc_state: list) -> None:
        try:
            while True:
                batch = q.get()
                sink = self_ref()
                if batch is None or sink is None:
                    try:
                        if sink is not None:
                            sink._close_fh_under_fsync_lock()
                    finally:
                        sink = None
                        q.task_done()
                    break
                try:
                    sink._process_one_batch(batch)
                finally:
                    sink = None
                    q.task_done()
        finally:
            sink = self_ref()
            if sink is not None:
                sink._close_fh_under_fsync_lock()
                sink = None
            else:
                AsyncDpSink._finalize_gc(q, fsync_lock, gc_state)

    def _process_one_batch(self, batch: list[dict]) -> None:
        if self._failed:
            self.unprocessed_dps.extend(batch)
            return
        fh = self._fh
        batch_exc: BaseException | None = None
        try:
            if fh is None:
                for idx, dp in enumerate(batch):
                    try:
                        self._apply_dp_in_memory(dp)
                        self.processed += 1
                    except BaseException as exc:
                        self.unprocessed_dps.extend(batch[idx:])
                        batch_exc = exc
                        break
            else:
                is_bin = (self.checkpoint_format == "binary")
                staged: list[tuple[int, dict, bytes, int]] = []
                cum_bytes = 0
                val_fail_idx: int | None = None
                for idx, raw_dp in enumerate(batch):
                    try:
                        dp = self._validate_checkpoint_dp(raw_dp)
                        if is_bin:
                            rec_bytes = self._pack_validated_dpbin_record(dp)
                        else:
                            rec_bytes = (
                                json.dumps({"t": dp["t"], "steps": dp["steps"], "x": dp["x"], "y": dp["y"]}) + "\n"
                            ).encode("utf-8")
                        cum_bytes += len(rec_bytes)
                        staged.append((idx, dp, rec_bytes, cum_bytes))
                    except BaseException as exc:
                        val_fail_idx = idx
                        batch_exc = exc
                        break

                start_pos = 0
                if staged:
                    with self._fsync_lock:
                        try:
                            fh.seek(0, os.SEEK_END)
                            start_pos = fh.tell()
                        except BaseException as exc:
                            self.unprocessed_dps.extend(batch[i] for i, _, _, _ in staged)
                            if val_fail_idx is not None:
                                self.unprocessed_dps.extend(batch[val_fail_idx:])
                                val_fail_idx = None
                            batch_exc = exc
                            staged = []

                        if staged:
                            try:
                                payload = b"".join(rb for _, _, rb, _ in staged)
                                _write_all_unbuffered(fh, payload)
                                fh.flush()
                            except BaseException as exc:
                                persisted_k = 0
                                size_known = True
                                try:
                                    fh.truncate(start_pos)
                                    fh.seek(start_pos)
                                except BaseException as rb_exc:
                                    self.rollback_failed = True
                                    cur_end = self._try_file_end(fh)
                                    if cur_end is None:
                                        size_known = False
                                        self.rollback_state_unknown = True
                                        if hasattr(exc, "add_note"):
                                            exc.add_note(
                                                f"rollback truncate({start_pos}) failed ({rb_exc!r}) and "
                                                "post-error file length could not be determined; "
                                                "on-disk record count is unknown"
                                            )
                                    else:
                                        written_n = max(0, cur_end - start_pos)
                                        for _, _, _, end_off in staged:
                                            if end_off <= written_n:
                                                persisted_k += 1
                                            else:
                                                break
                                        if hasattr(exc, "add_note"):
                                            exc.add_note(
                                                f"rollback truncate({start_pos}) failed ({rb_exc!r}); "
                                                f"{persisted_k}/{len(staged)} complete unprocessed records "
                                                "remain physically on disk in persisted_unprocessed_dps"
                                            )
                                if size_known and persisted_k > 0:
                                    self.persisted_unprocessed_dps.extend(
                                        batch[i] for i, _, _, _ in staged[:persisted_k]
                                    )
                                    self.unprocessed_dps.extend(
                                        batch[i] for i, _, _, _ in staged[persisted_k:]
                                    )
                                else:
                                    self.unprocessed_dps.extend(batch[i] for i, _, _, _ in staged)
                                if val_fail_idx is not None:
                                    self.unprocessed_dps.extend(batch[val_fail_idx:])
                                    val_fail_idx = None
                                batch_exc = exc
                                staged = []

                if staged:
                    committed_end = start_pos
                    for k, (idx, dp, _, end_off) in enumerate(staged):
                        try:
                            self._apply_dp_in_memory(dp)
                            committed_end = start_pos + end_off
                            self.processed += 1
                        except BaseException as exc:
                            persisted_extra = 0
                            size_known = True
                            with self._fsync_lock:
                                try:
                                    fh.truncate(committed_end)
                                    fh.seek(committed_end)
                                except BaseException as rb_exc:
                                    self.rollback_failed = True
                                    cur_end = self._try_file_end(fh)
                                    if cur_end is None:
                                        size_known = False
                                        self.rollback_state_unknown = True
                                        if hasattr(exc, "add_note"):
                                            exc.add_note(
                                                f"callback rollback truncate({committed_end}) failed ({rb_exc!r}) "
                                                "and post-error file length could not be determined; "
                                                "on-disk record count is unknown"
                                            )
                                    else:
                                        for _, _, _, tail_end_off in staged[k:]:
                                            if start_pos + tail_end_off <= cur_end:
                                                persisted_extra += 1
                                            else:
                                                break
                                        if hasattr(exc, "add_note"):
                                            exc.add_note(
                                                f"callback rollback truncate({committed_end}) failed ({rb_exc!r}); "
                                                f"{persisted_extra}/{len(staged) - k} unprocessed records "
                                                "remain physically on disk in persisted_unprocessed_dps"
                                            )
                            if size_known and persisted_extra > 0:
                                self.persisted_unprocessed_dps.extend(
                                    batch[i] for i, _, _, _ in staged[k:k + persisted_extra]
                                )
                                self.unprocessed_dps.extend(
                                    batch[i] for i, _, _, _ in staged[k + persisted_extra:]
                                )
                            else:
                                self.unprocessed_dps.extend(batch[i] for i, _, _, _ in staged[k:])
                            if val_fail_idx is not None:
                                self.unprocessed_dps.extend(batch[val_fail_idx:])
                                val_fail_idx = None
                            batch_exc = exc
                            break

                if val_fail_idx is not None:
                    self.unprocessed_dps.extend(batch[val_fail_idx:])
        except BaseException as exc:
            if batch_exc is None:
                batch_exc = exc
        finally:
            if batch_exc is not None:
                with self._lifecycle_lock:
                    if self.error is None:
                        self.error = batch_exc
                    self._failed = True

    def flush(self, fsync: bool = False) -> None:
        if threading.current_thread() is self._thread:
            raise RuntimeError("Cannot call flush() from AsyncDpSink worker thread")
        self._q.join()
        with self._fsync_lock:
            with self._lifecycle_lock:
                err = self.error
                closed = self._closed
            if err is not None:
                raise err
            if fsync and self.checkpoint_path is not None:
                fh = self._fh
                if fh is None or closed:
                    raise RuntimeError("AsyncDpSink closed before fsync completed")
                fh.flush()
                if hasattr(fh, "fileno"):
                    try:
                        os.fsync(fh.fileno())
                    except OSError as exc:
                        if exc.errno not in _IGNORED_FILE_FSYNC_ERRNOS:
                            raise

    def close(self) -> None:
        if threading.current_thread() is self._thread:
            raise RuntimeError("Cannot call close() from AsyncDpSink worker thread")
        with self._submit_lock:
            need_put = False
            with self._lifecycle_lock:
                if not self._closed:
                    self._closed = True
                    need_put = True
            if need_put:
                self._q.put(None)
        self._thread.join()
        if self.error is not None:
            raise self.error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
        return False


_ECCP131_LIB = None
_ECCP131_METAL_LIB = None
_ECCP131_VULKAN_LIB = None


def load_eccp131_cuda_lib():
    global _ECCP131_LIB
    if _ECCP131_LIB is not None:
        return _ECCP131_LIB
    with _LIB_LOAD_LOCK:
        if _ECCP131_LIB is None:
            path = native_lib_path("eccp131_cuda")
            lib = _load_cdll(path)
            try:
                lib.eccp131_cuda_abi_version.argtypes = []
                lib.eccp131_cuda_abi_version.restype = ctypes.c_uint32
                lib.eccp131_cuda_walk_config.argtypes = []
                lib.eccp131_cuda_walk_config.restype = ctypes.c_uint64
                lib.eccp131_cuda_params_size.argtypes = []
                lib.eccp131_cuda_params_size.restype = ctypes.c_uint32
            except AttributeError as exc:
                raise RuntimeError(f"{path.name} missing ABI symbols; rebuild CUDA library") from exc
            abi = lib.eccp131_cuda_abi_version()
            wcfg = lib.eccp131_cuda_walk_config()
            psz = lib.eccp131_cuda_params_size()
            if abi != 11 or wcfg != WALK_CONFIG_MAGIC or psz != ctypes.sizeof(EccP131Params):
                raise RuntimeError(
                    f"{path.name} ABI/config mismatch (got abi={abi}, walk_config={wcfg:#x}, "
                    f"params_size={psz}; expected abi=11, walk_config={WALK_CONFIG_MAGIC:#x}, "
                    f"params_size={ctypes.sizeof(EccP131Params)})"
                )
            lib.eccp131_cuda_device_count.argtypes = []
            lib.eccp131_cuda_device_count.restype = ctypes.c_int
            lib.eccp131_cuda_has_device.argtypes = []
            lib.eccp131_cuda_has_device.restype = ctypes.c_int
            lib.eccp131_cuda_recommended_threads.argtypes = []
            lib.eccp131_cuda_recommended_threads.restype = ctypes.c_uint32
            lib.eccp131_cuda_recommended_threads_for_device.argtypes = [ctypes.c_int]
            lib.eccp131_cuda_recommended_threads_for_device.restype = ctypes.c_uint32
            if hasattr(lib, "eccp131_cuda_device_compute_cap"):
                lib.eccp131_cuda_device_compute_cap.argtypes = [ctypes.c_int]
                lib.eccp131_cuda_device_compute_cap.restype = ctypes.c_uint32
            if hasattr(lib, "eccp131_cuda_recommended_batch"):
                lib.eccp131_cuda_recommended_batch.argtypes = []
                lib.eccp131_cuda_recommended_batch.restype = ctypes.c_uint32
            if hasattr(lib, "eccp131_cuda_recommended_batch_for_device"):
                lib.eccp131_cuda_recommended_batch_for_device.argtypes = [ctypes.c_int]
                lib.eccp131_cuda_recommended_batch_for_device.restype = ctypes.c_uint32
            lib.eccp131_cuda_context_device_id.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_context_device_id.restype = ctypes.c_int
            lib.eccp131_cuda_is_warpspec.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_is_warpspec.restype = ctypes.c_int
            lib.eccp131_cuda_is_phase_aligned.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_is_phase_aligned.restype = ctypes.c_int
            lib.eccp131_cuda_cycle_escapes.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_cycle_escapes.restype = ctypes.c_uint64
            lib.eccp131_cuda_set_cycle_escapes.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.eccp131_cuda_set_cycle_escapes.restype = ctypes.c_int
            lib.eccp131_cuda_export_slots.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.eccp131_cuda_export_slots.restype = ctypes.c_int
            lib.eccp131_cuda_import_slots.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.eccp131_cuda_import_slots.restype = ctypes.c_int
            lib.eccp131_cuda_create.argtypes = [
                ctypes.POINTER(EccP131Params),
                ctypes.POINTER(TableEntry131),
            ]
            lib.eccp131_cuda_create.restype = ctypes.c_void_p
            lib.eccp131_cuda_create_on_device.argtypes = [
                ctypes.POINTER(EccP131Params),
                ctypes.POINTER(TableEntry131),
                ctypes.c_int,
            ]
            lib.eccp131_cuda_create_on_device.restype = ctypes.c_void_p
            lib.eccp131_cuda_set_slot.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint8, ctypes.c_uint8,
            ]
            lib.eccp131_cuda_set_slot.restype = ctypes.c_int
            lib.eccp131_cuda_get_slot.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.eccp131_cuda_get_slot.restype = ctypes.c_int
            lib.eccp131_cuda_init_slots_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.eccp131_cuda_init_slots_batch.restype = ctypes.c_int
            lib.eccp131_cuda_events_ptr.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_events_ptr.restype = ctypes.c_void_p
            lib.eccp131_cuda_device_name.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_device_name.restype = ctypes.c_char_p
            lib.eccp131_cuda_run.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
            ]
            lib.eccp131_cuda_run.restype = ctypes.c_uint64
            lib.eccp131_cuda_destroy.argtypes = [ctypes.c_void_p]
            lib.eccp131_cuda_destroy.restype = None
            _ECCP131_LIB = lib
        return _ECCP131_LIB


def eccp131_cuda_device_count() -> int:
    if sys.platform == "darwin":
        return 0
    if not native_lib_path("eccp131_cuda").exists():
        return 0
    try:
        lib = load_eccp131_cuda_lib()
    except OSError:
        return 0
    return max(0, int(lib.eccp131_cuda_device_count()))


def recommended_batch_for_compute_cap(major: int, minor: int) -> int:
    """Return empirically optimal WarpSpec 15+1 M=3 batch size B for a CUDA compute capability.

    - Blackwell (sm_120+): B = 12 (native 64-bit Pornin XGCD finishes ahead of the 15 walker warps).
    - Ada Lovelace (sm_89): B = 16 (+4.7% on RTX 4090 by amortizing the inverter warp across 16 walks;
      working set fits comfortably in Ada's 32-72 MB L2 cache).
    - Other architectures (Ampere sm_80/86, Hopper sm_90, fallback): B = 12.
    """
    if type(major) is not int or type(minor) is not int or major <= 0 or minor < 0:
        raise ValueError(f"invalid compute capability: ({major!r}, {minor!r})")
    if major == 8 and minor == 9:
        return ADA_SM89_BATCH_PER_THREAD
    return DEFAULT_BATCH_PER_THREAD


def _parse_cuda_visible_devices(cvd: str) -> list[str]:
    """Parse `CUDA_VISIBLE_DEVICES` matching CUDA runtime semantics: stop at the first
    empty or invalid token (anything other than ASCII non-negative digits or a `GPU-`/`MIG-` UUID)."""
    entries: list[str] = []
    for tok in cvd.split(","):
        tok = tok.strip()
        if not tok:
            break
        is_idx = all("0" <= c <= "9" for c in tok)
        is_uuid = tok.startswith(("GPU-", "MIG-")) and len(tok) > 4
        if not (is_idx or is_uuid):
            break
        entries.append(tok)
    return entries


def _query_nvidia_smi_compute_cap(device_id: int | None) -> tuple[int, int] | None:
    """Fallback compute-capability probe via `nvidia-smi` when running against an older
    precompiled ABI-v11 `libeccp131_cuda.so` without `eccp131_cuda_recommended_batch_for_device`."""
    idx = 0 if device_id is None else device_id
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        entries = _parse_cuda_visible_devices(cvd)
        if not (0 <= idx < len(entries)):
            return None
        target = entries[idx]
    else:
        target = str(idx)
    smi_env = _sanitized_external_env()
    try:
        out = subprocess.check_output(
            [_find_nvidia_smi(), "-i", target, "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
            stderr=subprocess.DEVNULL,
            env=smi_env,
        ).strip()
        first = out.splitlines()[0].strip()
        parts = first.split(".")
        if len(parts) == 2:
            maj, min_ = int(parts[0]), int(parts[1])
            if maj > 0 and min_ >= 0:
                return maj, min_
    except Exception:
        pass
    return None


def eccp131_cuda_recommended_batch_for_device(device_id: int | None = None, lib=None) -> int:
    """Return empirically optimal WarpSpec batch size B for `device_id` (`None` = active device)."""
    if device_id is not None and (type(device_id) is not int or not (0 <= device_id <= INT32_MAX)):
        raise ValueError(f"device_id must be None or an int in [0, {INT32_MAX}]")
    if lib is None:
        lib = load_eccp131_cuda_lib()
    c_dev = -1 if device_id is None else device_id
    fn_rec = getattr(lib, "eccp131_cuda_recommended_batch_for_device", None)
    if fn_rec is not None:
        rec_b = int(fn_rec(c_dev))
        if rec_b <= 0:
            raise ValueError(f"Invalid or unavailable CUDA device_id={device_id}")
        return rec_b
    # Backwards-compatibility fallback for pre-rebuild ABI-v11 libraries
    rec_thr = int(lib.eccp131_cuda_recommended_threads_for_device(c_dev))
    if rec_thr <= 0:
        raise ValueError(f"Invalid or unavailable CUDA device_id={device_id}")
    fn_cnt = getattr(lib, "eccp131_cuda_device_count", None)
    if fn_cnt is not None and int(fn_cnt()) <= 0:
        return DEFAULT_BATCH_PER_THREAD
    cc = _query_nvidia_smi_compute_cap(device_id)
    if cc is not None:
        return recommended_batch_for_compute_cap(cc[0], cc[1])
    return DEFAULT_BATCH_PER_THREAD


def eccp131_cuda_has_device() -> bool:
    return eccp131_cuda_device_count() > 0


def load_eccp131_metal_lib():
    global _ECCP131_METAL_LIB
    if _ECCP131_METAL_LIB is not None:
        return _ECCP131_METAL_LIB
    with _LIB_LOAD_LOCK:
        if _ECCP131_METAL_LIB is None:
            path = native_lib_path("eccp131_metal")
            lib = _load_cdll(path)
            try:
                lib.eccp131_metal_abi_version.argtypes = []
                lib.eccp131_metal_abi_version.restype = ctypes.c_uint32
                lib.eccp131_metal_walk_config.argtypes = []
                lib.eccp131_metal_walk_config.restype = ctypes.c_uint64
                lib.eccp131_metal_params_size.argtypes = []
                lib.eccp131_metal_params_size.restype = ctypes.c_uint32
            except AttributeError as exc:
                raise RuntimeError("libeccp131_metal.dylib missing ABI symbols; run `make metal`") from exc
            abi = lib.eccp131_metal_abi_version()
            wcfg = lib.eccp131_metal_walk_config()
            psz = lib.eccp131_metal_params_size()
            if abi != 1 or wcfg != WALK_CONFIG_MAGIC or psz != ctypes.sizeof(EccP131Params):
                raise RuntimeError(
                    f"libeccp131_metal.dylib ABI/config mismatch (got abi={abi}, walk_config={wcfg:#x}, "
                    f"params_size={psz}; expected abi=1, walk_config={WALK_CONFIG_MAGIC:#x}, "
                    f"params_size={ctypes.sizeof(EccP131Params)})"
                )
            lib.eccp131_metal_device_count.argtypes = []
            lib.eccp131_metal_device_count.restype = ctypes.c_int
            lib.eccp131_metal_has_device.argtypes = []
            lib.eccp131_metal_has_device.restype = ctypes.c_int
            lib.eccp131_metal_recommended_threads.argtypes = []
            lib.eccp131_metal_recommended_threads.restype = ctypes.c_uint32
            lib.eccp131_metal_recommended_threads_for_device.argtypes = [ctypes.c_int]
            lib.eccp131_metal_recommended_threads_for_device.restype = ctypes.c_uint32
            lib.eccp131_metal_recommended_batch.argtypes = []
            lib.eccp131_metal_recommended_batch.restype = ctypes.c_uint32
            lib.eccp131_metal_recommended_batch_for_device.argtypes = [ctypes.c_int]
            lib.eccp131_metal_recommended_batch_for_device.restype = ctypes.c_uint32
            lib.eccp131_metal_context_device_id.argtypes = [ctypes.c_void_p]
            lib.eccp131_metal_context_device_id.restype = ctypes.c_int
            lib.eccp131_metal_is_phase_aligned.argtypes = [ctypes.c_void_p]
            lib.eccp131_metal_is_phase_aligned.restype = ctypes.c_int
            lib.eccp131_metal_cycle_escapes.argtypes = [ctypes.c_void_p]
            lib.eccp131_metal_cycle_escapes.restype = ctypes.c_uint64
            lib.eccp131_metal_set_cycle_escapes.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.eccp131_metal_set_cycle_escapes.restype = ctypes.c_int
            lib.eccp131_metal_export_slots.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.eccp131_metal_export_slots.restype = ctypes.c_int
            lib.eccp131_metal_import_slots.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.eccp131_metal_import_slots.restype = ctypes.c_int
            lib.eccp131_metal_create.argtypes = [
                ctypes.POINTER(EccP131Params),
                ctypes.POINTER(TableEntry131),
            ]
            lib.eccp131_metal_create.restype = ctypes.c_void_p
            lib.eccp131_metal_create_on_device.argtypes = [
                ctypes.POINTER(EccP131Params),
                ctypes.POINTER(TableEntry131),
                ctypes.c_int,
            ]
            lib.eccp131_metal_create_on_device.restype = ctypes.c_void_p
            lib.eccp131_metal_set_slot.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint8, ctypes.c_uint8,
            ]
            lib.eccp131_metal_set_slot.restype = ctypes.c_int
            lib.eccp131_metal_get_slot.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.eccp131_metal_get_slot.restype = ctypes.c_int
            lib.eccp131_metal_init_slots_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.eccp131_metal_init_slots_batch.restype = ctypes.c_int
            lib.eccp131_metal_events_ptr.argtypes = [ctypes.c_void_p]
            lib.eccp131_metal_events_ptr.restype = ctypes.c_void_p
            lib.eccp131_metal_device_name.argtypes = [ctypes.c_void_p]
            lib.eccp131_metal_device_name.restype = ctypes.c_char_p
            lib.eccp131_metal_run.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
            ]
            lib.eccp131_metal_run.restype = ctypes.c_uint64
            lib.eccp131_metal_destroy.argtypes = [ctypes.c_void_p]
            lib.eccp131_metal_destroy.restype = None
            _ECCP131_METAL_LIB = lib
        return _ECCP131_METAL_LIB


def eccp131_metal_device_count() -> int:
    if sys.platform != "darwin":
        return 0
    if not native_lib_path("eccp131_metal").exists():
        return 0
    try:
        lib = load_eccp131_metal_lib()
    except OSError:
        return 0
    return max(0, int(lib.eccp131_metal_device_count()))


def eccp131_metal_recommended_batch_for_device(device_id: int | None = None, lib=None) -> int:
    if device_id is not None and (type(device_id) is not int or not (0 <= device_id <= INT32_MAX)):
        raise ValueError(f"device_id must be None or an int in [0, {INT32_MAX}]")
    if lib is None:
        lib = load_eccp131_metal_lib()
    c_dev = -1 if device_id is None else device_id
    rec_b = int(lib.eccp131_metal_recommended_batch_for_device(c_dev))
    if rec_b <= 0:
        raise ValueError(f"Invalid or unavailable Metal device_id={device_id}")
    return rec_b


def eccp131_metal_has_device() -> bool:
    return eccp131_metal_device_count() > 0


def load_eccp131_vulkan_lib():
    global _ECCP131_VULKAN_LIB
    if _ECCP131_VULKAN_LIB is not None:
        return _ECCP131_VULKAN_LIB
    with _LIB_LOAD_LOCK:
        if _ECCP131_VULKAN_LIB is None:
            path = native_lib_path("eccp131_vulkan")
            lib = _load_cdll(path)
            try:
                lib.eccp131_vulkan_abi_version.argtypes = []
                lib.eccp131_vulkan_abi_version.restype = ctypes.c_uint32
                lib.eccp131_vulkan_walk_config.argtypes = []
                lib.eccp131_vulkan_walk_config.restype = ctypes.c_uint64
                lib.eccp131_vulkan_params_size.argtypes = []
                lib.eccp131_vulkan_params_size.restype = ctypes.c_uint32
            except AttributeError as exc:
                raise RuntimeError(f"{path.name} missing ABI symbols; run `make vulkan`") from exc
            abi = lib.eccp131_vulkan_abi_version()
            wcfg = lib.eccp131_vulkan_walk_config()
            psz = lib.eccp131_vulkan_params_size()
            if abi != 1 or wcfg != WALK_CONFIG_MAGIC or psz != ctypes.sizeof(EccP131Params):
                raise RuntimeError(
                    f"{path.name} ABI/config mismatch (got abi={abi}, walk_config={wcfg:#x}, "
                    f"params_size={psz}; expected abi=1, walk_config={WALK_CONFIG_MAGIC:#x}, "
                    f"params_size={ctypes.sizeof(EccP131Params)})"
                )
            lib.eccp131_vulkan_device_count.argtypes = []
            lib.eccp131_vulkan_device_count.restype = ctypes.c_int
            lib.eccp131_vulkan_has_device.argtypes = []
            lib.eccp131_vulkan_has_device.restype = ctypes.c_int
            lib.eccp131_vulkan_recommended_threads.argtypes = []
            lib.eccp131_vulkan_recommended_threads.restype = ctypes.c_uint32
            lib.eccp131_vulkan_recommended_threads_for_device.argtypes = [ctypes.c_int]
            lib.eccp131_vulkan_recommended_threads_for_device.restype = ctypes.c_uint32
            lib.eccp131_vulkan_recommended_batch.argtypes = []
            lib.eccp131_vulkan_recommended_batch.restype = ctypes.c_uint32
            lib.eccp131_vulkan_recommended_batch_for_device.argtypes = [ctypes.c_int]
            lib.eccp131_vulkan_recommended_batch_for_device.restype = ctypes.c_uint32
            lib.eccp131_vulkan_context_device_id.argtypes = [ctypes.c_void_p]
            lib.eccp131_vulkan_context_device_id.restype = ctypes.c_int
            lib.eccp131_vulkan_is_phase_aligned.argtypes = [ctypes.c_void_p]
            lib.eccp131_vulkan_is_phase_aligned.restype = ctypes.c_int
            lib.eccp131_vulkan_cycle_escapes.argtypes = [ctypes.c_void_p]
            lib.eccp131_vulkan_cycle_escapes.restype = ctypes.c_uint64
            lib.eccp131_vulkan_set_cycle_escapes.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            lib.eccp131_vulkan_set_cycle_escapes.restype = ctypes.c_int
            lib.eccp131_vulkan_export_slots.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.eccp131_vulkan_export_slots.restype = ctypes.c_int
            lib.eccp131_vulkan_import_slots.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.eccp131_vulkan_import_slots.restype = ctypes.c_int
            lib.eccp131_vulkan_create.argtypes = [
                ctypes.POINTER(EccP131Params),
                ctypes.POINTER(TableEntry131),
            ]
            lib.eccp131_vulkan_create.restype = ctypes.c_void_p
            lib.eccp131_vulkan_create_on_device.argtypes = [
                ctypes.POINTER(EccP131Params),
                ctypes.POINTER(TableEntry131),
                ctypes.c_int,
            ]
            lib.eccp131_vulkan_create_on_device.restype = ctypes.c_void_p
            lib.eccp131_vulkan_set_slot.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint8, ctypes.c_uint8,
            ]
            lib.eccp131_vulkan_set_slot.restype = ctypes.c_int
            lib.eccp131_vulkan_get_slot.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.eccp131_vulkan_get_slot.restype = ctypes.c_int
            lib.eccp131_vulkan_init_slots_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(U160), ctypes.POINTER(U160),
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.eccp131_vulkan_init_slots_batch.restype = ctypes.c_int
            lib.eccp131_vulkan_events_ptr.argtypes = [ctypes.c_void_p]
            lib.eccp131_vulkan_events_ptr.restype = ctypes.c_void_p
            lib.eccp131_vulkan_device_name.argtypes = [ctypes.c_void_p]
            lib.eccp131_vulkan_device_name.restype = ctypes.c_char_p
            lib.eccp131_vulkan_run.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
            ]
            lib.eccp131_vulkan_run.restype = ctypes.c_uint64
            lib.eccp131_vulkan_destroy.argtypes = [ctypes.c_void_p]
            lib.eccp131_vulkan_destroy.restype = None
            _ECCP131_VULKAN_LIB = lib
        return _ECCP131_VULKAN_LIB


def eccp131_vulkan_device_count() -> int:
    if not native_lib_path("eccp131_vulkan").exists():
        return 0
    try:
        lib = load_eccp131_vulkan_lib()
    except OSError:
        return 0
    return max(0, int(lib.eccp131_vulkan_device_count()))


def eccp131_vulkan_recommended_batch_for_device(device_id: int | None = None, lib=None) -> int:
    if device_id is not None and (type(device_id) is not int or not (0 <= device_id <= INT32_MAX)):
        raise ValueError(f"device_id must be None or an int in [0, {INT32_MAX}]")
    if lib is None:
        lib = load_eccp131_vulkan_lib()
    c_dev = -1 if device_id is None else device_id
    rec_b = int(lib.eccp131_vulkan_recommended_batch_for_device(c_dev))
    if rec_b <= 0:
        raise ValueError(f"Invalid or unavailable Vulkan device_id={device_id}")
    return rec_b


def eccp131_vulkan_has_device() -> bool:
    return eccp131_vulkan_device_count() > 0


class _EccP131GpuSolverBase:
    """Shared GPU solver driver for CUDA, Apple Silicon Metal, and Vulkan 1.1 backends."""

    _abi_prefix: str = "eccp131_cuda"
    _backend_name: str = "CUDA"
    _default_device_name: str = "CUDA GPU"
    _has_warpspec: bool = True

    @classmethod
    def _load_backend_lib(cls):
        raise NotImplementedError

    @classmethod
    def _recommended_batch_for_device(cls, device_id: int | None, lib) -> int:
        raise NotImplementedError

    def _abi_fn(self, suffix: str):
        return getattr(self.lib, f"{self._abi_prefix}_{suffix}")

    def __init__(self, w: int = DEFAULT_DP_WIDTH, num_threads: int | None = None,
                 batch_per_thread: int | None = None,
                 max_len: int | None = None, max_events: int | None = None,
                 q_point: tuple[int, int] = ECCP131_Q_POINT, tag: bytes = b"eccp131-v1",
                 rng_t=None, init_walks: bool = True, dp_sink: AsyncDpSink | None = None,
                 device_id: int | None = None, track_collisions: bool = True):
        if not isinstance(track_collisions, bool):
            raise TypeError("track_collisions must be a bool")
        if device_id is not None and (type(device_id) is not int or not (0 <= device_id <= INT32_MAX)):
            raise ValueError(f"device_id must be None or an int in [0, {INT32_MAX}]")
        self.lib = self._load_backend_lib()
        c_dev = -1 if device_id is None else device_id
        if num_threads is None:
            rec_thr = int(self._abi_fn("recommended_threads_for_device")(c_dev))
            if rec_thr <= 0:
                raise ValueError(f"Invalid or unavailable {self._backend_name} device_id={device_id}")
            num_threads = rec_thr
        if batch_per_thread is None:
            batch_per_thread = self._recommended_batch_for_device(device_id=device_id, lib=self.lib)
        if type(w) is not int or not (1 <= w <= 63):
            raise ValueError("w must be an int in [1, 63]")
        if type(num_threads) is not int or not (1 <= num_threads <= UINT32_MAX):
            raise ValueError(f"num_threads must be an int in [1, {UINT32_MAX}]")
        if type(batch_per_thread) is not int or not (1 <= batch_per_thread <= INT32_MAX):
            raise ValueError(f"batch_per_thread must be an int in [1, {INT32_MAX}]")
        total_walks = num_threads * batch_per_thread
        if total_walks > INT32_MAX:
            raise ValueError("total_walks exceeds 32-bit device buffer addressing limits")
        if max_len is None:
            max_len = min(UINT64_MAX, DEFAULT_MAX_LEN_MULT * (1 << w))
        if type(max_len) is not int or not (1 <= max_len <= UINT64_MAX):
            raise ValueError(f"max_len must be an int in [1, {UINT64_MAX}]")
        if max_events is None:
            max_events = max(262144, total_walks)
        if type(max_events) is not int or not (1 <= max_events <= UINT32_MAX):
            raise ValueError(f"max_events must be an int in [1, {UINT32_MAX}]")
        if init_walks and rng_t is None:
            base_seed = secrets.randbits(64)
            ctr = itertools.count(0)
            rng_t = lambda: (base_seed + next(ctr)) & UINT64_MAX
        if rng_t is not None and not callable(rng_t):
            raise TypeError("rng_t must be callable")
        if not isinstance(tag, (bytes, bytearray)):
            raise TypeError("tag must be bytes")
        tag = bytes(tag)
        _validate_q_point(q_point)
        table = build_eccp131_table(q_point=q_point, tag=tag)
        if dp_sink is not None:
            if (dp_sink.w != w or dp_sink.q_point != q_point or dp_sink.tag != tag or
                    tuple(tuple(r) for r in dp_sink.table) != tuple(table)):
                raise ValueError(
                    f"dp_sink configuration (w, q_point, tag, table) does not match {type(self).__name__}"
                )

        self._step_lock = threading.Lock()
        self._lock = threading.Lock()
        self.w = w
        self.max_len = max_len
        self.q_point = q_point
        self.tag = tag
        self.num_threads = num_threads
        self.batch_per_thread = batch_per_thread
        self.total_walks = total_walks
        self.max_events = max_events
        self.rng_t = rng_t
        self.dp_sink = dp_sink
        self.track_collisions = track_collisions
        self.table = table

        t_arr = (TableEntry131 * TABLE_LEN)()
        for i, (rx, ry, _, _) in enumerate(self.table):
            t_arr[i].rx_m = U160.from_int_28(_to_mont(rx))
            t_arr[i].ry_m = U160.from_int_28(_to_mont(ry))
        self.table_arr = t_arr

        self.params = EccP131Params(
            w=w,
            _pad0=0,
            dp_mask=(1 << w) - 1,
            max_len=max_len,
            num_threads=num_threads,
            batch_per_thread=batch_per_thread,
            num_steps=1,
            max_events=max_events,
        )
        self.ctx = self._abi_fn("create_on_device")(ctypes.byref(self.params), self.table_arr, c_dev)
        if not self.ctx:
            raise RuntimeError(f"{self._abi_prefix}_create_on_device failed (device_id={c_dev})")
        try:
            self.device_id = int(self._abi_fn("context_device_id")(self.ctx))
            ev_ptr = self._abi_fn("events_ptr")(self.ctx)
            self._events = (EccP131Event * max_events).from_address(ev_ptr)
            raw_name = self._abi_fn("device_name")(self.ctx)
            self.device_name = raw_name.decode("utf-8", errors="replace") if raw_name else self._default_device_name
            self.is_warpspec = bool(self._abi_fn("is_warpspec")(self.ctx)) if self._has_warpspec else False

            self.steps_done = 0
            self.abandoned = 0
            self.cycle_escapes = 0
            self.dp_table: dict[int, dict] = {}
            self._solution: int | None = None
            self._pending_refills: deque[int] = deque()
            self._unprocessed_dps: deque[dict] = deque()
            self._pending_dps: list[dict] = []
            self._slot_seeds = array.array("Q", [0]) * total_walks
            self._slot_active = bytearray(total_walks)

            pq_pt = ECCP131_CURVE.add(ECCP131_P_POINT, self.q_point)
            if pq_pt is not None:
                self._gpu_init_bases = (
                    U160.from_int_28(_to_mont(ECCP131_P_POINT[0])),
                    U160.from_int_28(_to_mont(ECCP131_P_POINT[1])),
                    U160.from_int_28(_to_mont(self.q_point[0])),
                    U160.from_int_28(_to_mont(self.q_point[1])),
                    U160.from_int_28(_to_mont(pq_pt[0])),
                    U160.from_int_28(_to_mont(pq_pt[1])),
                )
            else:
                self._gpu_init_bases = None

            if init_walks:
                self._init_slots_from_rng_unlocked(range(total_walks))
        except BaseException:
            self._close_unlocked()
            raise

    @property
    def is_phase_aligned(self) -> bool:
        with self._lock:
            if not self.ctx:
                return False
            return bool(self._abi_fn("is_phase_aligned")(self.ctx))

    @property
    def solution(self) -> int | None:
        if self._solution is not None:
            return self._solution
        sink = getattr(self, "dp_sink", None)
        return sink.solution if sink is not None else None

    @solution.setter
    def solution(self, val: int | None) -> None:
        self._solution = val

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _ensure_slot_tracking_unlocked(self) -> tuple[array.array, bytearray]:
        seeds = getattr(self, "_slot_seeds", None)
        act = getattr(self, "_slot_active", None)
        if seeds is None or act is None:
            n = getattr(self, "total_walks", 0)
            seeds = array.array("Q", [0]) * max(1, n)
            act = bytearray(max(1, n))
            self._slot_seeds = seeds
            self._slot_active = act
        return seeds, act

    def _set_slot_raw_unlocked(self, idx: int, x: int, y: int, seed_t: int,
                               steps: int = 0, active: int = 1,
                               branch_j: int | None = None, snap_x: int | None = None):
        if not self.ctx:
            raise RuntimeError(f"{type(self).__name__} is closed")
        if type(idx) is not int or not (0 <= idx < self.total_walks):
            raise ValueError(f"idx must be in [0, {self.total_walks - 1}]")
        if type(x) is not int or not (0 <= x < ECCP131_P):
            raise ValueError("x out of field range")
        if type(y) is not int or not (0 <= y < ECCP131_P):
            raise ValueError("y out of field range")
        if type(seed_t) is not int or not (0 <= seed_t <= UINT64_MAX):
            raise ValueError(f"seed_t must be in [0, {UINT64_MAX}]")
        if type(steps) is not int or not (0 <= steps <= UINT64_MAX):
            raise ValueError(f"steps must be in [0, {UINT64_MAX}]")
        if type(active) is not int or active not in (0, 1):
            raise ValueError("active must be 0 or 1")
        if active == 1 and steps >= self.max_len:
            raise ValueError("active slot cannot have steps >= max_len")
        xm_int = _to_mont(x)
        ym_int = _to_mont(y)
        if active == 1 and ((ym_int & 1) != 0 or not ECCP131_CURVE.on_curve((x, y))):
            raise ValueError("active slot must be a canonical even-y_m ECCp-131 curve point")
        if branch_j is None:
            branch_j = (xm_int >> self.w) & TABLE_MASK
        if type(branch_j) is not int or not (0 <= branch_j < TABLE_LEN):
            raise ValueError(f"branch_j must be in [0, {TABLE_LEN - 1}]")
        if snap_x is None:
            snap_x = _snap_tag(xm_int, branch_j)
        if type(snap_x) is not int or not (0 <= snap_x <= UINT64_MAX):
            raise ValueError(f"snap_x must be in [0, {UINT64_MAX}]")

        xm = U160.from_int_28(xm_int)
        ym = U160.from_int_28(ym_int)
        rc = self._abi_fn("set_slot")(
            self.ctx, idx, ctypes.byref(xm), ctypes.byref(ym),
            seed_t, steps, snap_x, active, branch_j,
        )
        if rc != 0:
            raise RuntimeError(f"{self._abi_prefix}_set_slot failed for slot {idx}")
        seeds, act = self._ensure_slot_tracking_unlocked()
        if idx < len(seeds):
            seeds[idx] = seed_t
            act[idx] = active

    def set_slot_raw(self, idx: int, x: int, y: int, seed_t: int,
                     steps: int = 0, active: int = 1,
                     branch_j: int | None = None, snap_x: int | None = None):
        """Thread-safe slot initializer / restorer."""
        self._reject_sink_worker_thread("set_slot_raw")
        with self._get_step_lock():
            with self._lock:
                self._set_slot_raw_unlocked(
                    idx, x, y, seed_t, steps=steps, active=active,
                    branch_j=branch_j, snap_x=snap_x,
                )
                if self._pending_refills:
                    self._pending_refills = deque(s for s in self._pending_refills if s != idx)

    def _init_slot_with_seed_unlocked(self, idx: int, t: int):
        _, _, (x, y) = derive_start(t, q_point=self.q_point, tag=self.tag)
        self._set_slot_raw_unlocked(idx, x, y, t, steps=0, active=1)

    def _init_slots_batch_unlocked(self, pairs: list[tuple[int, int]]):
        """Initialize ``pairs = [(slot_idx, seed_t), ...]`` on GPU using Shamir's trick.
        Produces 100% bit-identical starting states to Python ``derive_start(t)``."""
        if not pairs:
            return
        if self._gpu_init_bases is None:
            for idx, t in pairs:
                self._init_slot_with_seed_unlocked(idx, t)
            return
        px_m, py_m, qx_m, qy_m, pqx_m, pqy_m = self._gpu_init_bases
        h_base = hashlib.sha256(self.tag + b"-start-")
        pack_into = struct.Struct("<IIQQQQQ").pack_into
        pack_q = struct.Struct(">Q").pack
        unpack_4q = struct.Struct(">QQQQ").unpack
        req_sz = ctypes.sizeof(SlotInitReq131)
        buf = bytearray(req_sz * len(pairs))
        gpu_count = 0
        gpu_pairs: list[tuple[int, int]] = []
        fallback_pairs: list[tuple[int, int]] = []
        u64_max = UINT64_MAX
        for idx, t in pairs:
            h = h_base.copy()
            h.update(pack_q(t))
            a_hi, a_lo, b_hi, b_lo = unpack_4q(h.digest())
            # a = (a_raw % (ECCP131_N - 1)) + 1; since a_raw < 2^128 < ECCP131_N - 1, a = a_raw + 1.
            # If a_raw == 2^128 - 1 (prob 2^-128), fall back to Python big-int derive_start().
            if a_lo < u64_max:
                a_lo += 1
            elif a_hi < u64_max:
                a_lo = 0
                a_hi += 1
            else:
                fallback_pairs.append((idx, t))
                continue
            if b_lo < u64_max:
                b_lo += 1
            elif b_hi < u64_max:
                b_lo = 0
                b_hi += 1
            else:
                fallback_pairs.append((idx, t))
                continue
            pack_into(buf, gpu_count * req_sz, idx, 0, t, a_lo, a_hi, b_lo, b_hi)
            gpu_pairs.append((idx, t))
            gpu_count += 1

        if gpu_count > 0:
            raw_arr = (ctypes.c_char * (gpu_count * req_sz)).from_buffer(buf)
            out_inf = ctypes.c_uint32(0)
            rc = self._abi_fn("init_slots_batch")(
                self.ctx,
                ctypes.byref(raw_arr),
                gpu_count,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(qx_m), ctypes.byref(qy_m),
                ctypes.byref(pqx_m), ctypes.byref(pqy_m),
                ctypes.byref(out_inf),
            )
            if rc != 0:
                raise RuntimeError(f"{self._abi_prefix}_init_slots_batch failed")
            seeds, act = self._ensure_slot_tracking_unlocked()
            for idx, t in gpu_pairs:
                seeds[idx] = t
                act[idx] = 1
            if out_inf.value > 0:
                # Rare point-at-infinity (~2^-131): fall back to Python retry loop for inactive slots
                xm, ym = U160(), U160()
                t_c, st_c, sn_c = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
                act_c, br_c = ctypes.c_uint8(0), ctypes.c_uint8(0)
                for idx, t in gpu_pairs:
                    if self._abi_fn("get_slot")(
                        self.ctx, idx, ctypes.byref(xm), ctypes.byref(ym),
                        ctypes.byref(t_c), ctypes.byref(st_c), ctypes.byref(sn_c),
                        ctypes.byref(act_c), ctypes.byref(br_c),
                    ) != 0:
                        raise RuntimeError(f"{self._abi_prefix}_get_slot failed for slot {idx}")
                    if act_c.value == 0:
                        act[idx] = 0
                        fallback_pairs.append((idx, t))
        for idx, t in fallback_pairs:
            self._init_slot_with_seed_unlocked(idx, t)

    def _init_slots_from_rng_unlocked(self, indices):
        pairs: list[tuple[int, int]] = []
        for idx in indices:
            t = self.rng_t()
            if type(t) is not int or not (0 <= t <= UINT64_MAX):
                raise ValueError(f"rng_t() must return an int in [0, {UINT64_MAX}], got {t!r}")
            pairs.append((idx, t))
        self._init_slots_batch_unlocked(pairs)

    def _drain_pending_refills_unlocked(self):
        pairs: list[tuple[int, int]] = []
        try:
            for idx in list(self._pending_refills):
                t = self.rng_t()
                if type(t) is not int or not (0 <= t <= UINT64_MAX):
                    raise ValueError(f"rng_t() must return an int in [0, {UINT64_MAX}], got {t!r}")
                pairs.append((idx, t))
        except BaseException:
            if pairs:
                self._init_slots_batch_unlocked(pairs)
                for _ in range(len(pairs)):
                    self._pending_refills.popleft()
            raise
        if pairs:
            self._init_slots_batch_unlocked(pairs)
            for _ in range(len(pairs)):
                self._pending_refills.popleft()

    def get_walk_state(self, idx: int) -> dict:
        if type(idx) is not int or not (0 <= idx < self.total_walks):
            raise ValueError(f"idx must be in [0, {self.total_walks - 1}]")
        with self._lock:
            if not self.ctx:
                raise RuntimeError(f"{type(self).__name__} is closed")
            xm, ym = U160(), U160()
            t = ctypes.c_uint64(0)
            steps = ctypes.c_uint64(0)
            snap_x = ctypes.c_uint64(0)
            active = ctypes.c_uint8(0)
            branch_j = ctypes.c_uint8(0)
            rc = self._abi_fn("get_slot")(
                self.ctx, idx, ctypes.byref(xm), ctypes.byref(ym),
                ctypes.byref(t), ctypes.byref(steps), ctypes.byref(snap_x),
                ctypes.byref(active), ctypes.byref(branch_j),
            )
            if rc != 0:
                raise RuntimeError(f"{self._abi_prefix}_get_slot failed for slot {idx}")
            return {
                "x": (xm.to_int_28() * ECCP131_R_INV) % ECCP131_P,
                "y": (ym.to_int_28() * ECCP131_R_INV) % ECCP131_P,
                "t": int(t.value),
                "steps": int(steps.value),
                "snap_x": int(snap_x.value),
                "active": int(active.value),
                "branch_j": int(branch_j.value),
            }

    def has_active_seed_in_range(self, seed_lo: int, seed_hi: int) -> bool:
        """Return True if any currently active GPU walk slot carries a seed ``t`` in ``[seed_lo, seed_hi)``."""
        with self._lock:
            seeds, act = self._ensure_slot_tracking_unlocked()
            for idx in range(min(self.total_walks, len(seeds))):
                if act[idx] and seed_lo <= seeds[idx] < seed_hi:
                    return True
            return False

    def replace_active_seeds_in_ranges(self, ranges: list[tuple[int, int]]) -> int:
        """Re-initialize all currently active GPU walk slots carrying a seed ``t`` in any
        ``[seed_lo, seed_hi)`` interval of ``ranges`` in a single pass using ``self.rng_t``
        (so replacement seeds drawn from a reclaimed lease range are never evicted twice).
        If ``self.rng_t`` raises ``StopIteration``, any remaining un-replaced target slots
        are deactivated and queued onto ``self._pending_refills``."""
        if not ranges:
            return 0
        norm_ranges = [(int(lo), int(hi)) for lo, hi in ranges if int(lo) < int(hi)]
        if not norm_ranges:
            return 0
        self._reject_sink_worker_thread("replace_active_seeds_in_ranges")
        with self._get_step_lock():
            with self._lock:
                if not self.ctx:
                    raise RuntimeError(f"{type(self).__name__} is closed")
                if self.rng_t is None:
                    raise ValueError("rng_t is required for replace_active_seeds_in_ranges")
                seeds, act = self._ensure_slot_tracking_unlocked()
                target_indices = [
                    idx
                    for idx in range(min(self.total_walks, len(seeds)))
                    if act[idx] and any(lo <= seeds[idx] < hi for lo, hi in norm_ranges)
                ]
                if not target_indices:
                    return 0
                pairs: list[tuple[int, int]] = []
                exhausted_at: int | None = None
                for pos, idx in enumerate(target_indices):
                    try:
                        t = self.rng_t()
                    except StopIteration:
                        exhausted_at = pos
                        break
                    if type(t) is not int or not (0 <= t <= UINT64_MAX):
                        raise ValueError(f"rng_t() must return an int in [0, {UINT64_MAX}], got {t!r}")
                    pairs.append((idx, t))
                if pairs:
                    self._init_slots_batch_unlocked(pairs)
                if exhausted_at is not None:
                    xm0 = U160()
                    ym0 = U160()
                    pending_set = set(self._pending_refills)
                    for idx in target_indices[exhausted_at:]:
                        rc = self._abi_fn("set_slot")(
                            self.ctx, idx, ctypes.byref(xm0), ctypes.byref(ym0),
                            seeds[idx], 0, 0, 0, 0,
                        )
                        if rc != 0:
                            raise RuntimeError(f"{self._abi_prefix}_set_slot failed for slot {idx}")
                        act[idx] = 0
                        if idx not in pending_set:
                            self._pending_refills.append(idx)
                            pending_set.add(idx)
                    raise StopIteration
                return len(pairs)

    def replace_active_seeds_in_range(self, seed_lo: int, seed_hi: int) -> int:
        return self.replace_active_seeds_in_ranges([(seed_lo, seed_hi)])

    def pop_pending_dps(self) -> list[dict]:
        """Pop and return any harvested DPs preserved across a ``StopIteration`` refill interruption."""
        with self._lock:
            out = list(self._pending_dps)
            self._pending_dps.clear()
            return out

    def _drain_unprocessed_dps_unlocked(self, start_overrides: dict | None = None):
        if self.dp_sink is not None:
            batch = list(self._unprocessed_dps)
            # Always invoke submit() so closed/failed sink states fail fast before GPU launch.
            self.dp_sink.submit(batch)
            if batch:
                self._unprocessed_dps.clear()
                self._pending_dps.extend(batch)
            if self.dp_sink.solution is not None:
                self.solution = self.dp_sink.solution
        elif not getattr(self, "track_collisions", True):
            if self._unprocessed_dps:
                self._pending_dps.extend(self._unprocessed_dps)
                self._unprocessed_dps.clear()
        else:
            while self._unprocessed_dps:
                dp = self._unprocessed_dps[0]
                prev = self.dp_table.get(dp["x"])
                if prev is not None and prev["t"] != dp["t"]:
                    sol = solve_collision(
                        prev, dp, self.table, self.w,
                        q_point=self.q_point, tag=self.tag,
                        start_overrides=start_overrides,
                    )
                    if sol is not None:
                        self.solution = sol
                else:
                    self.dp_table[dp["x"]] = dp
                self._unprocessed_dps.popleft()
                self._pending_dps.append(dp)

    def _submit_sink_unlocked_lock(self) -> None:
        """Submit any queued DPs to self.dp_sink without holding self._lock so
        user on_dp callbacks may safely query solver state under backpressure."""
        with self._lock:
            batch = list(self._unprocessed_dps)
            sink = self.dp_sink
        if sink is None:
            return
        # Always invoke submit() so closed/failed sink states fail fast before GPU launch.
        sink.submit(batch)
        with self._lock:
            if batch:
                for _ in range(min(len(batch), len(self._unprocessed_dps))):
                    self._unprocessed_dps.popleft()
                self._pending_dps.extend(batch)
            if sink.solution is not None:
                self.solution = sink.solution

    def _get_step_lock(self) -> threading.Lock:
        step_lock = getattr(self, "_step_lock", None)
        if step_lock is None:
            with self._lock:
                step_lock = getattr(self, "_step_lock", None)
                if step_lock is None:
                    step_lock = threading.Lock()
                    self._step_lock = step_lock
        return step_lock

    def _reject_sink_worker_thread(self, method_name: str) -> None:
        sink = getattr(self, "dp_sink", None)
        if sink is not None and threading.current_thread() is getattr(sink, "_thread", None):
            raise RuntimeError(f"Cannot call {method_name}() from AsyncDpSink worker thread")

    @staticmethod
    def _validate_slot_checkpoint_dest(dst: Path, sink_ref: AsyncDpSink | None,
                                       hold_lock_for_replace: bool = False):
        """Prevent atomic os.replace() from unlinking an active/locked AsyncDpSink file,
        symlink/directory/device, or non-empty non-slot-checkpoint user file. When
        ``hold_lock_for_replace=True`` on POSIX, returns an open locked file handle on
        any pre-existing ``dst`` so the advisory lock is held continuously across ``os.replace``."""
        dst_res = dst.resolve(strict=False)
        if sink_ref is not None and sink_ref.checkpoint_path is not None:
            sink_res = sink_ref.checkpoint_path.resolve(strict=False)
            if dst_res == sink_res:
                raise ValueError(f"Slot checkpoint path {dst} conflicts with active dp_sink checkpoint_path")
            if os.path.lexists(dst) and os.path.lexists(sink_ref.checkpoint_path):
                try:
                    if os.path.samefile(dst, sink_ref.checkpoint_path):
                        raise ValueError(f"Slot checkpoint path {dst} aliases active dp_sink checkpoint_path")
                except OSError:
                    pass

        with AsyncDpSink._ACTIVE_CHECKPOINTS_LOCK:
            if dst_res in AsyncDpSink._ACTIVE_CHECKPOINT_PATHS:
                raise BlockingIOError(errno.EAGAIN, f"Destination {dst} is an active AsyncDpSink checkpoint")
            active_inodes = set(AsyncDpSink._ACTIVE_CHECKPOINT_INODES)

        if os.path.lexists(dst):
            lst = os.lstat(dst)
            if not stat.S_ISREG(lst.st_mode):
                raise ValueError(f"Slot checkpoint destination {dst} must be a regular file (not symlink/dir)")
            if lst.st_ino != 0 and (int(lst.st_dev), int(lst.st_ino)) in active_inodes:
                raise BlockingIOError(errno.EAGAIN, f"Destination {dst} aliases an active AsyncDpSink checkpoint")
            efh = open(dst, "rb")
            keep_open = False
            locked = False
            try:
                if fcntl is not None:
                    fcntl.flock(efh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                st_efh = os.fstat(efh.fileno())
                if st_efh.st_ino != 0 and (int(st_efh.st_dev), int(st_efh.st_ino)) in active_inodes:
                    raise BlockingIOError(errno.EAGAIN, f"Destination {dst} aliases an active AsyncDpSink checkpoint")
                if st_efh.st_size > 0:
                    magic_prefix = _read_exact(efh, len(_SLOT_CKPT_MAGIC))
                    if magic_prefix != _SLOT_CKPT_MAGIC:
                        raise ValueError(f"Refusing to overwrite existing non-slot-checkpoint file {dst}")
                if hold_lock_for_replace and fcntl is not None:
                    keep_open = True
                    return efh
            finally:
                if not keep_open:
                    if locked and fcntl is not None:
                        try:
                            fcntl.flock(efh.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass
                    efh.close()
        return None

    def save_slot_checkpoint(self, path: str | Path) -> str:
        """Atomically persist all live GPU walk slots (x, y, branch_j, active, t, steps, snap_x),
        counters, and pending refill queue to a SHA-256-checksummed binary file (flushing and
        fsyncing any attached dp_sink, fsyncing the temporary slot file, atomically replacing
        the target path, and syncing its parent directory where supported) for planned/graceful
        spot-instance preemptions."""
        self._reject_sink_worker_thread("save_slot_checkpoint")
        dst = Path(path)
        dst_res = dst.resolve(strict=False)
        with self._get_step_lock():
            with self._lock:
                if not self.ctx:
                    raise RuntimeError(f"{type(self).__name__} is closed")
                sink_ref = self.dp_sink
                if sink_ref is None and self._unprocessed_dps:
                    self._drain_unprocessed_dps_unlocked()
            self._validate_slot_checkpoint_dest(dst, sink_ref)
            with AsyncDpSink._ACTIVE_CHECKPOINTS_LOCK:
                if dst_res in AsyncDpSink._ACTIVE_CHECKPOINT_PATHS or dst_res in AsyncDpSink._ACTIVE_SLOT_SAVES:
                    raise BlockingIOError(errno.EAGAIN, f"Destination {dst} is actively in use")
                AsyncDpSink._ACTIVE_SLOT_SAVES.add(dst_res)
            try:
                if sink_ref is not None:
                    self._submit_sink_unlocked_lock()
                    sink_ref.flush(fsync=True)

                with self._lock:
                    if not self.ctx:
                        raise RuntimeError(f"{type(self).__name__} is closed")
                    n = self.total_walks
                    slot_buf = bytearray(64 * n)
                    c_buf = ctypes.c_char * (64 * n)
                    raw = c_buf.from_buffer(slot_buf)
                    base_addr = ctypes.addressof(raw)
                    rc = self._abi_fn("export_slots")(
                        self.ctx,
                        ctypes.c_void_p(base_addr),
                        ctypes.c_void_p(base_addr + 16 * n),
                        ctypes.c_void_p(base_addr + 32 * n),
                        ctypes.c_void_p(base_addr + 40 * n),
                        ctypes.c_void_p(base_addr + 48 * n),
                        ctypes.c_void_p(base_addr + 56 * n),
                    )
                    if rc != 0:
                        raise RuntimeError(f"{self._abi_prefix}_export_slots failed")
                    self.cycle_escapes = int(self._abi_fn("cycle_escapes")(self.ctx))
                    steps_done = self.steps_done
                    abandoned = self.abandoned
                    cycle_escapes = self.cycle_escapes
                    refills = list(self._pending_refills)
                    cfg_digest = _solver_config_digest(self.w, self.q_point, self.tag, tuple(self.table))

                refills_bytes = struct.pack(f"<{len(refills)}I", *refills) if refills else b""
                hdr = _SLOT_CKPT_HDR_STRUCT.pack(
                    _SLOT_CKPT_MAGIC,
                    WALK_CONFIG_MAGIC,
                    self.w,
                    self.num_threads,
                    self.batch_per_thread,
                    len(refills),
                    self.max_len,
                    steps_done,
                    abandoned,
                    cycle_escapes,
                    cfg_digest,
                )
                h = hashlib.sha256()
                h.update(hdr)
                h.update(slot_buf)
                h.update(refills_bytes)
                digest = h.digest()
                h.update(digest)
                file_sha_hex = h.hexdigest()

                dst.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
                fd_owned = False
                held_dest_fh = None
                try:
                    tfh = os.fdopen(fd, "wb", buffering=0)
                    fd_owned = True
                    with tfh:
                        _write_all_unbuffered(tfh, hdr)
                        _write_all_unbuffered(tfh, slot_buf)
                        if refills_bytes:
                            _write_all_unbuffered(tfh, refills_bytes)
                        _write_all_unbuffered(tfh, digest)
                        os.fsync(tfh.fileno())
                    held_dest_fh = self._validate_slot_checkpoint_dest(
                        dst, sink_ref, hold_lock_for_replace=True
                    )
                    os.replace(tmp_name, dst)
                    _fsync_parent_dir(dst)
                except BaseException:
                    if not fd_owned:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
                finally:
                    if held_dest_fh is not None:
                        if fcntl is not None:
                            try:
                                fcntl.flock(held_dest_fh.fileno(), fcntl.LOCK_UN)
                            except OSError:
                                pass
                        held_dest_fh.close()
            finally:
                with AsyncDpSink._ACTIVE_CHECKPOINTS_LOCK:
                    AsyncDpSink._ACTIVE_SLOT_SAVES.discard(dst_res)
            return file_sha_hex

    def load_slot_checkpoint(self, path: str | Path) -> None:
        """Validate and atomically restore all GPU walk slots, counters, and pending refills
        from a binary slot checkpoint created by save_slot_checkpoint()."""
        self._reject_sink_worker_thread("load_slot_checkpoint")
        src = Path(path)
        with self._get_step_lock():
            with self._lock:
                if not self.ctx:
                    raise RuntimeError(f"{type(self).__name__} is closed")
                n = self.total_walks
                exp_digest = _solver_config_digest(self.w, self.q_point, self.tag, tuple(self.table))

            hdr_sz = _SLOT_CKPT_HDR_STRUCT.size
            slots_sz = 64 * n
            min_sz = hdr_sz + slots_sz + 32
            max_sz = min_sz + 4 * n

            with open(src, "rb") as fh:
                file_sz = os.fstat(fh.fileno()).st_size
                if not (min_sz <= file_sz <= max_sz):
                    raise ValueError(
                        f"Slot checkpoint size mismatch in {src} (got {file_sz} B, expected [{min_sz}, {max_sz}] B)"
                    )
                hdr_raw = _read_exact(fh, hdr_sz)
                if len(hdr_raw) != hdr_sz:
                    raise ValueError(f"Truncated slot checkpoint header in {src}")
                (
                    magic, walk_cfg, fw, fn_thr, fb_thr, n_refills,
                    fmax_len, steps_done, abandoned, cycle_escapes, fcfg_digest,
                ) = _SLOT_CKPT_HDR_STRUCT.unpack(hdr_raw)
                if magic != _SLOT_CKPT_MAGIC:
                    raise ValueError(f"Invalid slot checkpoint magic in {src}")
                if n_refills > n or file_sz != min_sz + 4 * n_refills:
                    raise ValueError(f"Corrupt slot checkpoint refill section size in {src}")
                if (walk_cfg != WALK_CONFIG_MAGIC or fw != self.w or
                        fn_thr != self.num_threads or fb_thr != self.batch_per_thread or
                        fmax_len != self.max_len or not hmac.compare_digest(fcfg_digest, exp_digest)):
                    raise ValueError(
                        f"Slot checkpoint configuration mismatch in {src} "
                        f"(file w={fw}, grid={fn_thr}x{fb_thr}, max_len={fmax_len}, "
                        f"walk_cfg={walk_cfg:#x}, cfg={fcfg_digest[:8].hex()}; "
                        f"expected cfg={exp_digest[:8].hex()})"
                    )

                slot_buf = bytearray(slots_sz)
                got_slots = _read_into_exact(fh, slot_buf)
                if got_slots != slots_sz:
                    raise ValueError(f"Truncated slot payload in {src}")
                refills_bytes = _read_exact(fh, 4 * n_refills) if n_refills else b""
                if len(refills_bytes) != 4 * n_refills:
                    raise ValueError(f"Truncated refill queue in {src}")
                file_digest = _read_exact(fh, 32)
                if len(file_digest) != 32:
                    raise ValueError(f"Truncated SHA-256 trailer in {src}")

            h = hashlib.sha256()
            h.update(hdr_raw)
            h.update(slot_buf)
            h.update(refills_bytes)
            if not hmac.compare_digest(file_digest, h.digest()):
                raise ValueError(f"Slot checkpoint SHA-256 integrity check failed for {src}")

            refills = list(struct.unpack(f"<{n_refills}I", refills_bytes)) if n_refills else []
            if (len(set(refills)) != len(refills) or
                    any(idx >= n or (slot_buf[32 * n + 8 * idx + 7] & 1) != 0 for idx in refills)):
                raise ValueError(f"Invalid pending refill slot indices in {src}")

            with self._lock:
                if not self.ctx:
                    raise RuntimeError(f"{type(self).__name__} is closed")
                c_buf = ctypes.c_char * slots_sz
                raw = c_buf.from_buffer(slot_buf)
                base_addr = ctypes.addressof(raw)
                rc = self._abi_fn("import_slots")(
                    self.ctx,
                    ctypes.c_void_p(base_addr),
                    ctypes.c_void_p(base_addr + 16 * n),
                    ctypes.c_void_p(base_addr + 32 * n),
                    ctypes.c_void_p(base_addr + 40 * n),
                    ctypes.c_void_p(base_addr + 48 * n),
                    ctypes.c_void_p(base_addr + 56 * n),
                )
                if rc == -2:
                    raise ValueError(f"Slot checkpoint contains invalid or off-curve GPU slot state in {src}")
                if rc != 0:
                    raise RuntimeError(f"{self._abi_prefix}_import_slots failed")
                if self._abi_fn("set_cycle_escapes")(self.ctx, cycle_escapes) != 0:
                    raise RuntimeError(f"{self._abi_prefix}_set_cycle_escapes failed")
                self.steps_done = steps_done
                self.abandoned = abandoned
                self.cycle_escapes = cycle_escapes
                self._pending_refills = deque(refills)
                self._unprocessed_dps.clear()
                self._pending_dps.clear()
                seeds, act = self._ensure_slot_tracking_unlocked()
                t_off = 40 * n
                xy4_off = 32 * n
                for idx in range(min(n, len(seeds))):
                    seeds[idx] = struct.unpack_from("<Q", slot_buf, t_off + 8 * idx)[0]
                    act[idx] = slot_buf[xy4_off + 8 * idx + 7] & 1

    def step(self, num_steps: int = DEFAULT_STEPS_PER_CALL, auto_replace: bool = True,
             start_overrides: dict | None = None) -> list[dict]:
        """Advance every active walk slot by up to ``num_steps`` steps.

        When slots are phase-aligned under WarpSpec and ``max_len`` is a multiple of
        ``SNAP_MASK + 1``, short-cycle escapes catch up on-GPU to keep 100% of slots
        phase-locked across the split Fast/Snap kernels. Default ``num_steps = 4 * (SNAP_MASK + 1)``
        chains 4 on-GPU macro-cycles per host sync for peak sustained throughput.
        """
        max_steps = (UINT32_MAX // 2) if self.is_warpspec else UINT32_MAX
        if type(num_steps) is not int or not (0 <= num_steps <= max_steps):
            raise ValueError(f"num_steps must be an int in [0, {max_steps}]")
        if auto_replace and not callable(self.rng_t):
            raise TypeError("rng_t must be callable when auto_replace=True")
        if start_overrides is not None and self.dp_sink is not None:
            raise ValueError("start_overrides must be passed to AsyncDpSink when dp_sink is attached")
        self._reject_sink_worker_thread("step")
        with self._get_step_lock():
            with self._lock:
                if not self.ctx:
                    raise RuntimeError(f"{type(self).__name__} is closed")
                if num_steps == 0:
                    return []
                has_sink = (self.dp_sink is not None)
                if not has_sink and self._unprocessed_dps:
                    self._drain_unprocessed_dps_unlocked(start_overrides=start_overrides)
            if has_sink:
                self._submit_sink_unlocked_lock()

            with self._lock:
                if not self.ctx:
                    raise RuntimeError(f"{type(self).__name__} is closed")
                if auto_replace and self._pending_refills:
                    self._drain_pending_refills_unlocked()

                out_ev = ctypes.c_uint32(0)
                out_err = ctypes.c_int(0)
                ran = int(self._abi_fn("run")(
                    self.ctx, num_steps, ctypes.byref(out_ev), ctypes.byref(out_err)
                ))
                self.steps_done += ran
                if out_err.value == -3:
                    raise ValueError(f"{self._abi_prefix}_run rejected invalid num_steps={num_steps}")
                if out_err.value != 0:
                    self._close_unlocked()
                    raise RuntimeError(f"{self._abi_prefix}_run failed (err={out_err.value})")
                self.cycle_escapes = int(self._abi_fn("cycle_escapes")(self.ctx))

                # Phase 1: copy all GPU events into Python memory before any callback/replay
                # so exceptions cannot silently discard remaining events in the GPU buffer.
                # (Short-cycle escapes are handled 100% on-GPU by escape_cycles kernels.)
                _, act_arr = self._ensure_slot_tracking_unlocked()
                for k in range(out_ev.value):
                    ev = self._events[k]
                    idx = int(ev.walk_idx)
                    if ev.kind == EVENT_DP:
                        if idx < len(act_arr):
                            act_arr[idx] = 0
                        dp = {
                            "t": int(ev.t),
                            "steps": int(ev.steps),
                            "x": ev.x.to_int(),
                            "y": ev.y.to_int(),
                        }
                        self._unprocessed_dps.append(dp)
                        if auto_replace:
                            self._pending_refills.append(idx)
                    elif ev.kind == EVENT_ABANDONED:
                        if idx < len(act_arr):
                            act_arr[idx] = 0
                        self.abandoned += 1
                        if auto_replace:
                            self._pending_refills.append(idx)

                # Phase 2: record DPs (async off GPU thread if dp_sink is attached, else inline)
                if not has_sink:
                    self._drain_unprocessed_dps_unlocked(start_overrides=start_overrides)

            if has_sink:
                self._submit_sink_unlocked_lock()

            with self._lock:
                # Phase 3: drain refills (if rng_t raises, remaining refills & DPs are preserved)
                if auto_replace and self._pending_refills:
                    if not self.ctx:
                        raise RuntimeError(f"{type(self).__name__} is closed")
                    self._drain_pending_refills_unlocked()

                found = list(self._pending_dps)
                self._pending_dps.clear()
                return found

    def _close_unlocked(self):
        ctx = getattr(self, "ctx", None)
        if ctx:
            self.ctx = None
            self._events = None
            self._abi_fn("destroy")(ctx)

    def close(self):
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._close_unlocked()
        else:
            self._close_unlocked()

    def __del__(self):
        self.close()


class EccP131CudaSolver(_EccP131GpuSolverBase):
    """High-throughput standalone CUDA solver for Certicom ECCp-131."""

    _abi_prefix = "eccp131_cuda"
    _backend_name = "CUDA"
    _default_device_name = "CUDA GPU"
    _has_warpspec = True

    @classmethod
    def _load_backend_lib(cls):
        return load_eccp131_cuda_lib()

    @classmethod
    def _recommended_batch_for_device(cls, device_id: int | None, lib) -> int:
        return eccp131_cuda_recommended_batch_for_device(device_id=device_id, lib=lib)


class EccP131MetalSolver(_EccP131GpuSolverBase):
    """Native Apple Silicon Metal GPU solver for Certicom ECCp-131 (100% bit-identical to CUDA)."""

    _abi_prefix = "eccp131_metal"
    _backend_name = "Metal"
    _default_device_name = "Apple Metal GPU"
    _has_warpspec = False

    @classmethod
    def _load_backend_lib(cls):
        return load_eccp131_metal_lib()

    @classmethod
    def _recommended_batch_for_device(cls, device_id: int | None, lib) -> int:
        return eccp131_metal_recommended_batch_for_device(device_id=device_id, lib=lib)


class EccP131VulkanSolver(_EccP131GpuSolverBase):
    """Portable Vulkan 1.1 Compute GPU solver for AMD/Intel/cross-vendor GPUs (100% bit-identical to CUDA)."""

    _abi_prefix = "eccp131_vulkan"
    _backend_name = "Vulkan"
    _default_device_name = "Vulkan GPU"
    _has_warpspec = False

    @classmethod
    def _load_backend_lib(cls):
        return load_eccp131_vulkan_lib()

    @classmethod
    def _recommended_batch_for_device(cls, device_id: int | None, lib) -> int:
        return eccp131_vulkan_recommended_batch_for_device(device_id=device_id, lib=lib)


def benchmark_eccp131(iters: int = 4, min_seconds: float = 0.0, warmup_seconds: float = 0.0,
                      w: int = DEFAULT_DP_WIDTH, backend: str = "auto"):
    """Validate bit-exactness on real Certicom ECCp-131 and benchmark end-to-end GPU throughput."""
    if backend not in ("auto", "cuda", "metal", "vulkan"):
        raise ValueError("backend must be one of 'auto', 'cuda', 'metal', 'vulkan'")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be an int >= 1")
    if isinstance(min_seconds, bool) or not isinstance(min_seconds, (int, float)):
        raise ValueError("min_seconds must be a finite number >= 0")
    if isinstance(warmup_seconds, bool) or not isinstance(warmup_seconds, (int, float)):
        raise ValueError("warmup_seconds must be a finite number >= 0")
    try:
        min_sec_f = float(min_seconds)
        warm_sec_f = float(warmup_seconds)
    except OverflowError as exc:
        raise ValueError("min_seconds and warmup_seconds must be finite numbers >= 0") from exc
    if not math.isfinite(min_sec_f) or min_sec_f < 0.0:
        raise ValueError("min_seconds must be a finite number >= 0")
    if not math.isfinite(warm_sec_f) or warm_sec_f < 0.0:
        raise ValueError("warmup_seconds must be a finite number >= 0")
    min_seconds = min_sec_f
    warmup_seconds = warm_sec_f
    if type(w) is not int or not (1 <= w <= 63):
        raise ValueError("w must be an int in [1, 63]")
    if backend == "auto":
        if eccp131_cuda_has_device():
            backend = "cuda"
        elif eccp131_metal_has_device():
            backend = "metal"
        elif eccp131_vulkan_has_device():
            backend = "vulkan"
        else:
            raise RuntimeError("No CUDA, Metal, or Vulkan GPU device available for benchmark")
    table = build_eccp131_table()
    W_VAL = w
    if backend == "metal":
        solver_cls = EccP131MetalSolver
        backend_tag = "METAL"
    elif backend == "vulkan":
        solver_cls = EccP131VulkanSolver
        backend_tag = "VULKAN"
    else:
        solver_cls = EccP131CudaSolver
        backend_tag = "CUDA"

    def _verify_bench_slot(s: _EccP131GpuSolverBase, idx: int, seed_t: int, target_steps: int, fast: bool) -> None:
        st = s.get_walk_state(idx)
        k = st["steps"]
        if not (1 <= k <= target_steps):
            raise RuntimeError(f"expected walk {idx} steps in [1, {target_steps}], got {k}")
        if st["active"] == 1:
            if k != target_steps:
                raise RuntimeError(f"expected active walk {idx} at step {target_steps}, got {k}")
        else:
            is_dp = (_to_mont(st["x"]) & ((1 << W_VAL) - 1)) == 0
            hit_max = (k == s.max_len)
            is_degen = (not is_dp and not hit_max and replay_walk(seed_t, k + 1, table, W_VAL) is None)
            if not (is_dp or hit_max or is_degen):
                raise RuntimeError(f"walk {idx} stopped early at step {k} without DP/max_len/degeneracy")
        ref = replay_walk_fast(seed_t, k, table, W_VAL) if fast else replay_walk(seed_t, k, table, W_VAL)
        if ref is None or (st["x"], st["y"], st["branch_j"], st["snap_x"]) != (ref[0], ref[1], ref[4], ref[5]):
            raise RuntimeError(f"mismatch on walk {idx} at step {k}: got {st}, expected {ref}")

    with solver_cls(w=W_VAL, num_threads=11, batch_per_thread=3,
                    rng_t=itertools.count(100).__next__) as s:
        s.step(300, auto_replace=False)
        if s.steps_done <= 0 or (W_VAL >= 16 and s.steps_done < 30 * 300):
            raise RuntimeError(f"unexpected General self-test steps_done={s.steps_done}")
        for idx in range(33):
            _verify_bench_slot(s, idx, 100 + idx, 300, fast=False)
    print(f"PASS [ECCP131-{backend_tag} w={W_VAL}] 33/33 walks x 300 steps bit-identical to Python reference (incl. negation & 2-cycle escapes)")

    if backend in ("metal", "vulkan"):
        sample_ids = [0, 1, 31, 63, 64, 255, 256 * 7 + 19, 256 * 15 + 255]
        with solver_cls(w=W_VAL, num_threads=256, batch_per_thread=16,
                        rng_t=itertools.count(500).__next__) as s:
            s.step(1100, auto_replace=False)
            if s.steps_done <= 0 or (W_VAL >= 16 and s.steps_done < 4000 * 1100):
                raise RuntimeError(f"expected ~{4096 * 1100} {backend_tag} steps_done, got {s.steps_done}")
            for idx in sample_ids:
                _verify_bench_slot(s, idx, 500 + idx, 1100, fast=True)
        print(f"PASS [ECCP131-{backend_tag} Phase-Locked Ping-Pong] sampled {len(sample_ids)}/4,096 walks (256t x B=16, table=256) x 1,100 steps bit-identical to reference")

        if backend == "metal":
            metal_lib = load_eccp131_metal_lib()
            rec_thr = int(metal_lib.eccp131_metal_recommended_threads())
            rec_b = eccp131_metal_recommended_batch_for_device(device_id=None, lib=metal_lib)
            batch_list = sorted({rec_b, 24, 32, 48})
        else:
            vk_lib = load_eccp131_vulkan_lib()
            rec_thr = int(vk_lib.eccp131_vulkan_recommended_threads())
            rec_b = eccp131_vulkan_recommended_batch_for_device(device_id=None, lib=vk_lib)
            batch_list = sorted({rec_b, 16, 24, 32})
        print(f"Auto-recommended production config: {rec_thr} threads x B={rec_b} ({rec_thr * rec_b:,} walks)", flush=True)
        k_default = DEFAULT_STEPS_PER_CALL
        configs = [(rec_thr, b, k_default) for b in batch_list]
    else:
        # Also validate WarpSpec 15+1 fast path (1 full CTA = 480 threads x B=12 = 5,760 walks)
        sample_ids = [0, 1, 31, 384, 479, 480 * 5 + 479, 480 * 6 + 0, 480 * 11 + 479]
        with EccP131CudaSolver(w=W_VAL, num_threads=480, batch_per_thread=12,
                               rng_t=itertools.count(500).__next__) as s:
            s.step(300, auto_replace=False)
            if s.steps_done <= 0 or (W_VAL >= 16 and s.steps_done < 5750 * 300):
                raise RuntimeError(f"expected ~{5760 * 300} WarpSpec steps_done, got {s.steps_done}")
            for idx in sample_ids:
                _verify_bench_slot(s, idx, 500 + idx, 300, fast=True)
            mode_tag = "WarpSpec 15+1 M=3" if s.is_warpspec else "General fallback"
        print(f"PASS [ECCP131-CUDA {mode_tag}] sampled {len(sample_ids)}/5,760 walks (480t x B=12, table=256) x 300 steps bit-identical to reference")

        cuda_lib = load_eccp131_cuda_lib()
        rec_thr = int(cuda_lib.eccp131_cuda_recommended_threads())
        rec_b = eccp131_cuda_recommended_batch_for_device(device_id=None, lib=cuda_lib)
        print(f"Auto-recommended production config: {rec_thr} threads x B={rec_b} ({rec_thr * rec_b:,} walks)", flush=True)
        k_default = DEFAULT_STEPS_PER_CALL
        configs = [
            (rec_thr, 12, k_default),
            (rec_thr, 14, k_default),
            (rec_thr, 16, k_default),
        ]

    for (n_thr, b_thr, k_steps) in configs:
        with tempfile.TemporaryDirectory(prefix="eccp131_bench_") as tmpdir:
            ckpt_path = os.path.join(tmpdir, f"bench_b{b_thr}.dpbin")
            t_init0 = time.perf_counter()
            with AsyncDpSink(table, W_VAL, checkpoint_path=ckpt_path, track_collisions=False) as sink:
                with solver_cls(w=W_VAL, num_threads=n_thr, batch_per_thread=b_thr,
                                init_walks=True, dp_sink=sink) as s:
                    init_dt = time.perf_counter() - t_init0
                    if warmup_seconds > 0.0:
                        t_w0 = time.perf_counter()
                        while (time.perf_counter() - t_w0) < warmup_seconds:
                            s.step(k_steps, auto_replace=True)
                    steps0 = s.steps_done
                    esc0 = s.cycle_escapes
                    expected = 0
                    ran_iters = 0
                    dps = 0
                    t0 = time.perf_counter()
                    while ran_iters < iters or (min_seconds > 0.0 and (time.perf_counter() - t0) < min_seconds):
                        batch_dps = s.step(k_steps, auto_replace=True)
                        expected += s.total_walks * k_steps
                        ran_iters += 1
                        dps += len(batch_dps)
                    sink.flush()
                    dt = time.perf_counter() - t0
                    steps = s.steps_done - steps0
                    if steps <= 0 or dt <= 0.0:
                        raise RuntimeError(
                            f"benchmark made zero progress for B={b_thr} (steps={steps}, dt={dt})"
                        )
                    esc_delta = s.cycle_escapes - esc0
                    rate = steps / dt
                    eff = rate * (2.0 ** 0.5)
                    act_pct = 100.0 * steps / max(1, expected)
                    mode = "PingPong" if backend in ("metal", "vulkan") else ("WarpSpec" if s.is_warpspec else "General")
                    print(
                        f"  ECCp-131 {backend_tag} [{mode}] ({s.device_name}, {n_thr}t x B={b_thr}, "
                        f"init={init_dt:.2f}s, {ran_iters}x{k_steps} steps, {dt:.2f}s): "
                        f"{rate / 1e9:6.2f} B steps/s  (equiv {eff / 1e9:6.2f} B plain steps/s, "
                        f"active={act_pct:.3f}%, dps={dps}, escapes={esc_delta})",
                        flush=True,
                    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Specialized Certicom ECCp-131 CUDA / Apple Metal / Vulkan solver")
    ap.add_argument("--bench", action="store_true", help="Run validation and end-to-end throughput sweep (default)")
    ap.add_argument("--backend", choices=("auto", "cuda", "metal", "vulkan"), default="auto",
                    help="GPU backend to benchmark (default: auto — CUDA, else Apple Metal, else Vulkan)")
    ap.add_argument("--iters", type=int, default=16, help=f"Minimum {DEFAULT_STEPS_PER_CALL}-step benchmark iterations per config (default: 16)")
    ap.add_argument("--seconds", type=float, default=0.0, help="Minimum measured wall-clock seconds per config")
    ap.add_argument("--warmup-seconds", type=float, default=0.0, help="Thermal pre-warm seconds per config before timing")
    ap.add_argument("--w", type=int, default=DEFAULT_DP_WIDTH, help=f"Distinguished-point bit width (default: {DEFAULT_DP_WIDTH})")
    args = ap.parse_args(argv)
    benchmark_eccp131(iters=args.iters, min_seconds=args.seconds, warmup_seconds=args.warmup_seconds, w=args.w, backend=args.backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
