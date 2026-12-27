#!/usr/bin/env python3
"""Distributed coordinator, C11 256-shard radix collision engine, and multi-GPU
lease/spot worker daemon for Certicom ECCp-131 campaigns.

Supports BOTH deployment models simultaneously:
  1. Private spot/on-demand GPU fleets (Bearer auth token, HTTPS transport guard,
     multi-GPU per-host process supervisor, boot WarpSpec GPU bit-exact self-test
     & power-cap watchdog, SHA-256-linked live GPU slot checkpoints, SIGTERM
     checkpoint-first preemption trap, and local store-and-forward .dpbin spooling).
  2. Public / crowdsourced untrusted contributors (trust-domain-isolated worker
     principals, dedicated public vs. private lease quotas, per-lease capability
     tokens, C11 batch curve/parity/CRC26/w-mask/lease verification, two-tier
     synchronous + bounded background C11 first-DP walk-replay spot-auditing with
     automatic strike banning and record pruning, lock-free background collision
     resolution, pre-thread Slowloris/request-deadline caps, and 0o600 local
     solution persistence requiring an explicit admin token over HTTP).
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None
import hashlib
import hmac
from http import HTTPStatus
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import itertools
import json
import math
import os
from pathlib import Path
import platform
import queue
import re
import secrets
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref

import eccp131_solver as solver_mod
from eccp131_solver import (
    DEFAULT_DP_WIDTH,
    DEFAULT_MAX_LEN_MULT,
    DEFAULT_STEPS_PER_CALL,
    ECCP131_CURVE,
    ECCP131_N,
    ECCP131_P,
    ECCP131_P_POINT,
    ECCP131_Q_POINT,
    NATIVE_DIR,
    SNAP_MASK,
    UINT32_MAX,
    UINT64_MAX,
    WALK_CONFIG_MAGIC,
    _DPBIN_CRC_INPUT,
    _DPBIN_HDR_STRUCT,
    _DPBIN_MAGIC,
    _DPBIN_REC_STRUCT,
    _fsync_parent_dir,
    _read_exact,
    _read_into_exact,
    _solver_config_digest,
    _to_mont,
    _validate_q_point,
    _write_all_unbuffered,
    build_eccp131_table,
    replay_walk,
    replay_walk_fast,
)

RADIX_SHARDS = 256
RADIX_ENTRY_STRUCT = struct.Struct("<QQ")  # (key_lo, (key_hi16 << 48) | rec_id48), 16 B
REC_ID48_MASK = (1 << 48) - 1              # Full 48-bit bitmask for unpacking rec_id from key_hi_rec
MAX_REC_ID48 = (1 << 48) - 2               # 0xFFFF_FFFF_FFFF reserved as empty cache sentinel
MAX_STEPS_DELTA = 1 << 50                  # Upper bound on per-request steps_delta telemetry
_LEASE_ID_CHARS = frozenset("0123456789abcdefABCDEF_-")
EXPECTED_NEG_MAP_STEPS = math.sqrt(math.pi * ECCP131_N / 4.0)
MEDIAN_NEG_MAP_STEPS = math.sqrt(math.log(2.0) * ECCP131_N)
ROLLING_RATE_WINDOW_SEC = 900.0
ROLLING_BUCKET_SEC = 15
MAX_UNTRUSTED_KEYS_PER_BUCKET = 256
MAX_RECLAIMED_RANGES = 8192
MAX_REMOTE_CKPT_BYTES = 96 * 1024 * 1024      # 96 MiB raw slot_ckpt.bin cap (< 100 MiB Cloudflare limit)
MAX_REMOTE_CKPT_META_BYTES = 256 * 1024       # 256 KiB lease_meta.json cap
MAX_REMOTE_CKPT_SLOTS = 512
REMOTE_CKPT_TTL_SEC = 1200.0                  # 20 min checkout timeout before auto-reclaim
PARKED_LEASE_GRACE_SEC = 86400.0              # 24h lease survival while referenced by a parked checkpoint
REMOTE_CKPT_ID_RE = re.compile(r"\A[0-9a-f]{32}\Z")
REMOTE_CKPT_BUCKET_RE = re.compile(r"\A[A-Za-z0-9._-]{1,128}\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_REMOTE_CKPT_HDR_STRUCT = struct.Struct(">I")


class SlotConflictError(ValueError):
    """Raised on remote slot-checkpoint ownership, status, bucket, or fencing-gen conflicts (HTTP 409)."""
MAX_PUBLIC_TEAMS_PER_WORKER = 64
_TEAM_UNSET = object()
DEFAULT_DASHBOARD_HTML = solver_mod.ROOT_DIR / "web" / "index.html"


class RadixEntry131(ctypes.Structure):
    _fields_ = [
        ("key_lo", ctypes.c_uint64),
        ("key_hi_rec", ctypes.c_uint64),
    ]


class CollisionPair131(ctypes.Structure):
    _fields_ = [
        ("rec_id_a", ctypes.c_uint64),
        ("rec_id_b", ctypes.c_uint64),
    ]


_RADIX_LIB = None
_RADIX_LIB_LOCK = threading.Lock()


def load_eccp131_radix_store_lib():
    global _RADIX_LIB
    if _RADIX_LIB is not None:
        return _RADIX_LIB
    with _RADIX_LIB_LOCK:
        if _RADIX_LIB is None:
            path = solver_mod.native_lib_path("eccp131_radix_store", native_dir=NATIVE_DIR)
            if not path.exists():
                raise RuntimeError(f"Missing {path}; run `make` first")
            lib = solver_mod._load_cdll(path)
            lib.eccp131_radix_store_abi_version.argtypes = []
            lib.eccp131_radix_store_abi_version.restype = ctypes.c_uint32
            abi = int(lib.eccp131_radix_store_abi_version())
            if abi != 1:
                raise RuntimeError(f"{path.name} ABI mismatch (got {abi}, expected 1); run `make`")
            lib.eccp131_verify_dpbin_batch.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            lib.eccp131_verify_dpbin_batch.restype = ctypes.c_int
            lib.eccp131_hot_cache_probe_insert.argtypes = [
                ctypes.POINTER(RadixEntry131),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.POINTER(CollisionPair131),
                ctypes.c_size_t,
            ]
            lib.eccp131_hot_cache_probe_insert.restype = ctypes.c_int64
            lib.eccp131_rescan_sorted_shard.argtypes = [
                ctypes.POINTER(RadixEntry131),
                ctypes.c_size_t,
                ctypes.c_uint64,
                ctypes.POINTER(CollisionPair131),
                ctypes.c_size_t,
            ]
            lib.eccp131_rescan_sorted_shard.restype = ctypes.c_int64
            lib.eccp131_sort_and_scan_shard.argtypes = [
                ctypes.POINTER(RadixEntry131),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(CollisionPair131),
                ctypes.c_size_t,
            ]
            lib.eccp131_sort_and_scan_shard.restype = ctypes.c_int64
            lib.eccp131_filter_pruned_entries.argtypes = [
                ctypes.POINTER(RadixEntry131),
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_size_t,
            ]
            lib.eccp131_filter_pruned_entries.restype = ctypes.c_int64
            _RADIX_LIB = lib
        return _RADIX_LIB


def validate_lease_id(lease_id: object) -> str:
    """Strictly validate ``lease_id`` to prevent path traversal in spool filenames."""
    if not isinstance(lease_id, str):
        raise ValueError("lease_id must be a string")
    lid = lease_id.strip()
    if not (1 <= len(lid) <= 64) or not all(c in _LEASE_ID_CHARS for c in lid):
        raise ValueError("lease_id must be 1..64 characters in [0-9A-Za-f_-]")
    return lid


def _sanitize_hostname_prefix(raw_host: str, max_len: int = 32) -> str:
    """Sanitize a machine hostname into printable non-space ASCII [0x21..0x7E] for default worker_id."""
    head = raw_host.split(".")[0]
    cleaned = "".join(c if 0x21 <= ord(c) <= 0x7E else "-" for c in head).strip("-")
    return (cleaned[:max_len] or "node")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# Legacy M=1024 (SNAP_MASK=1023, SNAP_WINDOW=16) compatibility for existing archives/campaigns.
LEGACY_SNAP_MASK = 1023
LEGACY_WALK_CONFIG_MAGIC = (solver_mod.TABLE_LEN << 32) | (LEGACY_SNAP_MASK << 8) | solver_mod.SNAP_WINDOW


def audit_or_replay_dp_walk(
    seed_t: int,
    target_steps: int,
    table,
    w: int,
    q_point: tuple[int, int] = ECCP131_Q_POINT,
    tag: bytes = b"eccp131-v1",
    start_override: tuple[int, int, tuple[int, int]] | None = None,
    require_first_dp: bool = False,
    cancel_flag: ctypes.c_int | None = None,
    snap_mask: int | None = None,
) -> tuple[int, tuple[int, int, int, int] | None]:
    """Cancelable C11 DP walk auditor & collision scalar replayer.

    Returns ``(rc, (x, y, a, b) | None)``:
      - ``rc == 0``: walk succeeded
      - ``rc == -2``: canceled cleanly via ``cancel_flag``
      - ``rc == -3``: intermediate earlier step already hit a ``w``-bit DP (multi-DP abuse)
      - ``rc == -1``: walk hit degeneracy or invalid input
    """
    eff_snap_mask = SNAP_MASK if snap_mask is None else int(snap_mask)
    table_key = solver_mod._validate_replay_args(target_steps, w, table)
    if start_override is not None:
        a, b, pt = solver_mod._validate_start_override(start_override)
    else:
        a, b, pt = solver_mod.derive_start(seed_t, q_point=q_point, tag=tag)

    lib = solver_mod.load_eccp131_cpu_replay_lib() if eff_snap_mask == SNAP_MASK else None
    if lib is not None and hasattr(lib, "eccp131_cpu_audit_dp_walk"):
        t_arr = solver_mod._marshal_cpu_replay_table(table_key)
        ix = solver_mod.U160.from_int_28(_to_mont(pt[0]))
        iy = solver_mod.U160.from_int_28(_to_mont(pt[1]))
        ia = solver_mod._int_to_u192_c(a % ECCP131_N)
        ib = solver_mod._int_to_u192_c(b % ECCP131_N)
        ox = (ctypes.c_uint32 * 5)()
        oy = (ctypes.c_uint32 * 5)()
        oa = (ctypes.c_uint64 * 3)()
        ob = (ctypes.c_uint64 * 3)()
        c_ptr = ctypes.byref(cancel_flag) if cancel_flag is not None else None
        rc = int(lib.eccp131_cpu_audit_dp_walk(
            t_arr,
            w,
            target_steps,
            ix.v,
            iy.v,
            ia,
            ib,
            1 if require_first_dp else 0,
            c_ptr,
            ox,
            oy,
            oa,
            ob,
        ))
        if rc != 0:
            return rc, None
        x_norm = sum(int(ox[k]) << (32 * k) for k in range(5))
        y_norm = sum(int(oy[k]) << (32 * k) for k in range(5))
        return 0, (
            x_norm,
            y_norm,
            solver_mod._u192_c_to_int(oa),
            solver_mod._u192_c_to_int(ob),
        )

    # Pure-Python fallback if native C11 shared library is unavailable (matches C11 require_first_dp & cancel_flag)
    xm0 = _to_mont(pt[0])
    j = (xm0 >> w) & solver_mod.TABLE_MASK
    snap_x = solver_mod._snap_tag(xm0, j)
    dp_mask = (1 << w) - 1
    for iter_idx in range(target_steps):
        if cancel_flag is not None and (iter_idx & 0xFFF) == 0 and cancel_flag.value != 0:
            return -2, None
        step = iter_idx + 1
        res = solver_mod._step_one_point(pt, a, b, j, table_key, w)
        if res is None:
            return -1, None
        pt, a, b, j, _ = res
        m = step & eff_snap_mask
        xm_cur = _to_mont(pt[0])
        x64 = xm_cur & UINT64_MAX
        stag = solver_mod._snap_tag(xm_cur, j)
        hit_dp = (x64 & dp_mask) == 0
        if require_first_dp and step < target_steps and hit_dp:
            return -3, None
        if m == 0:
            snap_x = stag
        elif m <= solver_mod.SNAP_WINDOW and stag == snap_x:
            if not (step == target_steps and hit_dp):
                esc = solver_mod.canonical_cycle_escape(pt, a, b, j, m, table_key, w)
                if esc is None:
                    return -1, None
                pt, a, b, j, snap_x = esc
                if require_first_dp and step < target_steps and (_to_mont(pt[0]) & dp_mask) == 0:
                    return -3, None
    return 0, (pt[0], pt[1], a, b)


def pack_dpbin_record(dp: dict) -> bytes:
    """Pack a validated ``{'t', 'steps', 'x', 'y'}`` dict into a 52-byte CRC26 `.dpbin` record."""
    t = dp["t"]
    steps = dp["steps"]
    x = dp["x"]
    y = dp["y"]
    if (type(t) is not int or type(steps) is not int or
            type(x) is not int or type(y) is not int):
        raise ValueError("DP fields must be exact ints")
    if not (0 <= t <= UINT64_MAX and 1 <= steps <= UINT64_MAX):
        raise ValueError("DP t/steps out of valid uint64 range")
    if not (0 <= x < ECCP131_P and 0 <= y < ECCP131_P):
        raise ValueError("DP x/y out of field range")
    x_lo = x & UINT64_MAX
    x_mid = (x >> 64) & UINT64_MAX
    y_lo = y & UINT64_MAX
    y_mid = (y >> 64) & UINT64_MAX
    hi6 = ((x >> 128) & 0x7) | (((y >> 128) & 0x7) << 3)
    crc26 = (solver_mod.zlib.crc32(_DPBIN_CRC_INPUT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6)) & UINT32_MAX) >> 6
    return _DPBIN_REC_STRUCT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6 | (crc26 << 6))


def unpack_dpbin_record(raw52: bytes) -> tuple[bool, dict | None]:
    if len(raw52) != _DPBIN_REC_STRUCT.size:
        return False, None
    t, steps, x_lo, x_mid, y_lo, y_mid, meta = _DPBIN_REC_STRUCT.unpack(raw52)
    hi6 = meta & 0x3F
    crc_stored = meta >> 6
    crc_calc = (solver_mod.zlib.crc32(_DPBIN_CRC_INPUT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6)) & UINT32_MAX) >> 6
    if crc_calc != crc_stored:
        return False, None
    x = x_lo | (x_mid << 64) | ((hi6 & 0x7) << 128)
    y = y_lo | (y_mid << 64) | (((hi6 >> 3) & 0x7) << 128)
    return True, {"t": t, "steps": steps, "x": x, "y": y}


def make_dpbin_header(w: int, cfg_digest: bytes, walk_config_magic: int = WALK_CONFIG_MAGIC) -> bytes:
    magic = int(walk_config_magic)
    body = struct.pack("<10sHQ8s", _DPBIN_MAGIC, w, magic, cfg_digest[:8])
    crc = solver_mod.zlib.crc32(body) & UINT32_MAX
    return _DPBIN_HDR_STRUCT.pack(_DPBIN_MAGIC, w, magic, cfg_digest[:8], crc)


def _atomic_write_json(dst: Path, payload: dict, mode: int = 0o600, compact: bool = False) -> None:
    """Atomically write JSON to ``dst`` with restrictive permissions, fsync, and parent-dir sync."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    else:
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    fd_owned = False
    try:
        if hasattr(os, "fchmod"):
            try:
                os.fchmod(fd, mode)
            except OSError:
                pass
        tfh = os.fdopen(fd, "wb", buffering=0)
        fd_owned = True
        with tfh:
            _write_all_unbuffered(tfh, raw)
            os.fsync(tfh.fileno())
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


def _atomic_write_bytes(dst: Path, data: bytes | bytearray | memoryview, mode: int = 0o600) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    fd_owned = False
    try:
        if hasattr(os, "fchmod"):
            try:
                os.fchmod(fd, mode)
            except OSError:
                pass
        tfh = os.fdopen(fd, "wb", buffering=0)
        fd_owned = True
        with tfh:
            _write_all_unbuffered(tfh, data)
            os.fsync(tfh.fileno())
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


_WIN_PREAD_LOCK = threading.Lock()


def _pread_exact(fd: int, n: int, offset: int) -> bytes:
    if n <= 0:
        return b""
    if hasattr(os, "pread"):
        chunks: list[bytes] = []
        rem = n
        cur = offset
        while rem > 0:
            part = os.pread(fd, rem, cur)
            if not part:
                break
            chunks.append(part)
            rem -= len(part)
            cur += len(part)
        return b"".join(chunks)
    # Non-POSIX fallback (Windows): serialize seek-read-restore on an isolated descriptor
    with _WIN_PREAD_LOCK:
        chunks = []
        rem = n
        saved = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            os.lseek(fd, offset, os.SEEK_SET)
            while rem > 0:
                part = os.read(fd, rem)
                if not part:
                    break
                chunks.append(part)
                rem -= len(part)
        except BaseException:
            try:
                os.lseek(fd, saved, os.SEEK_SET)
            except OSError:
                pass
            raise
        os.lseek(fd, saved, os.SEEK_SET)
        return b"".join(chunks)


_VERIFY_ERR_MESSAGES = {
    -1: "invalid batch verification parameters",
    -2: "corrupt .dpbin record (CRC26 mismatch)",
    -3: "DP seed t is outside assigned lease [seed_lo, seed_hi)",
    -4: "DP steps is 0 or exceeds max_steps",
    -5: "DP coordinate x or y >= p",
    -6: "DP point is off-curve or lacks canonical even Montgomery y_m",
    -7: "DP x_m does not satisfy distinguished-point w mask",
}


class BatchValidationError(ValueError):
    """Raised when an incoming worker .dpbin batch fails cryptographic or range validation."""

    def __init__(self, message: str, code: int = -1, bad_index: int = 0, cheated: bool = False):
        super().__init__(message)
        self.code = code
        self.bad_index = bad_index
        self.cheated = cheated


class ServerBusyError(RuntimeError):
    """Raised when lease tables or untrusted async audit queues are at capacity (HTTP 503)."""


def _radix_collision_worker(
    store_ref: weakref.ReferenceType,
    work_q: queue.Queue,
    cancel_flag: ctypes.c_int,
) -> None:
    """Background lock-free collision walk-replay worker so slow replays never hold store locks."""
    while True:
        item = work_q.get()
        if item is None:
            work_q.task_done()
            return
        try:
            store = store_ref()
            if store is not None and cancel_flag.value == 0:
                store._process_collision_pairs_background(item, cancel_flag)
        except Exception:
            pass
        finally:
            work_q.task_done()


def _radix_compaction_worker(
    store_ref: weakref.ReferenceType,
    wake_ev: threading.Event,
    cancel_flag: ctypes.c_int,
) -> None:
    """Dedicated background shard compaction thread so 2 GB shard sorts/merges/fsyncs
    run completely outside RadixDpStore._lock and CoordinatorState._lock."""
    while cancel_flag.value == 0:
        wake_ev.wait(timeout=1.0)
        wake_ev.clear()
        if cancel_flag.value != 0:
            return
        store = store_ref()
        if store is None:
            return
        while cancel_flag.value == 0:
            s_id = store._pop_and_reserve_dirty_compact_shard()
            if s_id is None:
                break
            try:
                store._compact_one_shard_lockfree(s_id, wait_if_busy=False, already_reserved=True, force=False)
            except Exception:
                break


class RadixDpStore:
    """Disk-backed lossless .dpbin archive + 256-shard C11 LSD-radix collision index.

    Uses a fixed 16 MiB 4-way set-associative hot collision cache in steady state,
    geometric LSM-ratio 256-shard NVMe compaction (Theta(N log N) total disk writes;
    2 x single-shard transient buffer during compaction), and a lock-free background
    collision-replay thread so long walk replays never block ingestion.
    """

    _ACTIVE_DIRS_LOCK = threading.Lock()
    _ACTIVE_DIRS: set[Path] = set()

    def __init__(
        self,
        data_dir: str | Path,
        w: int = DEFAULT_DP_WIDTH,
        q_point: tuple[int, int] = ECCP131_Q_POINT,
        tag: bytes = b"eccp131-v1",
        max_steps: int | None = None,
        hot_cache_slots: int = 1 << 20,
        shard_scan_delta_threshold: int = 4096,
        immediate_small_shard_max_entries: int = 64,
        fsync_archive: bool = True,
        start_overrides: dict | None = None,
        on_forged_record=None,
        on_duplicate_records=None,
    ):
        if type(w) is not int or not (1 <= w <= 63):
            raise ValueError("w must be an int in [1, 63]")
        if type(hot_cache_slots) is not int or hot_cache_slots < 4 or (hot_cache_slots & (hot_cache_slots - 1)) != 0:
            raise ValueError("hot_cache_slots must be a power-of-two int >= 4")
        if type(shard_scan_delta_threshold) is not int or shard_scan_delta_threshold < 1:
            raise ValueError("shard_scan_delta_threshold must be an int >= 1")
        if type(immediate_small_shard_max_entries) is not int or immediate_small_shard_max_entries < 0:
            raise ValueError("immediate_small_shard_max_entries must be an int >= 0")
        if not isinstance(tag, (bytes, bytearray)):
            raise TypeError("tag must be bytes")
        _validate_q_point(q_point)

        self.lib = load_eccp131_radix_store_lib()
        self.w = w
        self.q_point = q_point
        self.tag = bytes(tag)
        self.max_steps = min(UINT64_MAX, DEFAULT_MAX_LEN_MULT * (1 << w)) if max_steps is None else int(max_steps)
        if type(self.max_steps) is not int or not (1 <= self.max_steps <= UINT64_MAX):
            raise ValueError(f"max_steps must be an int in [1, {UINT64_MAX}]")
        self.table = tuple(build_eccp131_table(q_point=self.q_point, tag=self.tag))
        self.cfg_digest = _solver_config_digest(self.w, self.q_point, self.tag, self.table)
        self.legacy_cfg_digest = _solver_config_digest(
            self.w, self.q_point, self.tag, self.table, walk_config_magic=LEGACY_WALK_CONFIG_MAGIC
        )
        self._archive_walk_config_magic = WALK_CONFIG_MAGIC
        self._archive_cfg_digest = self.cfg_digest
        self._legacy_dp_compat = False
        self._legacy_cutoff_records = 0
        self.start_overrides = start_overrides
        self.fsync_archive = bool(fsync_archive)
        self._on_forged_record = on_forged_record
        self._on_duplicate_records = on_duplicate_records

        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._res_dir = self.data_dir.resolve(strict=False)
        self.shards_dir = self.data_dir / "shards"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.archive_path = self.data_dir / "archive.dpbin"
        self.meta_path = self.shards_dir / "index_meta.json"
        self.tombstones_path = self.shards_dir / "tombstones.bin"
        self.solution_path = self.data_dir / "solution.json"
        self._lock_path = self.data_dir / "store.lock"

        self._lock = threading.Lock()
        self._closed = False
        self._cancel_flag = ctypes.c_int(0)
        self._collision_q: queue.Queue = queue.Queue()
        self._collision_thread: threading.Thread | None = None
        self._compaction_event = threading.Event()
        self._dirty_compact_shards: set[int] = set()
        self._compacting_shards: set[int] = set()
        self._compacting_cond = threading.Condition(self._lock)
        self._compaction_thread: threading.Thread | None = None
        self._lock_fh = open(self._lock_path, "a+b", buffering=0)
        self._win_locked = False
        self._registered_dir = False
        self._archive_fh = None
        self._tombstones_fh = None
        try:
            if fcntl is not None:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif msvcrt is not None:
                try:
                    self._lock_fh.seek(0)
                    msvcrt.locking(self._lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
                    self._win_locked = True
                except OSError as exc:
                    raise BlockingIOError(
                        errno.EAGAIN, f"RadixDpStore directory {self.data_dir} is locked by another process"
                    ) from exc
            with self._ACTIVE_DIRS_LOCK:
                if self._res_dir in self._ACTIVE_DIRS:
                    raise BlockingIOError(errno.EAGAIN, f"RadixDpStore directory {self.data_dir} is already open")
                self._ACTIVE_DIRS.add(self._res_dir)
                self._registered_dir = True

            self.hot_cache_slots = hot_cache_slots
            self._hot_cache_buf = bytearray(b"\xff" * (hot_cache_slots * ctypes.sizeof(RadixEntry131)))
            self._hot_cache = (RadixEntry131 * hot_cache_slots).from_buffer(self._hot_cache_buf)
            self.shard_scan_delta_threshold = shard_scan_delta_threshold
            self.immediate_small_shard_max_entries = immediate_small_shard_max_entries

            self.total_records = 0
            self.total_steps = 0
            self.shard_counts = [0] * RADIX_SHARDS
            self.shard_sorted_prefixes = [0] * RADIX_SHARDS
            self._tombstoned_rids: set[int] = set()
            self._tombstoned_steps = 0
            self._pruned_rids: set[int] = set()
            self._compacted_tombstones = 0
            self._next_collision_batch_id = 1
            self._pending_collision_batches: dict[int, list[tuple[int, int]]] = {}
            self.forged_records_pruned = 0
            self.duplicate_records_pruned = 0
            self.solution: int | None = None
            self.solution_record: dict | None = None

            self._archive_fh = open(self.archive_path, "a+b", buffering=0)
            self._tombstones_fh = open(self.tombstones_path, "a+b", buffering=0)
            self._load_existing_solution_if_any()
            self._recover_archive_and_index()

            cf = self._cancel_flag
            cq = self._collision_q
            cev = self._compaction_event
            thr = threading.Thread(
                target=_radix_collision_worker,
                args=(weakref.ref(self), cq, cf),
                name="RadixDpStore-CollisionWorker",
                daemon=True,
            )
            thr.start()
            self._collision_thread = thr

            cthr = threading.Thread(
                target=_radix_compaction_worker,
                args=(weakref.ref(self), cev, cf),
                name="RadixDpStore-CompactionWorker",
                daemon=True,
            )
            cthr.start()
            self._compaction_thread = cthr

            def _cleanup_threads(
                q_obj: queue.Queue,
                ev_obj: threading.Event,
                c_flag: ctypes.c_int,
                t_col: threading.Thread,
                t_cmp: threading.Thread,
            ):
                c_flag.value = 1
                q_obj.put(None)
                ev_obj.set()
                t_col.join(timeout=2.0)
                t_cmp.join(timeout=2.0)

            self._finalizer = weakref.finalize(self, _cleanup_threads, cq, cev, cf, thr, cthr)
        except BaseException:
            self.close()
            raise

    @property
    def active_records(self) -> int:
        """Thread-safe count of non-tombstoned verified DPs currently retained in the archive."""
        with self._lock:
            return max(0, self.total_records - len(self._tombstoned_rids))

    @property
    def active_steps(self) -> int:
        """Thread-safe sum of verified dp.steps across all non-tombstoned DPs in the archive."""
        with self._lock:
            return max(0, self.total_steps - self._tombstoned_steps)

    def stats_snapshot(self) -> tuple[int, int, int]:
        """Atomically read ``(total_records, active_records, active_steps)`` under a single lock."""
        with self._lock:
            tot = self.total_records
            act_r = max(0, tot - len(self._tombstoned_rids))
            act_s = max(0, self.total_steps - self._tombstoned_steps)
            return tot, act_r, act_s

    @staticmethod
    def _read_dp_steps_from_fd(fd: int, rec_id: int) -> int:
        # _DPBIN_REC_STRUCT = "<QQQQQQI": field 0 = t (bytes 0..8), field 1 = steps (bytes 8..16)
        off = _DPBIN_HDR_STRUCT.size + rec_id * _DPBIN_REC_STRUCT.size + 8
        raw8 = _pread_exact(fd, 8, off)
        if len(raw8) != 8:
            raise RuntimeError(f"Short read for steps at rec_id={rec_id}")
        return int(struct.unpack("<Q", raw8)[0])

    def read_dp_steps(self, rec_id: int) -> int:
        """Thread-safe lookup of verified dp.steps for a single archive record ID."""
        with self._lock:
            if self._closed or self._archive_fh is None or not (0 <= rec_id < self.total_records):
                return 0
            return self._read_dp_steps_from_fd(self._archive_fh.fileno(), rec_id)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _shard_path(self, shard_id: int) -> Path:
        return self.shards_dir / f"shard_{shard_id:02x}.idx"

    def _load_existing_solution_if_any(self) -> None:
        if not self.solution_path.exists():
            return
        data = json.loads(self.solution_path.read_text(encoding="utf-8"))
        sol_int = int(data["solution_hex"], 16)
        if not (1 <= sol_int < ECCP131_N):
            raise ValueError(f"Invalid persisted solution range in {self.solution_path}")
        if ECCP131_CURVE.mul(sol_int, ECCP131_P_POINT) != self.q_point:
            raise ValueError(f"Persisted solution in {self.solution_path} does not satisfy k*P == Q")
        self.solution = sol_int
        self.solution_record = data

    def _load_tombstones_unlocked(self, max_rec_id: int) -> None:
        tfh = self._tombstones_fh
        if tfh is None:
            return
        tfh.seek(0, os.SEEK_END)
        tsz = tfh.tell()
        if tsz == 0:
            self._tombstoned_rids = set()
            return
        valid_sz = tsz - (tsz % 8)
        if valid_sz != tsz:
            tfh.truncate(valid_sz)
            if self.fsync_archive:
                os.fsync(tfh.fileno())
        tfh.seek(0)
        raw = _read_exact(tfh, valid_sz)
        n_q = len(raw) // 8
        unpacked = [int(r) for r in struct.unpack(f"<{n_q}Q", raw[:n_q * 8])] if n_q > 0 else []
        valid_rids = sorted({r for r in unpacked if 0 <= r < max_rec_id})
        if unpacked != valid_rids:
            # Atomic temp-file replacement avoids any 0-byte truncation crash window on tombstones.bin
            payload = struct.pack(f"<{len(valid_rids)}Q", *valid_rids) if valid_rids else b""
            tfh.close()
            self._tombstones_fh = None
            _atomic_write_bytes(self.tombstones_path, payload, mode=0o600)
            self._tombstones_fh = open(self.tombstones_path, "a+b", buffering=0)
            self._tombstones_fh.seek(0, os.SEEK_END)
        else:
            tfh.seek(0, os.SEEK_END)
        self._tombstoned_rids = set(valid_rids)

    def _append_tombstones_unlocked(self, rec_ids) -> list[int]:
        added = sorted({
            int(r) for r in rec_ids
            if 0 <= int(r) < self.total_records and int(r) not in self._tombstoned_rids
        })
        if not added:
            return []
        # Read steps BEFORE writing tombstones.bin / mutating sets so an I/O error cannot
        # leave _tombstoned_rids and _tombstoned_steps out of sync.
        added_steps = 0
        if self._archive_fh is not None:
            fd = self._archive_fh.fileno()
            for rid in added:
                added_steps += self._read_dp_steps_from_fd(fd, rid)
        tfh = self._tombstones_fh
        if tfh is not None:
            tfh.seek(0, os.SEEK_END)
            tpos = tfh.tell()
            payload = struct.pack(f"<{len(added)}Q", *added)
            try:
                _write_all_unbuffered(tfh, payload)
                tfh.flush()
                if self.fsync_archive:
                    os.fsync(tfh.fileno())
            except BaseException:
                try:
                    tfh.truncate(tpos)
                    tfh.seek(tpos)
                except OSError:
                    pass
                raise
        self._tombstoned_rids.update(added)
        self._pruned_rids.update(added)
        self._tombstoned_steps += added_steps
        return added

    def _register_collision_batch_unlocked(
        self, pairs: list[tuple[int, int]]
    ) -> tuple[int, list[tuple[int, int]]] | None:
        clean: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for a_raw, b_raw in pairs:
            a, b = int(a_raw), int(b_raw)
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            if key not in seen:
                seen.add(key)
                clean.append(key)
        if not clean:
            return None
        bid = self._next_collision_batch_id
        self._next_collision_batch_id += 1
        self._pending_collision_batches[bid] = clean
        return bid, clean

    def _save_index_meta_unlocked(self) -> None:
        pending_flat = [
            [a, b]
            for batch in self._pending_collision_batches.values()
            for a, b in batch
        ]
        meta_payload = {
            "version": 2,
            "w": self.w,
            "walk_config_magic": self._archive_walk_config_magic,
            "cfg_digest_hex": self._archive_cfg_digest.hex(),
            "indexed_records": self.total_records,
            "total_steps": self.total_steps,
            "tombstoned_steps": self._tombstoned_steps,
            "tombstoned_count": len(self._tombstoned_rids),
            "compacted_tombstones": self._compacted_tombstones,
            "shard_counts": self.shard_counts,
            "shard_sorted_prefixes": self.shard_sorted_prefixes,
            "pending_collisions": pending_flat,
        }
        if self._legacy_dp_compat:
            meta_payload["legacy_snap_mask"] = LEGACY_SNAP_MASK
            meta_payload["legacy_cutoff_records"] = self._legacy_cutoff_records
        _atomic_write_json(
            self.meta_path,
            meta_payload,
            mode=0o600,
            compact=True,
        )

    def _warm_hot_cache_range_unlocked(
        self, klo_c, khi_c, chunk_base_rec: int, start_off: int, end_off: int
    ) -> list[tuple[int, int]]:
        if start_off >= end_off:
            return []
        has_tomb = bool(self._tombstoned_rids) and any(
            (chunk_base_rec + i) in self._tombstoned_rids for i in range(start_off, end_off)
        )
        if not has_tomb:
            if start_off == 0:
                return self._probe_insert_hot_cache_unlocked(klo_c, khi_c, chunk_base_rec, end_off)
            sub_n = end_off - start_off
            klo_sub = (ctypes.c_uint64 * sub_n)(*klo_c[start_off:end_off])
            khi_sub = (ctypes.c_uint16 * sub_n)(*khi_c[start_off:end_off])
            return self._probe_insert_hot_cache_unlocked(
                klo_sub, khi_sub, chunk_base_rec + start_off, sub_n
            )

        pairs_out: list[tuple[int, int]] = []
        run_lo = None
        for i in range(start_off, end_off + 1):
            is_valid = i < end_off and (chunk_base_rec + i) not in self._tombstoned_rids
            if is_valid and run_lo is None:
                run_lo = i
            elif not is_valid and run_lo is not None:
                sub_n = i - run_lo
                klo_sub = (ctypes.c_uint64 * sub_n)(*klo_c[run_lo:i])
                khi_sub = (ctypes.c_uint16 * sub_n)(*khi_c[run_lo:i])
                pairs_out.extend(
                    self._probe_insert_hot_cache_unlocked(
                        klo_sub, khi_sub, chunk_base_rec + run_lo, sub_n
                    )
                )
                run_lo = None
        return pairs_out

    def _recover_archive_and_index(self) -> None:
        fh = self._archive_fh
        exp_hdr = make_dpbin_header(self.w, self.cfg_digest)
        hdr_sz = _DPBIN_HDR_STRUCT.size
        rec_sz = _DPBIN_REC_STRUCT.size

        fh.seek(0, os.SEEK_END)
        file_sz = fh.tell()
        if file_sz == 0:
            _write_all_unbuffered(fh, exp_hdr)
            fh.flush()
            os.fsync(fh.fileno())
            file_sz = hdr_sz
        else:
            fh.seek(0)
            hdr_raw = _read_exact(fh, hdr_sz)
            if len(hdr_raw) < hdr_sz:
                if (file_sz < hdr_sz and len(hdr_raw) == file_sz and
                        len(hdr_raw) >= len(_DPBIN_MAGIC) and hdr_raw == exp_hdr[:len(hdr_raw)]):
                    fh.truncate(0)
                    fh.seek(0)
                    _write_all_unbuffered(fh, exp_hdr)
                    fh.flush()
                    os.fsync(fh.fileno())
                    file_sz = hdr_sz
                else:
                    raise ValueError(f"Invalid or foreign archive header in {self.archive_path}")
            elif hdr_raw != exp_hdr:
                legacy_hdr = make_dpbin_header(self.w, self.legacy_cfg_digest, walk_config_magic=LEGACY_WALK_CONFIG_MAGIC)
                if hdr_raw == legacy_hdr:
                    self._archive_walk_config_magic = LEGACY_WALK_CONFIG_MAGIC
                    self._archive_cfg_digest = self.legacy_cfg_digest
                    self._legacy_dp_compat = True
                    print(
                        f"[eccp131_cluster] Opened legacy M=1024 archive {self.archive_path} "
                        f"with M=4096 compat (preserving original header)",
                        file=sys.stderr,
                    )
                else:
                    magic, fw, fcfg, fhash, fcrc = _DPBIN_HDR_STRUCT.unpack(hdr_raw)
                    body_crc = solver_mod.zlib.crc32(hdr_raw[:hdr_sz - 4]) & UINT32_MAX
                    if magic != _DPBIN_MAGIC or fcrc != body_crc:
                        raise ValueError(f"Corrupt archive header in {self.archive_path}")
                    raise ValueError(
                        f"Archive config mismatch in {self.archive_path} "
                        f"(file w={fw}, cfg={fhash.hex()}; expected w={self.w}, cfg={self.cfg_digest[:8].hex()})"
                    )

        # Peel partial trailing crash bytes (< 52 B) and ALL trailing torn/zeroed crash-tail records
        rem = (file_sz - hdr_sz) % rec_sz
        if rem != 0:
            file_sz -= rem
            fh.truncate(file_sz)
        valid_recs = (file_sz - hdr_sz) // rec_sz
        peeled = 0
        while valid_recs > 0:
            last_off = hdr_sz + (valid_recs - 1) * rec_sz
            last_raw = _pread_exact(fh.fileno(), rec_sz, last_off)
            try:
                self.verify_dpbin_bytes(
                    last_raw, enforce_seed_range=False, max_steps_override=UINT64_MAX
                )
                break
            except BatchValidationError:
                valid_recs -= 1
                peeled += 1
        if peeled > 0:
            file_sz = hdr_sz + valid_recs * rec_sz
            fh.truncate(file_sz)
            os.fsync(fh.fileno())
        fh.seek(0, os.SEEK_END)
        self.total_records = valid_recs
        self._load_tombstones_unlocked(valid_recs)

        # Sweep any orphaned lock-free compaction temp files left by a prior SIGKILL/crash
        for stale_cmp in self.shards_dir.glob(".shard_*.cmp.*"):
            try:
                stale_cmp.unlink(missing_ok=True)
            except OSError:
                pass

        # Inspect index_meta.json and shard files; rebuild cleanly from archive.dpbin on any mismatch
        need_full_rebuild = True
        indexed_recs = 0
        steps_exact_up_to = 0
        meta_tomb_steps: int | None = None
        meta_tomb_count: int | None = None
        loaded_legacy_cutoff: int | None = None
        recovered_pairs: list[tuple[int, int]] = []
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if (meta.get("version") in (1, 2) and
                        meta.get("w") == self.w and
                        meta.get("walk_config_magic") == self._archive_walk_config_magic and
                        meta.get("cfg_digest_hex") == self._archive_cfg_digest.hex()):
                    if self._legacy_dp_compat:
                        raw_lc = meta.get("legacy_cutoff_records")
                        if type(raw_lc) is int and 0 <= raw_lc <= valid_recs:
                            loaded_legacy_cutoff = int(raw_lc)
                    sc = meta.get("shard_counts")
                    sp = meta.get("shard_sorted_prefixes")
                    ir = meta.get("indexed_records")
                    ct = meta.get("compacted_tombstones", 0)
                    if (isinstance(sc, list) and len(sc) == RADIX_SHARDS and
                            isinstance(sp, list) and len(sp) == RADIX_SHARDS and
                            type(ir) is int and 0 <= ir <= valid_recs and
                            type(ct) is int):
                        tomb_lt_ir = sum(1 for r in self._tombstoned_rids if r < ir)
                        if 0 <= ct <= tomb_lt_ir and (sum(sc) + ct) == ir:
                            sizes_match = True
                            tail_truncs: list[tuple[Path, int]] = []
                            entry_sz = RADIX_ENTRY_STRUCT.size
                            for s_id in range(RADIX_SHARDS):
                                p_s = self._shard_path(s_id)
                                actual_sz = p_s.stat().st_size if p_s.exists() else 0
                                exp_sz = sc[s_id] * entry_sz
                                if not (0 <= sp[s_id] <= sc[s_id]):
                                    sizes_match = False
                                    break
                                if actual_sz == exp_sz:
                                    continue
                                # Safe recovery for crash between shard append and index_meta save:
                                # only allow truncation when every trailing entry has rec_id >= ir.
                                if actual_sz > exp_sz and ((actual_sz - exp_sz) % entry_sz) == 0:
                                    extra_bytes = actual_sz - exp_sz
                                    all_post_ir = True
                                    with open(p_s, "rb") as sfh_chk:
                                        sfh_chk.seek(exp_sz)
                                        tail_raw = sfh_chk.read(extra_bytes)
                                    if len(tail_raw) != extra_bytes:
                                        all_post_ir = False
                                    else:
                                        for off_t in range(0, extra_bytes, entry_sz):
                                            _, hi_rec = RADIX_ENTRY_STRUCT.unpack_from(tail_raw, off_t)
                                            if (hi_rec & REC_ID48_MASK) < ir:
                                                all_post_ir = False
                                                break
                                    if all_post_ir:
                                        tail_truncs.append((p_s, exp_sz))
                                        continue
                                sizes_match = False
                                break
                            if sizes_match:
                                for p_trunc, trunc_sz in tail_truncs:
                                    with open(p_trunc, "r+b") as tfh_t:
                                        tfh_t.truncate(trunc_sz)
                                        os.fsync(tfh_t.fileno())
                                self.shard_counts = list(sc)
                                self.shard_sorted_prefixes = list(sp)
                                self._compacted_tombstones = ct
                                self._pruned_rids = (
                                    {r for r in self._tombstoned_rids if r < ir}
                                    if ct < tomb_lt_ir
                                    else set()
                                )
                                raw_pc = meta.get("pending_collisions", [])
                                if isinstance(raw_pc, list):
                                    for pair_item in raw_pc:
                                        if isinstance(pair_item, list) and len(pair_item) == 2:
                                            pa, pb = int(pair_item[0]), int(pair_item[1])
                                            if 0 <= pa < valid_recs and 0 <= pb < valid_recs and pa != pb:
                                                recovered_pairs.append((pa, pb))
                                indexed_recs = ir
                                raw_ts = meta.get("total_steps")
                                if type(raw_ts) is int and raw_ts >= ir:
                                    self.total_steps = raw_ts
                                    steps_exact_up_to = ir
                                raw_tms = meta.get("tombstoned_steps")
                                raw_tmc = meta.get("tombstoned_count")
                                if (type(raw_tmc) is int and raw_tmc >= 0 and
                                        type(raw_tms) is int and raw_tms >= raw_tmc):
                                    meta_tomb_steps = raw_tms
                                    meta_tomb_count = raw_tmc
                                need_full_rebuild = False
                                if self._legacy_dp_compat:
                                    self._legacy_cutoff_records = (
                                        loaded_legacy_cutoff
                                        if loaded_legacy_cutoff is not None
                                        else valid_recs
                                    )
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                need_full_rebuild = True

        tomb_lt_ir = 0
        compacted_at_boot = False
        if not need_full_rebuild and self._pruned_rids:
            # Compact any uncompacted pre-crash tombstones once at startup in C11 so
            # _pruned_rids does not linger across clean shards during steady-state uptime.
            tomb_lt_ir = sum(1 for r in self._tombstoned_rids if r < indexed_recs)
            try:
                compacted_at_boot = self._compact_pruned_from_all_shards_unlocked()
                # Every tombstoned rec_id < indexed_recs must either already have been
                # counted in compacted_tombstones (ct) or removed during boot compaction.
                # Any mismatch indicates a pre-crash shard compaction removed tombstones
                # and appended an equal number of post-ir records (byte-size alias) before
                # index_meta.json was saved; fall back to full shard rebuild so no delta
                # collision is skipped.
                if (self._compacted_tombstones != tomb_lt_ir or
                        (sum(self.shard_counts) + self._compacted_tombstones) != indexed_recs):
                    need_full_rebuild = True
                    compacted_at_boot = False
            except (OSError, RuntimeError):
                need_full_rebuild = True
                compacted_at_boot = False

        if need_full_rebuild:
            if self._legacy_dp_compat:
                self._legacy_cutoff_records = (
                    loaded_legacy_cutoff
                    if loaded_legacy_cutoff is not None
                    else valid_recs
                )
            for s_id in range(RADIX_SHARDS):
                p_s = self._shard_path(s_id)
                if p_s.exists():
                    p_s.unlink()
            self.shard_counts = [0] * RADIX_SHARDS
            self.shard_sorted_prefixes = [0] * RADIX_SHARDS
            self._compacted_tombstones = 0
            self._pruned_rids = set()
            recovered_pairs = []
            indexed_recs = 0
            self.total_steps = 0
            steps_exact_up_to = 0
            meta_tomb_steps = None
            meta_tomb_count = None

        # Stream any un-indexed archive records, missing step sums, and/or warm hot cache tail
        steps_recomputed = steps_exact_up_to < valid_recs
        warm_start = max(0, valid_recs - self.hot_cache_slots)
        stream_start = min(indexed_recs, warm_start, steps_exact_up_to)
        chunk_recs = 4096
        cur_rec = stream_start
        while cur_rec < valid_recs:
            take = min(chunk_recs, valid_recs - cur_rec)
            raw_chunk = _pread_exact(fh.fileno(), take * rec_sz, hdr_sz + cur_rec * rec_sz)
            shards_c, klo_c, khi_c, _, steps_c = self.verify_dpbin_bytes(
                raw_chunk,
                enforce_seed_range=False,
                seed_lo=0,
                seed_hi=0,
                max_steps_override=UINT64_MAX,
            )
            if cur_rec + take > steps_exact_up_to:
                st_off = max(0, steps_exact_up_to - cur_rec)
                self.total_steps += sum(int(steps_c[i]) for i in range(st_off, take))
                steps_exact_up_to = cur_rec + take
            if cur_rec + take > warm_start:
                off_w = max(0, warm_start - cur_rec)
                hot_p = self._warm_hot_cache_range_unlocked(klo_c, khi_c, cur_rec, off_w, take)
                if hot_p and (cur_rec + take > indexed_recs):
                    for ra, rb in hot_p:
                        if ra >= indexed_recs or rb >= indexed_recs:
                            recovered_pairs.append((ra, rb))

            if cur_rec + take > indexed_recs:
                idx_off = max(0, indexed_recs - cur_rec)
                self._append_shard_entries_unlocked(
                    shards_c, klo_c, khi_c, cur_rec, idx_off, take, skip_tombstoned=True
                )
            cur_rec += take

        if (meta_tomb_steps is not None and
                meta_tomb_count == len(self._tombstoned_rids) and
                meta_tomb_steps <= self.total_steps):
            self._tombstoned_steps = meta_tomb_steps
            tomb_steps_recomputed = False
        else:
            fd_now = fh.fileno()
            self._tombstoned_steps = sum(
                self._read_dp_steps_from_fd(fd_now, rid) for rid in self._tombstoned_rids
            )
            tomb_steps_recomputed = True

        if (need_full_rebuild or indexed_recs < valid_recs) and self.solution is None:
            for s_id in range(RADIX_SHARDS):
                s_total = self.shard_counts[s_id]
                s_sorted = self.shard_sorted_prefixes[s_id]
                s_delta = s_total - s_sorted
                if s_delta <= 0 or s_total <= 1:
                    continue
                if need_full_rebuild or s_delta >= self._shard_compaction_threshold(s_id, s_sorted):
                    recovered_pairs.extend(self._scan_shard_unlocked(s_id))

        reg_batch = None
        if recovered_pairs and self.solution is None:
            reg_batch = self._register_collision_batch_unlocked(recovered_pairs)

        if (need_full_rebuild or indexed_recs != valid_recs or compacted_at_boot or
                steps_recomputed or tomb_steps_recomputed or
                not self.meta_path.exists() or reg_batch is not None):
            self._save_index_meta_unlocked()

        if reg_batch is not None:
            self._collision_q.put(reg_batch)

    def verify_dpbin_bytes(
        self,
        raw_bytes: bytes | bytearray | memoryview,
        enforce_seed_range: bool = False,
        seed_lo: int = 0,
        seed_hi: int = 0,
        max_steps_override: int | None = None,
    ):
        """Run C11 batch verification (upper 26 bits of IEEE CRC-32, lease seed bounds,
        step bounds, <p, canonical even y_m, on_curve, w-mask) and extract shard + 80-bit fingerprints."""
        raw_len = len(raw_bytes)
        rec_sz = _DPBIN_REC_STRUCT.size
        if raw_len == 0 or (raw_len % rec_sz) != 0:
            raise BatchValidationError(
                f"Invalid .dpbin payload length {raw_len} (must be a positive multiple of {rec_sz})"
            )
        count = raw_len // rec_sz
        if isinstance(raw_bytes, bytes):
            c_ptr = ctypes.c_char_p(raw_bytes)
        else:
            mv = memoryview(raw_bytes)
            buf_t = ctypes.c_char * raw_len
            c_arr = buf_t.from_buffer(mv) if not mv.readonly else buf_t.from_buffer_copy(mv)
            c_ptr = ctypes.cast(c_arr, ctypes.c_void_p)

        out_shards = (ctypes.c_uint8 * count)()
        out_klo = (ctypes.c_uint64 * count)()
        out_khi = (ctypes.c_uint16 * count)()
        out_t = (ctypes.c_uint64 * count)()
        out_steps = (ctypes.c_uint64 * count)()
        bad_idx = ctypes.c_size_t(0)
        eff_max_steps = self.max_steps if max_steps_override is None else int(max_steps_override)

        rc = int(self.lib.eccp131_verify_dpbin_batch(
            c_ptr,
            count,
            self.w,
            1 if enforce_seed_range else 0,
            seed_lo,
            seed_hi,
            eff_max_steps,
            out_shards,
            out_klo,
            out_khi,
            out_t,
            out_steps,
            ctypes.byref(bad_idx),
        ))
        if rc != 0:
            msg = _VERIFY_ERR_MESSAGES.get(rc, f"batch verification error {rc}")
            raise BatchValidationError(
                f"Record {bad_idx.value}: {msg}",
                code=rc,
                bad_index=int(bad_idx.value),
                cheated=(rc in (-3, -4, -5, -6, -7)),
            )
        return out_shards, out_klo, out_khi, out_t, out_steps

    def _probe_insert_hot_cache_unlocked(self, klo_c, khi_c, base_rec_id: int, count: int) -> list[tuple[int, int]]:
        max_pairs = max(64, count * 4)
        pairs_arr = (CollisionPair131 * max_pairs)()
        found = int(self.lib.eccp131_hot_cache_probe_insert(
            self._hot_cache,
            self.hot_cache_slots,
            klo_c,
            khi_c,
            base_rec_id,
            count,
            pairs_arr,
            max_pairs,
        ))
        if found < 0:
            raise RuntimeError("eccp131_hot_cache_probe_insert failed")
        take = min(found, max_pairs)
        return [(int(pairs_arr[i].rec_id_a), int(pairs_arr[i].rec_id_b)) for i in range(take)]

    def _append_shard_entries_unlocked(
        self,
        shards_c,
        klo_c,
        khi_c,
        base_rec_id: int,
        start_idx: int,
        end_idx: int,
        skip_tombstoned: bool = False,
    ) -> set[int]:
        if end_idx > start_idx and (base_rec_id + end_idx - 1) > MAX_REC_ID48:
            raise OverflowError("Archive exceeded 48-bit record ID capacity")
        by_shard: dict[int, bytearray] = {}
        counts_delta: dict[int, int] = {}
        skipped_tombstones = 0
        pack = RADIX_ENTRY_STRUCT.pack
        for i in range(start_idx, end_idx):
            rec_id = base_rec_id + i
            if skip_tombstoned and rec_id in self._tombstoned_rids:
                skipped_tombstones += 1
                continue
            s_id = int(shards_c[i])
            khr = (int(khi_c[i]) << 48) | rec_id
            buf = by_shard.get(s_id)
            if buf is None:
                buf = bytearray()
                by_shard[s_id] = buf
                counts_delta[s_id] = 0
            buf.extend(pack(int(klo_c[i]), khr))
            counts_delta[s_id] += 1

        committed_shards: list[tuple[int, Path, int]] = []
        try:
            for s_id, payload in by_shard.items():
                s_path = self._shard_path(s_id)
                existed = s_path.exists()
                with open(s_path, "a+b", buffering=0) as sfh:
                    sfh.seek(0, os.SEEK_END)
                    s_pos = sfh.tell()
                    try:
                        _write_all_unbuffered(sfh, payload)
                    except BaseException:
                        try:
                            sfh.truncate(s_pos)
                        except OSError:
                            pass
                        raise
                committed_shards.append((s_id, s_path, s_pos if existed else -1))
        except BaseException:
            # Atomic rollback across all touched shard files on disk-full / EMFILE
            for _, prev_path, prev_pos in reversed(committed_shards):
                try:
                    if prev_pos < 0:
                        prev_path.unlink(missing_ok=True)
                    else:
                        with open(prev_path, "r+b", buffering=0) as rfh:
                            rfh.truncate(prev_pos)
                except OSError:
                    pass
            raise

        touched: set[int] = set()
        for s_id, delta in counts_delta.items():
            self.shard_counts[s_id] += delta
            touched.add(s_id)
        if skipped_tombstones > 0:
            self._compacted_tombstones += skipped_tombstones
        return touched

    def _read_dp_by_rec_id_pread(self, fd: int, rec_id: int) -> dict:
        off = _DPBIN_HDR_STRUCT.size + rec_id * _DPBIN_REC_STRUCT.size
        raw = _pread_exact(fd, _DPBIN_REC_STRUCT.size, off)
        ok, dp = unpack_dpbin_record(raw)
        if not ok or dp is None:
            raise RuntimeError(f"Corrupt record at rec_id={rec_id} in {self.archive_path}")
        return dp

    def _record_solution_unlocked(self, sol: int, rid_a: int, dp_a: dict, rid_b: int, dp_b: dict) -> int:
        if ECCP131_CURVE.mul(sol, ECCP131_P_POINT) != self.q_point:
            raise RuntimeError("Recovered collision scalar failed k*P == Q verification")
        if self.solution is not None:
            return self.solution
        self.solution = sol
        sol_doc = {
            "solved_at_unix": time.time(),
            "w": self.w,
            "walk_config_magic_hex": f"{WALK_CONFIG_MAGIC:#018x}",
            "q_point_x_hex": hex(self.q_point[0]),
            "q_point_y_hex": hex(self.q_point[1]),
            "tag_hex": self.tag.hex(),
            "solution_hex": hex(sol),
            "solution_dec": str(sol),
            "total_records_at_solve": self.total_records,
            "dp_a": {
                "rec_id": rid_a,
                "t": dp_a["t"],
                "steps": dp_a["steps"],
                "x_hex": hex(dp_a["x"]),
                "y_hex": hex(dp_a["y"]),
            },
            "dp_b": {
                "rec_id": rid_b,
                "t": dp_b["t"],
                "steps": dp_b["steps"],
                "x_hex": hex(dp_b["x"]),
                "y_hex": hex(dp_b["y"]),
            },
        }
        _atomic_write_json(self.solution_path, sol_doc, mode=0o600)
        self.solution_record = sol_doc
        return sol

    def _process_collision_pairs_background(
        self, item: tuple[int, list[tuple[int, int]]], cancel_flag: ctypes.c_int
    ) -> None:
        """Resolve equivalence-class collision pairs completely OUTSIDE store/coordinator locks."""
        batch_id, pairs = item
        if not pairs or cancel_flag.value != 0:
            return
        with self._lock:
            if self._closed or self._archive_fh is None:
                return
            if hasattr(os, "pread"):
                fd = os.dup(self._archive_fh.fileno())
            else:
                # On Windows, os.dup() shares the kernel file offset with _archive_fh;
                # open an independent read-only handle so background collision reads never
                # race with concurrent appends on _archive_fh.
                fd = os.open(str(self.archive_path), os.O_RDONLY | getattr(os, "O_BINARY", 0))

        dups_found: list[int] = []
        solved_tuple: tuple[int, int, dict, int, dict] | None = None
        aborted = False
        try:
            # Build connected components BEFORE filtering tombstones so a pruned
            # star-anchor record never severs transitive closure between genuine records!
            adj: dict[int, list[int]] = {}
            for rid_a, rid_b in pairs:
                if rid_a == rid_b:
                    continue
                adj.setdefault(rid_a, []).append(rid_b)
                adj.setdefault(rid_b, []).append(rid_a)

            visited: set[int] = set()
            for root in sorted(adj):
                if cancel_flag.value != 0:
                    aborted = True
                    break
                if root in visited:
                    continue
                comp_raw: list[int] = []
                stack = [root]
                visited.add(root)
                while stack:
                    cur = stack.pop()
                    comp_raw.append(cur)
                    for nxt in adj.get(cur, ()):
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
                # Filter against live _tombstoned_rids without cloning the full set under lock
                with self._lock:
                    if self._closed:
                        aborted = True
                        break
                    comp = sorted(r for r in comp_raw if r not in self._tombstoned_rids)
                if len(comp) < 2:
                    continue

                by_x: dict[int, list[tuple[int, dict]]] = {}
                for rid in comp:
                    dp = self._read_dp_by_rec_id_pread(fd, rid)
                    by_x.setdefault(dp["x"], []).append((rid, dp))

                comp_forged: list[int] = []
                for x_recs in by_x.values():
                    if cancel_flag.value != 0:
                        aborted = True
                        break
                    if len(x_recs) < 2:
                        continue
                    unique_walks: list[tuple[int, dict]] = []
                    seen_ts: set[tuple[int, int]] = set()
                    seen_legacy_t: dict[int, tuple[int, int]] = {}
                    for rid, dp in x_recs:
                        ts = (dp["t"], dp["steps"])
                        if ts in seen_ts:
                            dups_found.append(rid)
                            continue
                        if self._legacy_dp_compat:
                            prev_ty = seen_legacy_t.get(dp["t"])
                            if (
                                prev_ty is not None
                                and prev_ty[0] < self._legacy_cutoff_records <= rid
                                and prev_ty[1] == dp["y"]
                            ):
                                # Same walk seed t and DP point (x, y) across M=1024 -> M=4096 boundary:
                                # steps differ due to 4-cycle escape density and cannot yield db != 0.
                                dups_found.append(rid)
                                continue
                            if prev_ty is None and rid < self._legacy_cutoff_records:
                                seen_legacy_t[dp["t"]] = (rid, dp["y"])
                        seen_ts.add(ts)
                        unique_walks.append((rid, dp))

                    if len(unique_walks) < 2:
                        continue

                    # Replay shorter walks first so forged pairs fail fast and skip long replays
                    unique_walks.sort(key=lambda pair_item: (int(pair_item[1]["steps"]), int(pair_item[0])))

                    valid_replays: list[tuple[int, dict, int, int]] = []
                    n_walks = len(unique_walks)
                    for w_idx, (rid, dp) in enumerate(unique_walks):
                        if cancel_flag.value != 0:
                            aborted = True
                            break
                        # Re-check live tombstones right before each potentially long CPU replay
                        with self._lock:
                            if self._closed:
                                aborted = True
                                break
                            if rid in self._tombstoned_rids:
                                if len(valid_replays) + (n_walks - w_idx - 1) < 2:
                                    break
                                continue
                        ov = self.start_overrides.get(dp["t"]) if self.start_overrides else None
                        rc, rep = audit_or_replay_dp_walk(
                            dp["t"],
                            dp["steps"],
                            self.table,
                            self.w,
                            q_point=self.q_point,
                            tag=self.tag,
                            start_override=ov,
                            require_first_dp=False,
                            cancel_flag=cancel_flag,
                        )
                        if rc == -2:
                            aborted = True
                            break
                        if (rc != 0 or rep is None or (rep[0], rep[1]) != (dp["x"], dp["y"])) and (
                                self._legacy_dp_compat and rid < self._legacy_cutoff_records):
                            rc, rep = audit_or_replay_dp_walk(
                                dp["t"],
                                dp["steps"],
                                self.table,
                                self.w,
                                q_point=self.q_point,
                                tag=self.tag,
                                start_override=ov,
                                require_first_dp=False,
                                cancel_flag=cancel_flag,
                                snap_mask=LEGACY_SNAP_MASK,
                            )
                            if rc == -2:
                                aborted = True
                                break
                        if rc != 0 or rep is None or (rep[0], rep[1]) != (dp["x"], dp["y"]):
                            comp_forged.append(rid)
                            # If fewer than 2 valid walks can possibly remain in this collision group,
                            # stop replaying remaining long walks immediately!
                            if len(valid_replays) + (n_walks - w_idx - 1) < 2:
                                break
                            continue
                        valid_replays.append((rid, dp, rep[2], rep[3]))
                    if aborted:
                        break

                    if solved_tuple is None and self.solution is None and len(valid_replays) >= 2:
                        rid1, dp1, a1, b1 = valid_replays[0]
                        for rid2, dp2, a2, b2 in valid_replays[1:]:
                            db = (b2 - b1) % ECCP131_N
                            if db == 0:
                                continue
                            cand_sol = ((a1 - a2) * pow(db, -1, ECCP131_N)) % ECCP131_N
                            if ECCP131_CURVE.mul(cand_sol, ECCP131_P_POINT) == self.q_point:
                                solved_tuple = (cand_sol, rid1, dp1, rid2, dp2)
                                break

                # Flush forged records & ban callback immediately per component so a multi-pair
                # attack batch bans and tombstones the attacker before component #2 even starts!
                if comp_forged:
                    with self._lock:
                        if not self._closed:
                            new_comp_forged = self._append_tombstones_unlocked(comp_forged)
                            self.forged_records_pruned += len(new_comp_forged)
                        else:
                            new_comp_forged = []
                    if new_comp_forged and self._on_forged_record is not None:
                        for bad_rid in new_comp_forged:
                            try:
                                self._on_forged_record(bad_rid)
                            except Exception:
                                pass
                if aborted:
                    break
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

        with self._lock:
            if self._closed:
                return
            if dups_found:
                new_dups = self._append_tombstones_unlocked(dups_found)
                self.duplicate_records_pruned += len(new_dups)
            else:
                new_dups = []
            if solved_tuple is not None and self.solution is None:
                self._record_solution_unlocked(*solved_tuple)
            if not aborted and cancel_flag.value == 0:
                if self._pending_collision_batches.pop(batch_id, None) is not None:
                    self._save_index_meta_unlocked()

        if new_dups and self._on_duplicate_records is not None:
            try:
                self._on_duplicate_records(list(new_dups))
            except Exception:
                pass

    def flush_collisions(self) -> int | None:
        """Wait (without holding store locks) for all queued background collision replays."""
        self._collision_q.join()
        return self.solution

    def mark_records_for_pruning(self, rec_ids) -> list[int]:
        with self._lock:
            if self._closed:
                return []
            added = self._append_tombstones_unlocked(rec_ids)
            self.forged_records_pruned += len(added)
            return added

    def is_record_tombstoned(self, rec_id: int) -> bool:
        with self._lock:
            return rec_id in self._tombstoned_rids

    def _shard_compaction_threshold(self, shard_id: int, sorted_pref: int) -> int:
        """Staggered per-shard geometric compaction threshold spreading 256 shards across
        [1/10 .. 1/6] so late-campaign compactions never fire in a correlated 256-shard herd."""
        return max(self.shard_scan_delta_threshold, sorted_pref // (6 + (shard_id % 5)))

    def _pop_and_reserve_dirty_compact_shard(self) -> int | None:
        """Atomically pop a dirty shard and mark it in _compacting_shards under a single lock
        so flush_compactions() / scan_dirty_shards() never observe a pop->reserve TOCTOU gap."""
        with self._lock:
            if self._closed or not self._dirty_compact_shards:
                return None
            for s_id in sorted(self._dirty_compact_shards):
                if s_id not in self._compacting_shards:
                    self._dirty_compact_shards.discard(s_id)
                    self._compacting_shards.add(s_id)
                    return s_id
            return None

    def _filter_pruned_entries_c11_set(
        self, entries_arr, total_n: int, sorted_pref: int, pruned_set: set[int]
    ) -> tuple[int, int, list[int]]:
        if not pruned_set or total_n <= 0:
            return total_n, sorted_pref, []
        sorted_pruned = sorted(pruned_set)
        n_p = len(sorted_pruned)
        pruned_c = (ctypes.c_uint64 * n_p)(*sorted_pruned)
        out_kept = ctypes.c_size_t(0)
        out_sp = ctypes.c_size_t(0)
        out_rem = (ctypes.c_uint64 * n_p)()
        removed = int(self.lib.eccp131_filter_pruned_entries(
            entries_arr,
            total_n,
            sorted_pref,
            pruned_c,
            n_p,
            ctypes.byref(out_kept),
            ctypes.byref(out_sp),
            out_rem,
            n_p,
        ))
        if removed < 0:
            raise RuntimeError("eccp131_filter_pruned_entries failed")
        rem_list = [int(out_rem[i]) for i in range(min(removed, n_p))]
        return int(out_kept.value), int(out_sp.value), rem_list

    def _filter_pruned_entries_c11_unlocked(
        self, entries_arr, total_n: int, sorted_pref: int
    ) -> tuple[int, int, list[int]]:
        return self._filter_pruned_entries_c11_set(entries_arr, total_n, sorted_pref, self._pruned_rids)

    def _shard_id_for_x(self, x: int) -> int:
        """Compute the exact C11 shard_id (0..255) matching eccp131_verify_dpbin_batch."""
        xm = solver_mod._to_mont(x)
        shifted = xm >> self.w
        klo = shifted & 0xFFFFFFFFFFFFFFFF
        khi = (shifted >> 64) & 0xFFFF
        mix = ((klo ^ (khi << 32)) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        return (mix >> 56) & 0xFF

    def _shards_for_pruned_rids_unlocked(self) -> list[int]:
        """Map uncompacted _pruned_rids directly to their exact shard_id(s) via 52 B archive
        reads so a single tombstone never forces reading all 256 shards (520 GB)."""
        if not self._pruned_rids:
            return []
        if self._archive_fh is None or len(self._pruned_rids) >= 2048:
            return list(range(RADIX_SHARDS))
        fd = self._archive_fh.fileno()
        hdr_sz = _DPBIN_HDR_STRUCT.size
        rec_sz = _DPBIN_REC_STRUCT.size
        target_shards: set[int] = set()
        try:
            for rid in self._pruned_rids:
                if rid < 0 or rid >= self.total_records:
                    continue
                raw = _pread_exact(fd, rec_sz, hdr_sz + rid * rec_sz)
                ok_u, dp_u = unpack_dpbin_record(raw)
                if not ok_u or dp_u is None:
                    return list(range(RADIX_SHARDS))
                s_id = self._shard_id_for_x(dp_u["x"])
                target_shards.add(s_id)
                if len(target_shards) >= RADIX_SHARDS:
                    return list(range(RADIX_SHARDS))
        except OSError:
            return list(range(RADIX_SHARDS))
        return sorted(target_shards)

    def _compact_pruned_from_all_shards_unlocked(self) -> bool:
        if not self._pruned_rids:
            return False
        entry_sz = RADIX_ENTRY_STRUCT.size
        any_changed = False
        for s_id in self._shards_for_pruned_rids_unlocked():
            total_n = self.shard_counts[s_id]
            if total_n <= 0:
                continue
            s_path = self._shard_path(s_id)
            raw = bytearray(total_n * entry_sz)
            with open(s_path, "rb") as sfh:
                got = _read_into_exact(sfh, raw)
            if got != total_n * entry_sz:
                raise RuntimeError(f"Shard {s_path} byte size mismatch ({got} != {total_n * entry_sz})")
            entries_arr = (RadixEntry131 * total_n).from_buffer(raw)
            sorted_pref = self.shard_sorted_prefixes[s_id]
            kept, new_sorted_pref, _ = self._filter_pruned_entries_c11_unlocked(
                entries_arr, total_n, sorted_pref
            )
            removed_cnt = total_n - kept
            if removed_cnt > 0:
                _atomic_write_bytes(s_path, memoryview(raw)[:kept * entry_sz], mode=0o600)
                self.shard_counts[s_id] = kept
                self.shard_sorted_prefixes[s_id] = new_sorted_pref
                self._compacted_tombstones += removed_cnt
                any_changed = True
        self._pruned_rids.clear()
        return any_changed

    def _scan_shard_unlocked(self, shard_id: int) -> list[tuple[int, int]]:
        total_n = self.shard_counts[shard_id]
        sorted_pref = self.shard_sorted_prefixes[shard_id]
        if total_n <= 1 or sorted_pref >= total_n:
            self.shard_sorted_prefixes[shard_id] = total_n
            return []

        s_path = self._shard_path(shard_id)
        entry_sz = RADIX_ENTRY_STRUCT.size
        raw = bytearray(total_n * entry_sz)
        with open(s_path, "rb") as sfh:
            got = _read_into_exact(sfh, raw)
        if got != total_n * entry_sz:
            raise RuntimeError(
                f"Shard {s_path} byte size mismatch ({got} != {total_n * entry_sz})"
            )
        entries_arr = (RadixEntry131 * total_n).from_buffer(raw)

        # Strip already-tombstoned records in C11 O(n log m) BEFORE sort-and-scan so known-forged
        # entries cannot act as star anchors or emit redundant replay pairs!
        removed_rids: list[int] = []
        removed_cnt = 0
        if self._pruned_rids:
            kept, new_sorted_pref, removed_rids = self._filter_pruned_entries_c11_unlocked(
                entries_arr, total_n, sorted_pref
            )
            removed_cnt = total_n - kept
            total_n = kept
            sorted_pref = new_sorted_pref

        if total_n <= 1 or sorted_pref >= total_n:
            if removed_cnt > 0:
                _atomic_write_bytes(s_path, memoryview(raw)[:total_n * entry_sz], mode=0o600)
                self.shard_counts[shard_id] = total_n
                self.shard_sorted_prefixes[shard_id] = total_n
                self._compacted_tombstones += removed_cnt
                self._pruned_rids.difference_update(removed_rids)
            else:
                self.shard_sorted_prefixes[shard_id] = total_n
            return []

        out_uniq = ctypes.c_size_t(0)
        out_min_new = ctypes.c_uint64(0)
        max_pairs = min(65536, max(64, (total_n - sorted_pref) * 2))
        pairs_arr = (CollisionPair131 * max_pairs)()

        found = int(self.lib.eccp131_sort_and_scan_shard(
            entries_arr,
            total_n,
            sorted_pref,
            ctypes.byref(out_uniq),
            ctypes.byref(out_min_new),
            pairs_arr,
            max_pairs,
        ))
        if found < 0:
            raise RuntimeError(f"eccp131_sort_and_scan_shard failed on shard {shard_id}")
        uniq_n = int(out_uniq.value)
        if found > max_pairs:
            # Overflow pass uses eccp131_rescan_sorted_shard with the EXACT min_new_rec_id from pass 1!
            pairs_arr = (CollisionPair131 * found)()
            found2 = int(self.lib.eccp131_rescan_sorted_shard(
                entries_arr,
                uniq_n,
                out_min_new.value,
                pairs_arr,
                found,
            ))
            if found2 < 0 or found2 > found:
                raise RuntimeError(f"eccp131_rescan_sorted_shard failed on shard {shard_id}")
            found = found2

        _atomic_write_bytes(s_path, memoryview(raw)[:uniq_n * entry_sz], mode=0o600)
        dedup_dropped = total_n - uniq_n
        self.shard_counts[shard_id] = uniq_n
        self.shard_sorted_prefixes[shard_id] = uniq_n
        self._compacted_tombstones += removed_cnt + dedup_dropped
        if removed_rids:
            self._pruned_rids.difference_update(removed_rids)

        if found > 0:
            return [(int(pairs_arr[i].rec_id_a), int(pairs_arr[i].rec_id_b)) for i in range(found)]
        return []

    def _compact_one_shard_lockfree(
        self,
        shard_id: int,
        wait_if_busy: bool = False,
        already_reserved: bool = False,
        force: bool = True,
    ) -> bool:
        """Compact one shard with read/sort/merge/fsync completely OUTSIDE self._lock.

        Step 1 (<1 ms under lock): reserve shard_id & snapshot immutable prefix [0..snap_n).
        Step 2 (lock-free): read [0..snap_n), C11 filter + radix sort/merge + scan, write tmp+fsync.
        Step 3 (<1 ms under lock): append any concurrent tail [snap_n..cur_n), atomically swap shard,
            register collision pairs and persist index_meta.json together (zero silent solution loss!).
        """
        entry_sz = RADIX_ENTRY_STRUCT.size
        reserved = already_reserved
        tmp_path: str | None = None
        reg_batch = None
        try:
            with self._lock:
                if not reserved:
                    while shard_id in self._compacting_shards and not self._closed:
                        if not wait_if_busy:
                            return False
                        self._compacting_cond.wait(timeout=0.5)
                    if self._closed or self._cancel_flag.value != 0:
                        return False
                    self._compacting_shards.add(shard_id)
                    reserved = True
                elif self._closed or self._cancel_flag.value != 0:
                    return False

                snap_n = self.shard_counts[shard_id]
                snap_sorted = self.shard_sorted_prefixes[shard_id]
                snap_delta = snap_n - snap_sorted
                if snap_n <= 1 or snap_sorted >= snap_n:
                    if snap_sorted != snap_n:
                        self.shard_sorted_prefixes[shard_id] = snap_n
                        self._save_index_meta_unlocked()
                    return False
                if not force:
                    thresh = self._shard_compaction_threshold(shard_id, snap_sorted)
                    small_imm = (
                        self.immediate_small_shard_max_entries > 0
                        and snap_n <= self.immediate_small_shard_max_entries
                        and snap_delta > 0
                    )
                    if snap_delta < thresh and not small_imm:
                        return False
                snap_pruned = set(self._pruned_rids)
                s_path = self._shard_path(shard_id)

            if self._cancel_flag.value != 0:
                return False

            # Step 2: lock-free read of immutable prefix [0..snap_n * 16), C11 sort/scan, tmp write
            raw = bytearray(snap_n * entry_sz)
            with open(s_path, "rb") as sfh:
                got = _read_into_exact(sfh, raw)
            if got != snap_n * entry_sz:
                raise RuntimeError(f"Shard {s_path} byte size mismatch ({got} != {snap_n * entry_sz})")
            if self._cancel_flag.value != 0:
                return False
            entries_arr = (RadixEntry131 * snap_n).from_buffer(raw)

            removed_rids: list[int] = []
            removed_cnt = 0
            work_n = snap_n
            work_sorted = snap_sorted
            if snap_pruned:
                kept, new_sp, removed_rids = self._filter_pruned_entries_c11_set(
                    entries_arr, work_n, work_sorted, snap_pruned
                )
                removed_cnt = work_n - kept
                work_n = kept
                work_sorted = new_sp

            if self._cancel_flag.value != 0:
                return False

            pairs: list[tuple[int, int]] = []
            dedup_dropped = 0
            if work_n > 1 and work_sorted < work_n:
                out_uniq = ctypes.c_size_t(0)
                out_min_new = ctypes.c_uint64(0)
                max_pairs = min(65536, max(64, (work_n - work_sorted) * 2))
                pairs_arr = (CollisionPair131 * max_pairs)()
                found = int(self.lib.eccp131_sort_and_scan_shard(
                    entries_arr,
                    work_n,
                    work_sorted,
                    ctypes.byref(out_uniq),
                    ctypes.byref(out_min_new),
                    pairs_arr,
                    max_pairs,
                ))
                if found < 0:
                    raise RuntimeError(f"eccp131_sort_and_scan_shard failed on shard {shard_id}")
                uniq_n = int(out_uniq.value)
                if found > max_pairs:
                    pairs_arr = (CollisionPair131 * found)()
                    found2 = int(self.lib.eccp131_rescan_sorted_shard(
                        entries_arr,
                        uniq_n,
                        out_min_new.value,
                        pairs_arr,
                        found,
                    ))
                    if found2 < 0 or found2 > found:
                        raise RuntimeError(f"eccp131_rescan_sorted_shard failed on shard {shard_id}")
                    found = found2
                dedup_dropped = work_n - uniq_n
                if found > 0:
                    pairs = [(int(pairs_arr[i].rec_id_a), int(pairs_arr[i].rec_id_b)) for i in range(found)]
            else:
                uniq_n = work_n

            if self._cancel_flag.value != 0:
                return False

            # Write compacted prefix to temp file + fsync completely outside self._lock (cross-platform safe)
            fd_t, tmp_path = tempfile.mkstemp(prefix=f".{s_path.name}.cmp.", dir=str(self.shards_dir))
            fd_owned = False
            try:
                if hasattr(os, "fchmod"):
                    try:
                        os.fchmod(fd_t, 0o600)
                    except OSError:
                        pass
                tfh = os.fdopen(fd_t, "wb", buffering=0)
                fd_owned = True
                with tfh:
                    if uniq_n > 0:
                        _write_all_unbuffered(tfh, memoryview(raw)[:uniq_n * entry_sz])
                    os.fsync(tfh.fileno())
            except BaseException:
                if not fd_owned:
                    try:
                        os.close(fd_t)
                    except OSError:
                        pass
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    tmp_path = None
                raise

            # Step 3 (<1 ms under lock): carry forward concurrent tail, swap atomically, register pairs + meta
            with self._lock:
                if self._closed or self._cancel_flag.value != 0:
                    return False
                cur_n = self.shard_counts[shard_id]
                tail_n = max(0, cur_n - snap_n)
                if tail_n > 0:
                    tail_buf = bytearray(tail_n * entry_sz)
                    with open(s_path, "rb") as sfh_tail:
                        sfh_tail.seek(snap_n * entry_sz)
                        got_t = _read_into_exact(sfh_tail, tail_buf)
                    if got_t != tail_n * entry_sz:
                        raise RuntimeError(f"Shard {s_path} tail read mismatch ({got_t} != {tail_n * entry_sz})")
                    with open(tmp_path, "r+b", buffering=0) as tfh_tail:
                        tfh_tail.seek(0, os.SEEK_END)
                        _write_all_unbuffered(tfh_tail, tail_buf)
                        os.fsync(tfh_tail.fileno())
                os.replace(tmp_path, s_path)
                tmp_path = None
                _fsync_parent_dir(s_path)
                new_total = uniq_n + tail_n
                self.shard_counts[shard_id] = new_total
                self.shard_sorted_prefixes[shard_id] = uniq_n
                self._compacted_tombstones += removed_cnt + dedup_dropped
                if removed_rids:
                    self._pruned_rids.difference_update(removed_rids)
                # Clear stale re-enqueue triggered while Step 2 ran unless tail_n itself meets threshold
                new_thresh = self._shard_compaction_threshold(shard_id, uniq_n)
                tail_small_imm = (
                    self.immediate_small_shard_max_entries > 0
                    and new_total <= self.immediate_small_shard_max_entries
                    and tail_n > 0
                    and new_total > 1
                )
                if tail_n < new_thresh and not tail_small_imm:
                    self._dirty_compact_shards.discard(shard_id)
                if pairs:
                    reg_batch = self._register_collision_batch_unlocked(pairs)
                self._save_index_meta_unlocked()

            # Enqueue registered collision batch BEFORE releasing _compacting_shards reservation
            # so flush_compactions() / scan_dirty_shards(wait_collisions=True) never miss it!
            if reg_batch is not None:
                self._collision_q.put(reg_batch)
                reg_batch = None
            return True
        finally:
            if reg_batch is not None:
                self._collision_q.put(reg_batch)
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            if reserved:
                with self._lock:
                    self._compacting_shards.discard(shard_id)
                    self._compacting_cond.notify_all()

    def flush_compactions(self) -> None:
        """Drain any queued asynchronous shard compactions cleanly."""
        while True:
            s_id: int | None = None
            with self._lock:
                if self._closed or self._cancel_flag.value != 0:
                    return
                for cand in sorted(self._dirty_compact_shards):
                    if cand not in self._compacting_shards:
                        self._dirty_compact_shards.discard(cand)
                        self._compacting_shards.add(cand)
                        s_id = cand
                        break
                if s_id is None:
                    if self._compacting_shards:
                        self._compacting_cond.wait(timeout=0.5)
                        continue
                    return
            self._compact_one_shard_lockfree(s_id, wait_if_busy=True, already_reserved=True, force=False)

    def scan_dirty_shards(self, force: bool = True, wait_collisions: bool = True) -> int | None:
        """Compact, deduplicate, and collision-scan dirty radix shards on disk (lock-free sort/fsync)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("RadixDpStore is closed")
            to_scan: list[int] = []
            for s_id in range(RADIX_SHARDS):
                delta = self.shard_counts[s_id] - self.shard_sorted_prefixes[s_id]
                if delta <= 0:
                    continue
                thresh = self._shard_compaction_threshold(s_id, self.shard_sorted_prefixes[s_id])
                if force or delta >= thresh:
                    to_scan.append(s_id)

        for s_id in to_scan:
            self._compact_one_shard_lockfree(s_id, wait_if_busy=True)

        with self._lock:
            if not self._closed:
                while self._compacting_shards and not self._closed:
                    self._compacting_cond.wait(timeout=0.5)
                if not self._closed and self._pruned_rids:
                    if self._compact_pruned_from_all_shards_unlocked():
                        self._save_index_meta_unlocked()

        if wait_collisions:
            self.flush_collisions()
            with self._lock:
                while self._compacting_shards and not self._closed:
                    self._compacting_cond.wait(timeout=0.5)
                if not self._closed and self._pruned_rids:
                    if self._compact_pruned_from_all_shards_unlocked():
                        self._save_index_meta_unlocked()
        return self.solution

    def ingest_dpbin_batch(
        self,
        raw_bytes: bytes,
        enforce_seed_range: bool = False,
        seed_lo: int = 0,
        seed_hi: int = 0,
        reject_in_batch_duplicates: bool = True,
        wait_collisions: bool = True,
    ) -> dict:
        """Validate, durably archive, index, and collision-check a batch of 52-byte `.dpbin` records."""
        shards_c, klo_c, khi_c, t_c, steps_c = self.verify_dpbin_bytes(
            raw_bytes,
            enforce_seed_range=enforce_seed_range,
            seed_lo=seed_lo,
            seed_hi=seed_hi,
        )
        return self.ingest_preverified_batch(
            raw_bytes,
            shards_c,
            klo_c,
            khi_c,
            t_c,
            steps_c,
            reject_in_batch_duplicates=reject_in_batch_duplicates,
            wait_collisions=wait_collisions,
        )

    def ingest_preverified_batch(
        self,
        raw_bytes: bytes,
        shards_c,
        klo_c,
        khi_c,
        t_c,
        steps_c,
        reject_in_batch_duplicates: bool = True,
        wait_collisions: bool = False,
    ) -> dict:
        count = len(raw_bytes) // _DPBIN_REC_STRUCT.size
        if reject_in_batch_duplicates and count > 1:
            seen_t: set[int] = set()
            fp_counts: dict[tuple[int, int], int] = {}
            for i in range(count):
                ti = int(t_c[i])
                if ti in seen_t:
                    raise BatchValidationError(
                        f"Duplicate walk seed t={ti} at index {i} within submitted batch",
                        code=-8,
                        bad_index=i,
                        cheated=True,
                    )
                seen_t.add(ti)
                fp = (int(klo_c[i]), int(khi_c[i]))
                c_fp = fp_counts.get(fp, 0) + 1
                if c_fp > 2:
                    raise BatchValidationError(
                        f"Excess identical 80-bit fingerprint records at index {i}",
                        code=-8,
                        bad_index=i,
                        cheated=True,
                    )
                fp_counts[fp] = c_fp

        queued_pairs: list[tuple[int, int]] = []
        reg_batch = None
        with self._lock:
            if self._closed:
                raise RuntimeError("RadixDpStore is closed")
            fh = self._archive_fh
            base_rec_id = self.total_records
            if count > 0 and (base_rec_id + count - 1) > MAX_REC_ID48:
                raise OverflowError("Archive exceeded 48-bit record ID capacity")
            fh.seek(0, os.SEEK_END)
            start_pos = fh.tell()
            exp_pos = _DPBIN_HDR_STRUCT.size + base_rec_id * _DPBIN_REC_STRUCT.size
            if start_pos != exp_pos:
                raise RuntimeError(f"Archive EOF offset mismatch ({start_pos} != {exp_pos})")
            try:
                _write_all_unbuffered(fh, raw_bytes)
                fh.flush()
                if self.fsync_archive:
                    os.fsync(fh.fileno())
                touched = self._append_shard_entries_unlocked(shards_c, klo_c, khi_c, base_rec_id, 0, count)
            except BaseException:
                try:
                    fh.truncate(start_pos)
                    fh.seek(start_pos)
                except OSError:
                    pass
                raise

            batch_steps = sum(int(steps_c[i]) for i in range(count))
            self.total_records += count
            self.total_steps += batch_steps
            hot_pairs = self._probe_insert_hot_cache_unlocked(klo_c, khi_c, base_rec_id, count)
            if hot_pairs:
                queued_pairs.extend(hot_pairs)

            wake_compactor = False
            for s_id in touched:
                s_total = self.shard_counts[s_id]
                s_sorted = self.shard_sorted_prefixes[s_id]
                s_delta = s_total - s_sorted
                # Staggered geometric LSM compaction scheduled asynchronously outside locks
                compaction_thresh = self._shard_compaction_threshold(s_id, s_sorted)
                if s_delta >= compaction_thresh or (
                    self.immediate_small_shard_max_entries > 0
                    and s_total <= self.immediate_small_shard_max_entries
                    and s_delta > 0
                    and s_total > 1
                ):
                    self._dirty_compact_shards.add(s_id)
                    wake_compactor = True

            if queued_pairs:
                reg_batch = self._register_collision_batch_unlocked(queued_pairs)
            self._save_index_meta_unlocked()
            total_now = self.total_records

        if wake_compactor:
            self._compaction_event.set()
        if reg_batch is not None:
            self._collision_q.put(reg_batch)
        if wait_collisions:
            if wake_compactor:
                self.flush_compactions()
            self.flush_collisions()

        return {
            "accepted": count,
            "accepted_steps": batch_steps,
            "base_rec_id": base_rec_id,
            "total_dps": total_now,
            "solved": self.solution is not None,
            "solution": self.solution,
        }

    def close(self) -> None:
        self._cancel_flag.value = 1
        self._compaction_event.set()
        cthr = self._compaction_thread
        if cthr is not None:
            if threading.current_thread() is not cthr:
                cthr.join(timeout=5.0)
            self._compaction_thread = None
        thr = self._collision_thread
        if thr is not None:
            self._collision_q.put(None)
            if threading.current_thread() is not thr:
                thr.join(timeout=5.0)
            self._collision_thread = None
        fin = getattr(self, "_finalizer", None)
        if fin is not None and fin.alive:
            fin.detach()

        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._compacting_cond.notify_all()
            if self._tombstones_fh is not None:
                try:
                    self._tombstones_fh.flush()
                    if self.fsync_archive:
                        os.fsync(self._tombstones_fh.fileno())
                except OSError:
                    pass
                try:
                    self._tombstones_fh.close()
                except OSError:
                    pass
                self._tombstones_fh = None
            if self._archive_fh is not None:
                try:
                    self._archive_fh.flush()
                    os.fsync(self._archive_fh.fileno())
                except OSError:
                    pass
                try:
                    self._archive_fh.close()
                except OSError:
                    pass
                self._archive_fh = None
            if self._registered_dir:
                with self._ACTIVE_DIRS_LOCK:
                    self._ACTIVE_DIRS.discard(self._res_dir)
                self._registered_dir = False
            if self._lock_fh is not None:
                if getattr(self, "_win_locked", False) and msvcrt is not None:
                    try:
                        self._lock_fh.seek(0)
                        msvcrt.locking(self._lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                    self._win_locked = False
                try:
                    self._lock_fh.close()
                except OSError:
                    pass
                self._lock_fh = None


class _AsyncAuditReservoir:
    """Thread-safe bounded audit queue with step-weighted A-Res reservoir replacement.

    When queue depth < capacity, items enqueue FIFO with zero drops (preserving
    deterministic auditing for low traffic and unit tests). When untrusted DP
    arrival rate exceeds CPU walk-replay capacity (e.g. w=30 multi-GPU fleets),
    incoming sampled DPs compete via log-domain Efraimidis-Spirakis (A-Res)
    weighted replacement so:
      1. HTTP DP uploads never block or return HTTP 503 when background CPU
         auditing is saturated.
      2. Large `steps` claims have proportionally higher audit retention without
         collapsing float64 keys or starving normal shorter DPs.
    """

    def __init__(self, capacity: int, rng: secrets.SystemRandom):
        self._cap = max(1, int(capacity))
        self._rng = rng
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._all_done = threading.Condition(self._lock)
        self._buf: list[tuple] = []
        self._keys: list[float] = []
        self._active = 0
        self._saturated_epoch = False
        self._closed = False
        self.replaced_count = 0

    def _sample_key(self, weight: float) -> float:
        w = max(1.0, float(weight))
        # Log-domain A-Res key: strictly monotonic with u^(1/w), full 53-bit precision up to 1e300.
        u = 1.0 - self._rng.random()
        if u <= 0.0:
            u = 1e-300
        return math.log(u) / w

    def enqueue(self, item: tuple, weight: float = 1.0) -> bool:
        """Insert item using log-domain step-weighted A-Res replacement when full.
        FIFO when below capacity for deterministic low-load / unit-test behavior."""
        with self._lock:
            if self._closed:
                return False
            key = self._sample_key(weight)
            if len(self._buf) < self._cap:
                self._buf.append(item)
                self._keys.append(key)
                self._not_empty.notify()
                return True
            self._saturated_epoch = True
            self.replaced_count += 1
            min_idx = min(range(len(self._keys)), key=self._keys.__getitem__)
            if key > self._keys[min_idx]:
                self._buf[min_idx] = item
                self._keys[min_idx] = key
                return True
            return False

    def pop(self) -> tuple | None:
        with self._lock:
            while not self._buf and not self._closed:
                self._not_empty.wait()
            if self._closed:
                return None
            if self._saturated_epoch and len(self._buf) > 1:
                # Uniformly sample from the step-weighted reservoir to avoid starving shorter DPs.
                idx = self._rng.randrange(len(self._buf))
                item = self._buf[idx]
                self._buf[idx] = self._buf[-1]
                self._buf.pop()
                self._keys[idx] = self._keys[-1]
                self._keys.pop()
            else:
                item = self._buf.pop(0)
                self._keys.pop(0)
            if not self._buf:
                self._saturated_epoch = False
            self._active += 1
            return item

    def task_done(self) -> None:
        with self._lock:
            if self._active > 0:
                self._active -= 1
            if self._active == 0 and not self._buf:
                self._all_done.notify_all()

    def join(self) -> None:
        with self._lock:
            while self._active > 0 or self._buf:
                self._all_done.wait()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._buf.clear()
            self._keys.clear()
            self._saturated_epoch = False
            self._not_empty.notify_all()
            if self._active == 0:
                self._all_done.notify_all()

    def stats(self) -> tuple[int, int, int]:
        """Return (queued, active, replaced_count)."""
        with self._lock:
            return len(self._buf), self._active, self.replaced_count


def _async_audit_worker(
    coord_ref: weakref.ReferenceType,
    audit_q: _AsyncAuditReservoir,
    cancel_flag: ctypes.c_int,
) -> None:
    """Bounded multi-worker background walk-replay auditor for long w>=28 untrusted DPs."""
    while True:
        item = audit_q.pop()
        if item is None:
            return
        coord = coord_ref()
        try:
            if coord is not None and cancel_flag.value == 0:
                coord._run_async_audit_item(item, cancel_flag)
        except Exception:
            pass
        finally:
            audit_q.task_done()


class _UntrustedLeaseSeedTracker:
    """Bounded per-lease seen-seed set/bitmap preventing untrusted cross-batch duplicate
    DP replays from inflating confirmed_cursor or bloating archive.dpbin."""

    __slots__ = ("seed_lo", "span", "_sparse", "_bitmap")

    def __init__(self, seed_lo: int, seed_hi: int):
        self.seed_lo = seed_lo
        self.span = max(1, seed_hi - seed_lo)
        self._sparse: set[int] | None = set()
        self._bitmap: bytearray | None = None

    def is_seen(self, seed_t: int) -> bool:
        off = seed_t - self.seed_lo
        if off < 0 or off >= self.span:
            return False
        bm = self._bitmap
        if bm is not None:
            return bool(bm[off >> 3] & (1 << (off & 7)))
        return off in self._sparse

    def mark_seen(self, seed_t: int) -> None:
        off = seed_t - self.seed_lo
        if off < 0 or off >= self.span:
            return
        bm = self._bitmap
        if bm is not None:
            bm[off >> 3] |= 1 << (off & 7)
            return
        sp = self._sparse
        sp.add(off)
        bm_bytes = (self.span + 7) >> 3
        if len(sp) * 48 > bm_bytes:
            new_bm = bytearray(bm_bytes)
            for prev_off in sp:
                new_bm[prev_off >> 3] |= 1 << (prev_off & 7)
            self._bitmap = new_bm
            self._sparse = None

    def seen_seeds_from(self, min_seed: int) -> list[int]:
        """Return sorted seen seeds >= min_seed within this lease tracker."""
        min_off = max(0, min_seed - self.seed_lo)
        if min_off >= self.span:
            return []
        bm = self._bitmap
        if bm is None:
            sp = self._sparse
            if not sp:
                return []
            return sorted(self.seed_lo + off for off in sp if off >= min_off)
        out: list[int] = []
        start_b = min_off >> 3
        span = self.span
        base = self.seed_lo
        for b_idx in range(start_b, len(bm)):
            byte = bm[b_idx]
            if not byte:
                continue
            bit_base = b_idx << 3
            while byte:
                lsb = byte & -byte
                off = bit_base + (lsb.bit_length() - 1)
                if off >= min_off and off < span:
                    out.append(base + off)
                byte ^= lsb
        return out


_ANSI_ESC_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


def _clean_telemetry_str(val: str, max_len: int) -> str:
    stripped = _ANSI_ESC_RE.sub("", val)
    return "".join(ch for ch in stripped if 0x20 <= ord(ch) <= 0x7E).strip()[:max_len]


def _worker_build_version() -> str:
    """Return embedded binary build version (from ECCP131_BUILD_VERSION or BUILD_VERSION),
    or 'source' when running directly from a source checkout."""
    ver = (os.environ.get("ECCP131_BUILD_VERSION") or "").strip()
    if not ver:
        vfile = solver_mod.ROOT_DIR / "BUILD_VERSION"
        if vfile.is_file():
            try:
                with vfile.open("rb") as fh:
                    ver = fh.read(256).decode("utf-8", errors="ignore").strip()
            except OSError:
                ver = ""
    return _clean_telemetry_str(ver or "source", 64) or "source"


def _sanitize_gpu_info(gpu_info: object) -> dict:
    """Validate and sanitize worker-reported hardware metadata before persisting."""
    if not isinstance(gpu_info, dict):
        return {}
    out: dict = {}
    for k, max_len in (
        ("device_name", 128),
        ("backend", 16),
        ("platform", 64),
        ("worker_version", 64),
    ):
        v = gpu_info.get(k)
        if isinstance(v, str):
            clean = _clean_telemetry_str(v, max_len)
            if clean:
                out[k] = clean
    if type(gpu_info.get("is_warpspec")) is bool:
        out["is_warpspec"] = gpu_info["is_warpspec"]
    for k, lo, hi in (
        ("device_id", 0, 1024),
        ("total_walks", 0, 100_000_000),
        ("compute_cap", 1, 999),
    ):
        v = gpu_info.get(k)
        if type(v) is int and lo <= v <= hi:
            out[k] = v
    return out


def _coordinator_state_persister(
    coord_ref: weakref.ReferenceType,
    wake_ev: threading.Event,
    stop_ev: threading.Event,
    cancel_flag: ctypes.c_int,
    interval_sec: float,
) -> None:
    """Background debounced state snapshot persister: encodes JSON under lock at most
    once per interval_sec and executes atomic write + fsync completely outside self._lock."""
    last_flush_t = 0.0
    while cancel_flag.value == 0 and not stop_ev.is_set():
        wake_ev.wait(timeout=max(0.25, interval_sec))
        if cancel_flag.value != 0 or stop_ev.is_set():
            return
        wake_ev.clear()
        coord = coord_ref()
        if coord is None:
            return
        if interval_sec > 0.0 and last_flush_t > 0.0:
            wait_rem = interval_sec - (time.monotonic() - last_flush_t)
            if wait_rem > 0.0:
                if stop_ev.wait(timeout=wait_rem) or cancel_flag.value != 0:
                    return
                wake_ev.clear()
        try:
            if coord._flush_dirty_state_snapshot():
                last_flush_t = time.monotonic()
        except Exception:
            pass


class RemoteCheckpointLocker:
    """Thread-safe persistent locker storing authenticated off-box GPU slot-checkpoint bundles.

    Each versioned ``<ckpt_id>.g<gen>.bundle`` stores:
      4-byte big-endian ``meta_len`` | UTF-8 ``lease_meta.json`` | raw ``slot_ckpt.bin``
    """

    def __init__(
        self,
        locker_dir: str | Path,
        cfg_digest_hex: str,
        ttl_sec: float = REMOTE_CKPT_TTL_SEC,
        max_slots: int = MAX_REMOTE_CKPT_SLOTS,
        max_ckpt_bytes: int = MAX_REMOTE_CKPT_BYTES,
        max_meta_bytes: int = MAX_REMOTE_CKPT_META_BYTES,
        active_lease_ids_fn=None,
        active_lease_expiries_fn=None,
        renew_leases_on_checkout_fn=None,
    ):
        if isinstance(ttl_sec, bool) or not isinstance(ttl_sec, (int, float)) or not math.isfinite(ttl_sec) or ttl_sec <= 0:
            raise ValueError("remote_ckpt_ttl_sec must be finite and > 0")
        if type(max_slots) is not int or max_slots < 1:
            raise ValueError("max_slots must be an int >= 1")
        if type(max_ckpt_bytes) is not int or max_ckpt_bytes < 1:
            raise ValueError("max_ckpt_bytes must be an int >= 1")
        if type(max_meta_bytes) is not int or max_meta_bytes < 1:
            raise ValueError("max_meta_bytes must be an int >= 1")
        self.locker_dir = Path(locker_dir)
        self.index_path = self.locker_dir / "index.json"
        self.cfg_digest_hex = str(cfg_digest_hex)
        self.ttl_sec = float(ttl_sec)
        self.max_slots = max_slots
        self.max_ckpt_bytes = max_ckpt_bytes
        self.max_meta_bytes = max_meta_bytes
        self._active_lease_ids_fn = active_lease_ids_fn
        self._active_lease_expiries_fn = active_lease_expiries_fn
        self._renew_leases_on_checkout_fn = renew_leases_on_checkout_fn
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}
        self._parked_lease_ids: dict[str, float] = {}
        self._parked_slot_count: int = 0
        self._load_index()

    @staticmethod
    def _validate_bucket(bucket: str) -> str:
        if not isinstance(bucket, str) or not REMOTE_CKPT_BUCKET_RE.match(bucket):
            raise ValueError("Invalid remote checkpoint bucket (expected 1..128 of [A-Za-z0-9._-])")
        return bucket

    @staticmethod
    def _validate_ckpt_id(ckpt_id: str, *, allow_new: bool = False) -> str:
        if allow_new and ckpt_id == "new":
            return ckpt_id
        if not isinstance(ckpt_id, str) or not REMOTE_CKPT_ID_RE.match(ckpt_id):
            raise ValueError("Invalid remote checkpoint id (expected 32 lowercase hex chars)")
        return ckpt_id

    @staticmethod
    def _worker_matches(owner_wid: str, target_wid: str) -> bool:
        if owner_wid == target_wid:
            return True
        prefix = f"{target_wid}-gpu"
        if owner_wid.startswith(prefix):
            suffix = owner_wid[len(prefix):]
            return bool(suffix) and suffix.isascii() and suffix.isdigit()
        return False

    def _bundle_path(self, ckpt_id: str, entry: dict | None = None) -> Path:
        if isinstance(entry, dict):
            bf = entry.get("bundle_file")
            if isinstance(bf, str) and bf and "/" not in bf and "\\" not in bf and bf.endswith(".bundle"):
                return self.locker_dir / bf
        return self.locker_dir / f"{ckpt_id}.bundle"

    def _ensure_dir_unlocked(self) -> None:
        if not self.locker_dir.exists():
            self.locker_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.locker_dir, 0o700)
            except OSError:
                pass

    def _unlink_bundle_quiet(self, path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _evict_dead_unlocked(self) -> bool:
        """Evict entries whose cfg_digest mismatches or whose leases are all inactive."""
        now = time.time()
        active_exp: dict[str, float] | None = None
        active_lids: set[str] | None = None
        if self._active_lease_expiries_fn is not None:
            try:
                active_exp = self._active_lease_expiries_fn()
            except Exception:
                active_exp = None
        elif self._active_lease_ids_fn is not None:
            try:
                active_lids = self._active_lease_ids_fn()
            except Exception:
                active_lids = None
        dead_ids: list[str] = []
        for cid, entry in self._entries.items():
            bp = self._bundle_path(cid, entry)
            if not bp.is_file():
                dead_ids.append(cid)
                continue
            if entry.get("cfg_digest_hex") != self.cfg_digest_hex:
                dead_ids.append(cid)
                continue
            lids = entry.get("lease_ids")
            if isinstance(lids, list) and lids:
                if active_exp is not None:
                    in_grace = (
                        entry.get("status") == "parked"
                        and (now - float(entry.get("updated_at") or 0.0)) < PARKED_LEASE_GRACE_SEC
                    )
                    if not any(
                        lid in active_exp and (active_exp[lid] > now or in_grace)
                        for lid in lids
                    ):
                        dead_ids.append(cid)
                elif active_lids is not None:
                    if not any(lid in active_lids for lid in lids):
                        dead_ids.append(cid)
        for cid in dead_ids:
            ent = self._entries.pop(cid, None)
            if ent is not None:
                self._unlink_bundle_quiet(self._bundle_path(cid, ent))
        return bool(dead_ids)

    def _load_index(self) -> None:
        if not self.locker_dir.is_dir():
            return
        loaded: dict[str, dict] = {}
        dirty = False
        if self.index_path.exists():
            try:
                doc = json.loads(self.index_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                doc = None
            raw_entries = doc.get("entries") if isinstance(doc, dict) else None
            if isinstance(raw_entries, dict):
                for cid, entry in raw_entries.items():
                    if not (isinstance(cid, str) and REMOTE_CKPT_ID_RE.match(cid) and isinstance(entry, dict)):
                        dirty = True
                        continue
                    if entry.get("cfg_digest_hex") != self.cfg_digest_hex:
                        dirty = True
                        continue
                    if entry.get("status") not in ("parked", "checked_out"):
                        dirty = True
                        continue
                    bp = self._bundle_path(cid, entry)
                    if not bp.is_file():
                        dirty = True
                        continue
                    loaded[cid] = dict(entry)
        self._entries = loaded
        if self._evict_dead_unlocked():
            dirty = True
        referenced = {self._bundle_path(cid, ent).name for cid, ent in self._entries.items()}
        try:
            for p in self.locker_dir.iterdir():
                if ".tmp." in p.name or (p.name.endswith(".bundle") and p.name not in referenced):
                    self._unlink_bundle_quiet(p)
        except OSError:
            pass
        if dirty:
            self._persist_index_unlocked()
        else:
            self._rebuild_parked_lease_snapshot_unlocked()

    def _rebuild_parked_lease_snapshot_unlocked(self) -> None:
        snap: dict[str, float] = {}
        parked_cnt = 0
        for entry in self._entries.values():
            if entry.get("status") != "parked":
                continue
            parked_cnt += 1
            upd = float(entry.get("updated_at") or 0.0)
            for lid in (entry.get("lease_ids") or ()):
                if isinstance(lid, str) and lid:
                    prev = snap.get(lid, 0.0)
                    if upd > prev:
                        snap[lid] = upd
        self._parked_lease_ids = snap
        self._parked_slot_count = parked_cnt

    def _persist_index_unlocked(self) -> None:
        self._ensure_dir_unlocked()
        _atomic_write_json(
            self.index_path,
            {"version": 2, "entries": self._entries},
            mode=0o600,
            compact=True,
        )
        self._rebuild_parked_lease_snapshot_unlocked()

    def precheck_put(
        self,
        ckpt_id: str,
        bucket: str,
        worker_id: str,
        expected_sha256: str,
        content_length: int,
        client_gen: int | None = None,
    ) -> int | None:
        """Validate upload headers, ownership, status, and fencing gen BEFORE streaming up to 96 MiB."""
        cid = self._validate_ckpt_id(ckpt_id, allow_new=True)
        bkt = self._validate_bucket(bucket)
        wid = CoordinatorState._validate_worker_id(worker_id)
        if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.match(expected_sha256):
            raise ValueError("Invalid X-Slot-Sha256 (expected 64 lowercase hex chars)")
        max_total = _REMOTE_CKPT_HDR_STRUCT.size + self.max_meta_bytes + self.max_ckpt_bytes
        if type(content_length) is not int or content_length <= _REMOTE_CKPT_HDR_STRUCT.size:
            raise ValueError("Invalid Content-Length for slot-checkpoint bundle")
        if content_length > max_total:
            raise ValueError(f"Slot-checkpoint bundle exceeds {max_total} B limit")
        with self._lock:
            if cid == "new":
                if len(self._entries) >= self.max_slots:
                    if self._evict_dead_unlocked():
                        self._persist_index_unlocked()
                if len(self._entries) >= self.max_slots:
                    raise ServerBusyError(f"Remote checkpoint locker is full ({self.max_slots} slots)")
                return None
            entry = self._entries.get(cid)
            if entry is None:
                raise KeyError(f"Unknown slot checkpoint {cid}")
            if entry.get("status") != "checked_out":
                raise SlotConflictError(f"Slot checkpoint {cid} is not checked out (status={entry.get('status')})")
            if entry.get("bucket") != bkt:
                raise SlotConflictError(f"Bucket mismatch for slot checkpoint {cid}")
            if entry.get("worker_id") != wid:
                raise SlotConflictError(f"Slot checkpoint {cid} is owned by another worker")
            cur_gen = int(entry.get("gen", 0))
            if client_gen is not None and cur_gen != client_gen:
                raise SlotConflictError(f"Slot checkpoint {cid} fencing gen mismatch (got {client_gen}, current {cur_gen})")
            return cur_gen

    def save_bundle_from_stream(
        self,
        *,
        ckpt_id: str,
        bucket: str,
        worker_id: str,
        expected_sha256: str,
        content_length: int,
        park: bool,
        read_chunk_fn,
        deadline_mono: float | None = None,
        expected_gen: int | None = None,
    ) -> dict:
        """Stream a slot-checkpoint bundle directly to a versioned file, verify hashes/meta, and commit atomically."""
        cid_req = self._validate_ckpt_id(ckpt_id, allow_new=True)
        bkt = self._validate_bucket(bucket)
        wid = CoordinatorState._validate_worker_id(worker_id)
        if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.match(expected_sha256):
            raise ValueError("Invalid X-Slot-Sha256 (expected 64 lowercase hex chars)")
        max_total = _REMOTE_CKPT_HDR_STRUCT.size + self.max_meta_bytes + self.max_ckpt_bytes
        if type(content_length) is not int or content_length <= _REMOTE_CKPT_HDR_STRUCT.size:
            raise ValueError("Invalid Content-Length for slot-checkpoint bundle")
        if content_length > max_total:
            raise ValueError(f"Slot-checkpoint bundle exceeds {max_total} B limit")

        final_cid = secrets.token_hex(16) if cid_req == "new" else cid_req
        with self._lock:
            self._ensure_dir_unlocked()
        tmp_path = self.locker_dir / f"{final_cid}.bundle.tmp.{threading.get_ident()}.{secrets.token_hex(6)}"

        def _read_exact_stream(n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    raise TimeoutError("Slot-checkpoint upload timed out")
                part = read_chunk_fn(min(n - len(buf), 65536))
                if not part:
                    raise ValueError("Truncated slot-checkpoint upload body")
                buf.extend(part)
            return bytes(buf)

        new_bundle_path: Path | None = None
        committed = False
        try:
            hdr_b = _read_exact_stream(_REMOTE_CKPT_HDR_STRUCT.size)
            (meta_len,) = _REMOTE_CKPT_HDR_STRUCT.unpack(hdr_b)
            if not (1 <= meta_len <= self.max_meta_bytes):
                raise ValueError(f"Invalid meta_len {meta_len} in slot-checkpoint bundle")
            ckpt_len = content_length - _REMOTE_CKPT_HDR_STRUCT.size - meta_len
            if ckpt_len <= 0:
                raise ValueError("Slot-checkpoint bundle has empty slot_ckpt.bin payload")
            if ckpt_len > self.max_ckpt_bytes:
                raise ValueError(f"slot_ckpt.bin exceeds {self.max_ckpt_bytes} B limit")
            meta_bytes = _read_exact_stream(meta_len)
            try:
                meta_doc = json.loads(meta_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Invalid UTF-8 JSON lease_meta in slot-checkpoint bundle") from exc
            if not isinstance(meta_doc, dict):
                raise ValueError("lease_meta in slot-checkpoint bundle must be a JSON object")
            if meta_doc.get("cfg_digest_hex") != self.cfg_digest_hex:
                raise ValueError("slot-checkpoint cfg_digest_hex mismatch with coordinator")
            raw_leases = meta_doc.get("leases")
            if not isinstance(raw_leases, list) or not raw_leases:
                raise ValueError("slot-checkpoint lease_meta must include a non-empty leases list")
            lease_ids = [
                str(l_it["lease_id"])
                for l_it in raw_leases
                if isinstance(l_it, dict) and isinstance(l_it.get("lease_id"), str) and l_it["lease_id"]
            ]
            if not lease_ids:
                raise ValueError("slot-checkpoint lease_meta must include at least one valid string lease_id")
            raw_steps_exec = meta_doc.get("per_slot_steps_executed")
            steps_exec = int(raw_steps_exec) if (type(raw_steps_exec) is int and raw_steps_exec >= 0) else 0
            meta_ckpt_sha = meta_doc.get("slot_ckpt_sha256")
            if not isinstance(meta_ckpt_sha, str) or not hmac.compare_digest(meta_ckpt_sha, expected_sha256):
                raise ValueError("slot_ckpt_sha256 in lease_meta does not match X-Slot-Sha256")

            sha_h = hashlib.sha256()
            meta_sha = hashlib.sha256(meta_bytes).hexdigest()
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as tf:
                tf.write(hdr_b)
                tf.write(meta_bytes)
                rem = ckpt_len
                while rem > 0:
                    if deadline_mono is not None and time.monotonic() >= deadline_mono:
                        raise TimeoutError("Slot-checkpoint upload timed out")
                    chunk = read_chunk_fn(min(rem, 65536))
                    if not chunk:
                        raise ValueError("Truncated slot-checkpoint payload body")
                    if len(chunk) > rem:
                        raise ValueError("Slot-checkpoint payload exceeded Content-Length")
                    sha_h.update(chunk)
                    tf.write(chunk)
                    rem -= len(chunk)
                tf.flush()
                os.fsync(tf.fileno())

            actual_sha = sha_h.hexdigest()
            if not hmac.compare_digest(actual_sha, expected_sha256):
                raise ValueError("slot_ckpt.bin SHA-256 mismatch")

            now = time.time()
            old_bundle_path: Path | None = None
            superseded_paths: list[Path] = []
            superseded_entries: list[tuple[str, dict]] = []
            with self._lock:
                if cid_req == "new":
                    lease_id_set = set(lease_ids)
                    dup_cids = [
                        ocid
                        for ocid, oent in self._entries.items()
                        if oent.get("status") == "checked_out"
                        and oent.get("bucket") == bkt
                        and oent.get("worker_id") == wid
                        and oent.get("cfg_digest_hex") == self.cfg_digest_hex
                        and bool(lease_id_set.intersection(oent.get("lease_ids") or ()))
                    ]
                    if len(self._entries) - len(dup_cids) >= self.max_slots:
                        self._evict_dead_unlocked()
                    if len(self._entries) - len(dup_cids) >= self.max_slots:
                        raise ServerBusyError(f"Remote checkpoint locker is full ({self.max_slots} slots)")
                    next_gen = 1
                else:
                    dup_cids = []
                    entry = self._entries.get(final_cid)
                    if entry is None:
                        raise KeyError(f"Slot checkpoint {final_cid} no longer exists")
                    if entry.get("status") != "checked_out":
                        raise SlotConflictError(f"Slot checkpoint {final_cid} is no longer checked out")
                    if entry.get("bucket") != bkt:
                        raise SlotConflictError(f"Bucket mismatch for slot checkpoint {final_cid}")
                    if entry.get("worker_id") != wid:
                        raise SlotConflictError(f"Slot checkpoint {final_cid} ownership changed during upload")
                    cur_gen = int(entry.get("gen", 0))
                    if expected_gen is not None and cur_gen != expected_gen:
                        raise SlotConflictError(f"Slot checkpoint {final_cid} generation changed during upload")
                    old_bundle_path = self._bundle_path(final_cid, entry)
                    next_gen = cur_gen + 1

                bundle_file = f"{final_cid}.g{next_gen}.bundle"
                new_bundle_path = self.locker_dir / bundle_file
                os.replace(tmp_path, new_bundle_path)
                _fsync_parent_dir(new_bundle_path)
                new_entry = {
                    "ckpt_id": final_cid,
                    "bundle_file": bundle_file,
                    "bucket": bkt,
                    "worker_id": wid,
                    "cfg_digest_hex": self.cfg_digest_hex,
                    "lease_ids": lease_ids,
                    "per_slot_steps_executed": steps_exec,
                    "status": "parked" if park else "checked_out",
                    "checked_out_at": 0.0 if park else now,
                    "updated_at": now,
                    "gen": next_gen,
                    "size_bytes": ckpt_len,
                    "meta_len": meta_len,
                    "bundle_size_bytes": content_length,
                    "slot_ckpt_sha256": actual_sha,
                    "meta_sha256": meta_sha,
                }
                for ocid in dup_cids:
                    oent = self._entries.pop(ocid, None)
                    if oent is not None:
                        superseded_entries.append((ocid, oent))
                        superseded_paths.append(self._bundle_path(ocid, oent))
                prev_entry = self._entries.get(final_cid)
                self._entries[final_cid] = new_entry
                try:
                    self._persist_index_unlocked()
                except BaseException:
                    if prev_entry is None:
                        self._entries.pop(final_cid, None)
                    else:
                        self._entries[final_cid] = prev_entry
                    for ocid, oent in superseded_entries:
                        self._entries[ocid] = oent
                    raise
                committed = True
            if old_bundle_path is not None and old_bundle_path != new_bundle_path:
                self._unlink_bundle_quiet(old_bundle_path)
            for sp_old in superseded_paths:
                if sp_old != new_bundle_path:
                    self._unlink_bundle_quiet(sp_old)
            return dict(new_entry)
        except BaseException:
            self._unlink_bundle_quiet(tmp_path)
            if not committed and new_bundle_path is not None:
                self._unlink_bundle_quiet(new_bundle_path)
            raise

    def checkout(self, bucket: str, worker_id: str) -> dict | None:
        bkt = self._validate_bucket(bucket)
        wid = CoordinatorState._validate_worker_id(worker_id)
        now = time.time()
        with self._lock:
            evicted = self._evict_dead_unlocked()
            candidates: list[tuple[int, int, float, str, bool]] = []
            for cid, entry in self._entries.items():
                if not self._bundle_path(cid, entry).is_file():
                    continue
                if entry.get("bucket") != bkt:
                    continue
                if entry.get("cfg_digest_hex") != self.cfg_digest_hex:
                    continue
                st = entry.get("status")
                reclaimed = False
                if st == "parked":
                    prio = 0
                elif st == "checked_out" and (now - float(entry.get("checked_out_at", 0.0))) >= self.ttl_sec:
                    prio = 1
                    reclaimed = True
                else:
                    continue
                candidates.append(
                    (prio, -int(entry.get("per_slot_steps_executed", 0) or 0), -float(entry.get("updated_at", 0.0)), cid, reclaimed)
                )
            candidates.sort()
            dead_unlinked: list[Path] = []
            dead_entries_popped: list[tuple[str, dict]] = []
            try:
                for _, _, _, chosen_id, was_reclaimed in candidates:
                    entry = self._entries.get(chosen_id)
                    if entry is None:
                        continue
                    if self._renew_leases_on_checkout_fn is not None:
                        lids = entry.get("lease_ids")
                        if isinstance(lids, list) and lids:
                            # Let ServerBusyError / transient exceptions propagate without evicting healthy bundles!
                            renewed_ok = bool(self._renew_leases_on_checkout_fn(list(lids)))
                            if not renewed_ok:
                                ent_dead = self._entries.pop(chosen_id, None)
                                if ent_dead is not None:
                                    dead_entries_popped.append((chosen_id, ent_dead))
                                    dead_unlinked.append(self._bundle_path(chosen_id, ent_dead))
                                evicted = True
                                continue
                    prev_ent_snap = dict(entry)
                    entry["status"] = "checked_out"
                    entry["worker_id"] = wid
                    entry["checked_out_at"] = now
                    entry["updated_at"] = now
                    entry["gen"] = int(entry.get("gen", 0)) + 1
                    try:
                        self._persist_index_unlocked()
                    except BaseException:
                        self._entries[chosen_id] = prev_ent_snap
                        raise
                    for dp_old in dead_unlinked:
                        self._unlink_bundle_quiet(dp_old)
                    res = dict(entry)
                    res["reclaimed"] = was_reclaimed
                    return res
                if evicted:
                    self._persist_index_unlocked()
                for dp_old in dead_unlinked:
                    self._unlink_bundle_quiet(dp_old)
                return None
            except BaseException:
                for dcid, dent in dead_entries_popped:
                    self._entries[dcid] = dent
                raise

    def open_bundle(self, ckpt_id: str, worker_id: str | None = None) -> tuple[dict, object]:
        cid = self._validate_ckpt_id(ckpt_id)
        wid = CoordinatorState._validate_worker_id(worker_id) if worker_id else None
        with self._lock:
            entry = self._entries.get(cid)
            if entry is None:
                raise KeyError(f"Unknown slot checkpoint {cid}")
            if wid is not None and (entry.get("status") != "checked_out" or entry.get("worker_id") != wid):
                raise SlotConflictError(f"Slot checkpoint {cid} is not checked out to {wid}")
            bp = self._bundle_path(cid, entry)
            try:
                fh = open(bp, "rb")
            except FileNotFoundError as exc:
                self._entries.pop(cid, None)
                self._persist_index_unlocked()
                raise KeyError(f"Slot checkpoint {cid} bundle missing on disk") from exc
            return dict(entry), fh

    def park(self, *, ckpt_id: str | None = None, worker_id: str | None = None) -> dict:
        if ckpt_id is None and worker_id is None:
            raise ValueError("park requires ckpt_id or worker_id")
        now = time.time()
        if ckpt_id is not None:
            cid = self._validate_ckpt_id(ckpt_id)
            wid = CoordinatorState._validate_worker_id(worker_id) if worker_id is not None else None
            with self._lock:
                entry = self._entries.get(cid)
                if entry is None:
                    raise KeyError(f"Unknown slot checkpoint {cid}")
                if wid is not None and entry.get("worker_id") != wid:
                    raise SlotConflictError(f"Slot checkpoint {cid} is owned by another worker")
                changed = entry.get("status") != "parked"
                if changed:
                    prev_ent_snap = dict(entry)
                    entry["status"] = "parked"
                    entry["checked_out_at"] = 0.0
                    entry["updated_at"] = now
                    entry["gen"] = int(entry.get("gen", 0)) + 1
                    try:
                        self._persist_index_unlocked()
                    except BaseException:
                        self._entries[cid] = prev_ent_snap
                        raise
                return {"parked": [cid], "count": 1 if changed else 0, "gen": int(entry.get("gen", 0))}
        wid = CoordinatorState._validate_worker_id(worker_id or "")
        with self._lock:
            parked_ids: list[str] = []
            prev_snaps: dict[str, dict] = {}
            for cid, entry in self._entries.items():
                if entry.get("status") == "checked_out" and self._worker_matches(str(entry.get("worker_id", "")), wid):
                    prev_snaps[cid] = dict(entry)
                    entry["status"] = "parked"
                    entry["checked_out_at"] = 0.0
                    entry["updated_at"] = now
                    entry["gen"] = int(entry.get("gen", 0)) + 1
                    parked_ids.append(cid)
            if parked_ids:
                try:
                    self._persist_index_unlocked()
                except BaseException:
                    for cid, snap in prev_snaps.items():
                        self._entries[cid] = snap
                    raise
            return {"parked": parked_ids, "count": len(parked_ids)}


class CoordinatorState:
    """Thread-safe campaign lease coordinator, two-tier spot-audit verifier, and RadixDpStore owner."""

    def __init__(
        self,
        data_dir: str | Path,
        w: int = DEFAULT_DP_WIDTH,
        q_point: tuple[int, int] = ECCP131_Q_POINT,
        tag: bytes = b"eccp131-v1",
        auth_token: str | None = None,
        admin_token: str | None = None,
        allow_public_workers: bool = False,
        base_seed: int = 1,
        default_lease_seeds: int = 1 << 22,
        max_lease_seeds: int = 1 << 26,
        max_untrusted_lease_seeds: int = 1 << 22,
        lease_ttl_sec: float = 1800.0,
        max_batch_dps: int = 4096,
        max_active_leases_per_public_worker: int = 16,
        max_active_leases_per_public_ip: int = 8,
        max_public_active_leases: int = 5000,
        max_total_active_leases: int = 20000,
        audit_samples_untrusted: int = 2,
        audit_rate_untrusted: float = 0.02,
        audit_samples_trusted: int = 0,
        sync_audit_max_steps: int = 500_000,
        async_audit_queue_max: int = 256,
        audit_workers: int = 1,
        max_strikes: int = 1,
        untrusted_probation_audits: int = 0,
        probation_after_unix: float | None = None,
        untrusted_probation_max_steps: int = 500_000_000_000,
        max_steps_mult: int = DEFAULT_MAX_LEN_MULT,
        hot_cache_slots: int = 1 << 20,
        fsync_archive: bool = True,
        start_overrides: dict | None = None,
        remote_ckpt_ttl_sec: float = REMOTE_CKPT_TTL_SEC,
        remote_ckpt_max_slots: int = MAX_REMOTE_CKPT_SLOTS,
    ):
        if type(base_seed) is not int or not (1 <= base_seed < UINT64_MAX):
            raise ValueError("base_seed must be an int in [1, UINT64_MAX - 1]")
        if type(default_lease_seeds) is not int or default_lease_seeds < 1:
            raise ValueError("default_lease_seeds must be an int >= 1")
        if type(max_lease_seeds) is not int or max_lease_seeds < default_lease_seeds:
            raise ValueError("max_lease_seeds must be an int >= default_lease_seeds")
        if type(max_untrusted_lease_seeds) is not int or max_untrusted_lease_seeds < 1:
            raise ValueError("max_untrusted_lease_seeds must be an int >= 1")
        if isinstance(lease_ttl_sec, bool) or not isinstance(lease_ttl_sec, (int, float)) or not math.isfinite(lease_ttl_sec) or lease_ttl_sec <= 0:
            raise ValueError("lease_ttl_sec must be finite and > 0")
        if type(max_batch_dps) is not int or not (1 <= max_batch_dps <= 65536):
            raise ValueError("max_batch_dps must be in [1, 65536]")
        if type(max_active_leases_per_public_worker) is not int or max_active_leases_per_public_worker < 1:
            raise ValueError("max_active_leases_per_public_worker must be an int >= 1")
        if type(max_active_leases_per_public_ip) is not int or max_active_leases_per_public_ip < 1:
            raise ValueError("max_active_leases_per_public_ip must be an int >= 1")
        if type(max_public_active_leases) is not int or max_public_active_leases < 0:
            raise ValueError("max_public_active_leases must be an int >= 0")
        if type(max_total_active_leases) is not int or max_total_active_leases < 1:
            raise ValueError("max_total_active_leases must be an int >= 1")
        if type(audit_samples_untrusted) is not int or audit_samples_untrusted < 0:
            raise ValueError("audit_samples_untrusted must be an int >= 0")
        if isinstance(audit_rate_untrusted, bool) or not isinstance(audit_rate_untrusted, (int, float)) or not (0.0 <= audit_rate_untrusted <= 1.0):
            raise ValueError("audit_rate_untrusted must be in [0.0, 1.0]")
        if type(audit_samples_trusted) is not int or audit_samples_trusted < 0:
            raise ValueError("audit_samples_trusted must be an int >= 0")
        if type(sync_audit_max_steps) is not int or sync_audit_max_steps < 0:
            raise ValueError("sync_audit_max_steps must be an int >= 0")
        if type(async_audit_queue_max) is not int or async_audit_queue_max < 1:
            raise ValueError("async_audit_queue_max must be an int >= 1")
        if type(audit_workers) is not int or not (1 <= audit_workers <= 64):
            raise ValueError("audit_workers must be an int in [1, 64]")
        if type(max_strikes) is not int or max_strikes < 1:
            raise ValueError("max_strikes must be an int >= 1")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token.strip()):
            raise ValueError("auth_token must be a non-empty string when set")
        if admin_token is not None and (not isinstance(admin_token, str) or not admin_token.strip()):
            raise ValueError("admin_token must be a non-empty string when set")
        if (auth_token is not None and admin_token is not None and
                hmac.compare_digest(auth_token.encode("utf-8"), admin_token.encode("utf-8"))):
            raise ValueError("admin_token must differ from worker auth_token")
        if auth_token is None and not allow_public_workers:
            raise ValueError("Either auth_token must be set or allow_public_workers=True must be enabled")

        self.data_dir = Path(data_dir)
        self.state_path = self.data_dir / "coordinator_state.json"
        self.state_wal_path = self.data_dir / "state_wal.jsonl"
        self.auth_token = auth_token
        # Strict admin separation: HTTP GET /api/v1/status never reveals solution_hex to worker auth_token
        self.admin_token = admin_token
        self.allow_public_workers = bool(allow_public_workers)
        self.default_lease_seeds = default_lease_seeds
        self.max_lease_seeds = max_lease_seeds
        self.max_untrusted_lease_seeds = min(max_lease_seeds, max_untrusted_lease_seeds)
        self.lease_ttl_sec = float(lease_ttl_sec)
        self.max_batch_dps = max_batch_dps
        self.max_active_leases_per_public_worker = max_active_leases_per_public_worker
        self.max_active_leases_per_public_ip = max_active_leases_per_public_ip
        self.max_public_active_leases = max_public_active_leases
        self.max_total_active_leases = max_total_active_leases
        self.audit_samples_untrusted = audit_samples_untrusted
        self.audit_rate_untrusted = float(audit_rate_untrusted)
        self.audit_samples_trusted = audit_samples_trusted
        self.sync_audit_max_steps = sync_audit_max_steps
        self.async_audit_queue_max = async_audit_queue_max
        if type(untrusted_probation_audits) is not int or untrusted_probation_audits < 0:
            raise ValueError("untrusted_probation_audits must be an int >= 0")
        if probation_after_unix is not None:
            if (
                isinstance(probation_after_unix, bool)
                or not isinstance(probation_after_unix, (int, float))
                or not math.isfinite(probation_after_unix)
                or probation_after_unix < 0.0
            ):
                raise ValueError("probation_after_unix must be finite and >= 0")
        if type(max_steps_mult) is not int or not (1 <= max_steps_mult <= 1000):
            raise ValueError("max_steps_mult must be an int in [1, 1000]")
        self.audit_workers = audit_workers
        self.max_strikes = max_strikes
        self.untrusted_probation_audits = untrusted_probation_audits
        self.probation_after_unix = float(probation_after_unix) if probation_after_unix is not None else None
        self.untrusted_probation_max_steps = max(0, int(untrusted_probation_max_steps))
        self.max_steps_mult = max_steps_mult
        self._remote_ckpt_ttl_sec = remote_ckpt_ttl_sec
        self._remote_ckpt_max_slots = remote_ckpt_max_slots
        self.remote_locker: RemoteCheckpointLocker | None = None
        self._sysrand = secrets.SystemRandom()

        self._lock = threading.Lock()
        self._state_write_lock = threading.Lock()
        self._state_persist_event = threading.Event()
        self._state_persist_stop_event = threading.Event()
        self._state_dirty = False
        self._state_gen = 0
        self._last_written_gen = 0
        self._wal_fh = None
        self._wal_epoch = 0
        self._state_persist_interval_sec = 5.0
        self._state_persister_thread: threading.Thread | None = None
        self._last_reap_monotonic = 0.0
        self._lb_cache_lock = threading.Lock()
        self._lb_cache_monotonic = 0.0
        self._lb_cache_snapshot: dict | None = None
        self._lb_cache_ttl_sec = 2.0
        self._status_cache_monotonic = 0.0
        self._status_cache_key: tuple | None = None
        self._status_cache_snapshot: dict | None = None
        self._status_version = 0
        self._closed = False
        self._state_loaded = False
        self._cancel_flag = ctypes.c_int(0)
        self._async_audit_q = _AsyncAuditReservoir(async_audit_queue_max, self._sysrand)
        self._untrusted_rec_spans: deque[tuple[int, int, str, str]] = deque(maxlen=65536)
        self._dp_rec_spans: deque[tuple[int, int, str, str, str | None, int | None]] = deque(maxlen=65536)
        self._untrusted_lease_seeds: dict[str, _UntrustedLeaseSeedTracker] = {}
        self._audit_threads: list[threading.Thread] = []
        self.store: RadixDpStore | None = None

        self.next_seed = base_seed
        self.reclaimed_ranges: list[list[int]] = []
        self.leases: dict[str, dict] = {}
        self.workers: dict[str, dict] = {}
        self.teams: dict[str, dict] = {}
        self.started_at = time.time()
        self._recent_dp_buckets: dict[int, dict] = {}
        self._banned_ips: dict[str, float] = {}
        self._ip_probation_steps: dict[str, tuple[int, float]] = {}
        self._worker_probation_steps: dict[str, int] = {}
        self.total_steps_reported = 0
        self.total_batches_accepted = 0
        self.total_audits_passed = 0
        self.total_audits_failed = 0

        try:
            # Hold self._lock across store creation + state reload so RadixDpStore's background
            # recovery thread blocks cleanly until _untrusted_rec_spans / _dp_rec_spans / workers are loaded.
            with self._lock:
                self.store = RadixDpStore(
                    data_dir=self.data_dir,
                    w=w,
                    max_steps=min(UINT64_MAX, self.max_steps_mult * (1 << w)),
                    q_point=q_point,
                    tag=tag,
                    hot_cache_slots=hot_cache_slots,
                    fsync_archive=fsync_archive,
                    start_overrides=start_overrides,
                    on_forged_record=self._handle_forged_record_from_store,
                    on_duplicate_records=self._handle_duplicate_records_from_store,
                )
                self._load_or_init_state()
                cfg_digest_hex_init = self.store.cfg_digest.hex()

            # Instantiate RemoteCheckpointLocker OUTSIDE self._lock so callbacks
            # can safely acquire self._lock (strict lock order: locker._lock -> coord._lock).
            def _active_lease_expiries() -> dict[str, float]:
                with self._lock:
                    return {
                        lid: float(lv.get("expires_at", 0.0))
                        for lid, lv in self.leases.items()
                        if lv.get("status") == "active"
                    }

            def _renew_leases_on_checkout(lease_ids: list[str]) -> bool:
                now_r = time.time()
                with self._lock:
                    if self._closed or not self._state_loaded:
                        raise ServerBusyError("Coordinator is shutting down")
                    renewed = 0
                    for lid in lease_ids:
                        lv = self.leases.get(lid)
                        if lv is not None and lv.get("status") == "active":
                            lv["expires_at"] = max(float(lv.get("expires_at", 0.0)), now_r + self.lease_ttl_sec)
                            lv["updated_at"] = now_r
                            renewed += 1
                    if renewed > 0:
                        self._persist_state_unlocked()
                    return renewed > 0

            self.remote_locker = RemoteCheckpointLocker(
                self.data_dir / "remote_checkpoints",
                cfg_digest_hex=cfg_digest_hex_init,
                ttl_sec=self._remote_ckpt_ttl_sec,
                max_slots=self._remote_ckpt_max_slots,
                active_lease_expiries_fn=_active_lease_expiries,
                renew_leases_on_checkout_fn=_renew_leases_on_checkout,
            )

            # Pre-warm C11 replay library before spawning concurrent audit workers.
            solver_mod.load_eccp131_cpu_replay_lib()

            cf = self._cancel_flag
            aq = self._async_audit_q
            thrs: list[threading.Thread] = []
            for wi in range(self.audit_workers):
                thr = threading.Thread(
                    target=_async_audit_worker,
                    args=(weakref.ref(self), aq, cf),
                    name=f"Coordinator-AsyncAuditWorker-{wi}",
                    daemon=True,
                )
                thr.start()
                thrs.append(thr)
            self._audit_threads = thrs

            sp_ev = self._state_persist_event
            sp_stop_ev = self._state_persist_stop_event
            sp_thr = threading.Thread(
                target=_coordinator_state_persister,
                args=(weakref.ref(self), sp_ev, sp_stop_ev, cf, self._state_persist_interval_sec),
                name="Coordinator-StatePersister",
                daemon=True,
            )
            sp_thr.start()
            self._state_persister_thread = sp_thr

            def _cleanup_audit(
                q_obj: _AsyncAuditReservoir,
                ev_obj: threading.Event,
                stop_ev_obj: threading.Event,
                c_flag: ctypes.c_int,
                t_objs: list[threading.Thread],
                t_sp: threading.Thread,
            ):
                c_flag.value = 1
                q_obj.close()
                stop_ev_obj.set()
                ev_obj.set()
                for t_obj in t_objs:
                    t_obj.join(timeout=2.0)
                t_sp.join(timeout=2.0)

            self._finalizer = weakref.finalize(self, _cleanup_audit, aq, sp_ev, sp_stop_ev, cf, thrs, sp_thr)
        except BaseException:
            self.close()
            raise

    @property
    def _pending_async_audits(self) -> int:
        q_len, active_n, _ = self._async_audit_q.stats()
        return q_len + active_n

    def flush_background_tasks(self) -> None:
        """Wait for all queued async walk audits, shard compactions, and collision replays to complete."""
        self._async_audit_q.join()
        self.store.flush_compactions()
        self.store.flush_collisions()
        self._async_audit_q.join()

    def close(self) -> None:
        self._cancel_flag.value = 1
        self._async_audit_q.close()
        self._state_persist_stop_event.set()
        self._state_persist_event.set()
        thrs = list(self._audit_threads)
        self._audit_threads = []
        cur_t = threading.current_thread()
        for thr in thrs:
            if cur_t is not thr:
                thr.join(timeout=5.0)
        sp_thr = self._state_persister_thread
        self._state_persister_thread = None
        if sp_thr is not None and cur_t is not sp_thr:
            sp_thr.join(timeout=5.0)
        fin = getattr(self, "_finalizer", None)
        if fin is not None and fin.alive:
            fin.detach()

        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    if self._state_loaded:
                        self._persist_state_unlocked(immediate=True)
                finally:
                    if self._wal_fh is not None:
                        try:
                            self._wal_fh.close()
                        except OSError:
                            pass
                        self._wal_fh = None
        if self.store is not None:
            self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _check_open_unlocked(self) -> None:
        if self._closed:
            raise RuntimeError("CoordinatorState is closed")

    def _open_wal_unlocked(self) -> None:
        if self._wal_fh is not None:
            return
        fh = open(self.state_wal_path, "a+b", buffering=0)
        if hasattr(os, "fchmod"):
            try:
                os.fchmod(fh.fileno(), 0o600)
            except OSError:
                pass
        fh.seek(0, os.SEEK_END)
        self._wal_fh = fh

    def _append_submit_wal_unlocked(self, ev: dict) -> None:
        """Append a ~200 B durable JSONL record for a committed submit_dpbin batch so
        SIGKILL before the 5s debounced coordinator_state.json snapshot never loses
        untrusted forgery attribution, confirmed cursors, or worker/team credit."""
        if self._wal_fh is None:
            self._open_wal_unlocked()
        line = (json.dumps(ev, separators=(",", ":")) + "\n").encode("utf-8")
        self._wal_fh.seek(0, os.SEEK_END)
        pos = self._wal_fh.tell()
        try:
            _write_all_unbuffered(self._wal_fh, line)
            if self.store is not None and self.store.fsync_archive:
                os.fsync(self._wal_fh.fileno())
        except BaseException:
            try:
                self._wal_fh.truncate(pos)
                self._wal_fh.seek(pos)
            except OSError:
                pass
            raise

    def _replay_submit_wal_unlocked(self, persisted_gen: int, min_bid: int, max_bid: int) -> int:
        if not self.state_wal_path.exists():
            return 0
        replayed = 0
        dp_weight_now = 1 << self.store.w
        try:
            raw_lines = self.state_wal_path.read_bytes().splitlines()
        except OSError:
            return 0
        for raw_ln in raw_lines:
            if not raw_ln.strip():
                continue
            try:
                ev = json.loads(raw_ln.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(ev, dict) or ev.get("op") != "submit":
                continue
            try:
                g = int(ev["g"])
                if g <= persisted_gen:
                    continue
                lid = str(ev["lid"])
                seq = int(ev["seq"])
                cnt = int(ev["cnt"])
                raw_cnt = int(ev.get("raw_cnt", cnt))
                rid = int(ev["rid"])
                cur_val = int(ev["cur"])
                sd = int(ev.get("sd", 0))
                sa = int(ev.get("sa", 0))
                acc_steps = int(ev.get("st", 0))
                ts = float(ev.get("t", time.time()))
                exp_at = float(ev.get("exp", ts + self.lease_ttl_sec))
                sha = str(ev["sha"])
                trusted = bool(ev.get("tr", False))
                wkey = str(ev["wk"])
                lease_team = ev.get("tm") if isinstance(ev.get("tm"), str) and ev.get("tm") else None
            except (KeyError, TypeError, ValueError):
                continue
            if rid < 0 or cnt < 0 or (rid + cnt) > self.store.total_records:
                continue
            info = self.leases.get(lid)
            if not isinstance(info, dict):
                continue
            if seq != int(info.get("last_batch_seq", 0)) + 1:
                continue

            info["confirmed_cursor"] = cur_val
            info["last_batch_seq"] = seq
            info["last_batch_sha256"] = sha
            info["last_batch_accepted"] = cnt
            info["dps_accepted"] = int(info.get("dps_accepted", 0)) + cnt
            info["dps_submitted_raw"] = int(info.get("dps_submitted_raw", info.get("dps_accepted", 0) - cnt)) + raw_cnt
            info["steps_reported"] = int(info.get("steps_reported", 0)) + sd
            info["expires_at"] = exp_at
            info["updated_at"] = ts

            self.total_batches_accepted += 1
            self.total_steps_reported += sd
            if sa > 0:
                self.total_audits_passed += sa
            if cnt > 0:
                if not trusted:
                    self._untrusted_rec_spans.append((rid, rid + cnt, wkey, lid))
                bid_ev = int(ts // ROLLING_BUCKET_SEC)
                if min_bid <= bid_ev <= max_bid:
                    bid_now = self._record_rolling_dp_unlocked(ts, wkey, cnt, steps=acc_steps)
                else:
                    bid_now = bid_ev
                self._dp_rec_spans.append((rid, rid + cnt, wkey, lid, lease_team, bid_now))

            wrec = self.workers.get(wkey)
            if isinstance(wrec, dict):
                spa = int(ev.get("spa", sa))
                if spa > 0:
                    wrec["audits_passed"] = int(wrec.get("audits_passed", 0)) + spa
                prev_w_dps = int(wrec.get("dps_accepted", 0))
                prev_w_steps = self._safe_nonneg_int(
                    wrec.get("dp_steps_accepted"), prev_w_dps * dp_weight_now
                )
                wrec["dps_accepted"] = prev_w_dps + cnt
                wrec["dp_steps_accepted"] = prev_w_steps + acc_steps
                wrec["batches_accepted"] = int(wrec.get("batches_accepted", 0)) + 1
                wrec["steps_reported"] = int(wrec.get("steps_reported", 0)) + sd
                wrec["last_seen"] = max(float(wrec.get("last_seen", 0.0)), ts)
                if lease_team and cnt > 0:
                    wrec["team"] = lease_team
                    tdps = wrec.get("team_dps")
                    if not isinstance(tdps, dict):
                        tdps = {}
                        wrec["team_dps"] = tdps
                    prev_wt_dps = int(tdps.get(lease_team, 0))
                    tdps[lease_team] = prev_wt_dps + cnt
                    tsteps = wrec.get("team_dp_steps")
                    if not isinstance(tsteps, dict):
                        tsteps = {}
                        wrec["team_dp_steps"] = tsteps
                    prev_wt_steps = self._safe_nonneg_int(
                        tsteps.get(lease_team), prev_wt_dps * dp_weight_now
                    )
                    tsteps[lease_team] = prev_wt_steps + acc_steps
                    tls = wrec.get("team_last_seen")
                    if not isinstance(tls, dict):
                        tls = {}
                        wrec["team_last_seen"] = tls
                    tls[lease_team] = max(float(tls.get(lease_team, 0.0)), ts)
                    t_rec = self.teams.get(lease_team)
                    if t_rec is None:
                        self.teams[lease_team] = {
                            "team": lease_team,
                            "dps_accepted": cnt,
                            "dp_steps_accepted": acc_steps,
                            "batches_accepted": 1,
                            "last_seen": ts,
                        }
                    else:
                        prev_t_dps = int(t_rec.get("dps_accepted", 0))
                        prev_t_steps = self._safe_nonneg_int(
                            t_rec.get("dp_steps_accepted"), prev_t_dps * dp_weight_now
                        )
                        t_rec["dps_accepted"] = prev_t_dps + cnt
                        t_rec["dp_steps_accepted"] = prev_t_steps + acc_steps
                        t_rec["batches_accepted"] = int(t_rec.get("batches_accepted", 0)) + 1
                        t_rec["last_seen"] = max(float(t_rec.get("last_seen", 0.0)), ts)

            if g > self._state_gen:
                self._state_gen = g
            replayed += 1
        return replayed

    def _load_or_init_state(self) -> None:
        if not self.state_path.exists():
            self._open_wal_unlocked()
            self._persist_state_unlocked(immediate=True)
            self._state_loaded = True
            return
        doc = json.loads(self.state_path.read_text(encoding="utf-8"))
        upgraded_from_legacy = False
        if doc.get("w") != self.store.w:
            raise ValueError(f"Coordinator state config mismatch in {self.state_path}")
        if (doc.get("walk_config_magic") == WALK_CONFIG_MAGIC and
                doc.get("cfg_digest_hex") == self.store.cfg_digest.hex()):
            pass
        elif (doc.get("walk_config_magic") == LEGACY_WALK_CONFIG_MAGIC and
                doc.get("cfg_digest_hex") == self.store.legacy_cfg_digest.hex()):
            upgraded_from_legacy = True
            print(
                f"[eccp131_cluster] Upgrading coordinator state {self.state_path} "
                f"from M=1024 ({LEGACY_WALK_CONFIG_MAGIC:#x}) to M=4096 ({WALK_CONFIG_MAGIC:#x})",
                file=sys.stderr,
            )
        else:
            raise ValueError(f"Coordinator state config mismatch in {self.state_path}")
        persisted_gen = max(0, int(doc.get("state_gen", 0)))
        self._state_gen = persisted_gen
        self._last_written_gen = persisted_gen
        self.next_seed = max(self.next_seed, int(doc["next_seed"]))
        self.reclaimed_ranges = [[int(a), int(b)] for a, b in doc.get("reclaimed_ranges", []) if int(a) < int(b)]
        raw_leases = doc.get("leases", {})
        self.leases = (
            {k: v for k, v in raw_leases.items() if isinstance(k, str) and isinstance(v, dict)}
            if isinstance(raw_leases, dict)
            else {}
        )
        if upgraded_from_legacy:
            for l_val in self.leases.values():
                if l_val.get("walk_config_magic") is None:
                    l_val["walk_config_magic"] = LEGACY_WALK_CONFIG_MAGIC
        raw_workers = doc.get("workers", {})
        self.workers = (
            {k: v for k, v in raw_workers.items() if isinstance(k, str) and isinstance(v, dict)}
            if isinstance(raw_workers, dict)
            else {}
        )
        raw_teams = doc.get("teams", {})
        self.teams = (
            {k: v for k, v in raw_teams.items() if isinstance(k, str) and isinstance(v, dict)}
            if isinstance(raw_teams, dict)
            else {}
        )
        raw_started = doc.get("started_at")
        if isinstance(raw_started, (int, float)) and not isinstance(raw_started, bool) and math.isfinite(raw_started) and raw_started > 0:
            self.started_at = float(raw_started)
        now_load = time.time()
        raw_bip = doc.get("banned_ips")
        if isinstance(raw_bip, dict):
            self._banned_ips = {
                str(ip_k): float(exp_v)
                for ip_k, exp_v in raw_bip.items()
                if isinstance(ip_k, str)
                and isinstance(exp_v, (int, float))
                and not isinstance(exp_v, bool)
                and math.isfinite(exp_v)
                and float(exp_v) > now_load
            }
        min_bid = int((now_load - ROLLING_RATE_WINDOW_SEC) // ROLLING_BUCKET_SEC)
        max_bid = int((now_load + 60.0) // ROLLING_BUCKET_SEC)
        raw_buckets = doc.get("recent_dp_buckets")
        if isinstance(raw_buckets, dict):
            for bk, bv in raw_buckets.items():
                if not isinstance(bv, dict):
                    continue
                try:
                    bid = int(bk)
                    t_cnt = int(bv.get("t", 0))
                    uo_cnt = int(bv.get("uo", 0))
                except (TypeError, ValueError):
                    continue
                if not (min_bid <= bid <= max_bid):
                    continue
                raw_u = bv.get("u", {})
                u_map: dict[str, int] = {}
                spilled_u: set[str] = set()
                if isinstance(raw_u, dict):
                    for uwk, ucnt in raw_u.items():
                        try:
                            ui = int(ucnt)
                        except (TypeError, ValueError):
                            continue
                        if isinstance(uwk, str) and ui > 0:
                            if len(u_map) < MAX_UNTRUSTED_KEYS_PER_BUCKET:
                                u_map[uwk] = ui
                            else:
                                uo_cnt += ui
                                spilled_u.add(uwk)
                t_pos = max(0, t_cnt)
                uo_pos = max(0, uo_cnt)
                if t_pos > 0 or uo_pos > 0 or u_map:
                    dp_w = 1 << self.store.w
                    has_per_steps = ("ts" in bv or "us" in bv or "uos" in bv)
                    if has_per_steps:
                        try:
                            ts_val = max(0, int(bv.get("ts", 0) or 0)) if t_pos > 0 else 0
                        except (TypeError, ValueError):
                            ts_val = 0
                        try:
                            uos_val = max(0, int(bv.get("uos", 0) or 0)) if uo_pos > 0 else 0
                        except (TypeError, ValueError):
                            uos_val = 0
                        raw_us = bv.get("us", {})
                        us_map: dict[str, int] = {}
                        if isinstance(raw_us, dict):
                            for uwk, ust in raw_us.items():
                                try:
                                    ui_s = max(0, int(ust))
                                except (TypeError, ValueError):
                                    continue
                                if not isinstance(uwk, str) or ui_s <= 0:
                                    continue
                                if uwk in u_map:
                                    us_map[uwk] = ui_s
                                elif uwk in spilled_u and uo_pos > 0:
                                    uos_val += ui_s
                        st_val = ts_val + uos_val + sum(us_map.values())
                    else:
                        tot_cnt = t_pos + uo_pos + sum(u_map.values())
                        default_st = tot_cnt * dp_w
                        try:
                            raw_st = bv.get("st")
                            st_val = default_st if raw_st is None else max(0, int(raw_st))
                        except (TypeError, ValueError):
                            st_val = default_st
                        if tot_cnt > 0 and st_val > 0:
                            ts_val = (st_val * t_pos) // tot_cnt
                            us_map = {uwk: (st_val * ui) // tot_cnt for uwk, ui in u_map.items()}
                            uos_val = max(0, st_val - ts_val - sum(us_map.values())) if uo_pos > 0 else 0
                            if uo_pos <= 0:
                                rem_st = st_val - ts_val - sum(us_map.values())
                                if rem_st > 0:
                                    if t_pos > 0:
                                        ts_val += rem_st
                                    elif u_map:
                                        first_k = next(iter(u_map))
                                        us_map[first_k] = us_map.get(first_k, 0) + rem_st
                            st_val = ts_val + uos_val + sum(us_map.values())
                        else:
                            ts_val, uos_val, us_map, st_val = 0, 0, {}, 0
                    self._recent_dp_buckets[bid] = {
                        "t": t_pos,
                        "u": u_map,
                        "uo": uo_pos,
                        "ts": ts_val,
                        "us": us_map,
                        "uos": uos_val,
                        "st": st_val,
                    }
        else:
            raw_recent = doc.get("recent_dp_events", [])
            if isinstance(raw_recent, list):
                cutoff_load = now_load - ROLLING_RATE_WINDOW_SEC
                dp_w = 1 << self.store.w
                for ev in raw_recent[-4096:]:
                    if isinstance(ev, list) and len(ev) == 3:
                        try:
                            ev_ts, ev_wk, ev_n = float(ev[0]), str(ev[1]), int(ev[2])
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(ev_ts) and cutoff_load <= ev_ts <= now_load + 60.0 and ev_n > 0:
                            self._record_rolling_dp_unlocked(ev_ts, ev_wk, ev_n, steps=ev_n * dp_w)
        self.total_steps_reported = int(doc.get("total_steps_reported", 0))
        self.total_batches_accepted = int(doc.get("total_batches_accepted", 0))
        self.total_audits_passed = int(doc.get("total_audits_passed", 0))
        self.total_audits_failed = int(doc.get("total_audits_failed", 0))
        raw_spans = doc.get("untrusted_rec_spans", [])
        if isinstance(raw_spans, list):
            for sp in raw_spans[-65536:]:
                if isinstance(sp, list) and len(sp) == 4:
                    self._untrusted_rec_spans.append((int(sp[0]), int(sp[1]), str(sp[2]), str(sp[3])))
        raw_dp_spans = doc.get("dp_rec_spans", [])
        if isinstance(raw_dp_spans, list):
            for sp in raw_dp_spans[-65536:]:
                if isinstance(sp, list) and len(sp) in (5, 6):
                    sp_t = sp[4] if isinstance(sp[4], str) and sp[4] else None
                    sp_bid = int(sp[5]) if (len(sp) == 6 and sp[5] is not None) else None
                    self._dp_rec_spans.append((int(sp[0]), int(sp[1]), str(sp[2]), str(sp[3]), sp_t, sp_bid))
        wal_replayed = self._replay_submit_wal_unlocked(persisted_gen, min_bid, max_bid)
        # Rebuild seen-seed trackers for active untrusted leases from persisted + WAL-replayed archive spans
        active_untrusted = {
            lid: _UntrustedLeaseSeedTracker(int(l_doc["seed_lo"]), int(l_doc["seed_hi"]))
            for lid, l_doc in self.leases.items()
            if l_doc.get("status") == "active" and not l_doc.get("trusted", False)
        }
        if active_untrusted and self.store._archive_fh is not None:
            afd = self.store._archive_fh.fileno()
            hdr_sz = _DPBIN_HDR_STRUCT.size
            rec_sz = _DPBIN_REC_STRUCT.size
            max_rid = self.store.total_records
            for r_lo, r_hi, _span_wk, span_lid in self._untrusted_rec_spans:
                tr = active_untrusted.get(span_lid)
                if tr is None:
                    continue
                for rid in range(max(0, r_lo), min(r_hi, max_rid)):
                    raw_t = _pread_exact(afd, 8, hdr_sz + rid * rec_sz)
                    if len(raw_t) == 8:
                        tr.mark_seen(struct.unpack("<Q", raw_t)[0])
        self._untrusted_lease_seeds = active_untrusted
        self._open_wal_unlocked()
        if wal_replayed > 0 or upgraded_from_legacy:
            self._persist_state_unlocked(immediate=True)
        elif self._wal_fh is not None and self._wal_fh.tell() > 0:
            # Truncate any stale <= persisted_gen or torn crash-tail bytes before appending
            # new WAL lines so a partial prior line can never fuse onto the next JSONL record!
            self._wal_fh.seek(0)
            self._wal_fh.truncate(0)
            if self.store is not None and self.store.fsync_archive:
                os.fsync(self._wal_fh.fileno())
            self._wal_epoch += 1
        self._state_loaded = True

    def _invalidate_leaderboard_cache(self) -> None:
        with self._lb_cache_lock:
            self._lb_cache_snapshot = None
            self._lb_cache_monotonic = 0.0
            self._status_cache_snapshot = None
            self._status_cache_monotonic = 0.0
            self._status_version += 1

    def _invalidate_status_cache(self) -> None:
        with self._lb_cache_lock:
            self._status_cache_snapshot = None
            self._status_cache_monotonic = 0.0
            self._status_version += 1

    def _recompute_bucket_st(self, slot: dict) -> None:
        us_map = slot.get("us")
        us_sum = sum(int(v) for v in us_map.values()) if isinstance(us_map, dict) else 0
        slot["st"] = max(0, int(slot.get("ts", 0)) + int(slot.get("uos", 0)) + us_sum)

    def _record_rolling_dp_unlocked(self, ts: float, wkey: str, count: int, steps: int = 0) -> int:
        bid = int(ts // ROLLING_BUCKET_SEC)
        if count <= 0:
            return bid
        st_add = max(0, int(steps))
        slot = self._recent_dp_buckets.get(bid)
        if slot is None:
            slot = {"t": 0, "u": {}, "uo": 0, "ts": 0, "us": {}, "uos": 0, "st": 0}
            self._recent_dp_buckets[bid] = slot
        us_map = slot.setdefault("us", {})
        if wkey.startswith("trusted:"):
            slot["t"] = int(slot["t"]) + count
            slot["ts"] = int(slot.get("ts", 0)) + st_add
        else:
            u_map = slot["u"]
            if wkey in u_map:
                u_map[wkey] = int(u_map[wkey]) + count
                if st_add > 0:
                    us_map[wkey] = int(us_map.get(wkey, 0)) + st_add
            elif len(u_map) < MAX_UNTRUSTED_KEYS_PER_BUCKET:
                u_map[wkey] = count
                if st_add > 0:
                    us_map[wkey] = st_add
            elif self._is_worker_probationary_unlocked(self.workers.get(wkey)):
                # Do not spill >256 probationary handles into anonymous uo/uos buckets
                return bid
            else:
                slot["uo"] = int(slot.get("uo", 0)) + count
                slot["uos"] = int(slot.get("uos", 0)) + st_add
        self._recompute_bucket_st(slot)
        return bid

    def _prune_rolling_buckets_unlocked(self, now: float) -> None:
        min_bid = int((now - ROLLING_RATE_WINDOW_SEC) // ROLLING_BUCKET_SEC)
        stale = [bid for bid in self._recent_dp_buckets if bid < min_bid]
        for bid in stale:
            self._recent_dp_buckets.pop(bid, None)

    def _scrub_rolling_worker_unlocked(
        self,
        wkey: str,
        overflow_by_bid: dict[int, int] | None = None,
        overflow_steps_by_bid: dict[int, int] | None = None,
    ) -> None:
        for bid in list(self._recent_dp_buckets.keys()):
            slot = self._recent_dp_buckets[bid]
            popped = slot["u"].pop(wkey, None)
            popped_cnt = int(popped) if popped is not None else 0
            us_map = slot.get("us")
            popped_st = int(us_map.pop(wkey, 0)) if isinstance(us_map, dict) else 0
            if overflow_by_bid:
                ov_cnt = int(overflow_by_bid.get(bid, 0))
                rem_cnt = max(0, ov_cnt - popped_cnt)
                if rem_cnt > 0 and int(slot.get("uo", 0)) > 0:
                    slot["uo"] = max(0, int(slot["uo"]) - rem_cnt)
                if rem_cnt > 0 and overflow_steps_by_bid:
                    ov_st = int(overflow_steps_by_bid.get(bid, 0))
                    rem_st = max(0, ov_st - popped_st)
                    if rem_st > 0 and int(slot.get("uos", 0)) > 0:
                        slot["uos"] = max(0, int(slot["uos"]) - rem_st)
            if int(slot.get("t", 0)) <= 0:
                slot["ts"] = 0
            if int(slot.get("uo", 0)) <= 0:
                slot["uos"] = 0
            self._recompute_bucket_st(slot)
            if int(slot["t"]) <= 0 and int(slot.get("uo", 0)) <= 0 and not slot["u"]:
                self._recent_dp_buckets.pop(bid, None)

    def _deduct_rolling_dp_unlocked(self, wkey: str, count: int, bid: int | None = None, steps: int = 0) -> None:
        if count <= 0 or bid is None:
            return
        slot = self._recent_dp_buckets.get(bid)
        if slot is None:
            return
        st_rm = max(0, int(steps))
        us_map = slot.setdefault("us", {})
        if wkey.startswith("trusted:"):
            cur = int(slot["t"])
            if cur > 0:
                slot["t"] = max(0, cur - count)
            if st_rm > 0:
                slot["ts"] = max(0, int(slot.get("ts", 0)) - st_rm)
        else:
            cur = int(slot["u"].get(wkey, 0))
            if cur > 0:
                take = min(cur, count)
                if cur - take <= 0:
                    slot["u"].pop(wkey, None)
                    popped_us = int(us_map.pop(wkey, 0))
                else:
                    slot["u"][wkey] = cur - take
                    prev_us = int(us_map.get(wkey, 0))
                    popped_us = min(prev_us, st_rm) if st_rm > 0 else 0
                    if st_rm > 0 and wkey in us_map:
                        us_map[wkey] = max(0, prev_us - st_rm)
                rem = count - take
                rem_st = max(0, st_rm - popped_us) if rem > 0 else 0
            else:
                rem = count
                rem_st = st_rm
            if rem > 0 and int(slot.get("uo", 0)) > 0:
                slot["uo"] = max(0, int(slot["uo"]) - rem)
            if rem_st > 0 and int(slot.get("uos", 0)) > 0:
                slot["uos"] = max(0, int(slot["uos"]) - rem_st)
        if int(slot.get("t", 0)) <= 0:
            slot["ts"] = 0
        if int(slot.get("uo", 0)) <= 0:
            slot["uos"] = 0
        self._recompute_bucket_st(slot)
        if int(slot["t"]) <= 0 and int(slot.get("uo", 0)) <= 0 and not slot["u"]:
            self._recent_dp_buckets.pop(bid, None)

    def _prune_tables_unlocked(self) -> None:
        inactive_ids = [
            (lid, info.get("updated_at", 0.0))
            for lid, info in self.leases.items()
            if info.get("status") != "active"
        ]
        for lid, _ in inactive_ids:
            self._untrusted_lease_seeds.pop(lid, None)
        if len(inactive_ids) > 1000:
            inactive_ids.sort(key=lambda pair: pair[1])
            for lid, _ in inactive_ids[:-1000]:
                self.leases.pop(lid, None)

        self._prune_rolling_buckets_unlocked(time.time())
        if len(self.teams) > 4096:
            low_teams = sorted(
                ((t_name, int(tv.get("dps_accepted", 0)), float(tv.get("last_seen", 0.0))) for t_name, tv in self.teams.items()),
                key=lambda item: (item[1], item[2]),
            )
            evicted_teams = {t_name for t_name, _, _ in low_teams[: len(self.teams) - 4096]}
            for t_name in evicted_teams:
                self.teams.pop(t_name, None)
            if evicted_teams:
                for wv in self.workers.values():
                    tdps = wv.get("team_dps")
                    if isinstance(tdps, dict):
                        for t_name in evicted_teams:
                            tdps.pop(t_name, None)
                    tsteps = wv.get("team_dp_steps")
                    if isinstance(tsteps, dict):
                        for t_name in evicted_teams:
                            tsteps.pop(t_name, None)
                    tls = wv.get("team_last_seen")
                    if isinstance(tls, dict):
                        for t_name in evicted_teams:
                            tls.pop(t_name, None)

        # Bound self.workers against public Sybil bloat (never evict trusted:* workers,
        # and never evict positive-DP contributors ahead of zero-DP / banned Sybils!)
        if len(self.workers) > 4096:
            active_wkeys = {
                v.get("worker_key")
                for v in self.leases.values()
                if v.get("status") == "active"
            }
            ephemeral_pub = [
                (wk, float(wv.get("last_seen", 0.0)))
                for wk, wv in self.workers.items()
                if wk.startswith("public:")
                and wk not in active_wkeys
                and not wv.get("banned", False)
                and int(wv.get("strikes", 0)) == 0
                and int(wv.get("dps_accepted", 0)) == 0
            ]
            if len(ephemeral_pub) > 1024:
                ephemeral_pub.sort(key=lambda pair: pair[1])
                for wk, _ in ephemeral_pub[:-1024]:
                    self.workers.pop(wk, None)
            banned_pub = [
                (wk, float(wv.get("last_seen", 0.0)))
                for wk, wv in self.workers.items()
                if wk.startswith("public:")
                and wk not in active_wkeys
                and wv.get("banned", False)
            ]
            if len(banned_pub) > 4096:
                banned_pub.sort(key=lambda pair: pair[1])
                for wk, _ in banned_pub[:-4096]:
                    self.workers.pop(wk, None)
            if len(self.workers) > 16384:
                evictable_pub = [
                    (
                        1 if int(wv.get("dps_accepted", 0)) > 0 else 0,
                        int(wv.get("dps_accepted", 0)),
                        float(wv.get("last_seen", 0.0)),
                        wk,
                    )
                    for wk, wv in self.workers.items()
                    if wk.startswith("public:") and wk not in active_wkeys
                ]
                evictable_pub.sort()
                excess = len(self.workers) - 16384
                for _, _, _, wk in evictable_pub[:excess]:
                    self.workers.pop(wk, None)

    def _encode_state_snapshot_unlocked(self) -> tuple[bytes, int, int, int]:
        self._prune_tables_unlocked()
        u_len = len(self._untrusted_rec_spans)
        u_start = max(0, u_len - 4096)
        persisted_spans = [list(x) for x in itertools.islice(self._untrusted_rec_spans, u_start, u_len)]
        d_len = len(self._dp_rec_spans)
        d_start = max(0, d_len - 4096)
        persisted_dp_spans = [list(x) for x in itertools.islice(self._dp_rec_spans, d_start, d_len)]
        persisted_buckets = {str(bid): slot for bid, slot in self._recent_dp_buckets.items()}
        now_p = time.time()
        persisted_banned_ips = {ip_k: exp_v for ip_k, exp_v in self._banned_ips.items() if exp_v > now_p}
        self._banned_ips = persisted_banned_ips
        self._state_gen += 1
        gen = self._state_gen
        payload = {
            "version": 3,
            "state_gen": gen,
            "w": self.store.w,
            "walk_config_magic": WALK_CONFIG_MAGIC,
            "cfg_digest_hex": self.store.cfg_digest.hex(),
            "started_at": self.started_at,
            "next_seed": self.next_seed,
            "reclaimed_ranges": self.reclaimed_ranges,
            "leases": self.leases,
            "workers": self.workers,
            "teams": self.teams,
            "recent_dp_buckets": persisted_buckets,
            "banned_ips": persisted_banned_ips,
            "untrusted_rec_spans": persisted_spans,
            "dp_rec_spans": persisted_dp_spans,
            "total_steps_reported": self.total_steps_reported,
            "total_batches_accepted": self.total_batches_accepted,
            "total_audits_passed": self.total_audits_passed,
            "total_audits_failed": self.total_audits_failed,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        wal_epoch = self._wal_epoch
        wal_cut_pos = self._wal_fh.tell() if self._wal_fh is not None else 0
        self._state_dirty = False
        return raw, gen, wal_epoch, wal_cut_pos

    def _truncate_wal_up_to_unlocked(self, gen: int, wal_epoch: int, wal_cut_pos: int) -> None:
        if self._wal_fh is None or wal_cut_pos <= 0 or wal_epoch != self._wal_epoch:
            return
        cur_pos = self._wal_fh.tell()
        if cur_pos <= wal_cut_pos and self._state_gen <= gen:
            self._wal_fh.seek(0)
            self._wal_fh.truncate(0)
            if self.store is not None and self.store.fsync_archive:
                os.fsync(self._wal_fh.fileno())
            self._wal_epoch += 1
            return
        if cur_pos > wal_cut_pos:
            self._wal_fh.seek(wal_cut_pos)
            tail = self._wal_fh.read(cur_pos - wal_cut_pos)
            self._wal_fh.close()
            self._wal_fh = None
            _atomic_write_bytes(self.state_wal_path, tail, mode=0o600)
            self._open_wal_unlocked()
            self._wal_epoch += 1

    def _write_state_snapshot_bytes(self, raw: bytes, gen: int) -> bool:
        with self._state_write_lock:
            if gen <= self._last_written_gen:
                return False
            _atomic_write_bytes(self.state_path, raw, mode=0o600)
            self._last_written_gen = gen
            return True

    def _flush_dirty_state_snapshot(self) -> bool:
        with self._lock:
            if self._closed or not self._state_loaded or not self._state_dirty:
                return False
            raw, gen, wal_epoch, wal_cut_pos = self._encode_state_snapshot_unlocked()
        try:
            wrote = self._write_state_snapshot_bytes(raw, gen)
        except Exception:
            with self._lock:
                self._state_dirty = True
            raise
        if wrote and wal_cut_pos > 0:
            with self._lock:
                if not self._closed:
                    self._truncate_wal_up_to_unlocked(gen, wal_epoch, wal_cut_pos)
        return wrote

    def _persist_state_unlocked(self, immediate: bool = False) -> None:
        if immediate:
            raw, gen, wal_epoch, wal_cut_pos = self._encode_state_snapshot_unlocked()
            wrote = self._write_state_snapshot_bytes(raw, gen)
            if wrote and wal_cut_pos > 0:
                self._truncate_wal_up_to_unlocked(gen, wal_epoch, wal_cut_pos)
            return
        self._state_dirty = True
        self._state_gen += 1
        self._state_persist_event.set()

    def check_bearer_auth(self, bearer_token: str | None) -> tuple[bool, bool]:
        """Return ``(is_trusted_worker, is_admin)`` using constant-time digest comparison."""
        if not bearer_token:
            return False, False
        tok_b = bearer_token.encode("utf-8")
        is_worker = (
            self.auth_token is not None
            and hmac.compare_digest(tok_b, self.auth_token.encode("utf-8"))
        )
        is_admin = (
            self.admin_token is not None
            and hmac.compare_digest(tok_b, self.admin_token.encode("utf-8"))
        )
        return is_worker or is_admin, is_admin

    def is_trusted_worker_token(self, bearer_token: str | None) -> bool:
        """Strictly verify ``auth_token`` (rejects unauthenticated and ``admin_token``)."""
        if not bearer_token or self.auth_token is None:
            return False
        return hmac.compare_digest(bearer_token.encode("utf-8"), self.auth_token.encode("utf-8"))

    def _add_reclaimed_ranges_batch_unlocked(self, new_ranges: list[list[int]]) -> None:
        valid = [r for r in new_ranges if r[0] < r[1]]
        if not valid:
            return
        self.reclaimed_ranges.extend(valid)
        if len(self.reclaimed_ranges) > 1:
            self.reclaimed_ranges.sort(key=lambda r: (r[0], r[1]))
            merged: list[list[int]] = []
            for r_lo, r_hi in self.reclaimed_ranges:
                if merged and r_lo <= merged[-1][1]:
                    if r_hi > merged[-1][1]:
                        merged[-1][1] = r_hi
                else:
                    merged.append([r_lo, r_hi])
            if len(merged) > MAX_RECLAIMED_RANGES:
                merged.sort(key=lambda r: (r[1] - r[0], r[0]))
                merged = merged[-MAX_RECLAIMED_RANGES:]
                merged.sort(key=lambda r: (r[0], r[1]))
            self.reclaimed_ranges = merged

    def _add_reclaimed_range_unlocked(self, lo: int, hi: int) -> None:
        if lo >= hi:
            return
        self._add_reclaimed_ranges_batch_unlocked([[lo, hi]])

    def _reclaim_range_excluding_seen_unlocked(
        self, lo: int, hi: int, tracker: _UntrustedLeaseSeedTracker | None
    ) -> int:
        """Reclaim [lo, hi) excluding any seeds already submitted under an untrusted lease
        so cherry-picked high-seed DPs cannot be re-allocated and replayed across leases,
        while discarding adversarial tiny checkerboard slivers and merging in O((K+R) log(K+R))."""
        if lo >= hi:
            return 0
        if tracker is None:
            self._add_reclaimed_range_unlocked(lo, hi)
            return hi - lo
        excl = tracker.seen_seeds_from(lo)
        if not excl:
            self._add_reclaimed_range_unlocked(lo, hi)
            return hi - lo
        # Discard adversarial fragmented slivers proportionally (<= 4 segments per lease regardless of size)
        min_seg = max(1, (hi - lo) // 4)
        segs: list[list[int]] = []
        seg_lo = lo
        reclaimed = 0
        for s in excl:
            if s >= hi:
                break
            if s - seg_lo >= min_seg:
                segs.append([seg_lo, s])
                reclaimed += s - seg_lo
            if s + 1 > seg_lo:
                seg_lo = s + 1
        if hi - seg_lo >= min_seg:
            segs.append([seg_lo, hi])
            reclaimed += hi - seg_lo
        if segs:
            self._add_reclaimed_ranges_batch_unlocked(segs)
        return reclaimed

    def _reap_expired_leases_unlocked(self, now: float, force: bool = True) -> int:
        mono_now = time.monotonic()
        reap_interval = min(5.0, max(0.05, self.lease_ttl_sec * 0.25))
        if not force and self._last_reap_monotonic > 0.0 and (mono_now - self._last_reap_monotonic) < reap_interval:
            return 0
        self._last_reap_monotonic = mono_now
        # Lock-free read of immutable snapshot maintained by RemoteCheckpointLocker
        parked_snap = self.remote_locker._parked_lease_ids if self.remote_locker is not None else {}
        reaped = 0
        for lid, info in self.leases.items():
            if info.get("status") == "active" and now > float(info["expires_at"]):
                parked_at = parked_snap.get(lid)
                if parked_at is not None and (now - parked_at) < PARKED_LEASE_GRACE_SEC:
                    continue
                info["status"] = "expired"
                info["updated_at"] = now
                tracker = self._untrusted_lease_seeds.pop(lid, None)
                cur = int(info["confirmed_cursor"])
                hi = int(info["seed_hi"])
                if cur < hi:
                    self._reclaim_range_excluding_seen_unlocked(cur, hi, tracker)
                reaped += 1
        if reaped > 0:
            self._invalidate_leaderboard_cache()
        return reaped

    def _allocate_seed_range_unlocked(self, count: int) -> tuple[int, int]:
        # Discard fragmented slivers (< count // 4) so sliver poisoning cannot exhaust lease quotas
        min_usable = max(1, count // 4)
        while self.reclaimed_ranges:
            lo, hi = self.reclaimed_ranges[0]
            span = hi - lo
            if span < min_usable:
                self.reclaimed_ranges.pop(0)
                continue
            if span <= count:
                self.reclaimed_ranges.pop(0)
                return lo, hi
            self.reclaimed_ranges[0][0] = lo + count
            return lo, lo + count

        if self.next_seed >= UINT64_MAX:
            raise OverflowError("64-bit campaign seed space exhausted")
        lo = self.next_seed
        hi = min(UINT64_MAX, lo + count)
        self.next_seed = hi
        return lo, hi

    @staticmethod
    def _validate_worker_id(worker_id: object) -> str:
        if not isinstance(worker_id, str):
            raise ValueError("worker_id must be a string")
        wid = worker_id.strip()
        if not (1 <= len(wid) <= 128) or not all(0x21 <= ord(c) <= 0x7E for c in wid):
            raise ValueError("worker_id must be 1..128 printable non-space ASCII characters")
        return wid

    @staticmethod
    def _validate_team(team: object) -> str | None:
        if team is None:
            return None
        if not isinstance(team, str):
            raise ValueError("team must be None or a string")
        t = team.strip()
        if not t:
            return None
        if not (1 <= len(t) <= 64) or not all(0x21 <= ord(c) <= 0x7E for c in t):
            raise ValueError("team must be 1..64 printable non-space ASCII characters")
        return t

    @staticmethod
    def _worker_principal_key(wid: str, trusted: bool) -> str:
        return f"trusted:{wid}" if trusted else f"public:{wid}"

    @staticmethod
    def _validate_steps_delta(steps_delta: object) -> int:
        if type(steps_delta) is not int or not (0 <= steps_delta <= MAX_STEPS_DELTA):
            raise ValueError(f"steps_delta must be an int in [0, {MAX_STEPS_DELTA}]")
        return steps_delta

    @staticmethod
    def _safe_nonneg_int(val: object, fallback: int) -> int:
        return val if type(val) is int and val >= 0 else fallback

    def _verify_lease_capability_unlocked(self, lease_id: str, lease_token: str) -> dict:
        if not isinstance(lease_id, str) or not isinstance(lease_token, str) or not lease_token:
            raise PermissionError("Missing lease_id or lease_token")
        try:
            lid = validate_lease_id(lease_id)
        except ValueError as exc:
            raise KeyError("Invalid lease_id format") from exc
        info = self.leases.get(lid)
        if info is None:
            raise KeyError(f"Unknown lease_id {lid}")
        got_hash = hashlib.sha256(lease_token.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(got_hash, info["lease_token_sha256"]):
            raise PermissionError("Invalid lease capability token")
        # Lazy exact expiry enforcement even between throttled full-table sweeps
        if info.get("status") == "active" and time.time() > float(info["expires_at"]):
            self._reap_expired_leases_unlocked(time.time(), force=True)
        return info

    @staticmethod
    def _is_loopback_ip(ip_str: str | None) -> bool:
        return (ip_str or "").strip().lower() in ("", "127.0.0.1", "::1", "localhost")

    def _prob_min_steps(self) -> int:
        # Force async-only clearing on w>=20 (> sync_audit_max_steps) while staying well below
        # the cold-start 500B unverified-step cap (max walk age ~32M-62M at 500B on 5090/5070/M6).
        return max(self.sync_audit_max_steps + 1, 1_000_000) if self.store.w >= 20 else 0

    def _get_ip_probation_steps_unlocked(self, ip_str: str, now_s: float) -> int:
        if not ip_str or self._is_loopback_ip(ip_str):
            return 0
        rec = self._ip_probation_steps.get(ip_str)
        if rec is None:
            return 0
        st_val, upd_ts = rec
        if (now_s - upd_ts) > 1800.0:
            self._ip_probation_steps.pop(ip_str, None)
            return 0
        return int(st_val)

    def _add_ip_probation_steps_unlocked(self, ip_str: str, delta: int, now_s: float) -> None:
        if delta <= 0 or not ip_str or self._is_loopback_ip(ip_str):
            return
        cur = self._get_ip_probation_steps_unlocked(ip_str, now_s)
        if ip_str not in self._ip_probation_steps and len(self._ip_probation_steps) >= 4096:
            stale = [k for k, (_, ts) in self._ip_probation_steps.items() if (now_s - ts) > 1800.0]
            for sk in stale:
                self._ip_probation_steps.pop(sk, None)
            if len(self._ip_probation_steps) >= 4096:
                oldest_k = min(self._ip_probation_steps, key=lambda k: self._ip_probation_steps[k][1])
                self._ip_probation_steps.pop(oldest_k, None)
        self._ip_probation_steps[ip_str] = (cur + int(delta), now_s)

    def _is_worker_probationary_unlocked(self, wv: dict | None) -> bool:
        if wv is None or bool(wv.get("trusted", False)) or self.untrusted_probation_audits <= 0:
            return False
        first_seen_raw = wv.get("first_seen")
        in_probation_window = (
            self.probation_after_unix is None
            or (
                isinstance(first_seen_raw, (int, float))
                and not isinstance(first_seen_raw, bool)
                and math.isfinite(first_seen_raw)
                and first_seen_raw >= self.probation_after_unix
            )
        )
        return in_probation_window and int(wv.get("audits_passed", 0)) < self.untrusted_probation_audits

    def _penalize_untrusted_cheater_unlocked(
        self, wkey: str, lease_id: str | None, prune_rec_ids: list[int] | None = None
    ) -> None:
        if not wkey.startswith("public:"):
            return
        now = time.time()
        self.total_audits_failed += 1
        offending_lease = self.leases.get(lease_id) if lease_id is not None else None
        offending_ip = (
            str(offending_lease.get("client_ip") or "").strip()
            if isinstance(offending_lease, dict)
            else ""
        )
        if offending_ip and not self._is_loopback_ip(offending_ip):
            self._banned_ips[offending_ip] = now + 86400.0
            self._ip_probation_steps.pop(offending_ip, None)
        self._worker_probation_steps.pop(wkey, None)
        # Scope revocation to offending lease_id and untrusted leases from the same (worker_key, client_ip)
        # so an unauthenticated attacker spoofing someone else's public worker_id cannot wipe their history!
        revoked_lids: set[str] = set()
        other_ip_active_dps = 0
        for lid_k, l_cur in self.leases.items():
            if l_cur.get("trusted", False):
                continue
            same_lid = (lease_id is not None and lid_k == lease_id)
            same_wk = (l_cur.get("worker_key") == wkey)
            cur_ip = str(l_cur.get("client_ip") or "").strip()
            same_ip_match = bool(offending_ip) and bool(cur_ip) and cur_ip == offending_ip
            if not same_lid and not (same_wk and same_ip_match):
                if same_wk and l_cur.get("status") != "revoked":
                    other_ip_active_dps += int(l_cur.get("dps_accepted", 0))
                continue
            revoked_lids.add(lid_k)
            s_lo = int(l_cur["seed_lo"])
            s_hi = int(l_cur["seed_hi"])
            prev_c = int(l_cur["confirmed_cursor"])
            st_prev = l_cur.get("status")
            if st_prev == "active":
                if s_lo < s_hi:
                    self._add_reclaimed_range_unlocked(s_lo, s_hi)
            elif prev_c > s_lo:
                self._add_reclaimed_range_unlocked(s_lo, prev_c)
            l_cur["status"] = "revoked"
            l_cur["confirmed_cursor"] = s_lo
            l_cur["updated_at"] = now
            self._untrusted_lease_seeds.pop(lid_k, None)

        w_cur = self.workers.get(wkey)
        affected_teams: set[str] = set()
        revoked_lease_dps = sum(int(self.leases[lid].get("dps_accepted", 0)) for lid in revoked_lids if lid in self.leases)
        # Also protect historical verified credit whose older leases already rotated out of self.leases!
        scoped_only = (
            other_ip_active_dps > 0
            or (w_cur is not None and int(w_cur.get("dps_accepted", 0)) > revoked_lease_dps)
        )
        if w_cur is not None and not scoped_only:
            # Scrub revoked/forged DPs & verified DP steps from individual and team leaderboards immediately
            raw_tdps = w_cur.get("team_dps")
            raw_tsteps = w_cur.get("team_dp_steps")
            if isinstance(raw_tdps, dict):
                for t_name, t_cnt in raw_tdps.items():
                    affected_teams.add(t_name)
                    t_rec = self.teams.get(t_name)
                    if t_rec is not None:
                        rem = int(t_rec.get("dps_accepted", 0)) - int(t_cnt)
                        if rem <= 0:
                            self.teams.pop(t_name, None)
                        else:
                            t_rec["dps_accepted"] = rem
                            if "dp_steps_accepted" in t_rec:
                                t_st_rm = self._safe_nonneg_int(
                                    raw_tsteps.get(t_name) if isinstance(raw_tsteps, dict) else None,
                                    int(t_cnt) * (1 << self.store.w),
                                )
                                cur_t_st = self._safe_nonneg_int(t_rec.get("dp_steps_accepted"), 0)
                                t_rec["dp_steps_accepted"] = max(0, cur_t_st - t_st_rm)
            w_cur["dps_accepted"] = 0
            w_cur["dp_steps_accepted"] = 0
            w_cur["team_dps"] = {}
            w_cur["team_dp_steps"] = {}
            w_cur["team_last_seen"] = {}
            w_cur["audits_passed"] = 0
            w_cur["first_seen"] = time.time()
            w_cur["strikes"] = int(w_cur.get("strikes", 0)) + 1
            if w_cur["strikes"] >= self.max_strikes:
                w_cur["banned"] = True

        # Unconditionally strip scrubbed spans from both _dp_rec_spans and _untrusted_rec_spans
        # so late duplicate/forged callbacks cannot double-deduct or stack strikes across rounds.
        kept_dp_spans: deque[tuple[int, int, str, str, str | None, int | None]] = deque(maxlen=65536)
        prune_set = set(prune_rec_ids or ())
        scrubbed_by_bid: dict[int, int] = {}
        scrubbed_steps_by_bid: dict[int, int] = {}
        for sp in self._dp_rec_spans:
            r_lo, r_hi, span_wk, span_lid, span_team, span_bid = sp
            match_span = (
                (span_lid in revoked_lids)
                or (not scoped_only and span_wk == wkey)
                or (lease_id is not None and span_lid == lease_id)
            )
            if match_span:
                span_n = max(0, r_hi - r_lo)
                live_cnt = 0
                live_st = 0
                if (span_bid is not None and span_n > 0) or (scoped_only and span_n > 0):
                    for r in range(r_lo, r_hi):
                        if (r in prune_set) or not self.store.is_record_tombstoned(r):
                            live_cnt += 1
                            live_st += self.store.read_dp_steps(r)
                if span_bid is not None and live_cnt > 0:
                    scrubbed_by_bid[span_bid] = scrubbed_by_bid.get(span_bid, 0) + live_cnt
                    scrubbed_steps_by_bid[span_bid] = scrubbed_steps_by_bid.get(span_bid, 0) + live_st
                if scoped_only and w_cur is not None and live_cnt > 0:
                    w_cur["dps_accepted"] = max(0, int(w_cur.get("dps_accepted", 0)) - live_cnt)
                    if "dp_steps_accepted" in w_cur:
                        w_cur["dp_steps_accepted"] = max(0, self._safe_nonneg_int(w_cur.get("dp_steps_accepted"), 0) - live_st)
                    if span_team and isinstance(w_cur.get("team_dps"), dict) and span_team in w_cur["team_dps"]:
                        w_cur["team_dps"][span_team] = max(0, int(w_cur["team_dps"][span_team]) - live_cnt)
                        if w_cur["team_dps"][span_team] == 0:
                            w_cur["team_dps"].pop(span_team, None)
                            tls_w = w_cur.get("team_last_seen")
                            if isinstance(tls_w, dict):
                                tls_w.pop(span_team, None)
                    if span_team and isinstance(w_cur.get("team_dp_steps"), dict) and span_team in w_cur["team_dp_steps"]:
                        w_cur["team_dp_steps"][span_team] = max(0, self._safe_nonneg_int(w_cur["team_dp_steps"][span_team], 0) - live_st)
                        if span_team not in (w_cur.get("team_dps") or {}):
                            w_cur["team_dp_steps"].pop(span_team, None)
                if (w_cur is None or scoped_only) and span_team:
                    affected_teams.add(span_team)
                    t_rec = self.teams.get(span_team)
                    if t_rec is not None:
                        rem_cnt = live_cnt if scoped_only else span_n
                        rem = int(t_rec.get("dps_accepted", 0)) - rem_cnt
                        if rem <= 0:
                            self.teams.pop(span_team, None)
                        else:
                            t_rec["dps_accepted"] = rem
                            if "dp_steps_accepted" in t_rec:
                                span_st = live_st if scoped_only else sum(self.store.read_dp_steps(r) for r in range(r_lo, r_hi))
                                cur_t_st = self._safe_nonneg_int(t_rec.get("dp_steps_accepted"), 0)
                                t_rec["dp_steps_accepted"] = max(0, cur_t_st - span_st)
            else:
                kept_dp_spans.append(sp)
        self._dp_rec_spans = kept_dp_spans

        # Recompute per-team last_seen on any remaining team touched by the cheater
        for t_name in affected_teams:
            t_rec = self.teams.get(t_name)
            if t_rec is None:
                continue
            max_ls = 0.0
            for owk, owv in self.workers.items():
                if (not scoped_only and owk == wkey) or owv.get("banned", False):
                    continue
                otdps = owv.get("team_dps")
                if isinstance(otdps, dict) and int(otdps.get(t_name, 0)) > 0:
                    otls = owv.get("team_last_seen")
                    if isinstance(otls, dict) and t_name in otls:
                        ols = float(otls[t_name])
                    else:
                        ols = float(owv.get("last_seen", 0.0))
                    if ols > max_ls:
                        max_ls = ols
            t_rec["last_seen"] = max_ls

        if not scoped_only:
            self._scrub_rolling_worker_unlocked(
                wkey,
                overflow_by_bid=scrubbed_by_bid,
                overflow_steps_by_bid=scrubbed_steps_by_bid,
            )
        else:
            for s_bid, s_cnt in scrubbed_by_bid.items():
                self._deduct_rolling_dp_unlocked(wkey, s_cnt, s_bid, steps=scrubbed_steps_by_bid.get(s_bid, 0))
        # Collect and strip all records submitted under the revoked lease(s) for pruning
        bad_rids: list[int] = list(prune_rec_ids or ())
        kept_untrusted_spans: deque[tuple[int, int, str, str]] = deque(maxlen=65536)
        for sp_u in self._untrusted_rec_spans:
            r_lo, r_hi, span_wk, span_lid = sp_u
            if (span_lid in revoked_lids) or (not scoped_only and span_wk == wkey) or (lease_id is not None and span_lid == lease_id):
                bad_rids.extend(range(r_lo, r_hi))
            else:
                kept_untrusted_spans.append(sp_u)
        self._untrusted_rec_spans = kept_untrusted_spans
        # Persist tombstones BEFORE coordinator_state.json so a crash cannot leave forged records untombstoned
        if bad_rids:
            self.store.mark_records_for_pruning(bad_rids)
        self._invalidate_leaderboard_cache()
        self._persist_state_unlocked(immediate=True)

    def _find_dp_rec_span_unlocked(self, rid: int) -> tuple[int, int, str, str, str | None, int | None] | None:
        """Binary search over monotonic _dp_rec_spans (Python 3.9+ compatible)."""
        spans = self._dp_rec_spans
        lo = 0
        hi = len(spans)
        while lo < hi:
            mid = (lo + hi) >> 1
            if spans[mid][0] <= rid:
                lo = mid + 1
            else:
                hi = mid
        idx = lo - 1
        if idx >= 0:
            sp = spans[idx]
            if sp[0] <= rid < sp[1]:
                return sp
        return None

    def _handle_forged_record_from_store(self, rec_id: int) -> None:
        with self._lock:
            if self._closed or not self._state_loaded:
                return
            for r_lo, r_hi, span_wk, span_lid in self._untrusted_rec_spans:
                if r_lo <= rec_id < r_hi:
                    l_info = self.leases.get(span_lid)
                    w_cur = self.workers.get(span_wk)
                    if (l_info is not None and l_info.get("status") == "revoked") or (
                        w_cur is not None and w_cur.get("banned", False)
                    ):
                        return
                    self._penalize_untrusted_cheater_unlocked(span_wk, span_lid, [rec_id])
                    return
            # Trusted hardware-fault record already tombstoned by collision replay: deduct once without banning
            matched = self._find_dp_rec_span_unlocked(rec_id)
            if matched is not None and str(matched[2]).startswith("trusted:"):
                self.total_audits_failed += 1
                bad_steps = self.store.read_dp_steps(rec_id)
                self._deduct_single_dp_record_unlocked(rec_id, bad_steps)
                self._invalidate_leaderboard_cache()
                self._persist_state_unlocked(immediate=True)

    def _deduct_single_dp_record_unlocked(self, rid: int, rec_steps: int) -> bool:
        matched = self._find_dp_rec_span_unlocked(rid)
        if matched is None:
            return False
        _, _, span_wk, span_lid, span_team, span_bid = matched
        l_info = self.leases.get(span_lid)
        if l_info is not None and l_info.get("status") == "revoked":
            return False
        if l_info is not None and int(l_info.get("dps_accepted", 0)) > 0:
            l_info["dps_accepted"] = int(l_info["dps_accepted"]) - 1
        changed = False
        wrec = self.workers.get(span_wk)
        if wrec is not None:
            prev_dps = int(wrec.get("dps_accepted", 0))
            if prev_dps > 0:
                wrec["dps_accepted"] = prev_dps - 1
                if "dp_steps_accepted" in wrec:
                    if prev_dps <= 1:
                        wrec["dp_steps_accepted"] = 0
                    else:
                        cur_w_st = self._safe_nonneg_int(wrec.get("dp_steps_accepted"), 0)
                        wrec["dp_steps_accepted"] = max(0, cur_w_st - rec_steps)
                changed = True
            if span_team:
                tdps = wrec.get("team_dps")
                if isinstance(tdps, dict) and int(tdps.get(span_team, 0)) > 0:
                    new_wt = int(tdps[span_team]) - 1
                    tsteps = wrec.get("team_dp_steps")
                    if new_wt <= 0:
                        tdps.pop(span_team, None)
                        if isinstance(tsteps, dict):
                            tsteps.pop(span_team, None)
                        tls = wrec.get("team_last_seen")
                        if isinstance(tls, dict):
                            tls.pop(span_team, None)
                    else:
                        tdps[span_team] = new_wt
                        if isinstance(tsteps, dict) and span_team in tsteps:
                            cur_wt_st = self._safe_nonneg_int(tsteps.get(span_team), 0)
                            tsteps[span_team] = max(0, cur_wt_st - rec_steps)
                    t_rec = self.teams.get(span_team)
                    if t_rec is not None:
                        rem_t = int(t_rec.get("dps_accepted", 0)) - 1
                        if rem_t <= 0:
                            self.teams.pop(span_team, None)
                        else:
                            t_rec["dps_accepted"] = rem_t
                            if "dp_steps_accepted" in t_rec:
                                cur_t_st = self._safe_nonneg_int(t_rec.get("dp_steps_accepted"), 0)
                                t_rec["dp_steps_accepted"] = max(0, cur_t_st - rec_steps)
                    changed = True
        elif span_team:
            # Worker was evicted from self.workers: still keep self.teams consistent
            t_rec = self.teams.get(span_team)
            if t_rec is not None:
                rem_t = int(t_rec.get("dps_accepted", 0)) - 1
                if rem_t <= 0:
                    self.teams.pop(span_team, None)
                else:
                    t_rec["dps_accepted"] = rem_t
                    if "dp_steps_accepted" in t_rec:
                        cur_t_st = self._safe_nonneg_int(t_rec.get("dp_steps_accepted"), 0)
                        t_rec["dp_steps_accepted"] = max(0, cur_t_st - rec_steps)
                changed = True
        self._deduct_rolling_dp_unlocked(span_wk, 1, span_bid, steps=rec_steps)
        return True or changed

    def _penalize_trusted_bad_record_unlocked(
        self, wkey: str, lease_id: str, rec_id: int, bad_steps: int
    ) -> None:
        """Handle a failed async spot-audit on a trusted private-fleet GPU (e.g. hardware
        bit-flip): tombstone the corrupt record, increment total_audits_failed, and deduct
        its credit at most once without banning the trusted worker."""
        added = self.store.mark_records_for_pruning([rec_id])
        if not added:
            # Already tombstoned & deducted by duplicate pruning or collision forgery replay
            return
        self.total_audits_failed += 1
        self._deduct_single_dp_record_unlocked(rec_id, max(0, int(bad_steps)))
        self._invalidate_leaderboard_cache()
        self._persist_state_unlocked(immediate=True)

    def _handle_duplicate_records_from_store(self, dup_rids: list[int]) -> None:
        if not dup_rids:
            return
        with self._lock:
            if self._closed or not self._state_loaded:
                return
            changed = False
            for rid in dup_rids:
                dup_steps = self.store.read_dp_steps(rid)
                if self._deduct_single_dp_record_unlocked(rid, dup_steps):
                    changed = True
            if changed:
                self._invalidate_leaderboard_cache()
                self._persist_state_unlocked()

    def _run_async_audit_item(self, item: tuple, cancel_flag: ctypes.c_int) -> None:
        wkey, lease_id, rec_id, dp_u = item
        with self._lock:
            if self._closed or not self._state_loaded:
                return
            wrec_pre = self.workers.get(wkey)
            if wrec_pre is not None and wrec_pre.get("banned", False):
                return
            if wkey.startswith("public:"):
                l_pre = self.leases.get(lease_id)
                if (l_pre is not None and l_pre.get("status") == "revoked") or self.store.is_record_tombstoned(rec_id):
                    return
        ov = self.store.start_overrides.get(dp_u["t"]) if self.store.start_overrides else None
        rc, rep = audit_or_replay_dp_walk(
            dp_u["t"],
            dp_u["steps"],
            self.store.table,
            self.store.w,
            q_point=self.store.q_point,
            tag=self.store.tag,
            start_override=ov,
            require_first_dp=(ov is None and self.store.start_overrides is None),
            cancel_flag=cancel_flag,
        )
        if rc == -2:
            return
        with self._lock:
            if self._closed or not self._state_loaded:
                return
            if rc != 0 or rep is None or (rep[0], rep[1]) != (dp_u["x"], dp_u["y"]):
                if wkey.startswith("public:"):
                    wrec_post = self.workers.get(wkey)
                    l_post = self.leases.get(lease_id)
                    if (
                        (wrec_post is not None and wrec_post.get("banned", False))
                        or (l_post is not None and l_post.get("status") == "revoked")
                        or self.store.is_record_tombstoned(rec_id)
                    ):
                        # Already penalized by concurrent collision forgery or another audit worker
                        return
                    self._penalize_untrusted_cheater_unlocked(wkey, lease_id, [rec_id])
                else:
                    self._penalize_trusted_bad_record_unlocked(wkey, lease_id, rec_id, int(dp_u["steps"]))
            else:
                wrec_ok = self.workers.get(wkey)
                if wkey.startswith("public:"):
                    l_ok = self.leases.get(lease_id)
                    if (
                        (wrec_ok is not None and wrec_ok.get("banned", False))
                        or (l_ok is not None and l_ok.get("status") == "revoked")
                        or self.store.is_record_tombstoned(rec_id)
                    ):
                        return
                self.total_audits_passed += 1
                prob_min_steps = self._prob_min_steps()
                if wrec_ok is not None and (wkey.startswith("trusted:") or int(dp_u["steps"]) >= prob_min_steps):
                    was_prob = self._is_worker_probationary_unlocked(wrec_ok)
                    wrec_ok["audits_passed"] = int(wrec_ok.get("audits_passed", 0)) + 1
                    if was_prob and not self._is_worker_probationary_unlocked(wrec_ok):
                        self._worker_probation_steps.pop(wkey, None)
                        l_ok_ip = str((self.leases.get(lease_id) or {}).get("client_ip") or "").strip()
                        if l_ok_ip and not self._is_loopback_ip(l_ok_ip):
                            self._ip_probation_steps.pop(l_ok_ip, None)
                self._invalidate_leaderboard_cache()
                self._persist_state_unlocked()

    def acquire_lease(
        self,
        worker_id: str,
        requested_seeds: int | None = None,
        bearer_token: str | None = None,
        gpu_info: dict | None = None,
        client_ip: str = "127.0.0.1",
        team: str | None = None,
        walk_config_magic: int = WALK_CONFIG_MAGIC,
    ) -> dict:
        wid = self._validate_worker_id(worker_id)
        norm_team = self._validate_team(team)
        if type(walk_config_magic) is not int or walk_config_magic != WALK_CONFIG_MAGIC:
            raise ValueError(
                f"Worker walk_config_magic mismatch (got {walk_config_magic!r}, "
                f"expected {WALK_CONFIG_MAGIC:#x}); please upgrade to the latest eccp131-worker release"
            )
        trusted, _ = self.check_bearer_auth(bearer_token)
        if not trusted and not self.allow_public_workers:
            raise PermissionError("Valid Authorization Bearer token required")

        eff_max = self.max_lease_seeds if trusted else self.max_untrusted_lease_seeds
        req_n = min(self.default_lease_seeds, eff_max) if requested_seeds is None else requested_seeds
        if type(req_n) is not int or not (1 <= req_n <= eff_max):
            raise ValueError(f"requested_seeds must be an int in [1, {eff_max}]")

        wkey = self._worker_principal_key(wid, trusted)
        now = time.time()
        with self._lock:
            self._check_open_unlocked()
            self._reap_expired_leases_unlocked(now)
            wrec = self.workers.get(wkey)
            if not trusted and not self._is_loopback_ip(client_ip) and self._banned_ips.get(client_ip, 0.0) > now:
                raise PermissionError("Client IP is temporarily banned due to failed walk audit")
            if (
                not trusted
                and self.untrusted_probation_max_steps > 0
                and not self._is_loopback_ip(client_ip)
                and self._get_ip_probation_steps_unlocked(client_ip, now) >= self.untrusted_probation_max_steps
            ):
                raise ServerBusyError(
                    "Client IP reached probationary unverified-step limit; waiting for async audit"
                )
            if not trusted and wrec is not None and wrec.get("banned", False):
                raise PermissionError(f"Public worker {wid} is banned due to failed walk audit")
            if self.store.solution is not None:
                return {
                    "solved": True,
                    "lease": None,
                    "campaign": self._campaign_descriptor(),
                }

            active_total = 0
            active_public = 0
            worker_active = 0
            ip_active = 0
            for v in self.leases.values():
                if v.get("status") != "active":
                    continue
                active_total += 1
                if not v.get("trusted", False):
                    active_public += 1
                    if v.get("worker_key") == wkey:
                        worker_active += 1
                    if v.get("client_ip") == client_ip:
                        ip_active += 1

            if active_total >= self.max_total_active_leases:
                raise ServerBusyError("Coordinator active lease table is full; retry later")
            if not trusted:
                if active_public >= self.max_public_active_leases:
                    raise ServerBusyError("Public contributor lease pool is at capacity; retry later")
                if worker_active >= self.max_active_leases_per_public_worker:
                    raise PermissionError(
                        f"Public worker {wid} reached max active leases ({self.max_active_leases_per_public_worker})"
                    )
                if ip_active >= self.max_active_leases_per_public_ip:
                    raise PermissionError(
                        f"Client IP reached max active public leases ({self.max_active_leases_per_public_ip})"
                    )

            if not trusted and norm_team is not None:
                used_teams: set[str] = set()
                if wrec is not None and isinstance(wrec.get("team_dps"), dict):
                    used_teams.update(wrec["team_dps"].keys())
                for l_v in self.leases.values():
                    if l_v.get("status") == "active" and l_v.get("worker_key") == wkey:
                        lt_v = l_v.get("team")
                        if isinstance(lt_v, str) and lt_v:
                            used_teams.add(lt_v)
                if len(used_teams) >= MAX_PUBLIC_TEAMS_PER_WORKER and norm_team not in used_teams:
                    raise ValueError(f"Worker exceeded maximum distinct teams ({MAX_PUBLIC_TEAMS_PER_WORKER})")

            seed_lo, seed_hi = self._allocate_seed_range_unlocked(req_n)
            lease_id = secrets.token_hex(16)
            lease_token = secrets.token_hex(32)
            token_hash = hashlib.sha256(lease_token.encode("utf-8")).hexdigest()
            expires_at = now + self.lease_ttl_sec

            if wrec is None:
                wrec = {
                    "worker_key": wkey,
                    "worker_id": wid,
                    "team": norm_team,
                    "team_dps": {},
                    "team_dp_steps": {},
                    "trusted": trusted,
                    "strikes": 0,
                    "banned": False,
                    "dps_accepted": 0,
                    "dp_steps_accepted": 0,
                    "steps_reported": 0,
                    "batches_accepted": 0,
                    "audits_passed": 0,
                    "first_seen": now,
                    "last_seen": now,
                }
                self.workers[wkey] = wrec
            else:
                wrec["team"] = norm_team
                if not isinstance(wrec.get("team_dps"), dict):
                    wrec["team_dps"] = {}
                if not isinstance(wrec.get("team_dp_steps"), dict):
                    wrec["team_dp_steps"] = {}
                wrec["last_seen"] = now

            safe_gpu = _sanitize_gpu_info(gpu_info)
            if safe_gpu:
                wrec["last_gpu_info"] = dict(safe_gpu)

            lease_doc = {
                "lease_id": lease_id,
                "worker_key": wkey,
                "worker_id": wid,
                "team": norm_team,
                "client_ip": client_ip,
                "trusted": trusted,
                "status": "active",
                "seed_lo": seed_lo,
                "seed_hi": seed_hi,
                "confirmed_cursor": seed_lo,
                "created_at": now,
                "updated_at": now,
                "expires_at": expires_at,
                "last_batch_seq": 0,
                "last_batch_sha256": "",
                "last_batch_accepted": 0,
                "dps_accepted": 0,
                "dps_submitted_raw": 0,
                "steps_reported": 0,
                "walk_config_magic": WALK_CONFIG_MAGIC,
                "max_steps": self.store.max_steps,
                "lease_token_sha256": token_hash,
                "gpu_info": safe_gpu,
            }
            self.leases[lease_id] = lease_doc
            if not trusted:
                self._untrusted_lease_seeds[lease_id] = _UntrustedLeaseSeedTracker(seed_lo, seed_hi)
            self._invalidate_leaderboard_cache()
            self._persist_state_unlocked(immediate=True)

        return {
            "solved": False,
            "campaign": self._campaign_descriptor(),
            "lease": {
                "lease_id": lease_id,
                "lease_token": lease_token,
                "worker_id": wid,
                "trusted": trusted,
                "seed_lo": seed_lo,
                "seed_hi": seed_hi,
                "confirmed_cursor": seed_lo,
                "expires_at": expires_at,
                "lease_ttl_sec": self.lease_ttl_sec,
                "max_batch_dps": self.max_batch_dps,
            },
        }

    def _campaign_descriptor(self) -> dict:
        return {
            "w": self.store.w,
            "max_steps": self.store.max_steps,
            "default_lease_seeds": self.default_lease_seeds,
            "max_lease_seeds": self.max_lease_seeds,
            "max_untrusted_lease_seeds": self.max_untrusted_lease_seeds,
            "walk_config_magic": WALK_CONFIG_MAGIC,
            "cfg_digest_hex": self.store.cfg_digest.hex(),
            "q_point_x_hex": hex(self.store.q_point[0]),
            "q_point_y_hex": hex(self.store.q_point[1]),
            "tag_hex": self.store.tag.hex(),
        }

    def heartbeat_lease(
        self,
        lease_id: str,
        lease_token: str,
        seed_cursor: int | None = None,
        steps_delta: int = 0,
        team: object = _TEAM_UNSET,
    ) -> dict:
        self._validate_steps_delta(steps_delta)
        update_team = team is not _TEAM_UNSET
        norm_team = self._validate_team(team) if update_team else None
        now = time.time()
        with self._lock:
            self._check_open_unlocked()
            self._reap_expired_leases_unlocked(now, force=False)
            info = self._verify_lease_capability_unlocked(lease_id, lease_token)
            trusted = bool(info.get("trusted", False))
            wkey = info.get("worker_key", self._worker_principal_key(info["worker_id"], trusted))
            wrec = self.workers.get(wkey)
            if not trusted and wrec is not None and wrec.get("banned", False):
                raise PermissionError(f"Public worker {info['worker_id']} is banned")
            lease_ip_chk = str(info.get("client_ip") or "").strip()
            if not trusted and not self._is_loopback_ip(lease_ip_chk) and self._banned_ips.get(lease_ip_chk, 0.0) > now:
                raise PermissionError("Client IP is temporarily banned due to failed walk audit")
            if info["status"] != "active":
                raise ValueError(f"Lease {lease_id} is no longer active (status={info['status']})")
            hb_magic = info.get("walk_config_magic")
            if hb_magic is not None and int(hb_magic) != WALK_CONFIG_MAGIC:
                raise ValueError(
                    f"Lease {lease_id} walk_config_magic mismatch ({int(hb_magic):#x} != {WALK_CONFIG_MAGIC:#x}); restart worker"
                )
            lo = int(info["seed_lo"])
            hi = int(info["seed_hi"])
            prev_cur = int(info["confirmed_cursor"])
            if seed_cursor is not None:
                if type(seed_cursor) is not int or not (lo <= seed_cursor <= hi):
                    raise ValueError(f"seed_cursor must be an int in [{lo}, {hi}]")
                # Untrusted public workers cannot inflate confirmed_cursor without verified DP work
                if trusted:
                    info["confirmed_cursor"] = max(prev_cur, seed_cursor)
            if update_team:
                if not trusted and norm_team is not None:
                    used_teams: set[str] = set()
                    if wrec is not None and isinstance(wrec.get("team_dps"), dict):
                        used_teams.update(wrec["team_dps"].keys())
                    for l_k, l_v in self.leases.items():
                        if l_k != lease_id and l_v.get("status") == "active" and l_v.get("worker_key") == wkey:
                            lt_v = l_v.get("team")
                            if isinstance(lt_v, str) and lt_v:
                                used_teams.add(lt_v)
                    if len(used_teams) >= MAX_PUBLIC_TEAMS_PER_WORKER and norm_team not in used_teams:
                        raise ValueError(
                            f"Worker exceeded maximum distinct teams ({MAX_PUBLIC_TEAMS_PER_WORKER})"
                        )
                if info.get("team") != norm_team:
                    info["team"] = norm_team
                    if wrec is not None:
                        wrec["team"] = norm_team
                    self._invalidate_leaderboard_cache()
            if steps_delta > 0 and trusted:
                info["steps_reported"] = int(info["steps_reported"]) + steps_delta
                self.total_steps_reported += steps_delta
                if wrec is not None:
                    wrec["steps_reported"] = int(wrec.get("steps_reported", 0)) + steps_delta
                    wrec["last_seen"] = now
                self._invalidate_status_cache()
            info["expires_at"] = now + self.lease_ttl_sec
            info["updated_at"] = now
            self._persist_state_unlocked()
            return {
                "ok": True,
                "solved": self.store.solution is not None,
                "lease_id": lease_id,
                "team": info.get("team"),
                "confirmed_cursor": int(info["confirmed_cursor"]),
                "last_batch_seq": int(info["last_batch_seq"]),
                "seed_lo": lo,
                "seed_hi": hi,
                "expires_at": float(info["expires_at"]),
            }

    def release_lease(
        self,
        lease_id: str,
        lease_token: str,
        seed_cursor: int | None = None,
    ) -> dict:
        now = time.time()
        with self._lock:
            self._check_open_unlocked()
            self._reap_expired_leases_unlocked(now, force=False)
            info = self._verify_lease_capability_unlocked(lease_id, lease_token)
            if info["status"] != "active":
                return {"ok": True, "status": info["status"], "reclaimed_seeds": 0}
            lo = int(info["seed_lo"])
            prev_cur = int(info["confirmed_cursor"])
            hi = int(info["seed_hi"])
            trusted = bool(info.get("trusted", False))
            if seed_cursor is not None:
                if type(seed_cursor) is not int or not (lo <= seed_cursor <= hi):
                    raise ValueError(f"seed_cursor must be an int in [{lo}, {hi}]")
                cur = max(prev_cur, seed_cursor) if trusted else prev_cur
            else:
                cur = prev_cur
            info["confirmed_cursor"] = cur
            info["status"] = "released"
            info["updated_at"] = now
            tracker = self._untrusted_lease_seeds.pop(info["lease_id"], None)
            reclaimed = self._reclaim_range_excluding_seen_unlocked(cur, hi, tracker)
            self._invalidate_leaderboard_cache()
            self._persist_state_unlocked()
            return {"ok": True, "status": "released", "reclaimed_seeds": reclaimed}

    def precheck_submit_headers(self, lease_id: str, lease_token: str, batch_seq: int) -> None:
        """Fast pre-body authentication check so unauthenticated Slowloris uploads are
        rejected immediately before reading 213 KB `.dpbin` bodies."""
        if type(batch_seq) is not int or batch_seq < 1:
            raise ValueError("batch_seq must be an int >= 1")
        now = time.time()
        with self._lock:
            self._check_open_unlocked()
            self._reap_expired_leases_unlocked(now, force=False)
            info = self._verify_lease_capability_unlocked(lease_id, lease_token)
            trusted = bool(info.get("trusted", False))
            wkey = info.get("worker_key", self._worker_principal_key(info["worker_id"], trusted))
            wrec = self.workers.get(wkey)
            if not trusted and wrec is not None and wrec.get("banned", False):
                raise PermissionError(f"Public worker {info['worker_id']} is banned")
            lease_ip_chk = str(info.get("client_ip") or "").strip()
            if not trusted and not self._is_loopback_ip(lease_ip_chk) and self._banned_ips.get(lease_ip_chk, 0.0) > now:
                raise PermissionError("Client IP is temporarily banned due to failed walk audit")
            if (
                not trusted
                and self.untrusted_probation_max_steps > 0
                and (
                    (
                        self._is_worker_probationary_unlocked(wrec)
                        and int(self._worker_probation_steps.get(wkey, 0)) >= self.untrusted_probation_max_steps
                    )
                    or (
                        lease_ip_chk
                        and not self._is_loopback_ip(lease_ip_chk)
                        and self._get_ip_probation_steps_unlocked(lease_ip_chk, now) >= self.untrusted_probation_max_steps
                    )
                )
            ):
                raise ServerBusyError(
                    "Untrusted worker/IP reached probationary unverified-step limit; waiting for async audit"
                )
            if info["status"] != "active":
                raise ValueError(f"Lease {lease_id} is not active (status={info['status']})")
            pre_magic = info.get("walk_config_magic")
            if pre_magic is not None and int(pre_magic) != WALK_CONFIG_MAGIC:
                raise ValueError(
                    f"Lease {lease_id} walk_config_magic mismatch ({int(pre_magic):#x} != {WALK_CONFIG_MAGIC:#x}); restart worker"
                )
            last_seq = int(info["last_batch_seq"])
            if batch_seq not in (last_seq, last_seq + 1):
                raise ValueError(f"Out-of-order batch_seq={batch_seq} (expected {last_seq + 1})")

    def submit_dpbin(
        self,
        lease_id: str,
        lease_token: str,
        batch_seq: int,
        raw_dpbin: bytes,
        seed_cursor: int | None = None,
        steps_delta: int = 0,
    ) -> dict:
        if type(batch_seq) is not int or batch_seq < 1:
            raise ValueError("batch_seq must be an int >= 1")
        self._validate_steps_delta(steps_delta)
        rec_sz = _DPBIN_REC_STRUCT.size
        if not isinstance(raw_dpbin, (bytes, bytearray)) or len(raw_dpbin) == 0 or (len(raw_dpbin) % rec_sz) != 0:
            raise BatchValidationError(f"Payload length must be a positive multiple of {rec_sz} bytes")
        raw_b = bytes(raw_dpbin)
        count = len(raw_b) // rec_sz
        if count > self.max_batch_dps:
            raise BatchValidationError(f"Batch count {count} exceeds max_batch_dps={self.max_batch_dps}")

        payload_sha = hashlib.sha256(raw_b).hexdigest()
        now = time.time()

        # Phase 1: verify lease capability, trust domain, expiry, & idempotent retry state
        with self._lock:
            self._check_open_unlocked()
            self._reap_expired_leases_unlocked(now, force=False)
            info = self._verify_lease_capability_unlocked(lease_id, lease_token)
            trusted = bool(info.get("trusted", False))
            wkey = info.get("worker_key", self._worker_principal_key(info["worker_id"], trusted))
            wrec = self.workers.get(wkey)
            if not trusted and wrec is not None and wrec.get("banned", False):
                raise PermissionError(f"Public worker {info['worker_id']} is banned")
            lease_ip_chk = str(info.get("client_ip") or "").strip()
            if not trusted and not self._is_loopback_ip(lease_ip_chk) and self._banned_ips.get(lease_ip_chk, 0.0) > now:
                raise PermissionError("Client IP is temporarily banned due to failed walk audit")
            if (
                not trusted
                and self.untrusted_probation_max_steps > 0
                and (
                    (
                        self._is_worker_probationary_unlocked(wrec)
                        and int(self._worker_probation_steps.get(wkey, 0)) >= self.untrusted_probation_max_steps
                    )
                    or (
                        lease_ip_chk
                        and not self._is_loopback_ip(lease_ip_chk)
                        and self._get_ip_probation_steps_unlocked(lease_ip_chk, now) >= self.untrusted_probation_max_steps
                    )
                )
            ):
                raise ServerBusyError(
                    "Untrusted worker/IP reached probationary unverified-step limit; waiting for async audit"
                )
            if info["status"] != "active":
                raise ValueError(f"Lease {lease_id} is not active (status={info['status']})")
            lease_magic = info.get("walk_config_magic")
            if lease_magic is not None and int(lease_magic) != WALK_CONFIG_MAGIC:
                raise ValueError(
                    f"Lease {lease_id} walk_config_magic mismatch ({int(lease_magic):#x} != {WALK_CONFIG_MAGIC:#x}); restart worker"
                )

            last_seq = int(info["last_batch_seq"])
            if batch_seq == last_seq and hmac.compare_digest(payload_sha, info["last_batch_sha256"]):
                return {
                    "ok": True,
                    "duplicate_retry": True,
                    "accepted": int(info["last_batch_accepted"]),
                    "total_dps": self.store.total_records,
                    "solved": self.store.solution is not None,
                    "expires_at": float(info["expires_at"]),
                }
            if batch_seq != last_seq + 1:
                raise ValueError(f"Out-of-order batch_seq={batch_seq} (expected {last_seq + 1})")

            seed_lo = int(info["seed_lo"])
            seed_hi = int(info["seed_hi"])
            max_lease_dps = 2 * (seed_hi - seed_lo)
            prev_raw = int(info.get("dps_submitted_raw", info["dps_accepted"]))
            if prev_raw + count > max_lease_dps:
                if not trusted:
                    self._penalize_untrusted_cheater_unlocked(wkey, lease_id)
                raise BatchValidationError(
                    f"Lease {lease_id} exceeded maximum DP submission quota ({max_lease_dps})",
                    code=-10,
                    bad_index=0,
                    cheated=True,
                )
            raw_ms = info.get("max_steps")
            lease_max_steps = raw_ms if (type(raw_ms) is int and 1 <= raw_ms <= UINT64_MAX) else self.store.max_steps
            if seed_cursor is not None:
                if type(seed_cursor) is not int or not (seed_lo <= seed_cursor <= seed_hi):
                    raise ValueError(f"seed_cursor must be an int in [{seed_lo}, {seed_hi}]")

        # Phase 2: C11 cryptographic batch verification + Two-Tier (Sync Fast + Bounded Async) Spot-Audit
        deferred_async_samples: list[tuple[int, dict]] = []
        sync_audits_done = 0
        sync_prob_audits_done = 0
        prob_min_steps = self._prob_min_steps()
        is_probationary_p2 = False
        try:
            shards_c, klo_c, khi_c, t_c, steps_c = self.store.verify_dpbin_bytes(
                raw_b,
                enforce_seed_range=True,
                seed_lo=seed_lo,
                seed_hi=seed_hi,
                max_steps_override=lease_max_steps,
            )
            seen_t: set[int] = set()
            fp_counts: dict[tuple[int, int], int] = {}
            intra_batch_fp_collisions = 0
            for i in range(count):
                ti = int(t_c[i])
                if ti in seen_t:
                    raise BatchValidationError(
                        f"Duplicate walk seed t={ti} at index {i} within submitted batch",
                        code=-8,
                        bad_index=i,
                        cheated=True,
                    )
                seen_t.add(ti)
                fp = (int(klo_c[i]), int(khi_c[i]))
                c_fp = fp_counts.get(fp, 0) + 1
                if c_fp > 2:
                    raise BatchValidationError(
                        f"Excess identical 80-bit fingerprint records at index {i}",
                        code=-8,
                        bad_index=i,
                        cheated=True,
                    )
                if c_fp == 2:
                    intra_batch_fp_collisions += 1
                    # Prevent single-POST 2,048-pair (361-day) Head-of-Line DoS on _collision_q:
                    # allow at most 1 genuine intra-batch colliding pair per untrusted batch.
                    if not trusted and intra_batch_fp_collisions > 1:
                        raise BatchValidationError(
                            f"Excess untrusted intra-batch fingerprint collisions at index {i}",
                            code=-8,
                            bad_index=i,
                            cheated=True,
                        )
                fp_counts[fp] = c_fp

            if trusted:
                audit_candidates = list(range(count))
                n_audit = min(len(audit_candidates), self.audit_samples_trusted)
            else:
                # Filter out already-seen seeds on this untrusted lease BEFORE sampling so
                # replaying valid decoy DPs across batches cannot dilute spot-audit probability!
                with self._lock:
                    tracker_p2 = self._untrusted_lease_seeds.get(lease_id)
                    if tracker_p2 is None:
                        audit_candidates = list(range(count))
                    else:
                        audit_candidates = [
                            i for i in range(count) if not tracker_p2.is_seen(int(t_c[i]))
                        ]
                    wrec_p2 = self.workers.get(wkey)
                    is_probationary_p2 = self._is_worker_probationary_unlocked(wrec_p2)
                    is_first_untrusted_batch = (
                        wrec_p2 is not None and int(wrec_p2.get("dps_accepted", 0)) == 0
                    )
                n_cand = len(audit_candidates)
                exp_rate = n_cand * self.audit_rate_untrusted
                n_rate = int(exp_rate)
                frac = exp_rate - n_rate
                if frac > 0.0 and self._sysrand.random() < frac:
                    n_rate += 1
                min_samples = self.audit_samples_untrusted
                if min_samples == 0 and self.audit_rate_untrusted > 0.0 and (is_first_untrusted_batch or is_probationary_p2):
                    min_samples = 1
                n_audit = min(n_cand, max(min_samples, n_rate))
            if n_audit > 0:
                sample_indices = self._sysrand.sample(audit_candidates, n_audit)
                if (
                    not trusted
                    and is_probationary_p2
                    and prob_min_steps > 0
                    and not any(int(steps_c[i]) >= prob_min_steps for i in sample_indices)
                ):
                    long_cands = [i for i in audit_candidates if int(steps_c[i]) >= prob_min_steps]
                    if long_cands:
                        sample_indices[0] = self._sysrand.choice(long_cands)
                overrides = self.store.start_overrides
                for s_idx in sample_indices:
                    ok_u, dp_u = unpack_dpbin_record(raw_b[s_idx * rec_sz:(s_idx + 1) * rec_sz])
                    if not ok_u or dp_u is None:
                        raise BatchValidationError(f"Record {s_idx} failed unpack during audit", code=-2, bad_index=s_idx)
                    if dp_u["steps"] > self.sync_audit_max_steps:
                        # Defer long w>=28 walk replay (both untrusted and trusted) to bounded
                        # step-weighted A-Res reservoir auditor so HTTP batches return in <10 ms!
                        deferred_async_samples.append((s_idx, dp_u))
                        continue
                    ov = overrides.get(dp_u["t"]) if overrides is not None else None
                    rc_a, rep = audit_or_replay_dp_walk(
                        dp_u["t"],
                        dp_u["steps"],
                        self.store.table,
                        self.store.w,
                        q_point=self.store.q_point,
                        tag=self.store.tag,
                        start_override=ov,
                        require_first_dp=(ov is None and overrides is None),
                        cancel_flag=self._cancel_flag,
                    )
                    if rc_a == -2:
                        raise ServerBusyError("Coordinator shutting down")
                    if rc_a != 0 or rep is None or (rep[0], rep[1]) != (dp_u["x"], dp_u["y"]):
                        raise BatchValidationError(
                            f"Spot-audit walk replay mismatch at record {s_idx} (t={dp_u['t']}, steps={dp_u['steps']})",
                            code=-9,
                            bad_index=s_idx,
                            cheated=True,
                        )
                    sync_audits_done += 1
                    if trusted or int(dp_u["steps"]) >= prob_min_steps:
                        sync_prob_audits_done += 1
        except BatchValidationError as exc:
            if exc.cheated and not trusted:
                with self._lock:
                    if not self._closed:
                        w_cur = self.workers.get(wkey)
                        l_cur = self.leases.get(lease_id)
                        if (
                            (w_cur is None or not w_cur.get("banned", False))
                            and l_cur is not None
                            and l_cur.get("status") != "revoked"
                        ):
                            self._penalize_untrusted_cheater_unlocked(wkey, lease_id)
            raise

        # Phase 3: Re-check lease state, reserve exact async audit permits BEFORE ingesting
        # into RadixDpStore (preventing post-ingest 503 double-ingest), and commit!
        with self._lock:
            self._check_open_unlocked()
            now2 = time.time()
            self._reap_expired_leases_unlocked(now2, force=False)
            info = self._verify_lease_capability_unlocked(lease_id, lease_token)
            wrec = self.workers.get(wkey)
            if not trusted and wrec is not None and wrec.get("banned", False):
                raise PermissionError(f"Public worker {info['worker_id']} is banned")
            lease_ip_chk = str(info.get("client_ip") or "").strip()
            if not trusted and not self._is_loopback_ip(lease_ip_chk) and self._banned_ips.get(lease_ip_chk, 0.0) > now2:
                raise PermissionError("Client IP is temporarily banned due to failed walk audit")
            if info["status"] != "active":
                raise ValueError(f"Lease {lease_id} expired or closed during batch verification")
            last_seq = int(info["last_batch_seq"])
            if batch_seq == last_seq and hmac.compare_digest(payload_sha, info["last_batch_sha256"]):
                return {
                    "ok": True,
                    "duplicate_retry": True,
                    "accepted": int(info["last_batch_accepted"]),
                    "total_dps": self.store.total_records,
                    "solved": self.store.solution is not None,
                    "expires_at": float(info["expires_at"]),
                }
            if batch_seq != last_seq + 1:
                raise ValueError(f"Concurrent out-of-order batch_seq={batch_seq} (expected {last_seq + 1})")
            s_lo_p3 = int(info["seed_lo"])
            s_hi_p3 = int(info["seed_hi"])
            max_lease_dps = 2 * (s_hi_p3 - s_lo_p3)
            new_raw_submitted = int(info.get("dps_submitted_raw", info["dps_accepted"])) + count
            if new_raw_submitted > max_lease_dps:
                if not trusted:
                    self._penalize_untrusted_cheater_unlocked(wkey, lease_id)
                raise BatchValidationError(
                    f"Lease {lease_id} exceeded maximum DP submission quota ({max_lease_dps})",
                    code=-10,
                    bad_index=0,
                    cheated=True,
                )

            # Filter cross-batch duplicate seeds t on untrusted leases so replaying valid DPs
            # across batch_seq=1,2,3... cannot inflate confirmed_cursor or bloat archive.dpbin!
            raw_to_ingest = raw_b
            shards_ing, klo_ing, khi_ing, t_ing, steps_ing = shards_c, klo_c, khi_c, t_c, steps_c
            eff_deferred = deferred_async_samples
            accepted_n = count
            tracker = None
            eff_steps_delta = steps_delta if trusted else 0
            if not trusted:
                tracker = self._untrusted_lease_seeds.get(info["lease_id"])
                if tracker is None:
                    tracker = _UntrustedLeaseSeedTracker(s_lo_p3, s_hi_p3)
                    self._untrusted_lease_seeds[info["lease_id"]] = tracker
                novel_indices = [i for i in range(count) if not tracker.is_seen(int(t_c[i]))]
                accepted_n = len(novel_indices)
                if accepted_n == 0:
                    info["dps_submitted_raw"] = new_raw_submitted
                    info["last_batch_seq"] = batch_seq
                    info["last_batch_sha256"] = payload_sha
                    info["last_batch_accepted"] = 0
                    info["steps_reported"] = int(info["steps_reported"]) + eff_steps_delta
                    info["expires_at"] = now2 + self.lease_ttl_sec
                    info["updated_at"] = now2
                    self.total_batches_accepted += 1
                    self.total_steps_reported += eff_steps_delta
                    if sync_audits_done > 0:
                        self.total_audits_passed += sync_audits_done
                    if wrec is not None:
                        if sync_prob_audits_done > 0:
                            was_prob_0 = self._is_worker_probationary_unlocked(wrec)
                            wrec["audits_passed"] = int(wrec.get("audits_passed", 0)) + sync_prob_audits_done
                            if was_prob_0 and not self._is_worker_probationary_unlocked(wrec):
                                self._worker_probation_steps.pop(wkey, None)
                                if lease_ip_chk and not self._is_loopback_ip(lease_ip_chk):
                                    self._ip_probation_steps.pop(lease_ip_chk, None)
                        wrec["batches_accepted"] = int(wrec.get("batches_accepted", 0)) + 1
                        wrec["steps_reported"] = int(wrec.get("steps_reported", 0)) + eff_steps_delta
                        wrec["last_seen"] = now2
                    self._state_gen += 1
                    self._append_submit_wal_unlocked({
                        "g": self._state_gen,
                        "op": "submit",
                        "lid": lease_id,
                        "wk": wkey,
                        "tm": info.get("team"),
                        "tr": trusted,
                        "seq": batch_seq,
                        "sha": payload_sha,
                        "cnt": 0,
                        "raw_cnt": count,
                        "st": 0,
                        "rid": self.store.total_records,
                        "cur": int(info["confirmed_cursor"]),
                        "sd": eff_steps_delta,
                        "sa": sync_audits_done,
                        "spa": sync_prob_audits_done,
                        "t": now2,
                        "exp": float(info["expires_at"]),
                    })
                    self._persist_state_unlocked()
                    return {
                        "ok": True,
                        "duplicate_retry": False,
                        "accepted": 0,
                        "total_dps": self.store.total_records,
                        "solved": self.store.solution is not None,
                        "confirmed_cursor": int(info["confirmed_cursor"]),
                        "expires_at": float(info["expires_at"]),
                    }
                if accepted_n < count:
                    raw_to_ingest = b"".join(raw_b[i * rec_sz:(i + 1) * rec_sz] for i in novel_indices)
                    shards_ing = (ctypes.c_uint8 * accepted_n)(*(int(shards_c[i]) for i in novel_indices))
                    klo_ing = (ctypes.c_uint64 * accepted_n)(*(int(klo_c[i]) for i in novel_indices))
                    khi_ing = (ctypes.c_uint16 * accepted_n)(*(int(khi_c[i]) for i in novel_indices))
                    t_ing = (ctypes.c_uint64 * accepted_n)(*(int(t_c[i]) for i in novel_indices))
                    steps_ing = (ctypes.c_uint64 * accepted_n)(*(int(steps_c[i]) for i in novel_indices))
                    idx_map = {orig_i: new_i for new_i, orig_i in enumerate(novel_indices)}
                    eff_deferred = [(idx_map[s_i], dp_u) for s_i, dp_u in deferred_async_samples if s_i in idx_map]
                # Enforce probationary step cap BEFORE ingesting into archive.dpbin (including Batch #1!)
                # Tracked in-memory only so coordinator restarts never deadlock waiting on dropped _async_audit_q.
                if self.untrusted_probation_max_steps > 0 and self._is_worker_probationary_unlocked(wrec):
                    incoming_steps = sum(int(steps_ing[i]) for i in range(accepted_n))
                    cur_w_steps = int(self._worker_probation_steps.get(wkey, 0))
                    cur_ip_steps = self._get_ip_probation_steps_unlocked(lease_ip_chk, now2)
                    if (
                        cur_w_steps + incoming_steps > self.untrusted_probation_max_steps
                        or (
                            lease_ip_chk
                            and not self._is_loopback_ip(lease_ip_chk)
                            and cur_ip_steps + incoming_steps > self.untrusted_probation_max_steps
                        )
                    ):
                        raise ServerBusyError(
                            "Untrusted worker/IP reached probationary unverified-step limit; waiting for async audit"
                        )

            res = self.store.ingest_preverified_batch(
                raw_to_ingest,
                shards_ing,
                klo_ing,
                khi_ing,
                t_ing,
                steps_ing,
                reject_in_batch_duplicates=False,
                wait_collisions=False,
            )

            base_rec_id = int(res["base_rec_id"])
            if not trusted:
                if tracker is not None:
                    for i in range(accepted_n):
                        tracker.mark_seen(int(t_ing[i]))
                self._untrusted_rec_spans.append((base_rec_id, base_rec_id + accepted_n, wkey, lease_id))
            min_audit_w = float(max(1, 1 << max(0, self.store.w - 4)))
            for s_idx, dp_u in eff_deferred:
                self._async_audit_q.enqueue(
                    (wkey, lease_id, base_rec_id + s_idx, dp_u),
                    weight=max(min_audit_w, float(max(1, int(dp_u.get("steps", 1))))),
                )

            new_dps_accepted = int(info["dps_accepted"]) + accepted_n
            max_t_plus_1 = max(int(t_ing[i]) + 1 for i in range(accepted_n))
            prev_cur_p3 = int(info["confirmed_cursor"])
            if trusted:
                new_cur = max(prev_cur_p3, max_t_plus_1)
                if seed_cursor is not None and seed_cursor > new_cur:
                    new_cur = seed_cursor
            else:
                # Bound untrusted cursor advancement by UNIQUE verified DP volume!
                bounded_t = min(max_t_plus_1, s_lo_p3 + 2 * new_dps_accepted)
                new_cur = max(prev_cur_p3, bounded_t)
            info["confirmed_cursor"] = min(s_hi_p3, new_cur)
            info["last_batch_seq"] = batch_seq
            info["last_batch_sha256"] = payload_sha
            info["last_batch_accepted"] = accepted_n
            info["dps_accepted"] = new_dps_accepted
            info["dps_submitted_raw"] = new_raw_submitted
            info["steps_reported"] = int(info["steps_reported"]) + eff_steps_delta
            info["expires_at"] = now2 + self.lease_ttl_sec
            info["updated_at"] = now2

            self.total_batches_accepted += 1
            self.total_steps_reported += eff_steps_delta
            if sync_audits_done > 0:
                self.total_audits_passed += sync_audits_done
                if wrec is not None and sync_prob_audits_done > 0:
                    was_prob_s = self._is_worker_probationary_unlocked(wrec)
                    wrec["audits_passed"] = int(wrec.get("audits_passed", 0)) + sync_prob_audits_done
                    if was_prob_s and not self._is_worker_probationary_unlocked(wrec):
                        self._worker_probation_steps.pop(wkey, None)
                        if lease_ip_chk and not self._is_loopback_ip(lease_ip_chk):
                            self._ip_probation_steps.pop(lease_ip_chk, None)
            lease_team = info.get("team")
            accepted_steps = int(res.get("accepted_steps", 0))
            if (
                not trusted
                and accepted_steps > 0
                and self._is_worker_probationary_unlocked(wrec)
            ):
                self._worker_probation_steps[wkey] = int(self._worker_probation_steps.get(wkey, 0)) + accepted_steps
                self._add_ip_probation_steps_unlocked(lease_ip_chk, accepted_steps, now2)
            if accepted_n > 0:
                bid_now = self._record_rolling_dp_unlocked(now2, wkey, accepted_n, steps=accepted_steps)
                self._dp_rec_spans.append((base_rec_id, base_rec_id + accepted_n, wkey, lease_id, lease_team, bid_now))
            dp_weight_now = 1 << self.store.w
            if wrec is not None:
                prev_w_dps = int(wrec.get("dps_accepted", 0))
                prev_w_steps = self._safe_nonneg_int(
                    wrec.get("dp_steps_accepted"), prev_w_dps * dp_weight_now
                )
                wrec["dps_accepted"] = prev_w_dps + accepted_n
                wrec["dp_steps_accepted"] = prev_w_steps + accepted_steps
                wrec["batches_accepted"] = int(wrec.get("batches_accepted", 0)) + 1
                wrec["steps_reported"] = int(wrec.get("steps_reported", 0)) + steps_delta
                wrec["last_seen"] = now2
                if lease_team and accepted_n > 0:
                    wrec["team"] = lease_team
                    tdps = wrec.get("team_dps")
                    if not isinstance(tdps, dict):
                        tdps = {}
                        wrec["team_dps"] = tdps
                    prev_wt_dps = int(tdps.get(lease_team, 0))
                    tdps[lease_team] = prev_wt_dps + accepted_n
                    tsteps = wrec.get("team_dp_steps")
                    if not isinstance(tsteps, dict):
                        tsteps = {}
                        wrec["team_dp_steps"] = tsteps
                    prev_wt_steps = self._safe_nonneg_int(
                        tsteps.get(lease_team), prev_wt_dps * dp_weight_now
                    )
                    tsteps[lease_team] = prev_wt_steps + accepted_steps
                    tls = wrec.get("team_last_seen")
                    if not isinstance(tls, dict):
                        tls = {}
                        wrec["team_last_seen"] = tls
                    tls[lease_team] = now2
                    t_rec = self.teams.get(lease_team)
                    if t_rec is None:
                        self.teams[lease_team] = {
                            "team": lease_team,
                            "dps_accepted": accepted_n,
                            "dp_steps_accepted": accepted_steps,
                            "batches_accepted": 1,
                            "last_seen": now2,
                        }
                    else:
                        prev_t_dps = int(t_rec.get("dps_accepted", 0))
                        prev_t_steps = self._safe_nonneg_int(
                            t_rec.get("dp_steps_accepted"), prev_t_dps * dp_weight_now
                        )
                        t_rec["dps_accepted"] = prev_t_dps + accepted_n
                        t_rec["dp_steps_accepted"] = prev_t_steps + accepted_steps
                        t_rec["batches_accepted"] = int(t_rec.get("batches_accepted", 0)) + 1
                        t_rec["last_seen"] = now2
            if accepted_n > 0 or res["solved"]:
                self._invalidate_leaderboard_cache()
            self._state_gen += 1
            self._append_submit_wal_unlocked({
                "g": self._state_gen,
                "op": "submit",
                "lid": lease_id,
                "wk": wkey,
                "tm": lease_team,
                "tr": trusted,
                "seq": batch_seq,
                "sha": payload_sha,
                "cnt": accepted_n,
                "raw_cnt": count,
                "st": accepted_steps,
                "rid": base_rec_id,
                "cur": int(info["confirmed_cursor"]),
                "sd": eff_steps_delta,
                "sa": sync_audits_done,
                "spa": sync_prob_audits_done,
                "t": now2,
                "exp": float(info["expires_at"]),
            })
            self._persist_state_unlocked()

            return {
                "ok": True,
                "duplicate_retry": False,
                "accepted": accepted_n,
                "total_dps": res["total_dps"],
                "solved": res["solved"],
                "confirmed_cursor": int(info["confirmed_cursor"]),
                "expires_at": float(info["expires_at"]),
            }

    def _build_hardware_summary_unlocked(
        self, max_profiles: int = 32, max_untrusted_zero_dp_profiles: int = 8
    ) -> tuple[int, list[dict]]:
        """Single-pass aggregation of active leases and privacy-safe hardware statistics
        (GPU model, backend, OS/arch, compute cap) across non-banned workers.

        Returns ``(active_leases_total, hardware_summary)``. Sanitizes legacy/persisted
        metadata defensively and caps untrusted zero-DP profiles so a single public IP
        cannot spam or evict verified/trusted hardware profiles."""

        def _profile_key(g: dict) -> tuple[str, str, str, int | None, bool | None]:
            dev = g.get("device_name") or "unknown"
            be = g.get("backend") or "unknown"
            plat = g.get("platform") or "unknown"
            cc = g.get("compute_cap")
            cc_v = cc if type(cc) is int else None
            ws = g.get("is_warpspec")
            ws_v = ws if type(ws) is bool else None
            return (dev, be, plat, cc_v, ws_v)

        agg: dict[tuple[str, str, str, int | None, bool | None], dict] = {}
        profile_wkeys: dict[tuple[str, str, str, int | None, bool | None], set[str]] = {}
        profile_trusted: dict[tuple[str, str, str, int | None, bool | None], bool] = {}

        def _slot(pk: tuple[str, str, str, int | None, bool | None]) -> dict:
            rec = agg.get(pk)
            if rec is None:
                rec = {
                    "device_name": pk[0],
                    "backend": pk[1],
                    "platform": pk[2],
                    "compute_cap": pk[3],
                    "is_warpspec": pk[4],
                    "workers": 0,
                    "active_leases": 0,
                    "dps_accepted": 0,
                }
                agg[pk] = rec
                profile_wkeys[pk] = set()
                profile_trusted[pk] = False
            return rec

        # Single pass over self.leases: count active leases, track most recent sanitized
        # lease gpu_info per worker (backwards-compat fallback), and bucket active leases.
        active_leases_total = 0
        lease_gpu_by_wkey: dict[str, tuple[float, dict]] = {}
        for ldoc in self.leases.values():
            if not isinstance(ldoc, dict):
                continue
            is_active = ldoc.get("status") == "active"
            if is_active:
                active_leases_total += 1
            wk = ldoc.get("worker_key")
            if not isinstance(wk, str):
                continue
            g_clean = _sanitize_gpu_info(ldoc.get("gpu_info"))
            if g_clean:
                raw_upd = ldoc.get("updated_at", 0.0)
                upd = 0.0
                if isinstance(raw_upd, (int, float)) and not isinstance(raw_upd, bool):
                    f_upd = float(raw_upd)
                    if math.isfinite(f_upd):
                        upd = f_upd
                prev = lease_gpu_by_wkey.get(wk)
                if prev is None or upd >= prev[0]:
                    lease_gpu_by_wkey[wk] = (upd, g_clean)
            if not is_active:
                continue
            wrec = self.workers.get(wk)
            if isinstance(wrec, dict) and wrec.get("banned", False):
                continue
            if not g_clean and isinstance(wrec, dict):
                g_clean = _sanitize_gpu_info(wrec.get("last_gpu_info"))
            pk = _profile_key(g_clean)
            _slot(pk)["active_leases"] += 1
            profile_wkeys[pk].add(wk)
            if bool(ldoc.get("trusted", False)) or (isinstance(wrec, dict) and bool(wrec.get("trusted", False))):
                profile_trusted[pk] = True

        # Credit verified DPs and worker counts across non-banned workers with dps_accepted > 0.
        # Active zero-DP workers are already accurately counted in profile_wkeys above.
        for wk, wrec in self.workers.items():
            if not isinstance(wk, str) or not isinstance(wrec, dict):
                continue
            if wrec.get("banned", False):
                continue
            raw_dps = wrec.get("dps_accepted", 0)
            dps_w = raw_dps if type(raw_dps) is int and raw_dps > 0 else 0
            if dps_w <= 0:
                continue
            g_clean = _sanitize_gpu_info(wrec.get("last_gpu_info"))
            if not g_clean:
                fb = lease_gpu_by_wkey.get(wk)
                g_clean = fb[1] if fb is not None else {}
            pk = _profile_key(g_clean)
            s = _slot(pk)
            s["dps_accepted"] += dps_w
            profile_wkeys[pk].add(wk)
            if bool(wrec.get("trusted", False)):
                profile_trusted[pk] = True

        verified_or_trusted: list[dict] = []
        untrusted_zero_dp: list[dict] = []
        for pk, rec in agg.items():
            rec["workers"] = len(profile_wkeys[pk])
            if rec["dps_accepted"] <= 0 and rec["active_leases"] <= 0:
                continue
            if rec["dps_accepted"] > 0 or profile_trusted[pk]:
                verified_or_trusted.append(rec)
            else:
                untrusted_zero_dp.append(rec)

        sort_key = lambda r: (
            -r["dps_accepted"],
            -r["active_leases"],
            -r["workers"],
            r["device_name"],
            r["backend"],
            r["platform"],
            r["compute_cap"] is None,
            -(r["compute_cap"] or 0),
            r["is_warpspec"] is None,
            not bool(r["is_warpspec"]),
        )
        verified_or_trusted.sort(key=sort_key)
        untrusted_zero_dp.sort(key=sort_key)
        rem_slots = max(0, max_profiles - len(verified_or_trusted))
        untrusted_budget = min(rem_slots, max_untrusted_zero_dp_profiles)
        combined = verified_or_trusted[:max_profiles] + untrusted_zero_dp[:untrusted_budget]
        return active_leases_total, combined

    def _status_cache_fingerprint(self) -> tuple:
        return (
            len(self.workers),
            len(self.leases),
            self.store.total_records,
            self.total_batches_accepted,
            self.total_steps_reported,
            self.total_audits_passed,
            self.total_audits_failed,
            self._status_version,
            self.store.solution is not None,
        )

    def get_status(self, bearer_token: str | None = None) -> dict:
        _, is_admin = self.check_bearer_auth(bearer_token)
        mono_now = time.monotonic()
        if not is_admin:
            cur_key = self._status_cache_fingerprint()
            with self._lb_cache_lock:
                snap = self._status_cache_snapshot
                if (
                    snap is not None
                    and self._status_cache_key == cur_key
                    and (mono_now - self._status_cache_monotonic) < self._lb_cache_ttl_sec
                ):
                    return {
                        **snap,
                        "campaign": dict(snap["campaign"]),
                        "hardware_summary": [dict(r) for r in snap["hardware_summary"]],
                    }
        now = time.time()
        with self._lock:
            if not is_admin:
                # Double-checked locking: reuse fresh snapshot populated by a concurrent caller
                mono_chk = time.monotonic()
                cur_key2 = self._status_cache_fingerprint()
                with self._lb_cache_lock:
                    snap2 = self._status_cache_snapshot
                    if (
                        snap2 is not None
                        and self._status_cache_key == cur_key2
                        and (mono_chk - self._status_cache_monotonic) < self._lb_cache_ttl_sec
                    ):
                        return {
                            **snap2,
                            "campaign": dict(snap2["campaign"]),
                            "hardware_summary": [dict(r) for r in snap2["hardware_summary"]],
                        }
            self._reap_expired_leases_unlocked(now, force=False)
            active_leases, hw_summary = self._build_hardware_summary_unlocked()
            banned_workers = sum(1 for w in self.workers.values() if isinstance(w, dict) and w.get("banned", False))
            reclaimed_seeds = sum(hi - lo for lo, hi in self.reclaimed_ranges)
            tot_dps, act_dps, act_steps = self.store.stats_snapshot()
            q_queued, q_active, q_replaced = self._async_audit_q.stats()
            status = {
                "campaign": self._campaign_descriptor(),
                "solved": self.store.solution is not None,
                "total_dps": tot_dps,
                "active_dps": act_dps,
                "verified_dp_steps": act_steps,
                "total_batches_accepted": self.total_batches_accepted,
                "total_steps_reported": self.total_steps_reported,
                "retention_pct": round(100.0 * float(act_steps) / float(act_dps * (1 << self.store.w)), 2) if act_dps > 0 else 0.0,
                "mean_dp_steps": round(float(act_steps) / float(act_dps), 1) if act_dps > 0 else 0.0,
                "active_leases": active_leases,
                "registered_workers": len(self.workers),
                "banned_workers": banned_workers,
                "next_seed": self.next_seed,
                "reclaimed_seeds": reclaimed_seeds,
                "audits_passed": self.total_audits_passed,
                "audits_failed": self.total_audits_failed,
                "audit_workers": self.audit_workers,
                "pending_async_audits": q_queued + q_active,
                "async_audits_queued": q_queued,
                "async_audits_active": q_active,
                "async_audits_replaced": q_replaced,
                "public_workers_enabled": self.allow_public_workers,
                "hardware_summary": hw_summary,
            }
            if not is_admin:
                snap_key = self._status_cache_fingerprint()
                with self._lb_cache_lock:
                    self._status_cache_snapshot = {
                        **status,
                        "campaign": dict(status["campaign"]),
                        "hardware_summary": [dict(r) for r in status["hardware_summary"]],
                    }
                    self._status_cache_key = snap_key
                    self._status_cache_monotonic = time.monotonic()
            if is_admin and self.store.solution is not None:
                status["solution_hex"] = hex(self.store.solution)
                status["solution_record"] = self.store.solution_record
            return status

    @staticmethod
    def _leaderboard_handle(worker_id: str) -> str:
        """Consolidate multi-GPU supervisor suffixes (`<handle>-gpu0`, `<handle>-gpu7`)
        into the contributor's base handle for public Top Contributors rankings while
        keeping per-GPU principals isolated internally for leases and spot-auditing."""
        m = re.match(r"^(.+)-gpu[0-9]+$", worker_id)
        return m.group(1) if m else worker_id

    @staticmethod
    def _slice_leaderboard_snapshot(snap: dict, lim: int) -> dict:
        return {
            **snap,
            "workers": [dict(r) for r in snap["workers"][:lim]],
            "teams": [dict(r) for r in snap["teams"][:lim]],
        }

    def get_leaderboard(self, limit: int = 50) -> dict:
        """Return public verified leaderboard (individual contributors + teams), live rolling
        verified step rate, and exact birthday collision probability. Never exposes secrets,
        client IPs, lease tokens, or `solution_hex`."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be an int >= 1")
        lim = min(200, limit)
        mono_now = time.monotonic()
        with self._lb_cache_lock:
            snap = self._lb_cache_snapshot
            if (
                snap is not None
                and (mono_now - self._lb_cache_monotonic) < self._lb_cache_ttl_sec
                and snap["solved"] == (self.store.solution is not None)
            ):
                return self._slice_leaderboard_snapshot(snap, lim)

        with self._lock:
            # Double-checked locking: reuse snapshot if another thread just refreshed while waiting on self._lock
            mono_chk = time.monotonic()
            with self._lb_cache_lock:
                snap2 = self._lb_cache_snapshot
                if (
                    snap2 is not None
                    and (mono_chk - self._lb_cache_monotonic) < self._lb_cache_ttl_sec
                    and snap2["solved"] == (self.store.solution is not None)
                ):
                    return self._slice_leaderboard_snapshot(snap2, lim)

            now = time.time()
            self._reap_expired_leases_unlocked(now, force=False)
            self._prune_rolling_buckets_unlocked(now)

            w = self.store.w
            dp_weight = 1 << w
            _, total_verified_dps, est_steps = self.store.stats_snapshot()

            parked_snap = self.remote_locker._parked_lease_ids if self.remote_locker is not None else {}
            active_leases = 0
            parked_checkpoints = self.remote_locker._parked_slot_count if self.remote_locker is not None else 0
            active_wkeys: set[str] = set()
            active_lease_teams: dict[str, set[str]] = {}
            for lid_doc, l_doc in self.leases.items():
                if l_doc.get("status") != "active":
                    continue
                if lid_doc in parked_snap:
                    continue
                upd_l = float(l_doc.get("updated_at") or 0.0)
                if (now - upd_l) > ROLLING_RATE_WINDOW_SEC:
                    continue
                active_leases += 1
                wk = l_doc.get("worker_key")
                if isinstance(wk, str):
                    active_wkeys.add(wk)
                    lt = l_doc.get("team")
                    if isinstance(lt, str) and lt:
                        active_lease_teams.setdefault(wk, set()).add(lt)

            probation_wkeys: set[str] = set()
            probation_all_dps = 0
            probation_all_steps = 0
            probation_team_dps: dict[str, int] = {}
            probation_team_steps: dict[str, int] = {}
            for wk_p, wv_p in self.workers.items():
                if wv_p.get("banned", False):
                    continue
                if self._is_worker_probationary_unlocked(wv_p):
                    probation_wkeys.add(wk_p)
                    pd_n = int(wv_p.get("dps_accepted", 0))
                    ps_n = self._safe_nonneg_int(wv_p.get("dp_steps_accepted"), pd_n * dp_weight)
                    probation_all_dps += pd_n
                    probation_all_steps += ps_n
                    tdps_p = wv_p.get("team_dps") if isinstance(wv_p.get("team_dps"), dict) else {}
                    tsteps_p = wv_p.get("team_dp_steps") if isinstance(wv_p.get("team_dp_steps"), dict) else {}
                    for t_name, t_cnt in tdps_p.items():
                        tc = int(t_cnt)
                        if tc > 0:
                            probation_team_dps[t_name] = probation_team_dps.get(t_name, 0) + tc
                            probation_team_steps[t_name] = probation_team_steps.get(t_name, 0) + self._safe_nonneg_int(
                                tsteps_p.get(t_name), tc * dp_weight
                            )

            # Exclude unverified probationary untrusted workers from global headline KPIs!
            total_verified_dps = max(0, total_verified_dps - probation_all_dps)
            est_steps = max(0, est_steps - probation_all_steps)
            expected_pct = (100.0 * float(est_steps)) / EXPECTED_NEG_MAP_STEPS
            median_pct = (100.0 * float(est_steps)) / MEDIAN_NEG_MAP_STEPS
            # Exact negation-map birthday CDF over verified archived dp.steps: P(collision <= S) = 1 - exp(-S^2 / n)
            ratio_sq = (float(est_steps) ** 2) / float(ECCP131_N)
            coll_prob = 1.0 if ratio_sq >= 700.0 else max(0.0, min(1.0, -math.expm1(-ratio_sq)))

            recent_dps = 0
            recent_verified_steps = 0
            for slot in self._recent_dp_buckets.values():
                u_map_s = slot.get("u") or {}
                us_map_s = slot.get("us") or {}
                prob_cnt_s = sum(int(v) for kw, v in u_map_s.items() if kw in probation_wkeys)
                prob_st_s = sum(int(v) for kw, v in us_map_s.items() if kw in probation_wkeys)
                slot_dps = int(slot["t"]) + int(slot.get("uo", 0)) + sum(int(v) for v in u_map_s.values())
                recent_dps += max(0, slot_dps - prob_cnt_s)
                recent_verified_steps += max(0, int(slot.get("st", 0)) - prob_st_s)
            elapsed_win = max(60.0, min(ROLLING_RATE_WINDOW_SEC, max(0.0, now - self.started_at)))
            rolling_raw_sps = (float(recent_dps) * float(dp_weight)) / elapsed_win
            rolling_verified_sps = float(recent_verified_steps) / elapsed_win
            rolling_equiv_sps = rolling_verified_sps * math.sqrt(2.0)
            # Unpoisonable retention metric derived purely from verified DP lengths (mean_dp_steps / 2^w).
            retention_pct = round(100.0 * float(est_steps) / float(total_verified_dps * dp_weight), 2) if total_verified_dps > 0 else 0.0
            rolling_retention_pct = round(100.0 * rolling_verified_sps / rolling_raw_sps, 2) if rolling_raw_sps > 0 else 0.0

            denom_steps = max(1, est_steps)
            grouped_workers: dict[tuple[bool, str], dict] = {}
            team_members: dict[str, set[tuple[bool, str]]] = {}
            team_active_members: dict[str, set[tuple[bool, str]]] = {}
            active_workers_cnt = 0
            for wk, wv in self.workers.items():
                if wv.get("banned", False) or wk in probation_wkeys:
                    continue
                is_trusted = bool(wv.get("trusted", False))
                dps_n = int(wv.get("dps_accepted", 0))
                tdps = wv.get("team_dps") if isinstance(wv.get("team_dps"), dict) else {}
                row_steps = self._safe_nonneg_int(wv.get("dp_steps_accepted"), dps_n * dp_weight)
                last_seen = float(wv.get("last_seen", 0.0))
                is_act = (wk in active_wkeys) or ((now - last_seen) <= ROLLING_RATE_WINDOW_SEC and dps_n > 0)
                if is_act:
                    active_workers_cnt += 1
                raw_wid = str(wv.get("worker_id", ""))
                base_handle = self._leaderboard_handle(raw_wid)
                member_id = (is_trusted, base_handle)
                cur_team = wv.get("team")
                w_lease_teams = active_lease_teams.get(wk, ())
                for t_name, t_cnt in tdps.items():
                    if int(t_cnt) > 0:
                        team_members.setdefault(t_name, set()).add(member_id)
                        if (t_name in w_lease_teams) or (is_act and cur_team == t_name):
                            team_active_members.setdefault(t_name, set()).add(member_id)
                if dps_n > 0:
                    team_rank = (cur_team is not None, is_act, last_seen, row_steps, wk)
                    grp = grouped_workers.get(member_id)
                    if grp is None:
                        grouped_workers[member_id] = {
                            "handle": base_handle,
                            "trusted": is_trusted,
                            "team": cur_team,
                            "team_rank": team_rank,
                            "dps_accepted": dps_n,
                            "estimated_steps": row_steps,
                            "active": is_act,
                            "last_seen": last_seen,
                            "gpus": 1,
                            "active_gpus": 1 if is_act else 0,
                        }
                    else:
                        grp["dps_accepted"] += dps_n
                        grp["estimated_steps"] += row_steps
                        grp["active"] = grp["active"] or is_act
                        grp["gpus"] += 1
                        if is_act:
                            grp["active_gpus"] += 1
                        if last_seen > grp["last_seen"]:
                            grp["last_seen"] = last_seen
                        if team_rank > grp["team_rank"]:
                            grp["team_rank"] = team_rank
                            grp["team"] = cur_team

            eligible_workers = sorted(
                grouped_workers.values(),
                key=lambda g: (-g["estimated_steps"], -g["dps_accepted"], g["handle"], not g["trusted"]),
            )
            workers_top = []
            for rank, grp in enumerate(eligible_workers[:200], start=1):
                share = min(100.0, max(0.0, 100.0 * float(grp["estimated_steps"]) / float(denom_steps)))
                workers_top.append({
                    "rank": rank,
                    "handle": grp["handle"],
                    "team": grp["team"],
                    "trusted": grp["trusted"],
                    "dps_accepted": grp["dps_accepted"],
                    "estimated_steps": grp["estimated_steps"],
                    "share_pct": round(share, 3),
                    "active": grp["active"],
                    "gpus": grp["gpus"],
                    "active_gpus": grp["active_gpus"],
                    "last_seen_unix": grp["last_seen"],
                })

            eligible_teams: list[tuple[int, int, str, dict]] = []
            for t_name, tv in self.teams.items():
                dps_adj = int(tv.get("dps_accepted", 0)) - probation_team_dps.get(t_name, 0)
                if dps_adj <= 0:
                    continue
                st_raw = self._safe_nonneg_int(tv.get("dp_steps_accepted"), int(tv.get("dps_accepted", 0)) * dp_weight)
                st_adj = max(0, st_raw - probation_team_steps.get(t_name, 0))
                eligible_teams.append((st_adj, dps_adj, t_name, tv))
            eligible_teams.sort(key=lambda item: (-item[0], -item[1], item[2]))
            active_teams_cnt = sum(
                1 for _, _, t_name, _ in eligible_teams if bool(team_active_members.get(t_name))
            )
            teams_top = []
            for rank, (row_steps, dps_n, t_name, tv) in enumerate(eligible_teams[:200], start=1):
                share = min(100.0, max(0.0, 100.0 * float(row_steps) / float(denom_steps)))
                teams_top.append({
                    "rank": rank,
                    "team": t_name,
                    "dps_accepted": dps_n,
                    "estimated_steps": row_steps,
                    "share_pct": round(share, 3),
                    "member_count": len(team_members.get(t_name, ())),
                    "active_members": len(team_active_members.get(t_name, ())),
                    "last_seen_unix": float(tv.get("last_seen", 0.0)),
                })

            full_snap = {
                "generated_at_unix": now,
                "campaign_started_unix": self.started_at,
                "solved": self.store.solution is not None,
                "w": w,
                "total_verified_dps": total_verified_dps,
                "estimated_unique_steps": est_steps,
                "verified_dp_steps": est_steps,
                "expected_steps": EXPECTED_NEG_MAP_STEPS,
                "median_steps": MEDIAN_NEG_MAP_STEPS,
                "expected_progress_pct": expected_pct,
                "median_progress_pct": median_pct,
                "collision_probability": coll_prob,
                "rolling_raw_steps_per_sec": rolling_raw_sps,
                "rolling_verified_steps_per_sec": rolling_verified_sps,
                "rolling_equiv_steps_per_sec": rolling_equiv_sps,
                "retention_pct": retention_pct,
                "rolling_retention_pct": rolling_retention_pct,
                "rolling_window_sec": elapsed_win,
                "active_leases": active_leases,
                "parked_checkpoints": parked_checkpoints,
                "active_workers": active_workers_cnt,
                "total_contributors": len(eligible_workers),
                "active_teams": active_teams_cnt,
                "total_teams": len(eligible_teams),
                "audits_passed": self.total_audits_passed,
                "audits_failed": self.total_audits_failed,
                "public_workers_enabled": self.allow_public_workers,
                "workers": workers_top,
                "teams": teams_top,
            }
            with self._lb_cache_lock:
                self._lb_cache_snapshot = full_snap
                self._lb_cache_monotonic = time.monotonic()

            return self._slice_leaderboard_snapshot(full_snap, lim)


class CoordinatorHTTPServer(ThreadingHTTPServer):
    # Non-daemon tracked threads ensure server_close() joins all in-flight handlers before store.close()
    daemon_threads = False
    allow_reuse_address = True
    request_queue_size = 1024

    def __init__(
        self,
        server_address: tuple[str, int],
        coord: CoordinatorState,
        max_concurrent_requests: int = 256,
        socket_timeout_sec: float = 15.0,
        trust_proxy_headers: bool = False,
        cors_origin: str | None = None,
        dashboard_html_path: str | Path | None = DEFAULT_DASHBOARD_HTML,
    ):
        if type(max_concurrent_requests) is not int or max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be an int >= 1")
        if isinstance(socket_timeout_sec, bool) or not isinstance(socket_timeout_sec, (int, float)) or not math.isfinite(socket_timeout_sec) or socket_timeout_sec <= 0:
            raise ValueError("socket_timeout_sec must be finite and > 0")
        norm_cors: str | None = None
        if cors_origin is not None:
            if not isinstance(cors_origin, str):
                raise ValueError("cors_origin must be None or a string")
            c = cors_origin.strip()
            if c:
                if c != "*":
                    if not all(0x21 <= ord(ch) <= 0x7E for ch in c):
                        raise ValueError("cors_origin must be '*' or a strict RFC 6454 http(s):// origin")
                    parsed_c = urllib.parse.urlsplit(c)
                    try:
                        port_c = parsed_c.port
                    except ValueError as exc:
                        raise ValueError("cors_origin has an invalid port") from exc
                    if (
                        parsed_c.scheme not in ("http", "https")
                        or not parsed_c.hostname
                        or parsed_c.netloc.endswith(":")
                        or (port_c is not None and not (1 <= port_c <= 65535))
                        or parsed_c.path != ""
                        or parsed_c.query != ""
                        or parsed_c.fragment != ""
                        or parsed_c.username is not None
                        or parsed_c.password is not None
                        or "," in parsed_c.netloc
                        or "\\" in parsed_c.netloc
                        or urllib.parse.urlunsplit((parsed_c.scheme, parsed_c.netloc, "", "", "")) != c
                    ):
                        raise ValueError("cors_origin must be '*' or a strict RFC 6454 http(s):// origin")
                norm_cors = c
        dash_bytes: bytes | None = None
        static_pages: dict[str, bytes] = {}
        if dashboard_html_path is not None:
            dp = Path(dashboard_html_path)
            try:
                if dp.is_file() and not dp.is_symlink() and dp.stat().st_size <= 1_048_576:
                    dash_bytes = dp.read_bytes()
                    static_pages["/"] = dash_bytes
                    static_pages["/index.html"] = dash_bytes
            except OSError:
                dash_bytes = None
            if dash_bytes is not None:
                for slug, fname in (
                    ("math", "math.html"),
                    ("gpu", "gpu.html"),
                    ("blog", "blog.html"),
                    ("about", "about.html"),
                    ("privacy", "privacy.html"),
                ):
                    sp = dp.parent / fname
                    try:
                        if sp.is_file() and not sp.is_symlink() and sp.stat().st_size <= 1_048_576:
                            page_bytes = sp.read_bytes()
                            static_pages[f"/{slug}"] = page_bytes
                            static_pages[f"/{slug}/"] = page_bytes
                            static_pages[f"/{fname}"] = page_bytes
                    except OSError:
                        pass
                blog_dir = dp.parent / "blog"
                try:
                    blog_entries = (
                        sorted(blog_dir.glob("*.html"))
                        if blog_dir.is_dir() and not blog_dir.is_symlink()
                        else []
                    )
                except OSError:
                    blog_entries = []
                loaded_posts = 0
                for bp in blog_entries:
                    if loaded_posts >= 256:
                        break
                    stem = bp.stem
                    if not (
                        stem
                        and len(stem) <= 128
                        and stem.isascii()
                        and all(ch.isalnum() or ch in ("-", "_") for ch in stem)
                    ):
                        continue
                    try:
                        if bp.is_file() and not bp.is_symlink() and bp.stat().st_size <= 1_048_576:
                            post_bytes = bp.read_bytes()
                            static_pages[f"/blog/{stem}"] = post_bytes
                            static_pages[f"/blog/{stem}/"] = post_bytes
                            static_pages[f"/blog/{bp.name}"] = post_bytes
                            loaded_posts += 1
                    except OSError:
                        continue
        if ":" in str(server_address[0]):
            self.address_family = socket.AF_INET6
        self.coord = coord
        self.req_sem = threading.BoundedSemaphore(max_concurrent_requests)
        # Reserve half of concurrent handler threads for Bearer-authenticated fleet/admin requests
        pub_cap = max(1, max_concurrent_requests // 2)
        self.public_req_sem = threading.BoundedSemaphore(pub_cap)
        self.socket_timeout_sec = float(socket_timeout_sec)
        self.trust_proxy_headers = bool(trust_proxy_headers)
        self.cors_origin = norm_cors
        self.dashboard_html_bytes = dash_bytes
        self.static_html_pages = static_pages
        super().__init__(server_address, _CoordinatorRequestHandler)

    def process_request(self, request, client_address) -> None:
        # Acquire concurrency permit BEFORE spawning an OS thread to block Slowloris thread/FD exhaustion
        if not self.req_sem.acquire(blocking=False):
            try:
                request.settimeout(0.1)
                body = b'{"error":"Server busy"}'
                resp = (
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json; charset=utf-8\r\n"
                    b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
                    b"Connection: close\r\n\r\n" + body
                )
                request.sendall(resp)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.req_sem.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.req_sem.release()


class _CoordinatorRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def setup(self) -> None:
        self._req_deadline = time.monotonic() + self.server.socket_timeout_sec
        self.request.settimeout(self.server.socket_timeout_sec)
        super().setup()

    def _extract_bearer(self) -> str | None:
        hdr = self.headers.get("Authorization", "")
        if hdr.startswith("Bearer "):
            return hdr[7:].strip()
        return None

    def _extract_client_ip(self) -> str:
        raw_peer = str(self.client_address[0]) if self.client_address else "unknown"
        cand = raw_peer
        if self.server.trust_proxy_headers and raw_peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            # Inspect ALL header lines (get_all) so multi-line X-Forwarded-For / X-Real-IP
            # headers appended by HAProxy/Go/Varnish cannot be spoofed by client-prepended lines!
            xff_all = self.headers.get_all("X-Forwarded-For") or []
            if xff_all:
                parts = [p.strip() for hdr in xff_all for p in hdr.split(",") if p.strip()]
                if parts:
                    cand = parts[-1]
            else:
                xri_all = [h.strip() for h in (self.headers.get_all("X-Real-IP") or []) if h.strip()]
                if xri_all:
                    cand = xri_all[-1]
        try:
            ip_obj = ipaddress.ip_address(cand)
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                ip_obj = ip_obj.ipv4_mapped
            if isinstance(ip_obj, ipaddress.IPv6Address) and not ip_obj.is_loopback:
                return str(ipaddress.IPv6Network((ip_obj, 64), strict=False))
            return str(ip_obj)
        except ValueError:
            return raw_peer

    def _acquire_public_slot_if_untrusted(self) -> tuple[bool, bool]:
        trusted, _ = self.server.coord.check_bearer_auth(self._extract_bearer())
        if trusted:
            return True, False
        if not self.server.public_req_sem.acquire(blocking=False):
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Public request pool busy; retry later"})
            return False, False
        return True, True

    def _send_json(
        self,
        code: int,
        payload: dict,
        *,
        allow_cors: bool = False,
        cache_control: str = "no-store",
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", cache_control)
            if allow_cors and self.server.cors_origin:
                self.send_header("Access-Control-Allow-Origin", self.server.cors_origin)
                if self.server.cors_origin != "*":
                    self.send_header("Vary", "Origin")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        self.close_connection = True

    def _send_html(self, code: int, body: bytes) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Cache-Control", "no-cache")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; "
                "frame-ancestors 'none'",
            )
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        self.close_connection = True

    def _read_bounded_body(self, max_bytes: int) -> bytes | None:
        if self.headers.get("Transfer-Encoding") is not None:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Transfer-Encoding not supported; set Content-Length"})
            return None
        cl_all = self.headers.get_all("Content-Length") or []
        if not cl_all:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Missing Content-Length"})
            return None
        if len(cl_all) > 1 or "," in cl_all[0]:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Multiple Content-Length headers not permitted"})
            return None
        cl_s = cl_all[0].strip()
        if not (cl_s and cl_s.isascii() and cl_s.isdigit()):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return None
        cl = int(cl_s)
        if cl > max_bytes:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"Payload exceeds {max_bytes} B limit"})
            return None

        # Enforce total wall-clock request deadline across all body chunks (prevents 1B/14s Slowloris)
        chunks: list[bytes] = []
        rem = cl
        while rem > 0:
            time_left = self._req_deadline - time.monotonic()
            if time_left <= 0:
                self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "Request body read timed out"})
                return None
            self.request.settimeout(time_left)
            read_fn = getattr(self.rfile, "read1", self.rfile.read)
            try:
                part = read_fn(min(rem, 65536))
            except (socket.timeout, TimeoutError):
                self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "Request body read timed out"})
                return None
            if not part:
                break
            chunks.append(part)
            rem -= len(part)
        data = b"".join(chunks)
        if len(data) != cl:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Truncated request body"})
            return None
        return data

    def _read_json_body(self, max_bytes: int = 65536) -> dict | None:
        raw = self._read_bounded_body(max_bytes)
        if raw is None:
            return None
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid UTF-8 JSON body"})
            return None
        if not isinstance(obj, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return None
        return obj

    def do_OPTIONS(self) -> None:
        allowed, held_pub = self._acquire_public_slot_if_untrusted()
        if not allowed:
            return
        try:
            parsed = urllib.parse.urlsplit(self.path)
            if self.server.cors_origin and parsed.path in ("/api/v1/status", "/api/v1/leaderboard"):
                try:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("Access-Control-Allow-Origin", self.server.cors_origin)
                    self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                    self.send_header("Access-Control-Max-Age", "600")
                    if self.server.cors_origin != "*":
                        self.send_header("Vary", "Origin")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                self.close_connection = True
            else:
                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "Method not allowed"})
        finally:
            if held_pub:
                self.server.public_req_sem.release()

    def do_GET(self) -> None:
        allowed, held_pub = self._acquire_public_slot_if_untrusted()
        if not allowed:
            return
        try:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/api/v1/status":
                bearer = self._extract_bearer()
                st = self.server.coord.get_status(bearer_token=bearer)
                # Never emit CORS headers on authenticated status responses (defense-in-depth for solution_hex)
                self._send_json(HTTPStatus.OK, st, allow_cors=(bearer is None and "solution_hex" not in st))
            elif parsed.path == "/api/v1/leaderboard":
                qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                lim = 50
                if "limit" in qs:
                    if len(qs["limit"]) != 1:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Duplicate limit parameter"})
                        return
                    raw_lim = qs["limit"][0].strip()
                    if not (raw_lim and len(raw_lim) <= 9 and raw_lim.isascii() and raw_lim.isdigit()):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid limit parameter"})
                        return
                    lim = int(raw_lim)
                    if lim < 1:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "limit must be >= 1"})
                        return
                lb = self.server.coord.get_leaderboard(limit=lim)
                self._send_json(HTTPStatus.OK, lb, allow_cors=True, cache_control="public, max-age=5")
            elif parsed.path.startswith("/api/v1/slot-checkpoint/"):
                bearer = self._extract_bearer()
                if not self.server.coord.is_trusted_worker_token(bearer):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Valid worker auth_token required"})
                    return
                ckpt_id = parsed.path[len("/api/v1/slot-checkpoint/"):]
                req_wid = self.headers.get("X-Worker-Id", "").strip() or None
                locker = self.server.coord.remote_locker
                if locker is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Remote checkpoint locker unavailable"})
                    return
                entry, fh = locker.open_bundle(ckpt_id, worker_id=req_wid)
                dl_deadline = time.monotonic() + max(self.server.socket_timeout_sec, 120.0)
                try:
                    self.request.settimeout(max(self.server.socket_timeout_sec, 120.0))
                    st_sz = int(os.fstat(fh.fileno()).st_size)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(st_sz))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("X-Ckpt-Id", str(entry["ckpt_id"]))
                    self.send_header("X-Bucket", str(entry["bucket"]))
                    self.send_header("X-Slot-Sha256", str(entry["slot_ckpt_sha256"]))
                    self.send_header("X-Meta-Len", str(entry["meta_len"]))
                    self.send_header("X-Worker-Id", str(entry["worker_id"]))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        time_left = dl_deadline - time.monotonic()
                        if time_left <= 0:
                            break
                        self.request.settimeout(time_left)
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    fh.close()
                self.close_connection = True
            elif parsed.path in self.server.static_html_pages:
                self._send_html(HTTPStatus.OK, self.server.static_html_pages[parsed.path])
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except SlotConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except ServerBusyError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except Exception:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
        finally:
            if held_pub:
                self.server.public_req_sem.release()

    def do_PUT(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if not parsed.path.startswith("/api/v1/slot-checkpoint/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
            return
        bearer = self._extract_bearer()
        coord: CoordinatorState = self.server.coord
        if not coord.is_trusted_worker_token(bearer):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Valid worker auth_token required"})
            return
        locker = coord.remote_locker
        if locker is None:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Remote checkpoint locker unavailable"})
            return
        try:
            ckpt_id = parsed.path[len("/api/v1/slot-checkpoint/"):]
            bucket = self.headers.get("X-Bucket", "").strip()
            worker_id = self.headers.get("X-Worker-Id", "").strip()
            slot_sha = self.headers.get("X-Slot-Sha256", "").strip()
            park_flag = self.headers.get("X-Park", "0").strip() in ("1", "true", "yes")
            raw_gen_hdr = self.headers.get("X-Slot-Gen", "").strip()
            client_gen: int | None = None
            if raw_gen_hdr:
                if not (len(raw_gen_hdr) <= 18 and raw_gen_hdr.isascii() and raw_gen_hdr.isdigit()):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid X-Slot-Gen header"})
                    return
                client_gen = int(raw_gen_hdr)
            if self.headers.get("Transfer-Encoding") is not None:
                self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Transfer-Encoding not supported; set Content-Length"})
                return
            cl_all = self.headers.get_all("Content-Length") or []
            if not cl_all:
                self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Missing Content-Length"})
                return
            if len(cl_all) > 1 or "," in cl_all[0]:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Multiple Content-Length headers not permitted"})
                return
            cl_s = cl_all[0].strip()
            if not (cl_s and cl_s.isascii() and cl_s.isdigit()):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            cl = int(cl_s)
            max_bundle = _REMOTE_CKPT_HDR_STRUCT.size + locker.max_meta_bytes + locker.max_ckpt_bytes
            if cl > max_bundle:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"Payload exceeds {max_bundle} B limit"})
                return
            expected_gen = locker.precheck_put(
                ckpt_id, bucket, worker_id, slot_sha, cl, client_gen=client_gen
            )
            upload_timeout = max(self.server.socket_timeout_sec, 120.0)
            deadline = time.monotonic() + upload_timeout
            read_fn = getattr(self.rfile, "read1", self.rfile.read)

            def _read_chunk(n: int) -> bytes:
                time_left = deadline - time.monotonic()
                if time_left <= 0:
                    raise TimeoutError("Slot-checkpoint upload timed out")
                self.request.settimeout(time_left)
                return read_fn(n)

            try:
                saved = locker.save_bundle_from_stream(
                    ckpt_id=ckpt_id,
                    bucket=bucket,
                    worker_id=worker_id,
                    expected_sha256=slot_sha,
                    content_length=cl,
                    park=park_flag,
                    read_chunk_fn=_read_chunk,
                    deadline_mono=deadline,
                    expected_gen=expected_gen,
                )
            finally:
                try:
                    self.request.settimeout(max(self.server.socket_timeout_sec, 15.0))
                except OSError:
                    pass
            self._send_json(HTTPStatus.OK, saved)
        except TimeoutError as exc:
            self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": str(exc)})
        except PermissionError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except ServerBusyError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except SlotConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})

    def do_POST(self) -> None:
        allowed, held_pub = self._acquire_public_slot_if_untrusted()
        if not allowed:
            return
        try:
            parsed = urllib.parse.urlsplit(self.path)
            coord: CoordinatorState = self.server.coord
            bearer = self._extract_bearer()
            client_ip = self._extract_client_ip()

            if parsed.path == "/api/v1/lease":
                doc = self._read_json_body(max_bytes=16384)
                if doc is None:
                    return
                res = coord.acquire_lease(
                    worker_id=doc.get("worker_id", ""),
                    requested_seeds=doc.get("requested_seeds"),
                    bearer_token=bearer,
                    gpu_info=doc.get("gpu_info"),
                    client_ip=client_ip,
                    team=doc.get("team"),
                    walk_config_magic=doc.get("walk_config_magic"),
                )
                self._send_json(HTTPStatus.OK, res)
            elif parsed.path == "/api/v1/heartbeat":
                doc = self._read_json_body(max_bytes=16384)
                if doc is None:
                    return
                hb_kwargs: dict = {
                    "lease_id": doc.get("lease_id", ""),
                    "lease_token": doc.get("lease_token", ""),
                    "seed_cursor": doc.get("seed_cursor"),
                    "steps_delta": doc.get("steps_delta", 0),
                }
                if "team" in doc:
                    hb_kwargs["team"] = doc.get("team")
                res = coord.heartbeat_lease(**hb_kwargs)
                self._send_json(HTTPStatus.OK, res)
            elif parsed.path == "/api/v1/release":
                doc = self._read_json_body(max_bytes=16384)
                if doc is None:
                    return
                res = coord.release_lease(
                    lease_id=doc.get("lease_id", ""),
                    lease_token=doc.get("lease_token", ""),
                    seed_cursor=doc.get("seed_cursor"),
                )
                self._send_json(HTTPStatus.OK, res)
            elif parsed.path == "/api/v1/submit_dpbin":
                lease_id = self.headers.get("X-Lease-Id", "").strip()
                lease_token = self.headers.get("X-Lease-Token", "").strip()
                try:
                    batch_seq = int(self.headers.get("X-Batch-Seq", "").strip())
                    cur_hdr = self.headers.get("X-Seed-Cursor")
                    seed_cursor = int(cur_hdr.strip()) if cur_hdr is not None and cur_hdr.strip() else None
                    steps_hdr = self.headers.get("X-Steps-Delta", "0").strip()
                    steps_delta = int(steps_hdr) if steps_hdr else 0
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid integer in X-Batch-Seq/Cursor/Steps headers"})
                    return
                # Authenticate lease capability BEFORE reading up to 213 KB of body bytes
                coord.precheck_submit_headers(lease_id, lease_token, batch_seq)
                max_dp_bytes = coord.max_batch_dps * _DPBIN_REC_STRUCT.size
                raw_dpbin = self._read_bounded_body(max_bytes=max_dp_bytes)
                if raw_dpbin is None:
                    return
                res = coord.submit_dpbin(
                    lease_id=lease_id,
                    lease_token=lease_token,
                    batch_seq=batch_seq,
                    raw_dpbin=raw_dpbin,
                    seed_cursor=seed_cursor,
                    steps_delta=steps_delta,
                )
                self._send_json(HTTPStatus.OK, res)
            elif parsed.path == "/api/v1/slot-checkpoint/checkout":
                if not coord.is_trusted_worker_token(bearer):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Valid worker auth_token required"})
                    return
                doc = self._read_json_body(max_bytes=4096)
                if doc is None:
                    return
                locker = coord.remote_locker
                if locker is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Remote checkpoint locker unavailable"})
                    return
                found = locker.checkout(doc.get("bucket"), doc.get("worker_id"))
                self._send_json(HTTPStatus.OK, {"ckpt": found})
            elif parsed.path == "/api/v1/slot-checkpoint/park":
                if not coord.is_trusted_worker_token(bearer):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Valid worker auth_token required"})
                    return
                doc = self._read_json_body(max_bytes=4096)
                if doc is None:
                    return
                locker = coord.remote_locker
                if locker is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Remote checkpoint locker unavailable"})
                    return
                res = locker.park(
                    ckpt_id=doc.get("ckpt_id") if doc.get("ckpt_id") is not None else None,
                    worker_id=doc.get("worker_id") if doc.get("worker_id") is not None else None,
                )
                self._send_json(HTTPStatus.OK, res)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
        except PermissionError as exc:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except BatchValidationError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc), "code": exc.code, "bad_index": exc.bad_index})
        except ServerBusyError as exc:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        except SlotConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except ValueError as exc:
            if parsed.path.startswith("/api/v1/slot-checkpoint/"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            else:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except Exception:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Internal server error"})
        finally:
            if held_pub:
                self.server.public_req_sem.release()


class CoordinatorHTTPError(RuntimeError):
    """HTTP error response returned by CoordinatorHTTPServer."""

    def __init__(self, status_code: int, method: str, path: str, body: str):
        super().__init__(f"HTTP {status_code} on {method} {path}: {body}")
        self.status_code = status_code
        self.method = method
        self.path = path
        self.body = body


def _is_coordinator_json_error(body: str) -> bool:
    """Return True only when an HTTP error response body is a structured JSON error
    emitted by CoordinatorHTTPServer (protecting against proxy/WAF/CDN HTML 403/404 pages)."""
    if not isinstance(body, str) or not body.strip():
        return False
    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        return False
    return isinstance(obj, dict) and isinstance(obj.get("error"), str)


def _is_transient_worker_error(exc: BaseException) -> bool:
    """Return True for transient network/upstream errors that a GUI/daemon supervisor
    should retry with backoff rather than treating as a permanent fatal failure."""
    if isinstance(exc, ssl.SSLError):
        return False
    if isinstance(exc, CoordinatorHTTPError):
        return (
            exc.status_code in (408, 429)
            or exc.status_code >= 500
            or (exc.status_code in (403, 404, 409) and not _is_coordinator_json_error(exc.body))
        )
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, ssl.SSLError)
    return isinstance(exc, (TimeoutError, ConnectionError, socket.timeout, socket.gaierror, http.client.HTTPException))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all 3xx HTTP redirects on coordinator RPC endpoints so Authorization
    Bearer tokens and X-Lease-Token capabilities are never forwarded or downgraded."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Refusing HTTP redirect ({code}) on coordinator RPC endpoint",
            headers,
            fp,
        )


def _build_ssl_context() -> ssl.SSLContext:
    """Build a TLS context loading any bundled Mozilla CA store (certs/cacert.pem)."""
    ca_bundle = solver_mod.ROOT_DIR / "certs" / "cacert.pem"
    if not os.environ.get("SSL_CERT_FILE") and not os.environ.get("SSL_CERT_DIR") and ca_bundle.is_file():
        try:
            ctx = ssl.create_default_context()
        except (ssl.SSLError, OSError):
            return ssl.create_default_context(cafile=str(ca_bundle))
        else:
            ctx.load_verify_locations(cafile=str(ca_bundle))
            return ctx
    return ssl.create_default_context()


def _build_https_opener() -> urllib.request.OpenerDirector:
    """Build a redirect-blocking URL opener that also loads any bundled Mozilla CA
    certificate store (certs/cacert.pem inside PyInstaller releases) unless the user
    explicitly configured SSL_CERT_FILE or SSL_CERT_DIR."""
    handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
    ca_bundle = solver_mod.ROOT_DIR / "certs" / "cacert.pem"
    if not os.environ.get("SSL_CERT_FILE") and not os.environ.get("SSL_CERT_DIR") and ca_bundle.is_file():
        handlers.append(urllib.request.HTTPSHandler(context=_build_ssl_context()))
    return urllib.request.build_opener(*handlers)


class CoordinatorClient:
    """Zero-dependency HTTP/1.1 client for talking to a remote or local CoordinatorHTTPServer."""

    def __init__(
        self,
        base_url: str,
        auth_token: str | None = None,
        timeout_sec: float = 15.0,
        transport=None,
        allow_insecure_http: bool = False,
    ):
        parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
        if (parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname or
                parsed.query or parsed.fragment or parsed.username or parsed.password):
            raise ValueError(f"Invalid coordinator URL: {base_url!r}")
        host_lower = (parsed.hostname or "").lower()
        is_loopback = host_lower in ("127.0.0.1", "localhost", "::1")
        if parsed.scheme == "http" and not is_loopback and not allow_insecure_http:
            raise ValueError(
                f"Refusing plaintext http:// coordinator connection to non-loopback host "
                f"{parsed.hostname!r} (exposes Bearer auth_token or lease capability tokens); "
                f"use https:// (TLS reverse proxy) or pass allow_insecure_http=True"
            )
        self.base_url = base_url.rstrip("/")
        self.auth_token = auth_token
        self.timeout_sec = float(timeout_sec)
        self.transport = transport
        self.allow_insecure_http = bool(allow_insecure_http)
        self._opener = _build_https_opener()
        self._upload_sock_lock = threading.Lock()
        self._active_upload_sock = None

    def cancel_active_upload(self) -> None:
        """Immediately unblock any in-flight blocking SSL_write/send during SIGTERM shutdown."""
        with self._upload_sock_lock:
            sock = self._active_upload_sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {"User-Agent": "eccp131-worker/1.0"}
        if self.auth_token:
            hdrs["Authorization"] = f"Bearer {self.auth_token}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_json(self, method: str, path: str, body: bytes | None = None,
                      headers: dict[str, str] | None = None,
                      timeout_sec: float | None = None) -> dict:
        full_headers = self._headers(headers)
        eff_to = float(timeout_sec) if timeout_sec is not None else self.timeout_sec
        if self.transport is not None:
            status_code, raw_resp = self.transport(method, path, body, full_headers, eff_to)
            text_resp = raw_resp.decode("utf-8", errors="replace")
            if status_code >= 300:
                raise CoordinatorHTTPError(status_code, method, path, text_resp)
            return json.loads(text_resp)
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers=full_headers,
            method=method,
        )
        try:
            with self._opener.open(req, timeout=eff_to) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            raise CoordinatorHTTPError(int(exc.code), method, path, err_body) from exc

    def status(self) -> dict:
        return self._request_json("GET", "/api/v1/status")

    def leaderboard(self, limit: int = 50) -> dict:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be an int >= 1")
        return self._request_json("GET", f"/api/v1/leaderboard?limit={min(200, limit)}")

    def acquire_lease(self, worker_id: str, requested_seeds: int | None = None,
                      gpu_info: dict | None = None, team: str | None = None,
                      walk_config_magic: int | None = WALK_CONFIG_MAGIC) -> dict:
        payload: dict = {"worker_id": worker_id}
        if requested_seeds is not None:
            payload["requested_seeds"] = requested_seeds
        if gpu_info is not None:
            payload["gpu_info"] = gpu_info
        if team is not None:
            payload["team"] = team
        if walk_config_magic is not None:
            payload["walk_config_magic"] = walk_config_magic
        return self._request_json(
            "POST",
            "/api/v1/lease",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    def heartbeat(self, lease_id: str, lease_token: str,
                  seed_cursor: int | None = None, steps_delta: int = 0,
                  team: object = _TEAM_UNSET,
                  timeout_sec: float | None = None) -> dict:
        payload: dict = {
            "lease_id": lease_id,
            "lease_token": lease_token,
            "steps_delta": steps_delta,
        }
        if seed_cursor is not None:
            payload["seed_cursor"] = seed_cursor
        if team is not _TEAM_UNSET:
            payload["team"] = team
        return self._request_json(
            "POST",
            "/api/v1/heartbeat",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            timeout_sec=timeout_sec,
        )

    def release(self, lease_id: str, lease_token: str, seed_cursor: int | None = None,
                timeout_sec: float | None = None) -> dict:
        payload: dict = {"lease_id": lease_id, "lease_token": lease_token}
        if seed_cursor is not None:
            payload["seed_cursor"] = seed_cursor
        return self._request_json(
            "POST",
            "/api/v1/release",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            timeout_sec=timeout_sec,
        )

    def submit_dpbin(self, lease_id: str, lease_token: str, batch_seq: int,
                     raw_dpbin: bytes, seed_cursor: int | None = None,
                     steps_delta: int = 0,
                     timeout_sec: float | None = None) -> dict:
        hdrs = {
            "Content-Type": "application/octet-stream",
            "X-Lease-Id": lease_id,
            "X-Lease-Token": lease_token,
            "X-Batch-Seq": str(batch_seq),
            "X-Steps-Delta": str(steps_delta),
        }
        if seed_cursor is not None:
            hdrs["X-Seed-Cursor"] = str(seed_cursor)
        return self._request_json("POST", "/api/v1/submit_dpbin", body=raw_dpbin, headers=hdrs, timeout_sec=timeout_sec)

    def checkout_remote_checkpoint(self, bucket: str, worker_id: str) -> dict | None:
        resp = self._request_json(
            "POST",
            "/api/v1/slot-checkpoint/checkout",
            body=json.dumps({"bucket": bucket, "worker_id": worker_id}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        ckpt = resp.get("ckpt")
        return ckpt if isinstance(ckpt, dict) else None

    def park_remote_checkpoint(self, ckpt_id: str | None = None, worker_id: str | None = None,
                               timeout_sec: float | None = None) -> dict:
        payload: dict = {}
        if ckpt_id is not None:
            payload["ckpt_id"] = ckpt_id
        if worker_id is not None:
            payload["worker_id"] = worker_id
        return self._request_json(
            "POST",
            "/api/v1/slot-checkpoint/park",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            timeout_sec=timeout_sec,
        )

    def upload_remote_checkpoint(
        self,
        ckpt_id: str | None,
        bucket: str,
        worker_id: str,
        meta_path: Path,
        ckpt_path: Path,
        slot_ckpt_sha256: str,
        *,
        park: bool = False,
        expected_gen: int | None = None,
        timeout_sec: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        slot_key = ckpt_id if ckpt_id else "new"
        path = f"/api/v1/slot-checkpoint/{slot_key}"
        meta_bytes = meta_path.read_bytes()
        hdr_bytes = _REMOTE_CKPT_HDR_STRUCT.pack(len(meta_bytes))
        eff_timeout = float(timeout_sec) if timeout_sec is not None else max(self.timeout_sec, 60.0)
        extra_hdrs = {
            "Content-Type": "application/octet-stream",
            "X-Bucket": bucket,
            "X-Worker-Id": worker_id,
            "X-Slot-Sha256": slot_ckpt_sha256,
            "X-Park": "1" if park else "0",
            "Connection": "close",
        }
        if ckpt_id and expected_gen is not None:
            extra_hdrs["X-Slot-Gen"] = str(int(expected_gen))
        if self.transport is not None:
            raw_ckpt = ckpt_path.read_bytes()
            total_len = len(hdr_bytes) + len(meta_bytes) + len(raw_ckpt)
            extra_hdrs["Content-Length"] = str(total_len)
            full_hdrs = self._headers(extra_hdrs)
            status_code, raw_resp = self.transport("PUT", path, hdr_bytes + meta_bytes + raw_ckpt, full_hdrs, eff_timeout)
            text_resp = raw_resp.decode("utf-8", errors="replace")
            if status_code >= 300:
                raise CoordinatorHTTPError(status_code, "PUT", path, text_resp)
            return json.loads(text_resp)

        parsed = urllib.parse.urlsplit(self.base_url)
        host = parsed.hostname or ""
        port = parsed.port
        req_path = f"{parsed.path.rstrip('/')}{path}"
        with open(ckpt_path, "rb") as cf:
            ckpt_size = int(os.fstat(cf.fileno()).st_size)
            total_len = len(hdr_bytes) + len(meta_bytes) + ckpt_size
            extra_hdrs["Content-Length"] = str(total_len)
            hdrs = self._headers(extra_hdrs)
            conn_to = min(eff_timeout, 15.0)
            upload_deadline = time.monotonic() + eff_timeout
            if parsed.scheme == "https":
                conn = http.client.HTTPSConnection(
                    host, port or 443, timeout=conn_to, context=_build_ssl_context()
                )
            else:
                conn = http.client.HTTPConnection(host, port or 80, timeout=conn_to)
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Remote checkpoint upload cancelled")
                conn.connect()
                with self._upload_sock_lock:
                    self._active_upload_sock = conn.sock
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Remote checkpoint upload cancelled")
                rem_hdr = upload_deadline - time.monotonic()
                if rem_hdr <= 0.0:
                    raise TimeoutError("Remote checkpoint upload wall-clock deadline exceeded")
                if conn.sock is not None:
                    conn.sock.settimeout(rem_hdr)
                conn.putrequest("PUT", req_path, skip_accept_encoding=True)
                for hk, hv in hdrs.items():
                    conn.putheader(hk, hv)
                conn.endheaders()
                try:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Remote checkpoint upload cancelled")
                    conn.send(hdr_bytes)
                    conn.send(meta_bytes)
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("Remote checkpoint upload cancelled")
                        rem_t = upload_deadline - time.monotonic()
                        if rem_t <= 0.0:
                            raise TimeoutError("Remote checkpoint upload wall-clock deadline exceeded")
                        if conn.sock is not None:
                            conn.sock.settimeout(rem_t)
                        chunk = cf.read(65536)
                        if not chunk:
                            break
                        conn.send(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ssl.SSLError, OSError) as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Remote checkpoint upload cancelled") from exc
                    if isinstance(exc, (TimeoutError, socket.timeout)):
                        raise
                    # Server rejected headers early (e.g. 400/403/404/409/413/503) and closed without reading body.
                    pass
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Remote checkpoint upload cancelled")
                rem_resp = upload_deadline - time.monotonic()
                if eff_timeout < 15.0 and rem_resp <= 0.0:
                    raise TimeoutError("Remote checkpoint upload wall-clock deadline exceeded")
                resp_to = max(0.25, min(eff_timeout, rem_resp)) if eff_timeout < 15.0 else max(15.0, rem_resp)
                if conn.sock is not None:
                    try:
                        conn.sock.settimeout(resp_to)
                    except OSError:
                        pass
                try:
                    resp = conn.getresponse()
                    raw_resp = resp.read()
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                    ssl.SSLError,
                    http.client.HTTPException,
                    OSError,
                ) as exc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Remote checkpoint upload cancelled") from exc
                    raise
                text_resp = raw_resp.decode("utf-8", errors="replace")
                if resp.status >= 300:
                    raise CoordinatorHTTPError(int(resp.status), "PUT", req_path, text_resp)
                return json.loads(text_resp)
            finally:
                with self._upload_sock_lock:
                    self._active_upload_sock = None
                try:
                    conn.close()
                except Exception:
                    pass

    def download_remote_checkpoint(
        self,
        ckpt_id: str,
        dest_meta_path: Path,
        dest_ckpt_path: Path,
        *,
        worker_id: str | None = None,
        expected_sha256: str | None = None,
        expected_cfg_digest_hex: str | None = None,
        timeout_sec: float | None = None,
    ) -> dict:
        path = f"/api/v1/slot-checkpoint/{ckpt_id}"
        eff_timeout = float(timeout_sec) if timeout_sec is not None else max(self.timeout_sec, 60.0)
        extra_hdrs: dict[str, str] = {}
        if worker_id:
            extra_hdrs["X-Worker-Id"] = worker_id
        full_headers = self._headers(extra_hdrs)

        tmp_ckpt = dest_ckpt_path.parent / f".{dest_ckpt_path.name}.dl.{secrets.token_hex(6)}"
        dest_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        resp_obj = None
        raw_mem: bytes | None = None
        mem_pos = 0
        hdr_sha: str | None = None

        try:
            if self.transport is not None:
                status_code, raw_resp = self.transport("GET", path, None, full_headers, eff_timeout)
                if status_code >= 300:
                    raise CoordinatorHTTPError(
                        status_code, "GET", path, raw_resp.decode("utf-8", errors="replace")
                    )
                raw_mem = raw_resp
            else:
                req = urllib.request.Request(f"{self.base_url}{path}", headers=full_headers, method="GET")
                try:
                    resp_obj = self._opener.open(req, timeout=eff_timeout)
                except urllib.error.HTTPError as exc:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    finally:
                        try:
                            exc.close()
                        except Exception:
                            pass
                    raise CoordinatorHTTPError(int(exc.code), "GET", path, err_body) from exc
                hdr_sha = (resp_obj.headers.get("X-Slot-Sha256") or "").strip() or None

            dl_deadline = time.monotonic() + eff_timeout
            dl_sock = getattr(getattr(getattr(resp_obj, "fp", None), "raw", None), "_sock", None) if resp_obj is not None else None

            def _read_exact_dl(n: int) -> bytes:
                nonlocal mem_pos
                if raw_mem is not None:
                    chunk = raw_mem[mem_pos:mem_pos + n]
                    mem_pos += len(chunk)
                    if len(chunk) != n:
                        raise ValueError("Truncated remote slot-checkpoint bundle")
                    return chunk
                buf = bytearray()
                while len(buf) < n:
                    rem_dl = dl_deadline - time.monotonic()
                    if rem_dl <= 0.0:
                        raise TimeoutError("Remote checkpoint download wall-clock deadline exceeded")
                    if dl_sock is not None:
                        try:
                            dl_sock.settimeout(rem_dl)
                        except OSError:
                            pass
                    part = resp_obj.read(n - len(buf))
                    if not part:
                        raise ValueError("Truncated remote slot-checkpoint bundle")
                    buf.extend(part)
                return bytes(buf)

            (meta_len,) = _REMOTE_CKPT_HDR_STRUCT.unpack(_read_exact_dl(_REMOTE_CKPT_HDR_STRUCT.size))
            if not (1 <= meta_len <= MAX_REMOTE_CKPT_META_BYTES):
                raise ValueError(f"Invalid meta_len {meta_len} in downloaded slot-checkpoint")
            meta_bytes = _read_exact_dl(meta_len)
            meta_doc = json.loads(meta_bytes.decode("utf-8"))
            if not isinstance(meta_doc, dict):
                raise ValueError("Downloaded lease_meta is not a JSON object")
            if expected_cfg_digest_hex is not None and meta_doc.get("cfg_digest_hex") != expected_cfg_digest_hex:
                raise ValueError("Downloaded slot-checkpoint cfg_digest_hex mismatch")
            meta_sha = meta_doc.get("slot_ckpt_sha256")
            if not isinstance(meta_sha, str) or not _SHA256_HEX_RE.match(meta_sha):
                raise ValueError("Downloaded lease_meta missing valid slot_ckpt_sha256")
            if hdr_sha and not hmac.compare_digest(meta_sha, hdr_sha):
                raise ValueError("Downloaded X-Slot-Sha256 does not match lease_meta")
            if expected_sha256 and not hmac.compare_digest(meta_sha, expected_sha256):
                raise ValueError("Downloaded slot_ckpt_sha256 does not match expected checkout hash")

            sha_h = hashlib.sha256()
            written = 0
            fd = os.open(tmp_ckpt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as tf:
                if raw_mem is not None:
                    while mem_pos < len(raw_mem):
                        chunk = raw_mem[mem_pos:mem_pos + 65536]
                        mem_pos += len(chunk)
                        sha_h.update(chunk)
                        tf.write(chunk)
                        written += len(chunk)
                        if written > MAX_REMOTE_CKPT_BYTES:
                            raise ValueError("Downloaded slot_ckpt.bin exceeds size limit")
                else:
                    while True:
                        rem_dl = dl_deadline - time.monotonic()
                        if rem_dl <= 0.0:
                            raise TimeoutError("Remote checkpoint download wall-clock deadline exceeded")
                        if dl_sock is not None:
                            try:
                                dl_sock.settimeout(rem_dl)
                            except OSError:
                                pass
                        chunk = resp_obj.read(65536)
                        if not chunk:
                            break
                        sha_h.update(chunk)
                        tf.write(chunk)
                        written += len(chunk)
                        if written > MAX_REMOTE_CKPT_BYTES:
                            raise ValueError("Downloaded slot_ckpt.bin exceeds size limit")
                tf.flush()
                os.fsync(tf.fileno())
            if written <= 0:
                raise ValueError("Downloaded slot_ckpt.bin is empty")
            if not hmac.compare_digest(sha_h.hexdigest(), meta_sha):
                raise ValueError("Downloaded slot_ckpt.bin SHA-256 verification failed")
            os.replace(tmp_ckpt, dest_ckpt_path)
            _fsync_parent_dir(dest_ckpt_path)
            _atomic_write_json(dest_meta_path, meta_doc, mode=0o600, compact=True)
            return meta_doc
        except BaseException:
            try:
                tmp_ckpt.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            if resp_obj is not None:
                try:
                    resp_obj.close()
                except Exception:
                    pass


class StoreAndForwardSpooler:
    """Crash-safe local `.dpbin` segment spooler with immutable segment filenames,
    max_batch_dps chunking, path-traversal validation, orphan cleanup, and lossless
    in-place JSON sequence resynchronization against Coordinator."""

    def __init__(self, spool_dir: str | Path, client: CoordinatorClient):
        self.spool_dir = Path(spool_dir)
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self._res_spool_dir = self.spool_dir.resolve(strict=False)
        self.client = client
        self._flush_lock = threading.Lock()
        self._lock = threading.Lock()
        self._seq_by_lease: dict[str, int] = {}
        self._file_id_by_lease: dict[str, int] = {}
        self._pending_dps_by_file: dict[str, int] = {}
        self.last_upload_monotonic_by_lease: dict[str, float] = {}
        self.uploaded_dps = 0
        self.campaign_solved = False
        self._discover_existing_sequences()

    @property
    def pending_dps(self) -> int:
        with self._lock:
            return sum(self._pending_dps_by_file.values())

    def has_pending_for_lease(self, lease_id: str) -> bool:
        """Return True if any un-uploaded spool segment still exists on disk for lease_id."""
        lid = validate_lease_id(lease_id)
        with self._lock:
            return bool(self._lease_spool_metas_unlocked(lid))

    def _discover_existing_sequences(self) -> None:
        paired_bins: set[Path] = set()
        for meta_p in sorted(self.spool_dir.glob("spool_*.json")):
            bin_p = meta_p.with_suffix(".dpbin")
            # Record bin_p BEFORE reading meta_p so a transient EIO or corrupt metadata
            # file never misclassifies its paired .dpbin as an unreferenced orphan.
            paired_bins.add(bin_p)
            parts = meta_p.stem.rsplit("_", 1)
            if len(parts) == 2 and parts[0].startswith("spool_") and parts[1].isascii() and parts[1].isdigit():
                raw_lid = parts[0][len("spool_"):]
                try:
                    lid_hint = validate_lease_id(raw_lid)
                    fid_hint = int(parts[1])
                    if fid_hint > self._file_id_by_lease.get(lid_hint, 0):
                        self._file_id_by_lease[lid_hint] = fid_hint
                except ValueError:
                    pass
            try:
                doc = json.loads(meta_p.read_text(encoding="utf-8"))
                lid = validate_lease_id(doc["lease_id"])
                seq = int(doc["batch_seq"])
                tail_str = meta_p.stem.rsplit("_", 1)[-1]
                fid = int(tail_str) if (tail_str.isascii() and tail_str.isdigit()) else seq
                if seq > self._seq_by_lease.get(lid, 0):
                    self._seq_by_lease[lid] = seq
                if fid > self._file_id_by_lease.get(lid, 0):
                    self._file_id_by_lease[lid] = fid
                raw_cnt = doc.get("count")
                if bin_p.exists() and type(raw_cnt) is int and raw_cnt > 0:
                    self._pending_dps_by_file[meta_p.name] = raw_cnt
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                self._quarantine_rejected_segment_unlocked(meta_p, bin_p, f"Corrupt spool metadata: {exc}")
            except OSError:
                # Preserve both meta_p and bin_p untouched across transient filesystem errors
                continue
        # Remove ONLY genuine orphan spool_*.dpbin files that have no paired .json metadata
        for bin_p in self.spool_dir.glob("spool_*.dpbin"):
            if bin_p not in paired_bins and not bin_p.with_suffix(".json").exists():
                bin_p.unlink(missing_ok=True)

    def set_lease_initial_seq(self, lease_id: str, last_seq: int) -> None:
        lid = validate_lease_id(lease_id)
        with self._lock:
            if last_seq > self._seq_by_lease.get(lid, 0):
                self._seq_by_lease[lid] = last_seq
            if last_seq > self._file_id_by_lease.get(lid, 0):
                self._file_id_by_lease[lid] = last_seq

    def enqueue_dps(
        self,
        lease_id: str,
        lease_token: str,
        dps: list[dict],
        seed_cursor: int,
        steps_delta: int = 0,
        max_batch_dps: int = 4096,
    ) -> Path | None:
        if not dps:
            return None
        lid = validate_lease_id(lease_id)
        chunk_sz = max(1, int(max_batch_dps))
        last_meta: Path | None = None
        with self._lock:
            for off in range(0, len(dps), chunk_sz):
                sub_dps = dps[off:off + chunk_sz]
                raw = b"".join(pack_dpbin_record(dp) for dp in sub_dps)
                seq = self._seq_by_lease.get(lid, 0) + 1
                self._seq_by_lease[lid] = seq
                fid = self._file_id_by_lease.get(lid, 0) + 1
                self._file_id_by_lease[lid] = fid
                stem = f"spool_{lid}_{fid:012d}"
                bin_path = self.spool_dir / f"{stem}.dpbin"
                meta_path = self.spool_dir / f"{stem}.json"
                if bin_path.resolve(strict=False).parent != self._res_spool_dir:
                    raise ValueError("Resolved spool path escaped spool_dir")
                _atomic_write_bytes(bin_path, raw, mode=0o600)
                _atomic_write_json(
                    meta_path,
                    {
                        "lease_id": lid,
                        "lease_token": lease_token,
                        "batch_seq": seq,
                        "seed_cursor": seed_cursor,
                        "steps_delta": steps_delta if off == 0 else 0,
                        "count": len(sub_dps),
                    },
                    mode=0o600,
                    compact=True,
                )
                self._pending_dps_by_file[meta_path.name] = len(sub_dps)
                last_meta = meta_path
        return last_meta

    def _quarantine_rejected_segment_unlocked(self, meta_path: Path, bin_path: Path, reason: str) -> bool:
        qdir = self.spool_dir / "quarantine"
        try:
            qdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Disk full / read-only FS: never destroy the original spool files
            return False
        dst_meta = qdir / meta_path.name
        dst_bin = qdir / bin_path.name
        wrote_enriched_meta = False
        moved_raw_meta = False
        try:
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                doc = {"raw_metadata": doc}
            doc["quarantined_reason"] = reason[:512]
            doc["quarantined_at_unix"] = time.time()
            _atomic_write_json(dst_meta, doc, mode=0o600, compact=True)
            wrote_enriched_meta = True
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            # Zero-allocation fallback (e.g. ENOSPC or corrupt JSON): atomic rename within spool_dir
            try:
                if meta_path.exists():
                    os.replace(meta_path, dst_meta)
                    moved_raw_meta = True
            except OSError:
                return False
        try:
            if bin_path.exists():
                os.replace(bin_path, dst_bin)
        except OSError:
            if wrote_enriched_meta:
                dst_meta.unlink(missing_ok=True)
            elif moved_raw_meta:
                try:
                    os.replace(dst_meta, meta_path)
                except OSError:
                    pass
            removed = not meta_path.exists()
            if removed:
                self._pending_dps_by_file.pop(meta_path.name, None)
            return removed
        if wrote_enriched_meta:
            try:
                meta_path.unlink(missing_ok=True)
            except OSError:
                if not bin_path.exists():
                    self._pending_dps_by_file.pop(meta_path.name, None)
                return False
        q_metas = sorted(qdir.glob("spool_*.json"))
        for old_m in q_metas[:-16]:
            try:
                old_m.with_suffix(".dpbin").unlink(missing_ok=True)
                old_m.unlink(missing_ok=True)
            except OSError:
                pass
        removed = not meta_path.exists()
        if removed or not bin_path.exists():
            self._pending_dps_by_file.pop(meta_path.name, None)
        return removed

    def _lease_spool_metas_unlocked(self, lid: str) -> list[Path]:
        prefix = f"spool_{lid}"
        out: list[Path] = []
        for mp in sorted(self.spool_dir.glob(f"{prefix}_*.json")):
            parts = mp.stem.rsplit("_", 1)
            if len(parts) == 2 and parts[0] == prefix and parts[1].isascii() and parts[1].isdigit():
                out.append(mp)
        return out

    def _renumber_lease_segments_in_place_unlocked(self, lid: str, base_seq: int) -> bool:
        """Atomically update ``batch_seq`` inside each remaining ``spool_{lid}_{fid}.json``
        in-place without ever moving or renaming ``.dpbin`` files (zero crash data-loss window)."""
        remaining = self._lease_spool_metas_unlocked(lid)
        next_seq = base_seq
        changed = False
        for mp in remaining:
            bp = mp.with_suffix(".dpbin")
            if not bp.exists():
                self._pending_dps_by_file.pop(mp.name, None)
                try:
                    mp.unlink(missing_ok=True)
                    changed = True
                except OSError:
                    pass
                continue
            try:
                doc = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            next_seq += 1
            if int(doc.get("batch_seq", 0)) != next_seq:
                doc["batch_seq"] = next_seq
                _atomic_write_json(mp, doc, mode=0o600, compact=True)
                changed = True
        self._seq_by_lease[lid] = next_seq
        return changed

    def _quarantine_all_for_dead_lease_unlocked(self, lid: str, reason: str) -> bool:
        changed = False
        for mp in self._lease_spool_metas_unlocked(lid):
            if self._quarantine_rejected_segment_unlocked(mp, mp.with_suffix(".dpbin"), reason):
                changed = True
        return changed

    def _resync_lease_spool_sequences(self, lease_id: str, lease_token: str) -> bool:
        """After quarantining a corrupt/invalid segment, resync remaining segments for
        ``lease_id`` against the coordinator's ``last_batch_seq`` in-place (network RPC
        executes outside self._lock so concurrent enqueue_dps never blocks)."""
        lid = validate_lease_id(lease_id)
        try:
            hb = self.client.heartbeat(lid, lease_token, steps_delta=0)
            base_seq = int(hb.get("last_batch_seq", 0))
        except CoordinatorHTTPError as exc:
            if exc.status_code in (403, 404, 409) and _is_coordinator_json_error(exc.body):
                with self._lock:
                    return self._quarantine_all_for_dead_lease_unlocked(lid, str(exc))
            return False
        except Exception:
            # Leave remaining segments untouched on transient network outage; flush_pending's
            # 409 gap recovery will renumber them losslessly once connectivity returns!
            return False
        with self._lock:
            return self._renumber_lease_segments_in_place_unlocked(lid, base_seq)

    def flush_pending(
        self,
        max_retries: int = 3,
        base_backoff_sec: float = 0.25,
        max_wall_sec: float | None = None,
    ) -> int:
        """Upload all spooled batches in strict FIFO order per lease, deleting local spool
        files only after durable coordinator `200 OK` acknowledgement, renumbering sequence
        gaps losslessly without quarantining valid segments, and quarantining dead/corrupt segments.

        Releases `self._lock` during network RPCs and retry sleeps (using `self._flush_lock`
        to serialize flushers) so concurrent GPU-thread `enqueue_dps()` calls never stall."""
        sent_batches = 0
        deadline = (
            time.monotonic() + float(max_wall_sec)
            if (max_wall_sec is not None and float(max_wall_sec) > 0.0)
            else None
        )
        if deadline is not None:
            rem_acq = deadline - time.monotonic()
            if rem_acq <= 0.0 or not self._flush_lock.acquire(timeout=rem_acq):
                return 0
        else:
            self._flush_lock.acquire()
        try:
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                with self._lock:
                    metas = sorted(self.spool_dir.glob("spool_*.json"))
                    if not metas:
                        self._pending_dps_by_file.clear()
                        break
                    live_meta_names = {m.name for m in metas}
                    for stale_name in [k for k in self._pending_dps_by_file if k not in live_meta_names]:
                        self._pending_dps_by_file.pop(stale_name, None)

                progressed = False
                budget_exhausted = False
                for meta_path in metas:
                    if deadline is not None and time.monotonic() >= deadline:
                        budget_exhausted = True
                        break
                    with self._lock:
                        if not meta_path.exists():
                            self._pending_dps_by_file.pop(meta_path.name, None)
                            continue
                        bin_path = meta_path.with_suffix(".dpbin")
                        if not bin_path.exists():
                            self._pending_dps_by_file.pop(meta_path.name, None)
                            meta_path.unlink(missing_ok=True)
                            progressed = True
                            continue
                        try:
                            doc = json.loads(meta_path.read_text(encoding="utf-8"))
                            if not isinstance(doc, dict):
                                raise TypeError("Spool metadata root must be a JSON object")
                            lid = validate_lease_id(doc["lease_id"])
                            lease_token_val = doc["lease_token"]
                            if not isinstance(lease_token_val, str) or not lease_token_val:
                                raise ValueError("Invalid lease_token")
                            raw_bseq = doc["batch_seq"]
                            if isinstance(raw_bseq, bool) or not isinstance(raw_bseq, int) or raw_bseq < 1:
                                raise ValueError("Invalid batch_seq")
                            batch_seq_val = int(raw_bseq)
                            raw_cursor = doc.get("seed_cursor")
                            if raw_cursor is None:
                                seed_cursor_val = None
                            else:
                                if isinstance(raw_cursor, bool) or not isinstance(raw_cursor, int):
                                    raise ValueError("Invalid seed_cursor")
                                seed_cursor_val = int(raw_cursor)
                            raw_sdelta = doc.get("steps_delta", 0)
                            if isinstance(raw_sdelta, bool) or not isinstance(raw_sdelta, int) or raw_sdelta < 0:
                                raise ValueError("Invalid steps_delta")
                            steps_delta_val = int(raw_sdelta)
                            raw_cnt = doc["count"]
                            if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt < 1:
                                raise ValueError("Invalid count")
                            count_val = int(raw_cnt)
                            self._pending_dps_by_file[meta_path.name] = count_val
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                            if self._quarantine_rejected_segment_unlocked(meta_path, bin_path, f"Corrupt spool metadata: {exc}"):
                                progressed = True
                            continue
                        raw = bin_path.read_bytes()

                    attempt = 0
                    resynced = False
                    while True:
                        try:
                            sub_to = (
                                max(0.25, min(self.client.timeout_sec, deadline - time.monotonic()))
                                if deadline is not None
                                else None
                            )
                            res = self.client.submit_dpbin(
                                lease_id=lid,
                                lease_token=lease_token_val,
                                batch_seq=batch_seq_val,
                                raw_dpbin=raw,
                                seed_cursor=seed_cursor_val,
                                steps_delta=steps_delta_val,
                                timeout_sec=sub_to,
                            )
                            with self._lock:
                                if res.get("solved"):
                                    self.campaign_solved = True
                                self.uploaded_dps += count_val
                                self.last_upload_monotonic_by_lease[lid] = time.monotonic()
                                self._pending_dps_by_file.pop(meta_path.name, None)
                                bin_path.unlink(missing_ok=True)
                                meta_path.unlink(missing_ok=True)
                            sent_batches += 1
                            progressed = True
                            break
                        except CoordinatorHTTPError as exc:
                            is_coord_err = _is_coordinator_json_error(exc.body)
                            if exc.status_code in (403, 404, 413, 422) and is_coord_err:
                                with self._lock:
                                    q_ok = self._quarantine_rejected_segment_unlocked(meta_path, bin_path, str(exc))
                                r_ok = self._resync_lease_spool_sequences(lid, lease_token_val)
                                if q_ok or r_ok:
                                    progressed = True
                                resynced = q_ok or r_ok
                                break
                            if exc.status_code == 409 and is_coord_err:
                                # Distinguish dead lease vs sequence gap (keep valid data!) vs stale segment!
                                try:
                                    hb_to = (
                                        max(0.25, min(self.client.timeout_sec, deadline - time.monotonic()))
                                        if deadline is not None
                                        else None
                                    )
                                    hb = self.client.heartbeat(lid, lease_token_val, steps_delta=0, timeout_sec=hb_to)
                                    base_seq = int(hb.get("last_batch_seq", 0))
                                except CoordinatorHTTPError as hb_exc:
                                    if hb_exc.status_code in (403, 404, 409) and _is_coordinator_json_error(hb_exc.body):
                                        with self._lock:
                                            q_dead = self._quarantine_all_for_dead_lease_unlocked(lid, str(hb_exc))
                                        if q_dead:
                                            progressed = True
                                        resynced = q_dead
                                        break
                                    attempt += 1
                                    if attempt > max_retries:
                                        raise
                                    time.sleep(base_backoff_sec * (2 ** (attempt - 1)))
                                    continue
                                except Exception:
                                    attempt += 1
                                    if attempt > max_retries:
                                        raise
                                    time.sleep(base_backoff_sec * (2 ** (attempt - 1)))
                                    continue

                                cur_seq = batch_seq_val
                                with self._lock:
                                    q_stale = False
                                    if cur_seq <= base_seq or cur_seq == base_seq + 1:
                                        # Genuinely stale (<= base_seq) or field conflict at expected seq
                                        q_stale = self._quarantine_rejected_segment_unlocked(meta_path, bin_path, str(exc))
                                    # For cur_seq > base_seq + 1 (sequence gap), keep meta_path & bin_path intact!
                                    r_gap = self._renumber_lease_segments_in_place_unlocked(lid, base_seq)
                                if q_stale or r_gap:
                                    progressed = True
                                resynced = q_stale or r_gap
                                break

                            attempt += 1
                            if attempt > max_retries:
                                raise
                            time.sleep(base_backoff_sec * (2 ** (attempt - 1)))
                        except Exception:
                            attempt += 1
                            if attempt > max_retries:
                                raise
                            time.sleep(base_backoff_sec * (2 ** (attempt - 1)))
                    if resynced:
                        break
                if budget_exhausted or not progressed:
                    break
        finally:
            self._flush_lock.release()
        return sent_batches


class LeaseSeedAllocator:
    """Deterministic monotonic 64-bit seed supplier backed by a single coordinator lease."""

    def __init__(self, lease: dict):
        self.lease_id = validate_lease_id(lease["lease_id"])
        self.lease_token = str(lease["lease_token"])
        self.seed_lo = int(lease["seed_lo"])
        self.seed_hi = int(lease["seed_hi"])
        self.cursor = int(lease.get("confirmed_cursor", self.seed_lo))
        self.max_batch_dps = max(1, int(lease.get("max_batch_dps", 4096)))
        self.exhausted_steps_anchor: int | None = (
            int(lease["exhausted_steps_anchor"])
            if lease.get("exhausted_steps_anchor") is not None
            else None
        )
        self.last_ok_monotonic: float = time.monotonic()
        if not (self.seed_lo <= self.cursor <= self.seed_hi):
            raise ValueError("Invalid lease cursor bounds")

    @property
    def remaining(self) -> int:
        return self.seed_hi - self.cursor

    def contains_seed(self, t: int) -> bool:
        return self.seed_lo <= t < self.seed_hi

    def __call__(self) -> int:
        if self.cursor >= self.seed_hi:
            raise StopIteration("Lease seed range exhausted")
        t = self.cursor
        self.cursor += 1
        return t

    def to_dict(self, last_batch_seq: int = 0) -> dict:
        return {
            "lease_id": self.lease_id,
            "lease_token": self.lease_token,
            "seed_lo": self.seed_lo,
            "seed_hi": self.seed_hi,
            "cursor": self.cursor,
            "max_batch_dps": self.max_batch_dps,
            "last_batch_seq": last_batch_seq,
            "exhausted_steps_anchor": self.exhausted_steps_anchor,
        }


class MultiLeaseSeedAllocator:
    """Seamless rolling multi-lease seed supplier so `EccP131CudaSolver` never resets or
    kills in-flight merged walks when rotating from an exhausted lease to a fresh lease."""

    def __init__(self, initial_leases: list[LeaseSeedAllocator], acquire_next_fn):
        if not initial_leases:
            raise ValueError("initial_leases must be non-empty")
        self._lock = threading.Lock()
        self.leases: list[LeaseSeedAllocator] = list(initial_leases)
        self._acquire_next_fn = acquire_next_fn
        self._prefetched_lease: LeaseSeedAllocator | None = None
        self.per_slot_steps_executed = 0

    @property
    def current(self) -> LeaseSeedAllocator:
        with self._lock:
            return self.leases[-1]

    def __call__(self) -> int:
        while True:
            with self._lock:
                cur = self.leases[-1]
                if cur.remaining > 0:
                    return cur()
                if cur.exhausted_steps_anchor is None:
                    cur.exhausted_steps_anchor = self.per_slot_steps_executed
                nxt = self._prefetched_lease
                self._prefetched_lease = None
                if nxt is not None:
                    self.leases.append(nxt)
                    continue
            # Acquire outside self._lock so background net thread never blocks during rotation
            nxt = self._acquire_next_fn()
            if nxt is None:
                raise StopIteration("Campaign solved or no further lease available")
            with self._lock:
                self.leases.append(nxt)

    def find_lease_for_seed(self, t: int) -> LeaseSeedAllocator | None:
        with self._lock:
            for lease in reversed(self.leases):
                if lease.contains_seed(t):
                    return lease
            return None


class CpuSimulatedWalkEngine:
    """Deterministic C11-backed incremental walk engine matching `EccP131CudaSolver`
    semantics for CPU-only nodes and end-to-end multi-worker cluster tests on macOS/CI."""

    def __init__(
        self,
        w: int,
        num_threads: int | None = 8,
        batch_per_thread: int | None = 4,
        max_len: int | None = None,
        q_point: tuple[int, int] = ECCP131_Q_POINT,
        tag: bytes = b"eccp131-v1",
        rng_t=None,
        init_walks: bool = True,
        device_id: int | None = None,
        start_overrides: dict | None = None,
        table=None,
        track_collisions: bool = False,
    ):
        self.w = w
        self.num_threads = 8 if num_threads is None else num_threads
        resolved_b = 4 if batch_per_thread is None else batch_per_thread
        if type(resolved_b) is not int or resolved_b < 1:
            raise ValueError("batch_per_thread must be None or an int >= 1")
        self.batch_per_thread = resolved_b
        self.total_walks = self.num_threads * self.batch_per_thread
        self.max_len = min(UINT64_MAX, DEFAULT_MAX_LEN_MULT * (1 << w)) if max_len is None else max_len
        self.q_point = q_point
        self.tag = bytes(tag)
        self.track_collisions = track_collisions
        self.table = (
            tuple(build_eccp131_table(q_point=self.q_point, tag=self.tag))
            if table is None
            else tuple(tuple(r) for r in table)
        )
        self._c_lib = solver_mod.load_eccp131_cpu_replay_lib()
        self._c_table = solver_mod._marshal_cpu_replay_table(self.table) if self._c_lib is not None else None
        self.rng_t = rng_t
        self.device_id = 0 if device_id is None else device_id
        self.device_name = "CPU-C11-Sim"
        self.is_warpspec = False
        self.steps_done = 0
        self.abandoned = 0
        self.cycle_escapes = 0
        self._start_overrides = start_overrides or {}
        self._pending_dps: list[dict] = []
        self._slots: list[dict] = [
            {"t": 0, "steps": 0, "active": 0, "xm": 0, "ym": 0, "j": 0, "snap_x": 0}
            for _ in range(self.total_walks)
        ]
        if init_walks:
            for idx in range(self.total_walks):
                self._init_slot(idx, int(self.rng_t()))

    def _init_slot(self, idx: int, seed_t: int) -> None:
        ov = self._start_overrides.get(seed_t)
        if ov is not None:
            _, _, pt = solver_mod._validate_start_override(ov)
        else:
            _, _, pt = solver_mod.derive_start(seed_t, q_point=self.q_point, tag=self.tag)
        xm = _to_mont(pt[0])
        ym = _to_mont(pt[1])
        j = (xm >> self.w) & solver_mod.TABLE_MASK
        snap_x = solver_mod._snap_tag(xm, j)
        self._slots[idx] = {
            "t": seed_t,
            "steps": 0,
            "active": 1,
            "xm": xm,
            "ym": ym,
            "j": j,
            "snap_x": snap_x,
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self) -> None:
        return

    def has_active_seed_in_range(self, seed_lo: int, seed_hi: int) -> bool:
        return any(s["active"] == 1 and seed_lo <= s["t"] < seed_hi for s in self._slots)

    def replace_active_seeds_in_ranges(self, ranges: list[tuple[int, int]]) -> int:
        norm_ranges = [(int(lo), int(hi)) for lo, hi in ranges if int(lo) < int(hi)]
        if not norm_ranges:
            return 0
        target_indices = [
            idx
            for idx, slot in enumerate(self._slots)
            if slot["active"] == 1 and any(lo <= slot["t"] < hi for lo, hi in norm_ranges)
        ]
        replaced = 0
        for pos, idx in enumerate(target_indices):
            try:
                t_new = int(self.rng_t())
            except StopIteration:
                for rem_idx in target_indices[pos:]:
                    self._slots[rem_idx]["active"] = 0
                raise
            self._init_slot(idx, t_new)
            replaced += 1
        return replaced

    def replace_active_seeds_in_range(self, seed_lo: int, seed_hi: int) -> int:
        return self.replace_active_seeds_in_ranges([(seed_lo, seed_hi)])

    def pop_pending_dps(self) -> list[dict]:
        out = list(self._pending_dps)
        self._pending_dps.clear()
        return out

    def save_slot_checkpoint(self, path: str | Path) -> str:
        serial_slots = [
            {
                "t": s["t"],
                "steps": s["steps"],
                "active": s["active"],
                "xm_hex": hex(s["xm"]),
                "ym_hex": hex(s["ym"]),
                "j": s["j"],
                "snap_x": s["snap_x"],
            }
            for s in self._slots
        ]
        raw = json.dumps(
            {
                "magic": "ECCP131_CPU_SIM_SLOTS_V2",
                "w": self.w,
                "total_walks": self.total_walks,
                "max_len": self.max_len,
                "steps_done": self.steps_done,
                "abandoned": self.abandoned,
                "slots": serial_slots,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        _atomic_write_bytes(Path(path), raw, mode=0o600)
        return hashlib.sha256(raw).hexdigest()

    def load_slot_checkpoint(self, path: str | Path) -> None:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if (doc.get("magic") != "ECCP131_CPU_SIM_SLOTS_V2" or
                doc.get("w") != self.w or
                doc.get("total_walks") != self.total_walks):
            raise ValueError("Incompatible CPU-sim slot checkpoint")
        self.steps_done = int(doc["steps_done"])
        self.abandoned = int(doc["abandoned"])
        loaded: list[dict] = []
        for s in doc["slots"]:
            loaded.append({
                "t": int(s["t"]),
                "steps": int(s["steps"]),
                "active": int(s["active"]),
                "xm": int(s["xm_hex"], 16),
                "ym": int(s["ym_hex"], 16),
                "j": int(s["j"]),
                "snap_x": int(s["snap_x"]),
            })
        self._slots = loaded
        self._pending_dps.clear()

    def step(self, num_steps: int = 64, auto_replace: bool = True) -> list[dict]:
        found: list[dict] = []
        use_fast_c = self._c_lib is not None and hasattr(self._c_lib, "eccp131_cpu_step_slot")
        io_xm = (ctypes.c_uint32 * 5)()
        io_ym = (ctypes.c_uint32 * 5)()
        io_steps = ctypes.c_uint64(0)
        io_snap = ctypes.c_uint64(0)
        io_j = ctypes.c_uint32(0)
        out_taken = ctypes.c_uint64(0)
        out_xn = (ctypes.c_uint32 * 5)()
        out_yn = (ctypes.c_uint32 * 5)()

        try:
            for idx, slot in enumerate(self._slots):
                if slot["active"] == 0:
                    if auto_replace:
                        self._init_slot(idx, int(self.rng_t()))
                        slot = self._slots[idx]
                    else:
                        continue

                if use_fast_c:
                    xm_u = solver_mod.U160.from_int_28(slot["xm"])
                    ym_u = solver_mod.U160.from_int_28(slot["ym"])
                    for k in range(5):
                        io_xm[k] = xm_u.v[k]
                        io_ym[k] = ym_u.v[k]
                    io_steps.value = slot["steps"]
                    io_snap.value = slot["snap_x"]
                    io_j.value = slot["j"]
                    rc = int(self._c_lib.eccp131_cpu_step_slot(
                        self._c_table,
                        self.w,
                        self.max_len,
                        num_steps,
                        io_xm,
                        io_ym,
                        ctypes.byref(io_steps),
                        ctypes.byref(io_snap),
                        ctypes.byref(io_j),
                        ctypes.byref(out_taken),
                        out_xn,
                        out_yn,
                    ))
                    if rc < 0:
                        raise RuntimeError(f"eccp131_cpu_step_slot returned error {rc}")
                    self.steps_done += int(out_taken.value)
                    slot["xm"] = sum(int(io_xm[k]) << (28 * k) for k in range(5))
                    slot["ym"] = sum(int(io_ym[k]) << (28 * k) for k in range(5))
                    slot["steps"] = int(io_steps.value)
                    slot["snap_x"] = int(io_snap.value)
                    slot["j"] = int(io_j.value)
                    if rc == 1:
                        xn = sum(int(out_xn[k]) << (32 * k) for k in range(5))
                        yn = sum(int(out_yn[k]) << (32 * k) for k in range(5))
                        found.append({"t": slot["t"], "steps": slot["steps"], "x": xn, "y": yn})
                        slot["active"] = 0
                    elif rc == 2:
                        slot["active"] = 0
                        self.abandoned += 1
                else:
                    dp_mask = (1 << self.w) - 1
                    t = slot["t"]
                    ov = self._start_overrides.get(t)
                    for _ in range(num_steps):
                        nxt_step = slot["steps"] + 1
                        rep = solver_mod.replay_walk(
                            t, nxt_step, self.table, self.w,
                            q_point=self.q_point, tag=self.tag, start_override=ov,
                        )
                        if rep is None:
                            slot["active"] = 0
                            self.abandoned += 1
                            break
                        self.steps_done += 1
                        slot["steps"] = nxt_step
                        slot["xm"] = _to_mont(rep[0])
                        slot["ym"] = _to_mont(rep[1])
                        slot["j"] = rep[4]
                        slot["snap_x"] = rep[5]
                        if (slot["xm"] & dp_mask) == 0:
                            found.append({"t": t, "steps": nxt_step, "x": rep[0], "y": rep[1]})
                            slot["active"] = 0
                            break
                        if nxt_step >= self.max_len:
                            slot["active"] = 0
                            self.abandoned += 1
                            break

                if slot["active"] == 0 and auto_replace:
                    self._init_slot(idx, int(self.rng_t()))
        except BaseException:
            if found:
                self._pending_dps.extend(found)
            raise
        return found


def _resolve_nvidia_smi_target(device_id: int) -> str:
    """Map CUDA ordinal ``device_id`` through ``CUDA_VISIBLE_DEVICES`` (indices or UUIDs)
    so ``nvidia-smi -i`` queries the matching physical GPU in containerized environments."""
    if type(device_id) is not int or not (0 <= device_id <= solver_mod.INT32_MAX):
        raise ValueError(f"device_id must be an int in [0, {solver_mod.INT32_MAX}]")
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        entries = solver_mod._parse_cuda_visible_devices(cvd)
        if not (0 <= device_id < len(entries)):
            raise SpotGpuHealthError(
                f"CUDA logical device_id={device_id} is not exposed by CUDA_VISIBLE_DEVICES={cvd!r}"
            )
        return entries[device_id]
    return str(device_id)


class SpotGpuHealthError(RuntimeError):
    """Raised when a rented/local GPU fails startup power, correctness, or throughput gates."""


EXIT_CODE_GPU_HEALTH_FAILED = 78  # EX_CONFIG: fail-fast exit code for spot fleet orchestrators
VALID_GPU_BACKENDS = ("auto", "cuda", "metal", "vulkan")
_BACKEND_LABELS = {"cuda": "CUDA", "metal": "Metal", "vulkan": "Vulkan"}
DEFAULT_STATUS_INTERVAL_SEC = 30.0


def _sanitize_log_text(text: str, max_len: int = 128) -> str:
    """Keep single-line printable ASCII only so logs never inject control/ANSI escapes."""
    s = str(text)[:max_len]
    return "".join(ch if 0x20 <= ord(ch) <= 0x7E else "?" for ch in s)


def _safe_coord_url_for_log(url: str) -> str:
    """Format a coordinator URL for stderr logs with userinfo, query, and fragment stripped."""
    raw = str(url)
    try:
        parsed = urllib.parse.urlsplit(raw)
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError:
        parsed = None
        host = ""
        port = None
    host_fmt = f"[{host}]" if (":" in host and not host.startswith("[")) else host
    port_fmt = f":{port}" if port is not None else ""
    path = parsed.path.rstrip("/") if parsed is not None else ""
    if parsed is not None and parsed.scheme and host_fmt:
        out = f"{parsed.scheme}://{host_fmt}{port_fmt}{path}"
    else:
        out = raw.split("?", 1)[0].split("#", 1)[0].rsplit("@", 1)[-1]
    return _sanitize_log_text(out, max_len=256)


def _fmt_steps_short(steps: int | float) -> str:
    try:
        v = float(steps)
    except (TypeError, ValueError, OverflowError):
        return "0"
    if not math.isfinite(v) or v <= 0.0:
        return "0"
    if v >= 1e12:
        return f"{v / 1e12:.2f}T"
    if v >= 1e9:
        return f"{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{int(v)}"


def _fmt_rate_short(steps_per_sec: float) -> str:
    try:
        v = float(steps_per_sec)
    except (TypeError, ValueError, OverflowError):
        return "0 /s"
    if not math.isfinite(v) or v <= 0.0:
        return "0 /s"
    if v >= 1e12:
        return f"{v / 1e12:.2f} T/s"
    if v >= 1e9:
        return f"{v / 1e9:.2f} B/s"
    if v >= 1e6:
        return f"{v / 1e6:.2f} M/s"
    if v >= 1e3:
        return f"{v / 1e3:.1f} K/s"
    return f"{v:.0f} /s"


def _fmt_uptime(seconds: float) -> str:
    try:
        v = float(seconds)
    except (TypeError, ValueError, OverflowError):
        return "0s"
    if not math.isfinite(v) or v <= 0.0:
        return "0s"
    s = int(v)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        m, sec = divmod(s, 60)
        return f"{m}m{sec:02d}s"
    if s < 86400:
        h, rem = divmod(s, 3600)
        return f"{h}h{rem // 60:02d}m"
    d, rem = divmod(s, 86400)
    h = rem // 3600
    m = (rem % 3600) // 60
    return f"{d}d{h:02d}h{m:02d}m"


def resolve_gpu_backend(backend: str = "auto") -> str:
    if not isinstance(backend, str) or backend not in VALID_GPU_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_GPU_BACKENDS}, got {backend!r}")
    if backend != "auto":
        return backend
    if solver_mod.eccp131_cuda_device_count() > 0:
        return "cuda"
    if solver_mod.eccp131_metal_device_count() > 0:
        return "metal"
    if solver_mod.eccp131_vulkan_device_count() > 0:
        return "vulkan"
    return "metal" if sys.platform == "darwin" else "cuda"


def gpu_device_count_for_backend(backend: str) -> int:
    resolved = resolve_gpu_backend(backend)
    if resolved == "metal":
        return solver_mod.eccp131_metal_device_count()
    if resolved == "vulkan":
        return solver_mod.eccp131_vulkan_device_count()
    return solver_mod.eccp131_cuda_device_count()


def _validate_positive_finite(
    name: str,
    val: float | None,
    *,
    min_val: float = 0.0,
    max_val: float | None = None,
    allow_none: bool = True,
    inclusive_min: bool = False,
) -> float | None:
    if val is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be finite")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be {'None or ' if allow_none else ''}a finite number")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be {'None or ' if allow_none else ''}a finite number")
    if (fval < min_val) if inclusive_min else (fval <= min_val):
        op = ">=" if inclusive_min else ">"
        raise ValueError(f"{name} must be {op} {min_val}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    return fval


def _validate_worker_config(
    *,
    batch_per_thread: int | None,
    num_threads: int | None,
    steps_per_call: int,
    lease_seeds: int | None,
    checkpoint_interval_sec: float,
    heartbeat_interval_sec: float,
    spool_flush_dps: int = 256,
    spool_flush_interval_sec: float = 30.0,
    min_power_limit_watts: float | None = None,
    min_raw_bps: float | None = None,
    throughput_probe_sec: float = 5.0,
    status_interval_sec: float | None = None,
    worker_id: str | None = None,
    team: str | None = None,
) -> tuple[float, float, float, float | None, float | None, float, float | None, str | None]:
    if batch_per_thread is not None and (
        type(batch_per_thread) is not int or not (1 <= batch_per_thread <= solver_mod.INT32_MAX)
    ):
        raise ValueError(f"batch_per_thread must be None or an int in [1, {solver_mod.INT32_MAX}]")
    if num_threads is not None and (
        type(num_threads) is not int or not (1 <= num_threads <= solver_mod.INT32_MAX)
    ):
        raise ValueError(f"num_threads must be None or an int in [1, {solver_mod.INT32_MAX}]")
    if (
        num_threads is not None
        and batch_per_thread is not None
        and num_threads * batch_per_thread > solver_mod.INT32_MAX
    ):
        raise ValueError("total_walks (num_threads * batch_per_thread) exceeds 32-bit device addressing limits")
    if type(steps_per_call) is not int or not (1 <= steps_per_call <= UINT32_MAX):
        raise ValueError(f"steps_per_call must be an int in [1, {UINT32_MAX}]")
    if lease_seeds is not None and (type(lease_seeds) is not int or lease_seeds < 1):
        raise ValueError("lease_seeds must be None or an int >= 1")
    ckpt_sec = float(
        _validate_positive_finite("checkpoint_interval_sec", checkpoint_interval_sec, min_val=0.0, allow_none=False, inclusive_min=True)
    )
    hb_sec = float(
        _validate_positive_finite("heartbeat_interval_sec", heartbeat_interval_sec, min_val=0.0, allow_none=False, inclusive_min=False)
    )
    if type(spool_flush_dps) is not int or spool_flush_dps < 1:
        raise ValueError("spool_flush_dps must be an int >= 1")
    flush_sec = float(
        _validate_positive_finite("spool_flush_interval_sec", spool_flush_interval_sec, min_val=0.0, allow_none=False, inclusive_min=True)
    )
    min_pwr = _validate_positive_finite("min_power_limit_watts", min_power_limit_watts, min_val=0.0)
    min_bps = _validate_positive_finite("min_raw_bps", min_raw_bps, min_val=0.0)
    probe_sec = float(
        _validate_positive_finite(
            "throughput_probe_sec",
            throughput_probe_sec,
            min_val=0.25,
            max_val=120.0,
            allow_none=False,
            inclusive_min=True,
        )
    )
    status_sec = _validate_positive_finite(
        "status_interval_sec",
        status_interval_sec,
        min_val=0.0,
        allow_none=True,
        inclusive_min=True,
    )
    if status_sec == 0.0:
        status_sec = 0.0
    if worker_id is not None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("worker_id must be None or a non-empty string")
        CoordinatorState._validate_worker_id(worker_id.strip()[:128])
    norm_team = CoordinatorState._validate_team(team)
    return ckpt_sec, hb_sec, flush_sec, min_pwr, min_bps, probe_sec, status_sec, norm_team


def check_spot_gpu_health(
    device_id: int,
    w: int = DEFAULT_DP_WIDTH,
    q_point: tuple[int, int] = ECCP131_Q_POINT,
    tag: bytes = b"eccp131-v1",
    min_power_limit_watts: float | None = None,
    min_raw_bps: float | None = None,
    throughput_probe_sec: float = 5.0,
    batch_per_thread: int | None = None,
    num_threads: int | None = None,
    steps_per_call: int = DEFAULT_STEPS_PER_CALL,
    stop_event: threading.Event | None = None,
    backend: str = "cuda",
) -> dict:
    """Validate optional board power limit (`nvidia-smi` on CUDA with 10s timeout &
    CUDA_VISIBLE_DEVICES remapping), run a GPU vs C11 bit-exact boot self-test, and
    optionally measure sustained full-GPU raw throughput (`min_raw_bps`, in billions
    of raw steps/sec) on `device_id` before leasing work."""
    resolved_backend = resolve_gpu_backend(backend)
    if type(device_id) is not int or not (0 <= device_id <= solver_mod.INT32_MAX):
        raise ValueError(f"device_id must be an int in [0, {solver_mod.INT32_MAX}]")
    if type(w) is not int or not (1 <= w <= 63):
        raise ValueError("w must be an int in [1, 63]")
    if not isinstance(tag, (bytes, bytearray)):
        raise TypeError("tag must be bytes")
    tag = bytes(tag)
    solver_mod._validate_q_point(q_point)
    min_power_limit_watts = _validate_positive_finite("min_power_limit_watts", min_power_limit_watts, min_val=0.0)
    min_raw_bps = _validate_positive_finite("min_raw_bps", min_raw_bps, min_val=0.0)
    throughput_probe_sec = float(
        _validate_positive_finite(
            "throughput_probe_sec",
            throughput_probe_sec,
            min_val=0.25,
            max_val=120.0,
            allow_none=False,
            inclusive_min=True,
        )
    )
    if batch_per_thread is not None and (
        type(batch_per_thread) is not int or not (1 <= batch_per_thread <= solver_mod.INT32_MAX)
    ):
        raise ValueError(f"batch_per_thread must be None or an int in [1, {solver_mod.INT32_MAX}]")
    if num_threads is not None and (
        type(num_threads) is not int or not (1 <= num_threads <= solver_mod.INT32_MAX)
    ):
        raise ValueError(f"num_threads must be None or an int in [1, {solver_mod.INT32_MAX}]")
    if (
        num_threads is not None
        and batch_per_thread is not None
        and num_threads * batch_per_thread > solver_mod.INT32_MAX
    ):
        raise ValueError("total_walks (num_threads * batch_per_thread) exceeds 32-bit device addressing limits")
    if type(steps_per_call) is not int or not (1 <= steps_per_call <= UINT32_MAX):
        raise ValueError(f"steps_per_call must be an int in [1, {UINT32_MAX}]")

    if stop_event is not None and stop_event.is_set():
        return {
            "backend": resolved_backend,
            "device_id": device_id,
            "device_name": "",
            "is_warpspec": False,
            "compute_cap": None,
            "power_limit_watts": None,
            "measured_raw_bps": None,
            "batch_per_thread": batch_per_thread,
            "num_threads": num_threads,
            "stopped": True,
        }

    pwr_limit = None
    if min_power_limit_watts is not None:
        if resolved_backend != "cuda":
            raise SpotGpuHealthError(
                f"--min-power-limit-watts requires CUDA nvidia-smi and is not supported on {_BACKEND_LABELS[resolved_backend]} backend"
            )
        smi_target = _resolve_nvidia_smi_target(device_id)
        smi_env = solver_mod._sanitized_external_env()
        try:
            out = subprocess.check_output(
                [
                    solver_mod._find_nvidia_smi(),
                    "-i",
                    smi_target,
                    "--query-gpu=power.limit",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10.0,
                env=smi_env,
            ).strip()
            pwr_limit = float(out.splitlines()[0].strip())
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            raise SpotGpuHealthError(
                f"GPU {device_id} ({smi_target}) power limit query failed: {exc}"
            ) from exc
        if not math.isfinite(pwr_limit) or pwr_limit < min_power_limit_watts:
            raise SpotGpuHealthError(
                f"GPU {device_id} ({smi_target}) power limit {pwr_limit} W is below required {min_power_limit_watts} W"
            )

    if stop_event is not None and stop_event.is_set():
        return {
            "backend": resolved_backend,
            "device_id": device_id,
            "device_name": "",
            "is_warpspec": False,
            "compute_cap": None,
            "power_limit_watts": pwr_limit,
            "measured_raw_bps": None,
            "batch_per_thread": batch_per_thread,
            "num_threads": num_threads,
            "stopped": True,
        }

    table = build_eccp131_table(q_point=q_point, tag=tag)
    if resolved_backend == "metal":
        solver_cls = solver_mod.EccP131MetalSolver
        n_thr, b_thr = 64, 16
        sample_slots = (0, 1, 31, 32, 63, 64 * 7 + 17, 64 * 8, 64 * 15 + 63)
        backend_label = "Metal"
    elif resolved_backend == "vulkan":
        solver_cls = solver_mod.EccP131VulkanSolver
        n_thr, b_thr = 64, 16
        sample_slots = (0, 1, 31, 32, 63, 64 * 7 + 17, 64 * 8, 64 * 15 + 63)
        backend_label = "Vulkan"
    else:
        solver_cls = solver_mod.EccP131CudaSolver
        n_thr, b_thr = 480, 12  # Full 1-CTA 15+1 WarpSpec configuration (5,760 walks)
        sample_slots = (0, 1, 31, 32, 224, 479, 480 * 5 + 17, 480 * 6, 480 * 6 + 320, 480 * 11 + 479)
        backend_label = "CUDA"
    seeds = iter(range(10_000, 10_000 + n_thr * b_thr + 64))
    try:
        with solver_cls(
            w=w,
            num_threads=n_thr,
            batch_per_thread=b_thr,
            q_point=q_point,
            tag=tag,
            rng_t=seeds.__next__,
            init_walks=True,
            device_id=device_id,
            track_collisions=False,
        ) as s:
            s.step(64, auto_replace=False)
            for idx in sample_slots:
                st = s.get_walk_state(idx)
                if st["steps"] < 1:
                    raise SpotGpuHealthError(f"GPU {device_id} self-test made zero progress on slot {idx}")
                ref = replay_walk_fast(10_000 + idx, st["steps"], table, w, q_point=q_point, tag=tag)
                if ref is None or (st["x"], st["y"], st["branch_j"]) != (ref[0], ref[1], ref[4]):
                    raise SpotGpuHealthError(f"GPU {device_id} failed bit-exact boot self-test on slot {idx}")
            res_batch = batch_per_thread
            res_threads = num_threads
            s_lib = getattr(s, "lib", None)
            if s_lib is not None:
                if res_batch is None:
                    try:
                        if resolved_backend == "metal":
                            res_batch = solver_mod.eccp131_metal_recommended_batch_for_device(device_id=device_id, lib=s_lib)
                        elif resolved_backend == "vulkan":
                            res_batch = solver_mod.eccp131_vulkan_recommended_batch_for_device(device_id=device_id, lib=s_lib)
                        else:
                            res_batch = solver_mod.eccp131_cuda_recommended_batch_for_device(device_id=device_id, lib=s_lib)
                    except Exception:
                        pass
                rec_thr_attr = (
                    "eccp131_metal_recommended_threads_for_device"
                    if resolved_backend == "metal"
                    else (
                        "eccp131_vulkan_recommended_threads_for_device"
                        if resolved_backend == "vulkan"
                        else "eccp131_cuda_recommended_threads_for_device"
                    )
                )
                if res_threads is None and hasattr(s_lib, rec_thr_attr):
                    try:
                        rt = int(getattr(s_lib, rec_thr_attr)(device_id))
                        if rt > 0:
                            res_threads = rt
                    except Exception:
                        pass
            compute_cap = None
            if resolved_backend == "cuda" and s_lib is not None and hasattr(s_lib, "eccp131_cuda_device_compute_cap"):
                try:
                    cc_val = int(s_lib.eccp131_cuda_device_compute_cap(device_id))
                    if cc_val > 0:
                        compute_cap = cc_val
                except Exception:
                    pass
            info = {
                "backend": resolved_backend,
                "device_id": s.device_id,
                "device_name": s.device_name,
                "is_warpspec": s.is_warpspec,
                "compute_cap": compute_cap,
                "power_limit_watts": pwr_limit,
                "measured_raw_bps": None,
                "batch_per_thread": res_batch,
                "num_threads": res_threads,
                "stopped": False,
            }
    except SpotGpuHealthError:
        raise
    except (RuntimeError, OSError, ValueError) as exc:
        raise SpotGpuHealthError(f"GPU {device_id} {backend_label} boot self-test failed: {exc}") from exc

    if min_raw_bps is not None:
        if stop_event is not None and stop_event.is_set():
            info["stopped"] = True
            return info
        try:
            with solver_cls(
                w=w,
                num_threads=num_threads,
                batch_per_thread=batch_per_thread,
                q_point=q_point,
                tag=tag,
                init_walks=True,
                device_id=device_id,
                track_collisions=False,
            ) as probe:
                info["batch_per_thread"] = probe.batch_per_thread
                info["num_threads"] = probe.num_threads
                warmup_sec = min(2.0, throughput_probe_sec * 0.4)
                t_w0 = time.monotonic()
                while True:
                    if stop_event is not None and stop_event.is_set():
                        info["stopped"] = True
                        return info
                    probe.step(steps_per_call, auto_replace=True)
                    if stop_event is not None and stop_event.is_set():
                        info["stopped"] = True
                        return info
                    if (time.monotonic() - t_w0) >= warmup_sec:
                        break
                steps0 = probe.steps_done
                t0 = time.monotonic()
                while True:
                    if stop_event is not None and stop_event.is_set():
                        info["stopped"] = True
                        return info
                    probe.step(steps_per_call, auto_replace=True)
                    if stop_event is not None and stop_event.is_set():
                        info["stopped"] = True
                        return info
                    if (time.monotonic() - t0) >= throughput_probe_sec:
                        break
                dt = time.monotonic() - t0
                steps_delta = probe.steps_done - steps0
                measured_bps = (float(steps_delta) / dt) / 1e9 if dt > 0.0 else 0.0
                info["measured_raw_bps"] = measured_bps
                if (
                    steps_delta <= 0
                    or dt <= 0.0
                    or not math.isfinite(measured_bps)
                    or measured_bps < min_raw_bps
                ):
                    raise SpotGpuHealthError(
                        f"GPU {device_id} ({probe.device_name}, {probe.num_threads}t x B={probe.batch_per_thread}) "
                        f"measured {measured_bps:.3f} B raw steps/s over {dt:.2f}s, "
                        f"below required --min-raw-bps {min_raw_bps:.3f} B/s"
                    )
        except SpotGpuHealthError:
            raise
        except (RuntimeError, OSError, ValueError) as exc:
            raise SpotGpuHealthError(f"GPU {device_id} throughput probe failed: {exc}") from exc
    return info


ECCP131_EVENT_PREFIX = "ECCP131_EVENT "
_STDERR_LOCK = threading.Lock()


def _write_stderr_line(line: str) -> None:
    err = sys.stderr
    if err is None:
        return
    with _STDERR_LOCK:
        try:
            err.write(line + "\n")
            err.flush()
        except (OSError, ValueError):
            pass


def _emit_worker_event(enabled: bool, event_type: str, **fields: object) -> None:
    if not enabled:
        return
    payload: dict[str, object] = {"type": str(event_type), "ts": round(time.time(), 3)}
    for k, v in fields.items():
        if isinstance(v, float) and not math.isfinite(v):
            payload[k] = None
        else:
            payload[k] = v
    try:
        line = ECCP131_EVENT_PREFIX + json.dumps(
            payload, separators=(",", ":"), sort_keys=True, allow_nan=False
        )
    except (ValueError, TypeError):
        return
    _write_stderr_line(line)


def _start_stdin_stop_watcher(on_stop, stdin_stream=None) -> threading.Thread:
    """Watch stdin in a daemon thread; invoke ``on_stop()`` once on EOF or a stop command.

    Reads raw bytes when ``stream.buffer`` is available so undecodable platform-codepage
    bytes cannot abort the watcher, and never invokes ``on_stop()`` twice if it raises.
    """
    raw_stream = sys.stdin if stdin_stream is None else stdin_stream
    stream = getattr(raw_stream, "buffer", raw_stream)

    def _watch() -> None:
        if stream is None:
            return
        should_stop = False
        try:
            while True:
                line = stream.readline()
                if not line:
                    should_stop = True
                    break
                if isinstance(line, (bytes, bytearray)):
                    txt = bytes(line).decode("utf-8", errors="replace").strip()
                else:
                    txt = str(line).strip()
                if not txt:
                    continue
                low = txt.lower()
                if low in ("stop", "quit", "exit"):
                    should_stop = True
                    break
                if txt.startswith("{"):
                    try:
                        obj = json.loads(txt)
                    except ValueError:
                        continue
                    if isinstance(obj, dict) and str(obj.get("cmd", "")).strip().lower() in ("stop", "quit", "exit"):
                        should_stop = True
                        break
        except (OSError, ValueError):
            should_stop = True
        if should_stop:
            try:
                on_stop()
            except Exception:
                pass

    t = threading.Thread(target=_watch, name="eccp131-stdin-ctl", daemon=True)
    t.start()
    return t


class DistributedLeaseWorker:
    """Single-GPU (or CPU-sim) lease worker with store-and-forward `.dpbin` spooling,
    SHA-256-linked live slot checkpoints, and checkpoint-first `SIGTERM` preemption shutdown."""

    def __init__(
        self,
        coordinator_url: str,
        work_dir: str | Path,
        worker_id: str | None = None,
        team: str | None = None,
        auth_token: str | None = None,
        device_id: int = 0,
        batch_per_thread: int | None = None,
        num_threads: int | None = None,
        steps_per_call: int = DEFAULT_STEPS_PER_CALL,
        lease_seeds: int | None = None,
        checkpoint_interval_sec: float = 300.0,
        heartbeat_interval_sec: float = 60.0,
        spool_flush_dps: int = 256,
        spool_flush_interval_sec: float = 30.0,
        min_power_limit_watts: float | None = None,
        min_raw_bps: float | None = None,
        throughput_probe_sec: float = 5.0,
        status_interval_sec: float | None = None,
        engine_factory=None,
        transport=None,
        allow_insecure_http: bool = False,
        backend: str = "auto",
        async_net_io: bool | None = None,
        emit_events: bool = False,
        remote_checkpoint: bool = False,
        remote_ckpt_bucket: str | None = None,
    ):
        if remote_checkpoint and not auth_token:
            raise ValueError("--remote-checkpoint requires --auth-token (or ECCP131_AUTH_TOKEN)")
        if remote_ckpt_bucket is not None:
            RemoteCheckpointLocker._validate_bucket(remote_ckpt_bucket)
        if not isinstance(backend, str) or backend not in VALID_GPU_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_GPU_BACKENDS}, got {backend!r}")
        if type(device_id) is not int or not (0 <= device_id <= solver_mod.INT32_MAX):
            raise ValueError(f"device_id must be an int in [0, {solver_mod.INT32_MAX}]")
        (
            ckpt_sec,
            hb_sec,
            flush_sec,
            min_power_limit_watts,
            min_raw_bps,
            throughput_probe_sec,
            status_sec,
            norm_team,
        ) = _validate_worker_config(
            batch_per_thread=batch_per_thread,
            num_threads=num_threads,
            steps_per_call=steps_per_call,
            lease_seeds=lease_seeds,
            checkpoint_interval_sec=checkpoint_interval_sec,
            heartbeat_interval_sec=heartbeat_interval_sec,
            spool_flush_dps=spool_flush_dps,
            spool_flush_interval_sec=spool_flush_interval_sec,
            min_power_limit_watts=min_power_limit_watts,
            min_raw_bps=min_raw_bps,
            throughput_probe_sec=throughput_probe_sec,
            status_interval_sec=status_interval_sec,
            worker_id=worker_id,
            team=team,
        )

        self.client = CoordinatorClient(
            coordinator_url,
            auth_token=auth_token,
            transport=transport,
            allow_insecure_http=allow_insecure_http,
        )
        self.work_dir = Path(work_dir).expanduser()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        host_short = _sanitize_hostname_prefix(socket.gethostname(), max_len=32)
        raw_wid = (worker_id.strip() if worker_id else f"{host_short}-gpu{device_id}")[:128]
        self.worker_id = CoordinatorState._validate_worker_id(raw_wid)
        self.team = norm_team
        self.device_id = device_id
        self.backend = backend
        self._resolved_backend: str | None = None if backend == "auto" else backend
        self._gpu_device_name: str | None = None
        self._gpu_is_warpspec: bool | None = None
        self._gpu_compute_cap: int | None = None
        self.batch_per_thread = batch_per_thread
        self.num_threads = num_threads
        self._resolved_batch_per_thread = batch_per_thread
        self._resolved_num_threads = num_threads
        self.steps_per_call = steps_per_call
        self.lease_seeds = lease_seeds
        self.checkpoint_interval_sec = ckpt_sec
        self.heartbeat_interval_sec = hb_sec
        self.spool_flush_dps = spool_flush_dps
        self.spool_flush_interval_sec = flush_sec
        self.min_power_limit_watts = min_power_limit_watts
        self.min_raw_bps = min_raw_bps
        self.throughput_probe_sec = throughput_probe_sec
        self.status_interval_sec = (
            float(status_sec)
            if status_sec is not None
            else (DEFAULT_STATUS_INTERVAL_SEC if engine_factory is None else 0.0)
        )
        self.engine_factory = engine_factory
        self.async_net_io = (engine_factory is None) if async_net_io is None else bool(async_net_io)
        self.emit_events = bool(emit_events)
        self.remote_checkpoint = bool(remote_checkpoint)
        self._remote_ckpt_bucket_override = remote_ckpt_bucket
        self._remote_ckpt_bucket: str | None = remote_ckpt_bucket
        self._remote_ckpt_id: str | None = None
        self._remote_ckpt_gen: int | None = None
        self._remote_ckpt_fenced: bool = False
        self._remote_ckpt_retry_at: float = 0.0
        self._remote_ckpt_fail_count: int = 0
        self.remote_ckpt_sidecar_path = self.work_dir / f"remote_ckpt_gpu{device_id}.json"
        self._remote_ckpt_lock = threading.Lock()
        self._remote_upload_io_lock = threading.Lock()
        self._remote_ckpt_pending: tuple[Path, Path, str, str] | None = None
        self._remote_ckpt_seq = 0
        self._remote_ckpt_nonce = secrets.token_hex(4)
        self._remote_ckpt_wake = threading.Event()
        self._remote_ckpt_stop = threading.Event()
        if self.remote_checkpoint:
            if ckpt_sec >= REMOTE_CKPT_TTL_SEC * 0.5:
                _write_stderr_line(
                    f"[eccp131] WARNING: --checkpoint-interval-sec={ckpt_sec:.0f}s >= "
                    f"{REMOTE_CKPT_TTL_SEC * 0.5:.0f}s (half of remote TTL); active slots may be reclaimed!"
                )
            stale_pfx = f".remote_up_gpu{device_id}_"
            try:
                for p in self.work_dir.iterdir():
                    if p.name.startswith(stale_pfx):
                        self._unlink_quiet(p)
            except OSError:
                pass

        self.spooler = StoreAndForwardSpooler(self.work_dir / f"spool_gpu{device_id}", self.client)
        self.slot_ckpt_path = self.work_dir / f"slots_gpu{device_id}.ckpt"
        self.lease_meta_path = self.work_dir / f"lease_gpu{device_id}.json"
        self._stop_event = threading.Event()
        self._net_lock = threading.Lock()
        self._next_net_retry_t = 0.0
        self._net_fail_count = 0
        self._net_down_logged = False
        self._resume_expired_ranges: list[tuple[int, int]] = []

    def _worker_tag(self) -> str:
        wid = _sanitize_log_text(self.worker_id, max_len=128)
        sfx = f"-gpu{self.device_id}"
        return wid if wid.endswith(sfx) else f"{wid}[gpu{self.device_id}]"

    def _log(self, msg: str) -> None:
        if self.status_interval_sec <= 0.0:
            return
        _write_stderr_line(f"[eccp131] {msg}")

    def _emit_event(self, event_type: str, **fields: object) -> None:
        _emit_worker_event(
            self.emit_events,
            event_type,
            device_id=self.device_id,
            backend=self._resolved_backend or self.backend,
            worker_id=self.worker_id,
            **fields,
        )

    def request_stop(self) -> None:
        self._stop_event.set()

    def _get_next_net_retry_t(self) -> float:
        with self._net_lock:
            return self._next_net_retry_t

    def _record_net_failure(self) -> None:
        log_down = False
        with self._net_lock:
            self._net_fail_count += 1
            delay = min(30.0, 0.5 * (2 ** min(self._net_fail_count - 1, 6)))
            self._next_net_retry_t = time.monotonic() + delay
            if not self._net_down_logged:
                self._net_down_logged = True
                log_down = True
        if log_down:
            self._log(
                f"{self._worker_tag()} | Coordinator unreachable; spooling DPs locally and retrying in background"
            )
            self._emit_event("net_status", online=False, uploaded_dps=self.spooler.uploaded_dps)

    def _record_net_success(self) -> None:
        log_up = False
        with self._net_lock:
            self._net_fail_count = 0
            self._next_net_retry_t = 0.0
            if self._net_down_logged:
                self._net_down_logged = False
                log_up = True
        if log_up:
            self._log(
                f"{self._worker_tag()} | Coordinator connection restored "
                f"(DPs uploaded: {self.spooler.uploaded_dps:,})"
            )
            self._emit_event("net_status", online=True, uploaded_dps=self.spooler.uploaded_dps)

    def _try_upload_spool_nonblocking(self) -> bool:
        if time.monotonic() < self._get_next_net_retry_t():
            return False
        try:
            sent = self.spooler.flush_pending(max_retries=0, max_wall_sec=5.0)
            if sent > 0:
                self._record_net_success()
            return True
        except CoordinatorHTTPError as exc:
            if exc.status_code == 403 and _is_coordinator_json_error(exc.body):
                raise
            self._record_net_failure()
            return False
        except Exception:
            self._record_net_failure()
            return False

    def _acquire_one_lease(
        self, campaign: dict | None = None, retry_transient: bool = False
    ) -> tuple[LeaseSeedAllocator | None, dict | None]:
        if self.lease_seeds is not None:
            req_seeds = self.lease_seeds
        else:
            default_thr = 16384 if self._resolved_backend in ("metal", "vulkan") else 81600
            default_b = (
                32
                if self._resolved_backend == "metal"
                else (16 if self._resolved_backend == "vulkan" else solver_mod.ADA_SM89_BATCH_PER_THREAD)
            )
            est_thr = (
                self._resolved_num_threads
                if self._resolved_num_threads is not None
                else (8 if self.engine_factory is not None else default_thr)
            )
            est_b = (
                self._resolved_batch_per_thread
                if self._resolved_batch_per_thread is not None
                else (4 if self.engine_factory is not None else default_b)
            )
            est_walks = est_thr * est_b
            req_seeds = max(est_walks * 16, 4096)
            if campaign is not None:
                if type(campaign.get("max_lease_seeds")) is int and campaign["max_lease_seeds"] >= 1:
                    req_seeds = min(req_seeds, int(campaign["max_lease_seeds"]))
                if (not self.client.auth_token and
                        type(campaign.get("max_untrusted_lease_seeds")) is int and
                        campaign["max_untrusted_lease_seeds"] >= 1):
                    req_seeds = min(req_seeds, int(campaign["max_untrusted_lease_seeds"]))

        gpu_info: dict = {
            "device_id": self.device_id,
            "platform": f"{sys.platform}/{platform.machine()}"[:64],
            "worker_version": _worker_build_version(),
        }
        if self._resolved_backend is not None:
            gpu_info["backend"] = self._resolved_backend
        if self._gpu_device_name is not None:
            gpu_info["device_name"] = self._gpu_device_name
        if self._gpu_is_warpspec is not None:
            gpu_info["is_warpspec"] = self._gpu_is_warpspec
        if self._gpu_compute_cap is not None:
            gpu_info["compute_cap"] = self._gpu_compute_cap
        if self._resolved_num_threads is not None and self._resolved_batch_per_thread is not None:
            gpu_info["total_walks"] = self._resolved_num_threads * self._resolved_batch_per_thread

        max_attempts = 30 if retry_transient else 1
        acq = None
        for attempt in range(max_attempts):
            if retry_transient and self._stop_event.is_set():
                raise StopIteration("Worker stop requested during lease rotation")
            try:
                acq = self.client.acquire_lease(
                    worker_id=self.worker_id,
                    requested_seeds=req_seeds,
                    gpu_info=gpu_info,
                    team=self.team,
                )
                break
            except CoordinatorHTTPError as exc:
                is_transient = (
                    exc.status_code in (408, 429)
                    or exc.status_code >= 500
                    or (exc.status_code in (403, 404, 409) and not _is_coordinator_json_error(exc.body))
                )
                if not retry_transient or not is_transient or attempt + 1 >= max_attempts:
                    raise
                delay = min(30.0, 0.25 * (2 ** min(attempt, 7)))
                if self._stop_event.wait(delay):
                    raise StopIteration("Worker stop requested during lease rotation") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if not retry_transient or attempt + 1 >= max_attempts:
                    raise
                delay = min(30.0, 0.25 * (2 ** min(attempt, 7)))
                if self._stop_event.wait(delay):
                    raise StopIteration("Worker stop requested during lease rotation") from exc

        if acq is None or acq.get("solved") or acq.get("lease") is None:
            self.spooler.campaign_solved = True
            return None, (acq.get("campaign") if isinstance(acq, dict) else campaign)
        self._record_net_success()
        lease_alloc = LeaseSeedAllocator(acq["lease"])
        if retry_transient:
            self._log(
                f"{self._worker_tag()} | Rotated to lease={lease_alloc.lease_id[:8]} "
                f"({lease_alloc.remaining:,} seeds)"
            )
        return lease_alloc, acq["campaign"]

    def _release_saved_leases_best_effort(self, entries) -> None:
        for entry in entries:
            try:
                self.client.release(
                    lease_id=entry["lease_id"],
                    lease_token=entry["lease_token"],
                    seed_cursor=int(entry["cursor"]),
                )
            except Exception:
                pass

    def _try_resume_saved_leases(self, campaign: dict) -> tuple[MultiLeaseSeedAllocator | None, bool]:
        self._resume_expired_ranges = []
        if not (self.lease_meta_path.exists() and self.slot_ckpt_path.exists()):
            return None, False
        try:
            doc = json.loads(self.lease_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._clear_worker_checkpoint()
            return None, False

        raw_leases = doc.get("leases")
        if (doc.get("cfg_digest_hex") != campaign["cfg_digest_hex"] or
                not isinstance(raw_leases, list) or not raw_leases):
            self._release_saved_leases_best_effort(raw_leases if isinstance(raw_leases, list) else ())
            self._clear_worker_checkpoint()
            return None, False

        # Verify cryptographic SHA-256 link between lease_gpu{id}.json and slots_gpu{id}.ckpt
        # to detect a torn crash between the two checkpoint writes!
        exp_ckpt_sha = doc.get("slot_ckpt_sha256")
        if not isinstance(exp_ckpt_sha, str) or not hmac.compare_digest(
            _sha256_file(self.slot_ckpt_path), exp_ckpt_sha
        ):
            self._release_saved_leases_best_effort(raw_leases)
            self._clear_worker_checkpoint()
            return None, False

        restored: list[LeaseSeedAllocator] = []
        expired_ranges: list[tuple[int, int]] = []
        for entry in raw_leases:
            hb = None
            lease_expired = False
            for attempt in range(3):
                try:
                    hb = self.client.heartbeat(
                        lease_id=entry["lease_id"],
                        lease_token=entry["lease_token"],
                        seed_cursor=int(entry["cursor"]),
                        steps_delta=0,
                        team=self.team,
                    )
                    break
                except CoordinatorHTTPError as exc:
                    if exc.status_code == 403 and _is_coordinator_json_error(exc.body):
                        # Terminal worker ban / auth revocation: discard stale checkpoint cleanly
                        self._release_saved_leases_best_effort(raw_leases)
                        self._clear_worker_checkpoint()
                        return None, False
                    if exc.status_code in (404, 409) and _is_coordinator_json_error(exc.body):
                        # Single saved lease expired: preserve any other live leases & evict only its slots
                        expired_ranges.append((int(entry["seed_lo"]), int(entry["seed_hi"])))
                        lease_expired = True
                        break
                    if attempt == 2:
                        raise
                    if self._stop_event.wait(0.25 * (2 ** attempt)):
                        return None, False
                except Exception:
                    if attempt == 2:
                        raise
                    if self._stop_event.wait(0.25 * (2 ** attempt)):
                        return None, False

            if lease_expired:
                continue
            if hb is None or hb.get("solved"):
                if hb is not None and hb.get("solved"):
                    self.spooler.campaign_solved = True
                return None, False
            alloc = LeaseSeedAllocator(
                {
                    "lease_id": entry["lease_id"],
                    "lease_token": entry["lease_token"],
                    "seed_lo": int(entry["seed_lo"]),
                    "seed_hi": int(entry["seed_hi"]),
                    "confirmed_cursor": max(int(entry["cursor"]), int(hb["confirmed_cursor"])),
                    "max_batch_dps": int(entry.get("max_batch_dps", 4096)),
                    "exhausted_steps_anchor": entry.get("exhausted_steps_anchor"),
                }
            )
            seq_init = max(int(entry.get("last_batch_seq", 0)), int(hb.get("last_batch_seq", 0)))
            self.spooler.set_lease_initial_seq(alloc.lease_id, seq_init)
            restored.append(alloc)

        if not restored:
            self._clear_worker_checkpoint()
            return None, False

        self._resume_expired_ranges = expired_ranges
        if self.remote_checkpoint:
            with self._remote_ckpt_lock:
                need_sidecar = self._remote_ckpt_id is None
            if need_sidecar and self.remote_ckpt_sidecar_path.is_file():
                try:
                    sc = json.loads(self.remote_ckpt_sidecar_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    sc = None
                if isinstance(sc, dict) and sc.get("cfg_digest_hex") == campaign["cfg_digest_hex"]:
                    sc_cid = sc.get("ckpt_id")
                    sc_gen = sc.get("gen")
                    sc_bkt = sc.get("bucket")
                    if isinstance(sc_cid, str) and REMOTE_CKPT_ID_RE.match(sc_cid):
                        with self._remote_ckpt_lock:
                            if self._remote_ckpt_id is None:
                                self._remote_ckpt_id = sc_cid
                                self._remote_ckpt_gen = int(sc_gen) if type(sc_gen) is int and sc_gen >= 0 else None
                                if isinstance(sc_bkt, str) and REMOTE_CKPT_BUCKET_RE.match(sc_bkt):
                                    self._remote_ckpt_bucket = sc_bkt
        multi = MultiLeaseSeedAllocator(
            restored,
            lambda: self._acquire_one_lease(campaign=campaign, retry_transient=True)[0],
        )
        multi.per_slot_steps_executed = int(doc.get("per_slot_steps_executed", 0))
        return multi, True

    def _compute_remote_ckpt_bucket(self, engine=None) -> str:
        if self._remote_ckpt_bucket_override:
            return self._remote_ckpt_bucket_override
        b_raw = re.sub(r"[^a-z0-9]+", "-", (self._resolved_backend or self.backend or "auto").lower()).strip("-") or "auto"
        dev_raw = (
            self._gpu_device_name
            or (getattr(engine, "device_name", None) if engine is not None else None)
            or "generic"
        )
        dev_norm = re.sub(r"[^a-z0-9]+", "-", str(dev_raw).lower()).strip("-")[:64] or "generic"
        n_thr = (
            getattr(engine, "num_threads", None)
            if engine is not None
            else self._resolved_num_threads
        )
        b_thr = (
            getattr(engine, "batch_per_thread", None)
            if engine is not None
            else self._resolved_batch_per_thread
        )
        if n_thr is not None and b_thr is not None:
            geom_tag = f"{int(n_thr)}x{int(b_thr)}"
        elif engine is not None and getattr(engine, "total_walks", None):
            geom_tag = str(int(engine.total_walks))
        else:
            geom_tag = "0"
        return f"{b_raw}-{dev_norm}-{geom_tag}"[:128]

    @staticmethod
    def _unlink_quiet(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _stage_remote_ckpt_upload(self, ckpt_sha: str, bucket: str) -> None:
        with self._remote_ckpt_lock:
            if self._remote_ckpt_fenced:
                return
        if not (self.lease_meta_path.is_file() and self.slot_ckpt_path.is_file()):
            return
        with self._remote_ckpt_lock:
            self._remote_ckpt_seq += 1
            seq = self._remote_ckpt_seq
        meta_snap = self.work_dir / f".remote_up_gpu{self.device_id}_{os.getpid()}_{self._remote_ckpt_nonce}_{seq}.meta"
        ckpt_snap = self.work_dir / f".remote_up_gpu{self.device_id}_{os.getpid()}_{self._remote_ckpt_nonce}_{seq}.ckpt"
        try:
            try:
                os.link(self.lease_meta_path, meta_snap)
            except OSError:
                shutil.copyfile(self.lease_meta_path, meta_snap)
            try:
                os.link(self.slot_ckpt_path, ckpt_snap)
            except OSError:
                shutil.copyfile(self.slot_ckpt_path, ckpt_snap)
        except OSError:
            self._unlink_quiet(meta_snap)
            self._unlink_quiet(ckpt_snap)
            return
        old_pending: tuple[Path, Path, str, str] | None = None
        with self._remote_ckpt_lock:
            old_pending = self._remote_ckpt_pending
            self._remote_ckpt_pending = (meta_snap, ckpt_snap, ckpt_sha, bucket)
        if old_pending is not None:
            self._unlink_quiet(old_pending[0])
            self._unlink_quiet(old_pending[1])
        self._remote_ckpt_wake.set()

    def _persist_remote_ckpt_sidecar(
        self, ckpt_id: str, gen: int | None, bucket: str | None, cfg_digest_hex: str
    ) -> None:
        try:
            _atomic_write_json(
                self.remote_ckpt_sidecar_path,
                {
                    "version": 1,
                    "ckpt_id": ckpt_id,
                    "gen": gen,
                    "bucket": bucket,
                    "cfg_digest_hex": cfg_digest_hex,
                    "updated_at_unix": time.time(),
                },
                mode=0o600,
                compact=True,
            )
        except OSError:
            pass

    def _clear_remote_ckpt_state(self, *, clear_fenced: bool = False, clear_pending: bool = False) -> None:
        leftover_pending: tuple[Path, Path, str, str] | None = None
        with self._remote_ckpt_lock:
            self._remote_ckpt_id = None
            self._remote_ckpt_gen = None
            if clear_fenced:
                self._remote_ckpt_fenced = False
                self._remote_ckpt_retry_at = 0.0
                self._remote_ckpt_fail_count = 0
            if clear_pending:
                leftover_pending = self._remote_ckpt_pending
                self._remote_ckpt_pending = None
        if leftover_pending is not None:
            self._unlink_quiet(leftover_pending[0])
            self._unlink_quiet(leftover_pending[1])
        self._unlink_quiet(self.remote_ckpt_sidecar_path)

    def _upload_remote_ckpt_once(
        self,
        meta_path: Path,
        ckpt_path: Path,
        ckpt_sha: str,
        bucket: str,
        *,
        park: bool,
        cfg_digest_hex: str = "",
        timeout_sec: float = 30.0,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        with self._remote_upload_io_lock:
            with self._remote_ckpt_lock:
                if self._remote_ckpt_fenced:
                    return False
                cur_id = self._remote_ckpt_id
                cur_gen = self._remote_ckpt_gen
            t_up0 = time.monotonic()
            for attempt in range(2):
                try:
                    resp = self.client.upload_remote_checkpoint(
                        cur_id,
                        bucket,
                        self.worker_id,
                        meta_path,
                        ckpt_path,
                        ckpt_sha,
                        park=park,
                        expected_gen=cur_gen,
                        timeout_sec=timeout_sec,
                        cancel_event=cancel_event,
                    )
                    new_id = resp.get("ckpt_id")
                    new_gen = resp.get("gen")
                    with self._remote_ckpt_lock:
                        if isinstance(new_id, str) and REMOTE_CKPT_ID_RE.match(new_id):
                            self._remote_ckpt_id = new_id
                        if type(new_gen) is int and new_gen >= 0:
                            self._remote_ckpt_gen = new_gen
                        saved_id = self._remote_ckpt_id
                        saved_gen = self._remote_ckpt_gen
                    if saved_id is not None and not park and cfg_digest_hex:
                        self._persist_remote_ckpt_sidecar(saved_id, saved_gen, bucket, cfg_digest_hex)
                    with self._remote_ckpt_lock:
                        self._remote_ckpt_retry_at = 0.0
                        self._remote_ckpt_fail_count = 0
                    return True
                except InterruptedError:
                    return False
                except CoordinatorHTTPError as exc:
                    if exc.status_code == 404 and cur_id is not None and attempt == 0:
                        cur_id = None
                        cur_gen = None
                        self._clear_remote_ckpt_state()
                        continue
                    if exc.status_code == 409 and cur_id is not None:
                        self._log(
                            f"{self._worker_tag()} | Remote slot checkpoint {cur_id[:8]} "
                            f"reclaimed/conflict (HTTP 409); fencing & scheduling lease rotation"
                        )
                        leftover_409: tuple[Path, Path, str, str] | None = None
                        with self._remote_ckpt_lock:
                            self._remote_ckpt_id = None
                            self._remote_ckpt_gen = None
                            self._remote_ckpt_fenced = True
                            self._remote_ckpt_retry_at = 0.0
                            self._remote_ckpt_fail_count = 0
                            leftover_409 = self._remote_ckpt_pending
                            self._remote_ckpt_pending = None
                        if leftover_409 is not None:
                            self._unlink_quiet(leftover_409[0])
                            self._unlink_quiet(leftover_409[1])
                        self._unlink_quiet(self.remote_ckpt_sidecar_path)
                        return False
                    with self._remote_ckpt_lock:
                        self._remote_ckpt_fail_count += 1
                        backoff_s = min(
                            self.checkpoint_interval_sec,
                            25.0 * (2 ** min(self._remote_ckpt_fail_count - 1, 3)),
                        )
                        self._remote_ckpt_retry_at = time.monotonic() + backoff_s
                    self._log(
                        f"{self._worker_tag()} | Remote slot checkpoint upload failed "
                        f"(HTTP {exc.status_code}, dt={time.monotonic() - t_up0:.1f}s); retry in {backoff_s:.0f}s"
                    )
                    return False
                except Exception as exc:
                    with self._remote_ckpt_lock:
                        self._remote_ckpt_fail_count += 1
                        backoff_s = min(
                            self.checkpoint_interval_sec,
                            25.0 * (2 ** min(self._remote_ckpt_fail_count - 1, 3)),
                        )
                        self._remote_ckpt_retry_at = time.monotonic() + backoff_s
                    self._log(
                        f"{self._worker_tag()} | Remote slot checkpoint upload error: "
                        f"{type(exc).__name__}: {_sanitize_log_text(str(exc), max_len=120)} "
                        f"(dt={time.monotonic() - t_up0:.1f}s, retry in {backoff_s:.0f}s)"
                    )
                    return False
            return False

    def _save_worker_checkpoint(self, solver, multi: MultiLeaseSeedAllocator, cfg_digest_hex: str) -> str:
        ret_sha = solver.save_slot_checkpoint(self.slot_ckpt_path)
        ckpt_sha = ret_sha if isinstance(ret_sha, str) and len(ret_sha) == 64 else _sha256_file(self.slot_ckpt_path)
        with multi._lock:
            leases_snap = list(multi.leases)
            steps_exec = multi.per_slot_steps_executed
        with self.spooler._lock:
            seq_snap = dict(self.spooler._seq_by_lease)
        leases_payload = [
            l_obj.to_dict(last_batch_seq=seq_snap.get(l_obj.lease_id, 0))
            for l_obj in leases_snap
        ]
        meta_doc = {
            "version": 3,
            "cfg_digest_hex": cfg_digest_hex,
            "slot_ckpt_sha256": ckpt_sha,
            "team": self.team,
            "per_slot_steps_executed": steps_exec,
            "leases": leases_payload,
            "saved_at_unix": time.time(),
        }
        _atomic_write_json(self.lease_meta_path, meta_doc, mode=0o600, compact=True)
        return ckpt_sha

    def _clear_worker_checkpoint(self) -> None:
        self.lease_meta_path.unlink(missing_ok=True)
        self.slot_ckpt_path.unlink(missing_ok=True)
        self.remote_ckpt_sidecar_path.unlink(missing_ok=True)

    def _retire_drained_leases(
        self,
        engine,
        multi: MultiLeaseSeedAllocator,
        max_steps: int,
        defer_releases: list[tuple[str, str, int]] | None = None,
    ) -> None:
        """Release any exhausted older leases once zero GPU/CPU slots still carry their seeds."""
        with multi._lock:
            if len(multi.leases) <= 1:
                return
        if defer_releases is None:
            if time.monotonic() < self._get_next_net_retry_t():
                return
            if not self._try_upload_spool_nonblocking():
                return
        with multi._lock:
            cur_leases = list(multi.leases)
            steps_exec = multi.per_slot_steps_executed
        to_release: list[LeaseSeedAllocator] = []
        for idx, l_obj in enumerate(cur_leases):
            is_last = idx == len(cur_leases) - 1
            if is_last or l_obj.remaining > 0 or self.spooler.has_pending_for_lease(l_obj.lease_id):
                continue
            drained = False
            if hasattr(engine, "has_active_seed_in_range"):
                drained = not engine.has_active_seed_in_range(l_obj.seed_lo, l_obj.seed_hi)
            elif l_obj.exhausted_steps_anchor is not None:
                drained = (steps_exec - l_obj.exhausted_steps_anchor) >= max_steps
            if drained:
                to_release.append(l_obj)
        if not to_release:
            return
        rel_ids = {l_obj.lease_id for l_obj in to_release}
        released_actual: list[LeaseSeedAllocator] = []
        with multi._lock:
            kept: list[LeaseSeedAllocator] = []
            for idx, l_obj in enumerate(multi.leases):
                is_last = idx == len(multi.leases) - 1
                if not is_last and l_obj.lease_id in rel_ids and l_obj.remaining <= 0:
                    released_actual.append(l_obj)
                else:
                    kept.append(l_obj)
            multi.leases = kept
        for l_obj in released_actual:
            if defer_releases is not None:
                with self._net_lock:
                    defer_releases.append((l_obj.lease_id, l_obj.lease_token, l_obj.cursor))
            else:
                try:
                    self.client.release(l_obj.lease_id, l_obj.lease_token, seed_cursor=l_obj.cursor)
                except Exception:
                    pass

    def _build_engine(self, campaign: dict, rng_t, init_walks: bool):
        w = int(campaign["w"])
        max_steps = int(campaign["max_steps"])
        q_point = (int(campaign["q_point_x_hex"], 16), int(campaign["q_point_y_hex"], 16))
        tag = bytes.fromhex(campaign["tag_hex"])
        if self.engine_factory is not None:
            return self.engine_factory(
                w=w,
                num_threads=self.num_threads,
                batch_per_thread=self.batch_per_thread,
                max_len=max_steps,
                q_point=q_point,
                tag=tag,
                rng_t=rng_t,
                init_walks=init_walks,
                device_id=self.device_id,
            )
        if self._resolved_backend == "metal":
            solver_cls = solver_mod.EccP131MetalSolver
        elif self._resolved_backend == "vulkan":
            solver_cls = solver_mod.EccP131VulkanSolver
        else:
            solver_cls = solver_mod.EccP131CudaSolver
        return solver_cls(
            w=w,
            num_threads=self.num_threads,
            batch_per_thread=self.batch_per_thread,
            max_len=max_steps,
            q_point=q_point,
            tag=tag,
            rng_t=rng_t,
            init_walks=init_walks,
            device_id=self.device_id,
            track_collisions=False,
        )

    def _spool_harvested_dps(
        self,
        dps: list[dict],
        multi: MultiLeaseSeedAllocator,
        unreported_steps: int,
        try_upload: bool = True,
    ) -> int:
        if not dps:
            return unreported_steps
        by_lease: dict[str, tuple[LeaseSeedAllocator, list[dict]]] = {}
        for dp in dps:
            owner = multi.find_lease_for_seed(dp["t"])
            if owner is None:
                # Never misattribute a DP to an unrelated lease (prevents false code=-3 strike!)
                continue
            pair = by_lease.get(owner.lease_id)
            if pair is None:
                by_lease[owner.lease_id] = (owner, [dp])
            else:
                pair[1].append(dp)
        if not by_lease:
            return unreported_steps
        sent_steps = min(unreported_steps, MAX_STEPS_DELTA)
        rem_steps = unreported_steps - sent_steps
        first_group = True
        for owner, grp_dps in by_lease.values():
            self.spooler.enqueue_dps(
                lease_id=owner.lease_id,
                lease_token=owner.lease_token,
                dps=grp_dps,
                seed_cursor=owner.cursor,
                steps_delta=sent_steps if first_group else 0,
                max_batch_dps=owner.max_batch_dps,
            )
            first_group = False
        if try_upload:
            self._try_upload_spool_nonblocking()
        return rem_steps

    def run(self, max_batches: int | None = None, release_on_stop: bool = False) -> dict:
        """Run the continuous lease-walk-spool loop until solved, stopped (`SIGTERM`), or `max_batches`."""
        safe_url = _safe_coord_url_for_log(self.client.base_url)
        tag_id = self._worker_tag()
        if self._stop_event.is_set():
            self._log(f"{tag_id} | Stopped before connecting")
            self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
            return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
        st0 = None
        for attempt in range(4):
            try:
                st0 = self.client.status()
                break
            except Exception:
                if self._stop_event.is_set():
                    self._log(f"{tag_id} | Stopped before connecting")
                    self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                    return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
                if attempt == 3:
                    raise
                if attempt == 0:
                    self._log(f"{tag_id} | Waiting for coordinator {safe_url} (retrying...)")
                if self._stop_event.wait(0.5 * (2 ** attempt)):
                    self._log(f"{tag_id} | Stopped before connecting")
                    self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                    return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
        if st0 is None or st0.get("solved"):
            self._log(f"{tag_id} | Campaign already solved on {safe_url}")
            self._emit_event("solved", session_steps=0, uploaded_dps=self.spooler.uploaded_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
            return {"solved": True, "batches_ran": 0, "uploaded_dps": 0}
        campaign = st0["campaign"]
        camp_wcfg = campaign.get("walk_config_magic")
        if type(camp_wcfg) is not int or camp_wcfg != WALK_CONFIG_MAGIC:
            raise RuntimeError(
                f"Worker walk_config mismatch with coordinator "
                f"(coordinator={camp_wcfg!r}, worker={WALK_CONFIG_MAGIC:#x}); "
                f"please upgrade to the latest eccp131-worker release."
            )
        q_point = (int(campaign["q_point_x_hex"], 16), int(campaign["q_point_y_hex"], 16))
        tag = bytes.fromhex(campaign["tag_hex"])

        if self._stop_event.is_set():
            self._log(f"{tag_id} | Stopped before starting search")
            self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
            return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
        team_part = f" | team={_sanitize_log_text(self.team, max_len=64)}" if self.team else ""
        if self.engine_factory is None:
            resolved_backend = resolve_gpu_backend(self.backend)
            self._resolved_backend = resolved_backend
            backend_label = _BACKEND_LABELS[resolved_backend]
            self._log(
                f"Connected to {safe_url} | w={int(campaign['w'])} | "
                f"worker={_sanitize_log_text(self.worker_id)}{team_part} | "
                f"GPU {self.device_id} ({backend_label}) - running boot self-test..."
            )
            health = check_spot_gpu_health(
                device_id=self.device_id,
                w=int(campaign["w"]),
                q_point=q_point,
                tag=tag,
                min_power_limit_watts=self.min_power_limit_watts,
                min_raw_bps=self.min_raw_bps,
                throughput_probe_sec=self.throughput_probe_sec,
                batch_per_thread=self.batch_per_thread,
                num_threads=self.num_threads,
                steps_per_call=self.steps_per_call,
                stop_event=self._stop_event,
                backend=resolved_backend,
            )
            if health.get("batch_per_thread") is not None:
                self._resolved_batch_per_thread = int(health["batch_per_thread"])
            if health.get("num_threads") is not None:
                self._resolved_num_threads = int(health["num_threads"])
            if health.get("device_name"):
                self._gpu_device_name = str(health["device_name"])[:128]
            if isinstance(health.get("is_warpspec"), bool):
                self._gpu_is_warpspec = health["is_warpspec"]
            if type(health.get("compute_cap")) is int and health["compute_cap"] > 0:
                self._gpu_compute_cap = health["compute_cap"]
            if not health.get("stopped") and not self._stop_event.is_set():
                dev_nm = _sanitize_log_text(self._gpu_device_name or f"{backend_label} GPU")
                extras: list[str] = []
                if self._gpu_is_warpspec:
                    extras.append("WarpSpec")
                elif resolved_backend == "cuda" and self._gpu_is_warpspec is False:
                    extras.append("General")
                if self._gpu_compute_cap is not None:
                    extras.append(f"sm_{self._gpu_compute_cap}")
                if health.get("power_limit_watts") is not None:
                    extras.append(f"power={health['power_limit_watts']:.0f}W")
                if health.get("measured_raw_bps") is not None:
                    extras.append(f"probe={_fmt_rate_short(float(health['measured_raw_bps']) * 1e9)}")
                extra_str = (" | " + " | ".join(extras)) if extras else ""
                self._log(
                    f"GPU {self.device_id} ready: {dev_nm} ({backend_label}) | "
                    f"C11 self-test OK{extra_str}"
                )
                self._emit_event(
                    "ready",
                    device_name=dev_nm,
                    is_warpspec=self._gpu_is_warpspec,
                    compute_cap=self._gpu_compute_cap,
                    w=int(campaign["w"]),
                    team=self.team,
                )
        else:
            if not self._stop_event.is_set():
                self._log(
                    f"Connected to {safe_url} | w={int(campaign['w'])} | "
                    f"worker={_sanitize_log_text(self.worker_id)}{team_part} | "
                    f"device {self.device_id}"
                )
                self._emit_event(
                    "ready",
                    device_name=self._gpu_device_name or "CPU-C11-Sim",
                    is_warpspec=self._gpu_is_warpspec,
                    compute_cap=self._gpu_compute_cap,
                    w=int(campaign["w"]),
                    team=self.team,
                )
        if self._stop_event.is_set():
            self._log(f"{tag_id} | Stopped before starting search")
            self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
            return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}

        try:
            flushed_boot = self.spooler.flush_pending(max_wall_sec=5.0)
            if flushed_boot > 0:
                self._log(
                    f"{tag_id} | Flushed {flushed_boot} previously spooled batch(es) "
                    f"({self.spooler.uploaded_dps:,} DPs uploaded)"
                )
        except Exception:
            pass
        if self.spooler.campaign_solved:
            self._log(f"{tag_id} | Campaign already solved!")
            self._emit_event("solved", session_steps=0, uploaded_dps=self.spooler.uploaded_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
            return {"solved": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
        if self._stop_event.is_set():
            self._log(f"{tag_id} | Stopped before resuming leases")
            self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
            return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}

        eff_release_on_stop = bool(release_on_stop)
        if self.remote_checkpoint and eff_release_on_stop:
            self._log(f"{tag_id} | Ignoring --release-on-stop because --remote-checkpoint is enabled (will park leases)")
            eff_release_on_stop = False

        batches_ran = 0
        checked_out_id: str | None = None
        entered_engine_loop = False
        if self.remote_checkpoint and not (self.lease_meta_path.exists() and self.slot_ckpt_path.exists()):
            boot_bucket = self._compute_remote_ckpt_bucket()
            try:
                ck_info = self.client.checkout_remote_checkpoint(boot_bucket, self.worker_id)
                if ck_info is not None and isinstance(ck_info.get("ckpt_id"), str):
                    checked_out_id = ck_info["ckpt_id"]
                    self.client.download_remote_checkpoint(
                        checked_out_id,
                        self.lease_meta_path,
                        self.slot_ckpt_path,
                        worker_id=self.worker_id,
                        expected_sha256=ck_info.get("slot_ckpt_sha256"),
                        expected_cfg_digest_hex=campaign["cfg_digest_hex"],
                        timeout_sec=120.0,
                    )
                    ck_gen_raw = ck_info.get("gen")
                    ck_gen = int(ck_gen_raw) if type(ck_gen_raw) is int and ck_gen_raw >= 0 else None
                    with self._remote_ckpt_lock:
                        self._remote_ckpt_id = checked_out_id
                        self._remote_ckpt_gen = ck_gen
                        self._remote_ckpt_bucket = boot_bucket
                        self._remote_ckpt_fenced = False
                    self._persist_remote_ckpt_sidecar(checked_out_id, ck_gen, boot_bucket, campaign["cfg_digest_hex"])
                    src_kind = "reclaimed" if ck_info.get("reclaimed") else "parked"
                    self._log(
                        f"{tag_id} | Checked out {src_kind} remote slot checkpoint "
                        f"{checked_out_id[:8]} ({int(ck_info.get('size_bytes', 0)) / (1024 * 1024):.2f} MiB, "
                        f"bucket={boot_bucket})"
                    )
            except ValueError as exc:
                self._log(f"{tag_id} | Remote checkpoint bundle invalid ({exc}); skipping")
                self._clear_remote_ckpt_state()
                checked_out_id = None
                self._clear_worker_checkpoint()
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    if checked_out_id is not None:
                        try:
                            self.client.park_remote_checkpoint(ckpt_id=checked_out_id, worker_id=self.worker_id)
                            self._clear_remote_ckpt_state()
                            self._clear_worker_checkpoint()
                        except Exception:
                            pass
                    raise
                self._log(
                    f"{tag_id} | Remote checkpoint checkout/download skipped: {type(exc).__name__}"
                )
                if checked_out_id is not None:
                    try:
                        self.client.park_remote_checkpoint(ckpt_id=checked_out_id, worker_id=self.worker_id)
                    except Exception:
                        pass
                    self._clear_remote_ckpt_state()
                    checked_out_id = None
                    self._clear_worker_checkpoint()

        def _park_boot_checkout_on_early_exit() -> None:
            if self.remote_checkpoint and checked_out_id is not None and not entered_engine_loop:
                try:
                    self.client.park_remote_checkpoint(ckpt_id=checked_out_id, worker_id=self.worker_id)
                    self._clear_remote_ckpt_state()
                    self._clear_worker_checkpoint()
                except Exception:
                    pass

        try:
            multi, resumed = self._try_resume_saved_leases(campaign)
            if self.spooler.campaign_solved:
                self._log(f"{tag_id} | Campaign already solved!")
                self._emit_event("solved", session_steps=0, uploaded_dps=self.spooler.uploaded_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                return {"solved": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
            if self._stop_event.is_set():
                self._log(f"{tag_id} | Stopped before acquiring lease")
                self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
            if multi is None:
                if self.remote_checkpoint:
                    checked_out_id = None
                    self._clear_remote_ckpt_state(clear_fenced=True)
                self._clear_worker_checkpoint()
                first_lease, camp_new = self._acquire_one_lease(campaign=campaign)
                if first_lease is None or self.spooler.campaign_solved:
                    self._log(f"{tag_id} | Campaign already solved!")
                    self._emit_event("solved", session_steps=0, uploaded_dps=self.spooler.uploaded_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                    return {"solved": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
                if camp_new is not None:
                    campaign = camp_new
                multi = MultiLeaseSeedAllocator(
                    [first_lease],
                    lambda: self._acquire_one_lease(campaign=campaign, retry_transient=True)[0],
                )
                resumed = False
            if self._stop_event.is_set():
                self._log(f"{tag_id} | Stopped before initializing GPU engine")
                self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                return {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}

            max_steps = int(campaign["max_steps"])
            if resumed:
                engine_ctx = None
                try:
                    engine_ctx = self._build_engine(campaign, rng_t=multi, init_walks=False)
                    engine_ctx.load_slot_checkpoint(self.slot_ckpt_path)
                except (ValueError, OSError):
                    self._resume_expired_ranges.clear()
                    if self.remote_checkpoint:
                        checked_out_id = None
                        self._clear_remote_ckpt_state(clear_fenced=True)
                    self._log(
                        f"{tag_id} | Saved slot checkpoint incompatible with current geometry; starting fresh lease"
                    )
                    if engine_ctx is not None:
                        try:
                            engine_ctx.close()
                        except Exception:
                            pass
                    for l_obj in multi.leases:
                        try:
                            self.client.release(l_obj.lease_id, l_obj.lease_token, seed_cursor=l_obj.cursor)
                        except Exception:
                            pass
                    if multi._prefetched_lease is not None:
                        pf = multi._prefetched_lease
                        multi._prefetched_lease = None
                        try:
                            self.client.release(pf.lease_id, pf.lease_token, seed_cursor=pf.cursor)
                        except Exception:
                            pass
                    self._clear_worker_checkpoint()
                    first_lease, _ = self._acquire_one_lease(campaign=campaign)
                    if first_lease is None or self.spooler.campaign_solved:
                        self._log(f"{tag_id} | Campaign already solved!")
                        self._emit_event("solved", session_steps=0, uploaded_dps=self.spooler.uploaded_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                        return {"solved": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
                    multi = MultiLeaseSeedAllocator(
                        [first_lease],
                        lambda: self._acquire_one_lease(campaign=campaign, retry_transient=True)[0],
                    )
                    engine_ctx = self._build_engine(campaign, rng_t=multi, init_walks=True)
                    resumed = False
            else:
                engine_ctx = self._build_engine(campaign, rng_t=multi, init_walks=True)
            setup_ok = True
        finally:
            if not locals().get("setup_ok", False):
                _park_boot_checkout_on_early_exit()

        run_start_t = time.monotonic()
        start_steps = 0
        final_steps_done = 0
        try:
            with engine_ctx as engine:
                if resumed and self._resume_expired_ranges:
                    exp_ranges = list(self._resume_expired_ranges)
                    self._resume_expired_ranges.clear()
                    self._log(
                        f"{tag_id} | Resumed {len(multi.leases)} live lease(s); "
                        f"refreshing walk slots from {len(exp_ranges)} expired lease(s)"
                    )
                    try:
                        if hasattr(engine, "replace_active_seeds_in_ranges"):
                            engine.replace_active_seeds_in_ranges(exp_ranges)
                        elif hasattr(engine, "replace_active_seeds_in_range"):
                            for exp_lo, exp_hi in exp_ranges:
                                engine.replace_active_seeds_in_range(exp_lo, exp_hi)
                    except StopIteration:
                        if self.spooler.campaign_solved:
                            self._log(f"{tag_id} | Campaign already solved!")
                            self._emit_event("solved", session_steps=0, uploaded_dps=self.spooler.uploaded_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                            return {"solved": True, "batches_ran": 0, "uploaded_dps": self.spooler.uploaded_dps}
                        if self._stop_event.is_set():
                            self._log(f"{tag_id} | Stopped during expired-lease slot refresh")
                            self._emit_event("stopped", stopped=True, session_steps=0, uploaded_dps=self.spooler.uploaded_dps, queued_dps=self.spooler.pending_dps, avg_raw_sps=0.0, uptime_sec=0.0, batches_ran=0)
                            return {
                                "solved": False,
                                "stopped": True,
                                "batches_ran": 0,
                                "uploaded_dps": self.spooler.uploaded_dps,
                            }
                        raise
                run_start_t = time.monotonic()
                first_ckpt_delay = (
                    min(
                        self.checkpoint_interval_sec,
                        min(self.checkpoint_interval_sec, 90.0)
                        + (((self.device_id % 8) * 25.0) if self.checkpoint_interval_sec >= 30.0 else 0.0),
                    )
                    if self.remote_checkpoint
                    else self.checkpoint_interval_sec
                )
                next_ckpt_t = run_start_t + first_ckpt_delay
                last_ckpt_t = run_start_t
                last_hb_t = run_start_t
                last_spool_t = run_start_t
                last_retire_t = run_start_t
                last_status_t = run_start_t
                start_steps = int(getattr(engine, "steps_done", 0))
                last_status_steps = start_steps
                final_steps_done = start_steps
                unreported_steps_box = [0]
                staged_dps: list[dict] = []

                n_thr = getattr(engine, "num_threads", self._resolved_num_threads)
                b_thr = getattr(engine, "batch_per_thread", self._resolved_batch_per_thread)
                tot_w = getattr(engine, "total_walks", (n_thr * b_thr) if (n_thr is not None and b_thr is not None) else None)
                if n_thr is not None and b_thr is not None and tot_w is not None:
                    geom_str = f"{n_thr:,}t x B={b_thr} ({tot_w:,} walks)"
                elif tot_w is not None:
                    geom_str = f"{tot_w:,} walks"
                else:
                    geom_str = "active"
                cur_l0 = multi.current
                self._log(
                    f"{tag_id} | Searching: {geom_str} | "
                    f"lease={cur_l0.lease_id[:8]} ({cur_l0.remaining:,} seeds left, {'resumed' if resumed else 'fresh'})"
                )

                # Background async network uploader/heartbeat/prefetch thread (enabled for all real GPU
                # workers so high-latency HTTPS uploads and heartbeats cause 0.0% GPU idle stalls).
                net_stop_ev = threading.Event()
                net_wake_ev = threading.Event()
                pending_releases: list[tuple[str, str, int]] = []
                pending_expired_ids: set[str] = set()
                fatal_net_exc: list[BaseException | None] = [None]
                net_thread: threading.Thread | None = None
                tot_walks_for_prefetch = max(int(tot_w or 1), 1)

                def _net_io_loop() -> None:
                    last_net_hb_t = run_start_t
                    reported_expired: set[str] = set()
                    while not net_stop_ev.is_set() and not self._stop_event.is_set() and not self.spooler.campaign_solved:
                        # 1. Process any deferred drained-lease releases off the GPU thread
                        rels_now: list[tuple[str, str, int]] = []
                        with self._net_lock:
                            if pending_releases:
                                rels_now = list(pending_releases)
                                pending_releases.clear()
                        for r_lid, r_tok, r_cur in rels_now:
                            if net_stop_ev.is_set() or self._stop_event.is_set():
                                return
                            try:
                                self.client.release(r_lid, r_tok, seed_cursor=r_cur)
                            except Exception:
                                pass

                        if net_stop_ev.is_set() or self._stop_event.is_set() or self.spooler.campaign_solved:
                            return

                        # 2. Upload any spooled .dpbin segments off the GPU thread
                        now_n = time.monotonic()
                        if self.spooler.pending_dps > 0 and now_n >= self._get_next_net_retry_t():
                            try:
                                self._try_upload_spool_nonblocking()
                            except CoordinatorHTTPError as exc:
                                with self._net_lock:
                                    if fatal_net_exc[0] is None:
                                        fatal_net_exc[0] = exc
                                return
                            except Exception:
                                pass

                        # 3. Periodic heartbeats & standby lease prefetch off the GPU thread
                        now_n = time.monotonic()
                        if (
                            not net_stop_ev.is_set()
                            and not self._stop_event.is_set()
                            and not self.spooler.campaign_solved
                            and (now_n - last_net_hb_t) >= self.heartbeat_interval_sec
                            and now_n >= self._get_next_net_retry_t()
                        ):
                            try:
                                up_ok = self._try_upload_spool_nonblocking()
                            except CoordinatorHTTPError as exc:
                                with self._net_lock:
                                    if fatal_net_exc[0] is None:
                                        fatal_net_exc[0] = exc
                                return
                            if not up_ok:
                                last_net_hb_t = time.monotonic()
                            else:
                                now_hb = time.monotonic()
                                with multi._lock:
                                    cur_list = list(multi.leases)
                                    pf_snap = multi._prefetched_lease
                                hb_aborted = False
                                for idx_l, l_obj in enumerate(cur_list):
                                    if net_stop_ev.is_set() or self._stop_event.is_set() or self.spooler.campaign_solved:
                                        hb_aborted = True
                                        break
                                    if l_obj.lease_id in reported_expired:
                                        continue
                                    is_last_l = idx_l == len(cur_list) - 1
                                    last_ok = max(
                                        l_obj.last_ok_monotonic,
                                        self.spooler.last_upload_monotonic_by_lease.get(l_obj.lease_id, 0.0),
                                    )
                                    s_rep = 0
                                    if is_last_l:
                                        # Atomically claim unreported steps BEFORE I/O (refund on failure!)
                                        with self._net_lock:
                                            s_rep = min(unreported_steps_box[0], MAX_STEPS_DELTA)
                                            unreported_steps_box[0] -= s_rep
                                    if (
                                        self.heartbeat_interval_sec >= 1.0
                                        and s_rep == 0
                                        and (now_hb - last_ok) < (self.heartbeat_interval_sec * 0.5)
                                    ):
                                        continue
                                    try:
                                        hb = self.client.heartbeat(
                                            l_obj.lease_id,
                                            l_obj.lease_token,
                                            seed_cursor=l_obj.cursor,
                                            steps_delta=s_rep,
                                        )
                                        l_obj.last_ok_monotonic = time.monotonic()
                                        self._record_net_success()
                                        if hb.get("solved"):
                                            self.spooler.campaign_solved = True
                                    except CoordinatorHTTPError as exc:
                                        if s_rep:
                                            with self._net_lock:
                                                unreported_steps_box[0] += s_rep
                                        if exc.status_code == 403 and _is_coordinator_json_error(exc.body):
                                            with self._net_lock:
                                                if fatal_net_exc[0] is None:
                                                    fatal_net_exc[0] = exc
                                            return
                                        if exc.status_code in (404, 409) and _is_coordinator_json_error(exc.body):
                                            self._record_net_success()
                                            reported_expired.add(l_obj.lease_id)
                                            with self._net_lock:
                                                pending_expired_ids.add(l_obj.lease_id)
                                            continue
                                        self._record_net_failure()
                                        hb_aborted = True
                                        break
                                    except Exception:
                                        if s_rep:
                                            with self._net_lock:
                                                unreported_steps_box[0] += s_rep
                                        self._record_net_failure()
                                        hb_aborted = True
                                        break

                                if (
                                    not hb_aborted
                                    and pf_snap is not None
                                    and not self.spooler.campaign_solved
                                    and not net_stop_ev.is_set()
                                ):
                                    if (
                                        self.heartbeat_interval_sec < 1.0
                                        or (now_hb - pf_snap.last_ok_monotonic) >= (self.heartbeat_interval_sec * 0.5)
                                    ):
                                        try:
                                            hb_pf = self.client.heartbeat(
                                                pf_snap.lease_id,
                                                pf_snap.lease_token,
                                                seed_cursor=pf_snap.cursor,
                                                steps_delta=0,
                                            )
                                            pf_snap.last_ok_monotonic = time.monotonic()
                                            if hb_pf.get("solved"):
                                                self.spooler.campaign_solved = True
                                        except CoordinatorHTTPError as exc:
                                            if exc.status_code == 403 and _is_coordinator_json_error(exc.body):
                                                with self._net_lock:
                                                    if fatal_net_exc[0] is None:
                                                        fatal_net_exc[0] = exc
                                                return
                                            if exc.status_code in (404, 409) and _is_coordinator_json_error(exc.body):
                                                promoted_exp = False
                                                with multi._lock:
                                                    if multi._prefetched_lease is pf_snap:
                                                        multi._prefetched_lease = None
                                                    else:
                                                        promoted_exp = any(
                                                            l_cur.lease_id == pf_snap.lease_id for l_cur in multi.leases
                                                        )
                                                if promoted_exp:
                                                    reported_expired.add(pf_snap.lease_id)
                                                    with self._net_lock:
                                                        pending_expired_ids.add(pf_snap.lease_id)
                                        except Exception:
                                            pass

                                # Opportunistic standby lease prefetch off the GPU thread
                                if (
                                    not hb_aborted
                                    and not net_stop_ev.is_set()
                                    and not self._stop_event.is_set()
                                    and not self.spooler.campaign_solved
                                ):
                                    need_pf = False
                                    with multi._lock:
                                        if multi.leases and multi._prefetched_lease is None and len(multi.leases) < 4:
                                            cur_top = multi.leases[-1]
                                            lease_span = cur_top.seed_hi - cur_top.seed_lo
                                            prefetch_thresh = min(tot_walks_for_prefetch, lease_span // 4)
                                            if (
                                                lease_span >= max(tot_walks_for_prefetch * 2, 1024)
                                                and 0 < cur_top.remaining <= prefetch_thresh
                                            ):
                                                need_pf = True
                                    if need_pf:
                                        try:
                                            pf_new, _ = self._acquire_one_lease(campaign=campaign, retry_transient=False)
                                            if pf_new is not None:
                                                installed = False
                                                with multi._lock:
                                                    if (
                                                        not net_stop_ev.is_set()
                                                        and not self._stop_event.is_set()
                                                        and multi._prefetched_lease is None
                                                    ):
                                                        multi._prefetched_lease = pf_new
                                                        installed = True
                                                if not installed:
                                                    try:
                                                        self.client.release(
                                                            pf_new.lease_id, pf_new.lease_token, seed_cursor=pf_new.cursor
                                                        )
                                                    except Exception:
                                                        pass
                                        except Exception:
                                            pass
                                last_net_hb_t = time.monotonic()

                        # 4. Sleep until woken by GPU spool enqueue / stop / next heartbeat or retry
                        if net_stop_ev.is_set() or self._stop_event.is_set() or self.spooler.campaign_solved:
                            return
                        now_w = time.monotonic()
                        if self.spooler.pending_dps > 0 and now_w >= self._get_next_net_retry_t():
                            continue
                        with self._net_lock:
                            has_rels = bool(pending_releases)
                        if has_rels:
                            continue
                        wait_hb = max(0.05, self.heartbeat_interval_sec - (now_w - last_net_hb_t))
                        wait_retry = max(0.05, self._get_next_net_retry_t() - now_w) if self.spooler.pending_dps > 0 else wait_hb
                        wait_s = min(1.0, wait_hb, wait_retry)
                        net_wake_ev.wait(timeout=wait_s)
                        net_wake_ev.clear()

                if self.async_net_io:
                    net_thread = threading.Thread(
                        target=_net_io_loop,
                        name=f"Worker-NetIO-gpu{self.device_id}",
                        daemon=True,
                    )
                    net_thread.start()

                if self.remote_checkpoint and self._remote_ckpt_bucket is None:
                    self._remote_ckpt_bucket = self._compute_remote_ckpt_bucket(engine)
                self._remote_ckpt_stop.clear()
                self._remote_ckpt_wake.clear()
                remote_ckpt_thread: threading.Thread | None = None

                def _remote_ckpt_uploader_loop() -> None:
                    while not self._remote_ckpt_stop.is_set() and not self._stop_event.is_set() and not self.spooler.campaign_solved:
                        item: tuple[Path, Path, str, str] | None = None
                        with self._remote_ckpt_lock:
                            item = self._remote_ckpt_pending
                            self._remote_ckpt_pending = None
                        if item is None:
                            self._remote_ckpt_wake.wait(timeout=1.0)
                            self._remote_ckpt_wake.clear()
                            continue
                        m_snap, c_snap, c_sha, c_bkt = item
                        try:
                            self._upload_remote_ckpt_once(
                                m_snap,
                                c_snap,
                                c_sha,
                                c_bkt,
                                park=False,
                                cfg_digest_hex=campaign["cfg_digest_hex"],
                                timeout_sec=120.0,
                                cancel_event=self._remote_ckpt_stop,
                            )
                        finally:
                            self._unlink_quiet(m_snap)
                            self._unlink_quiet(c_snap)

                if self.remote_checkpoint:
                    remote_ckpt_thread = threading.Thread(
                        target=_remote_ckpt_uploader_loop,
                        name=f"Worker-RemoteCkpt-gpu{self.device_id}",
                        daemon=True,
                    )
                    remote_ckpt_thread.start()

                def _flush_staged_dps(try_upload: bool = True) -> None:
                    nonlocal last_spool_t
                    if staged_dps:
                        batch_out = list(staged_dps)
                        staged_dps.clear()
                        # Atomically claim unreported steps BEFORE spooling (refund unconsumed/failed steps!)
                        with self._net_lock:
                            claimed_steps = min(unreported_steps_box[0], MAX_STEPS_DELTA)
                            unreported_steps_box[0] -= claimed_steps
                        sync_upload = try_upload and (not self.async_net_io)
                        try:
                            rem_unrep = self._spool_harvested_dps(
                                batch_out, multi, claimed_steps, try_upload=sync_upload
                            )
                        except BaseException:
                            if claimed_steps > 0:
                                with self._net_lock:
                                    unreported_steps_box[0] += claimed_steps
                            raise
                        if rem_unrep > 0:
                            with self._net_lock:
                                unreported_steps_box[0] += rem_unrep
                        last_spool_t = time.monotonic()
                        if try_upload and self.async_net_io:
                            net_wake_ev.set()

                try:
                    entered_engine_loop = True
                    while not self._stop_event.is_set() and not self.spooler.campaign_solved:
                        if max_batches is not None and batches_ran >= max_batches:
                            break

                        # Rotate immediately off stolen/reclaimed leases on HTTP 409 to avoid split-brain duplicates!
                        if self.remote_checkpoint:
                            with self._remote_ckpt_lock:
                                is_fenced_now = self._remote_ckpt_fenced
                            if is_fenced_now:
                                self._log(f"{tag_id} | Remote slot fenced (HTTP 409); rotating to fresh lease & walks")
                                _flush_staged_dps(try_upload=False)
                                with multi._lock:
                                    repl_pf = multi._prefetched_lease
                                    multi._prefetched_lease = None
                                if repl_pf is not None:
                                    repl_l = repl_pf
                                else:
                                    try:
                                        repl_l, _ = self._acquire_one_lease(campaign=campaign, retry_transient=True)
                                    except StopIteration:
                                        break
                                    if repl_l is None:
                                        self.spooler.campaign_solved = True
                                        break
                                with multi._lock:
                                    old_leases = list(multi.leases)
                                    multi.leases = [repl_l]
                                    multi.per_slot_steps_executed = 0
                                self._clear_remote_ckpt_state(clear_fenced=True, clear_pending=True)
                                self._clear_worker_checkpoint()
                                exp_ranges = [(ol.seed_lo, ol.seed_hi) for ol in old_leases]
                                if hasattr(engine, "replace_active_seeds_in_ranges"):
                                    try:
                                        engine.replace_active_seeds_in_ranges(exp_ranges)
                                    except StopIteration:
                                        break
                                elif hasattr(engine, "replace_active_seeds_in_range"):
                                    for exp_lo, exp_hi in exp_ranges:
                                        try:
                                            engine.replace_active_seeds_in_range(exp_lo, exp_hi)
                                        except StopIteration:
                                            break
                                next_ckpt_t = time.monotonic() + min(self.checkpoint_interval_sec, 90.0)

                        if self.async_net_io:
                            with self._net_lock:
                                f_exc = fatal_net_exc[0]
                                exp_ids_now = set(pending_expired_ids)
                                pending_expired_ids.clear()
                            if f_exc is not None:
                                raise f_exc
                            if exp_ids_now:
                                expired_objs: list[LeaseSeedAllocator] = []
                                need_repl = False
                                with multi._lock:
                                    alive_now: list[LeaseSeedAllocator] = []
                                    for l_obj in multi.leases:
                                        if l_obj.lease_id in exp_ids_now:
                                            expired_objs.append(l_obj)
                                        else:
                                            alive_now.append(l_obj)
                                    if not alive_now and multi._prefetched_lease is not None:
                                        alive_now.append(multi._prefetched_lease)
                                        multi._prefetched_lease = None
                                    multi.leases = alive_now
                                    need_repl = not alive_now
                                if need_repl and not self.spooler.campaign_solved and not self._stop_event.is_set():
                                    try:
                                        repl_l, _ = self._acquire_one_lease(campaign=campaign, retry_transient=True)
                                    except StopIteration:
                                        break
                                    if repl_l is None:
                                        self.spooler.campaign_solved = True
                                    else:
                                        with multi._lock:
                                            multi.leases.append(repl_l)
                                if expired_objs and not self.spooler.campaign_solved and not self._stop_event.is_set():
                                    self._log(
                                        f"{tag_id} | Dropped {len(expired_objs)} expired lease(s); refreshing affected walk slots"
                                    )
                                    exp_ranges = [(exp_l.seed_lo, exp_l.seed_hi) for exp_l in expired_objs]
                                    if hasattr(engine, "replace_active_seeds_in_ranges"):
                                        try:
                                            engine.replace_active_seeds_in_ranges(exp_ranges)
                                        except StopIteration:
                                            pass
                                    elif hasattr(engine, "replace_active_seeds_in_range"):
                                        for exp_lo, exp_hi in exp_ranges:
                                            try:
                                                engine.replace_active_seeds_in_range(exp_lo, exp_hi)
                                            except StopIteration:
                                                break
                                if self.spooler.campaign_solved or self._stop_event.is_set():
                                    break

                        prev_steps = engine.steps_done
                        stopped_by_exhaustion = False
                        try:
                            dps = engine.step(self.steps_per_call, auto_replace=True)
                        except StopIteration:
                            dps = engine.pop_pending_dps() if hasattr(engine, "pop_pending_dps") else []
                            stopped_by_exhaustion = True
                        except BaseException:
                            err_dps = engine.pop_pending_dps() if hasattr(engine, "pop_pending_dps") else []
                            if err_dps:
                                staged_dps.extend(err_dps)
                            with self._net_lock:
                                unreported_steps_box[0] += max(0, engine.steps_done - prev_steps)
                            _flush_staged_dps(try_upload=False)
                            raise

                        multi.per_slot_steps_executed += self.steps_per_call
                        step_delta = max(0, engine.steps_done - prev_steps)
                        with self._net_lock:
                            unreported_steps_box[0] += step_delta
                        batches_ran += 1

                        if dps:
                            staged_dps.extend(dps)
                        now_m = time.monotonic()
                        if staged_dps and (
                            stopped_by_exhaustion
                            or len(staged_dps) >= self.spool_flush_dps
                            or (now_m - last_spool_t) >= self.spool_flush_interval_sec
                        ):
                            _flush_staged_dps(try_upload=True)
                        if stopped_by_exhaustion:
                            break

                        if len(multi.leases) > 1 and (now_m - last_retire_t) >= 30.0:
                            _flush_staged_dps(try_upload=False)
                            if self.async_net_io:
                                self._retire_drained_leases(engine, multi, max_steps, defer_releases=pending_releases)
                                net_wake_ev.set()
                            else:
                                self._retire_drained_leases(engine, multi, max_steps)
                            last_retire_t = time.monotonic()

                        now_m = time.monotonic()
                        if (
                            not self.async_net_io
                            and (now_m - last_hb_t) >= self.heartbeat_interval_sec
                            and now_m >= self._get_next_net_retry_t()
                        ):
                            _flush_staged_dps(try_upload=False)
                            if not self._try_upload_spool_nonblocking():
                                last_hb_t = time.monotonic()
                                continue
                            now_hb = time.monotonic()
                            alive_leases: list[LeaseSeedAllocator] = []
                            expired_leases: list[LeaseSeedAllocator] = []
                            hb_aborted = False
                            with multi._lock:
                                cur_list = list(multi.leases)
                            for idx_l, l_obj in enumerate(cur_list):
                                is_last_l = idx_l == len(cur_list) - 1
                                s_rep = min(unreported_steps_box[0], MAX_STEPS_DELTA) if is_last_l else 0
                                last_ok = max(
                                    l_obj.last_ok_monotonic,
                                    self.spooler.last_upload_monotonic_by_lease.get(l_obj.lease_id, 0.0),
                                )
                                if (
                                    self.heartbeat_interval_sec >= 1.0
                                    and s_rep == 0
                                    and (now_hb - last_ok) < (self.heartbeat_interval_sec * 0.5)
                                ):
                                    alive_leases.append(l_obj)
                                    continue
                                try:
                                    hb = self.client.heartbeat(
                                        l_obj.lease_id,
                                        l_obj.lease_token,
                                        seed_cursor=l_obj.cursor,
                                        steps_delta=s_rep,
                                    )
                                    if s_rep:
                                        unreported_steps_box[0] = max(0, unreported_steps_box[0] - s_rep)
                                    l_obj.last_ok_monotonic = time.monotonic()
                                    self._record_net_success()
                                    alive_leases.append(l_obj)
                                    if hb.get("solved"):
                                        self.spooler.campaign_solved = True
                                except CoordinatorHTTPError as exc:
                                    if exc.status_code == 403 and _is_coordinator_json_error(exc.body):
                                        raise
                                    if exc.status_code in (404, 409) and _is_coordinator_json_error(exc.body):
                                        # Coordinator responded; lease expired/revoked -> drop it & evict in-flight slots!
                                        self._record_net_success()
                                        expired_leases.append(l_obj)
                                        continue
                                    self._record_net_failure()
                                    alive_leases.extend(cur_list[idx_l:])
                                    hb_aborted = True
                                    break
                                except Exception:
                                    self._record_net_failure()
                                    alive_leases.extend(cur_list[idx_l:])
                                    hb_aborted = True
                                    break
                            # Keep any prefetched standby lease alive as well
                            if not hb_aborted and multi._prefetched_lease is not None and not self.spooler.campaign_solved:
                                pf_l = multi._prefetched_lease
                                if (
                                    self.heartbeat_interval_sec < 1.0
                                    or (now_hb - pf_l.last_ok_monotonic) >= (self.heartbeat_interval_sec * 0.5)
                                ):
                                    try:
                                        hb_pf = self.client.heartbeat(
                                            pf_l.lease_id,
                                            pf_l.lease_token,
                                            seed_cursor=pf_l.cursor,
                                            steps_delta=0,
                                        )
                                        pf_l.last_ok_monotonic = time.monotonic()
                                        if hb_pf.get("solved"):
                                            self.spooler.campaign_solved = True
                                    except CoordinatorHTTPError as exc:
                                        if exc.status_code == 403 and _is_coordinator_json_error(exc.body):
                                            raise
                                        if exc.status_code in (404, 409) and _is_coordinator_json_error(exc.body):
                                            multi._prefetched_lease = None
                                    except Exception:
                                        pass
                            if not hb_aborted:
                                if not alive_leases and not self.spooler.campaign_solved and not self._stop_event.is_set():
                                    repl_l = multi._prefetched_lease
                                    multi._prefetched_lease = None
                                    if repl_l is None:
                                        try:
                                            repl_l, _ = self._acquire_one_lease(campaign=campaign, retry_transient=True)
                                        except StopIteration:
                                            break
                                    if repl_l is None:
                                        self.spooler.campaign_solved = True
                                    else:
                                        alive_leases.append(repl_l)
                                with multi._lock:
                                    multi.leases = alive_leases
                                if expired_leases and not self.spooler.campaign_solved and not self._stop_event.is_set():
                                    self._log(
                                        f"{tag_id} | Dropped {len(expired_leases)} expired lease(s); refreshing affected walk slots"
                                    )
                                    exp_ranges = [(exp_l.seed_lo, exp_l.seed_hi) for exp_l in expired_leases]
                                    if hasattr(engine, "replace_active_seeds_in_ranges"):
                                        try:
                                            engine.replace_active_seeds_in_ranges(exp_ranges)
                                        except StopIteration:
                                            pass
                                    elif hasattr(engine, "replace_active_seeds_in_range"):
                                        for exp_lo, exp_hi in exp_ranges:
                                            try:
                                                engine.replace_active_seeds_in_range(exp_lo, exp_hi)
                                            except StopIteration:
                                                break
                                # Pre-fetch a standby lease ahead of exhaustion so engine.step() never blocks on network
                                if (
                                    multi.leases
                                    and multi._prefetched_lease is None
                                    and len(multi.leases) < 4
                                    and not self.spooler.campaign_solved
                                    and not self._stop_event.is_set()
                                ):
                                    cur_top = multi.current
                                    lease_span = cur_top.seed_hi - cur_top.seed_lo
                                    tot_walks_now = max(int(getattr(engine, "total_walks", 1) or 1), 1)
                                    prefetch_thresh = min(tot_walks_now, lease_span // 4)
                                    if lease_span >= max(tot_walks_now * 2, 1024) and 0 < cur_top.remaining <= prefetch_thresh:
                                        try:
                                            pf_new, _ = self._acquire_one_lease(campaign=campaign, retry_transient=False)
                                            if pf_new is not None:
                                                multi._prefetched_lease = pf_new
                                        except Exception:
                                            # Opportunistic prefetch: never crash a healthy worker on quota 403 or transient errors
                                            pass
                            last_hb_t = time.monotonic()

                        now_m = time.monotonic()
                        with self._remote_ckpt_lock:
                            retry_due_at = self._remote_ckpt_retry_at
                        need_ckpt = (now_m >= next_ckpt_t) or (
                            self.remote_checkpoint and retry_due_at > 0.0 and now_m >= retry_due_at
                        )
                        if need_ckpt and not self.spooler.campaign_solved:
                            _flush_staged_dps(try_upload=False)
                            saved_sha = self._save_worker_checkpoint(engine, multi, campaign["cfg_digest_hex"])
                            if self.remote_checkpoint:
                                with self._remote_ckpt_lock:
                                    self._remote_ckpt_retry_at = 0.0
                                self._stage_remote_ckpt_upload(saved_sha, self._remote_ckpt_bucket or self._compute_remote_ckpt_bucket(engine))
                            last_ckpt_t = now_m
                            next_ckpt_t = now_m + self.checkpoint_interval_sec

                        progress_interval = (
                            self.status_interval_sec
                            if self.status_interval_sec > 0.0
                            else (DEFAULT_STATUS_INTERVAL_SEC if self.emit_events else 0.0)
                        )
                        if progress_interval > 0.0:
                            now_s = time.monotonic()
                            dt_s = now_s - last_status_t
                            if dt_s >= progress_interval:
                                cur_steps = int(getattr(engine, "steps_done", 0))
                                d_steps = max(0, cur_steps - last_status_steps)
                                sess_steps = max(0, cur_steps - start_steps)
                                raw_rate = d_steps / dt_s if dt_s > 0.0 else 0.0
                                eq_rate = raw_rate * math.sqrt(2.0)
                                queued_dps = len(staged_dps) + self.spooler.pending_dps
                                q_str = f" (+{queued_dps:,} queued)" if queued_dps > 0 else ""
                                self._log(
                                    f"{tag_id} | {_fmt_rate_short(raw_rate)} ({_fmt_rate_short(eq_rate)} equiv) | "
                                    f"steps {_fmt_steps_short(sess_steps)} | "
                                    f"DPs {self.spooler.uploaded_dps:,} uploaded{q_str} | "
                                    f"up {_fmt_uptime(now_s - run_start_t)}"
                                )
                                self._emit_event(
                                    "progress",
                                    device_name=self._gpu_device_name or getattr(engine, "device_name", ""),
                                    raw_sps=raw_rate,
                                    equiv_sps=eq_rate,
                                    session_steps=sess_steps,
                                    uploaded_dps=self.spooler.uploaded_dps,
                                    queued_dps=queued_dps,
                                    uptime_sec=round(now_s - run_start_t, 2),
                                    w=int(campaign["w"]),
                                )
                                last_status_t = now_s
                                last_status_steps = cur_steps
                finally:
                    # Anchor shutdown budget at the very top of finally so local flush/save count against Docker grace window!
                    shutdown_deadline = time.monotonic() + (9.0 if (self._stop_event.is_set() and self.remote_checkpoint) else 20.0)
                    net_stop_ev.set()
                    net_wake_ev.set()
                    self._remote_ckpt_stop.set()
                    self._remote_ckpt_wake.set()
                    # Immediately unblock any stuck SSL_write/send in background uploader (<10ms)
                    if self.remote_checkpoint:
                        self.client.cancel_active_upload()
                    final_steps_done = int(getattr(engine, "steps_done", start_steps))
                    if self._stop_event.is_set() and not self.spooler.campaign_solved and sys.exc_info()[0] is None:
                        stop_act = (
                            "releasing lease & flushing DPs"
                            if eff_release_on_stop
                            else (
                                "saving & parking remote slot checkpoint"
                                if self.remote_checkpoint
                                else "saving slot checkpoint & flushing DPs"
                            )
                        )
                        self._log(f"{tag_id} | Stop requested - {stop_act}...")
                        self._emit_event("checkpointing", release_on_stop=eff_release_on_stop)
                    # Preemption & mid-run error durability order:
                    # 1. Spool any staged in-RAM DPs and save volatile GPU walk slots to local disk FIRST
                    #    (never waits on in-flight background HTTPS requests!).
                    # 2. Join background threads, park remote checkpoint (even if net_thread stalled!),
                    #    and flush spooled .dpbin segments / heartbeat / release leases.
                    try:
                        _flush_staged_dps(try_upload=False)
                    except Exception:
                        if sys.exc_info()[0] is None:
                            raise

                    engine_alive = getattr(engine, "ctx", True) is not None
                    final_ckpt_sha: str | None = None
                    if engine_alive and not self.spooler.campaign_solved and not eff_release_on_stop:
                        try:
                            final_ckpt_sha = self._save_worker_checkpoint(engine, multi, campaign["cfg_digest_hex"])
                            self._emit_event("checkpoint_saved")
                        except Exception:
                            if sys.exc_info()[0] is None:
                                raise

                    if remote_ckpt_thread is not None:
                        remote_ckpt_thread.join(timeout=max(0.2, min(0.75, shutdown_deadline - time.monotonic())))
                    with self._remote_ckpt_lock:
                        leftover_pending = self._remote_ckpt_pending
                        self._remote_ckpt_pending = None
                    if leftover_pending is not None:
                        self._unlink_quiet(leftover_pending[0])
                        self._unlink_quiet(leftover_pending[1])

                    net_still_alive = False
                    if net_thread is not None:
                        net_join_cap = (
                            1.5
                            if (self._stop_event.is_set() and self.remote_checkpoint)
                            else 4.0
                        )
                        net_thread.join(timeout=max(0.2, min(net_join_cap, shutdown_deadline - time.monotonic())))
                        net_still_alive = net_thread.is_alive()
                    with self._net_lock:
                        f_exc_final = fatal_net_exc[0]
                        rem_rels = list(pending_releases)
                        pending_releases.clear()

                    # Always attempt remote checkpoint parking inside the shutdown budget even if net_thread stalled!
                    if (
                        f_exc_final is None
                        and not self.spooler.campaign_solved
                        and not eff_release_on_stop
                        and self.remote_checkpoint
                        and final_ckpt_sha is not None
                    ):
                        remote_alive = remote_ckpt_thread is not None and remote_ckpt_thread.is_alive()
                        parked_ok = False
                        if not remote_alive and time.monotonic() < shutdown_deadline - 2.0:
                            rem_upload = max(1.0, min(5.0, shutdown_deadline - time.monotonic() - 1.8))
                            if self.lease_meta_path.is_file() and self.slot_ckpt_path.is_file():
                                bkt_final = self._remote_ckpt_bucket or self._compute_remote_ckpt_bucket(engine)
                                parked_ok = self._upload_remote_ckpt_once(
                                    self.lease_meta_path,
                                    self.slot_ckpt_path,
                                    final_ckpt_sha,
                                    bkt_final,
                                    park=True,
                                    cfg_digest_hex=campaign["cfg_digest_hex"],
                                    timeout_sec=rem_upload,
                                )
                        if parked_ok:
                            self._clear_worker_checkpoint()
                            self._log(
                                f"{tag_id} | Parked remote slot checkpoint "
                                f"{(self._remote_ckpt_id or '')[:8]}"
                            )
                        else:
                            with self._remote_ckpt_lock:
                                fallback_cid = self._remote_ckpt_id
                            if fallback_cid is not None and time.monotonic() < shutdown_deadline:
                                try:
                                    self.client.park_remote_checkpoint(
                                        ckpt_id=fallback_cid,
                                        worker_id=self.worker_id,
                                        timeout_sec=max(0.5, min(2.5, shutdown_deadline - time.monotonic())),
                                    )
                                    self._clear_worker_checkpoint()
                                except Exception:
                                    pass

                    # Only run final lease/spool network RPCs if net_thread exited cleanly within the preemption
                    # budget (otherwise checkpoint + spool are already durable on disk — exit fast!).
                    if not net_still_alive:
                        for r_lid, r_tok, r_cur in rem_rels:
                            if time.monotonic() >= shutdown_deadline - 1.0:
                                break
                            try:
                                self.client.release(
                                    r_lid,
                                    r_tok,
                                    seed_cursor=r_cur,
                                    timeout_sec=max(0.5, min(2.5, shutdown_deadline - time.monotonic())),
                                )
                            except Exception:
                                pass

                        if f_exc_final is None and time.monotonic() < shutdown_deadline - 0.5:
                            try:
                                flush_cap = (
                                    1.5
                                    if (self._stop_event.is_set() and self.remote_checkpoint)
                                    else 5.0
                                )
                                self.spooler.flush_pending(
                                    max_retries=1,
                                    max_wall_sec=max(0.5, min(flush_cap, shutdown_deadline - time.monotonic() - 0.5)),
                                )
                            except CoordinatorHTTPError as exc:
                                if exc.status_code == 403 and _is_coordinator_json_error(exc.body) and sys.exc_info()[0] is None:
                                    raise
                            except Exception:
                                pass

                        # Release any unused standby prefetched lease cleanly on stop
                        with multi._lock:
                            pf_unused = multi._prefetched_lease
                            multi._prefetched_lease = None
                            final_leases = list(multi.leases)
                        if pf_unused is not None and time.monotonic() < shutdown_deadline - 0.5:
                            try:
                                self.client.release(
                                    pf_unused.lease_id,
                                    pf_unused.lease_token,
                                    seed_cursor=pf_unused.cursor,
                                    timeout_sec=max(0.5, min(2.5, shutdown_deadline - time.monotonic())),
                                )
                            except Exception:
                                pass

                        if f_exc_final is None and not self.spooler.campaign_solved:
                            if eff_release_on_stop:
                                for l_obj in final_leases:
                                    if time.monotonic() >= shutdown_deadline:
                                        break
                                    try:
                                        self.client.release(
                                            l_obj.lease_id,
                                            l_obj.lease_token,
                                            seed_cursor=l_obj.cursor,
                                            timeout_sec=max(0.5, min(2.5, shutdown_deadline - time.monotonic())),
                                        )
                                    except Exception:
                                        pass
                                self._clear_worker_checkpoint()
                            else:
                                with self._net_lock:
                                    rem_unrep_final = unreported_steps_box[0]
                                    unreported_steps_box[0] = 0
                                for idx_l, l_obj in enumerate(final_leases):
                                    if time.monotonic() >= shutdown_deadline:
                                        break
                                    s_rep = min(rem_unrep_final, MAX_STEPS_DELTA) if idx_l == len(final_leases) - 1 else 0
                                    try:
                                        self.client.heartbeat(
                                            l_obj.lease_id,
                                            l_obj.lease_token,
                                            seed_cursor=l_obj.cursor,
                                            steps_delta=s_rep,
                                            timeout_sec=max(0.5, min(2.5, shutdown_deadline - time.monotonic())),
                                        )
                                        if s_rep:
                                            rem_unrep_final = max(0, rem_unrep_final - s_rep)
                                    except Exception:
                                        pass

                    if f_exc_final is not None and sys.exc_info()[0] is None:
                        raise f_exc_final
        finally:
            if not entered_engine_loop:
                _park_boot_checkout_on_early_exit()

        total_dt = max(0.0, time.monotonic() - run_start_t)
        sess_steps = max(0, final_steps_done - start_steps)
        avg_rate = (sess_steps / total_dt) if total_dt > 0.0 else 0.0
        if self.spooler.campaign_solved:
            self._log(
                f"{tag_id} | Campaign SOLVED! | steps {_fmt_steps_short(sess_steps)} | "
                f"DPs {self.spooler.uploaded_dps:,} uploaded | avg {_fmt_rate_short(avg_rate)} | "
                f"up {_fmt_uptime(total_dt)}"
            )
            self._emit_event(
                "solved",
                session_steps=sess_steps,
                uploaded_dps=self.spooler.uploaded_dps,
                avg_raw_sps=avg_rate,
                uptime_sec=round(total_dt, 2),
                batches_ran=batches_ran,
            )
        else:
            rem_q = self.spooler.pending_dps
            q_sfx = f" (+{rem_q:,} spooled locally)" if rem_q > 0 else ""
            end_word = "Stopped" if self._stop_event.is_set() else "Finished"
            self._log(
                f"{tag_id} | {end_word} | steps {_fmt_steps_short(sess_steps)} | "
                f"DPs {self.spooler.uploaded_dps:,} uploaded{q_sfx} | avg {_fmt_rate_short(avg_rate)} | "
                f"up {_fmt_uptime(total_dt)}"
            )
            self._emit_event(
                "stopped",
                stopped=self._stop_event.is_set(),
                session_steps=sess_steps,
                uploaded_dps=self.spooler.uploaded_dps,
                queued_dps=rem_q,
                avg_raw_sps=avg_rate,
                uptime_sec=round(total_dt, 2),
                batches_ran=batches_ran,
            )

        return {
            "solved": self.spooler.campaign_solved,
            "stopped": self._stop_event.is_set(),
            "batches_ran": batches_ran,
            "uploaded_dps": self.spooler.uploaded_dps,
        }


def parse_gpu_targets(gpus_spec: str, backend: str = "auto") -> list[int]:
    if not isinstance(backend, str) or backend not in VALID_GPU_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_GPU_BACKENDS}, got {backend!r}")
    spec = gpus_spec.strip().lower()
    if spec == "all":
        resolved = resolve_gpu_backend(backend)
        if resolved == "metal":
            n = solver_mod.eccp131_metal_device_count()
            if n <= 0:
                if backend == "auto":
                    raise RuntimeError(
                        "No CUDA, Metal, or Vulkan GPU devices detected (`--gpus all`). "
                        "On macOS, run `make` to build native/libeccp131_metal.dylib."
                    )
                raise RuntimeError(
                    "No Metal GPU devices detected (`--gpus all`). "
                    "On macOS, run `make` to build native/libeccp131_metal.dylib."
                )
            return list(range(n))
        if resolved == "vulkan":
            n = solver_mod.eccp131_vulkan_device_count()
            if n <= 0:
                raise RuntimeError(
                    "No Vulkan GPU devices detected (`--gpus all`). "
                    "Ensure up-to-date GPU graphics drivers (AMD Adrenalin / Intel / Vulkan 1.1+) are installed."
                )
            return list(range(n))
        n = solver_mod.eccp131_cuda_device_count()
        if n <= 0:
            if backend == "auto":
                raise RuntimeError(
                    "No CUDA, Metal, or Vulkan GPU devices detected (`--gpus all`). "
                    "Ensure NVIDIA CUDA or AMD/Intel Vulkan 1.1+ graphics drivers are installed."
                )
            raise RuntimeError("No CUDA devices detected (`--gpus all`)")
        return list(range(n))
    ids: list[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        gid = int(p)
        if gid < 0 or gid > solver_mod.INT32_MAX:
            raise ValueError(f"GPU index {gid} must be in [0, {solver_mod.INT32_MAX}]")
        if gid not in ids:
            ids.append(gid)
    if not ids:
        raise ValueError(f"No GPU indices parsed from {gpus_spec!r}")
    return ids


def run_multi_gpu_supervisor(args: argparse.Namespace) -> int:
    emit_events = bool(getattr(args, "events_json", False))
    control_stdin = bool(getattr(args, "control_stdin", False))
    req_backend = getattr(args, "backend", "auto")
    if not isinstance(req_backend, str) or req_backend not in VALID_GPU_BACKENDS:
        msg = f"backend must be one of {VALID_GPU_BACKENDS}, got {req_backend!r}"
        _write_stderr_line(f"[eccp131] Configuration error: {msg}")
        _emit_worker_event(emit_events, "error", message=msg, exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
        if emit_events:
            return EXIT_CODE_GPU_HEALTH_FAILED
        raise ValueError(msg)
    auth_token = args.auth_token or os.environ.get("ECCP131_AUTH_TOKEN")
    # Validate all worker CLI flags upfront so multi-GPU supervisor fails fast on bad CLI args
    if getattr(args, "remote_checkpoint", False) is True and not auth_token:
        msg = "--remote-checkpoint requires --auth-token (or ECCP131_AUTH_TOKEN)"
        _write_stderr_line(f"[eccp131] Configuration error: {msg}")
        _emit_worker_event(emit_events, "error", message=msg, exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
        if emit_events:
            return EXIT_CODE_GPU_HEALTH_FAILED
        raise ValueError(msg)
    raw_status_interval = getattr(args, "status_interval_sec", DEFAULT_STATUS_INTERVAL_SEC)
    spool_flush_dps_arg = getattr(args, "spool_flush_dps", 256)
    spool_flush_interval_arg = getattr(args, "spool_flush_interval_sec", 30.0)
    try:
        _, _, _, _, _, _, status_sec_val, norm_team = _validate_worker_config(
            batch_per_thread=args.batch_per_thread,
            num_threads=args.num_threads,
            steps_per_call=args.steps_per_call,
            lease_seeds=args.lease_seeds,
            checkpoint_interval_sec=args.checkpoint_interval_sec,
            heartbeat_interval_sec=args.heartbeat_interval_sec,
            spool_flush_dps=spool_flush_dps_arg,
            spool_flush_interval_sec=spool_flush_interval_arg,
            min_power_limit_watts=args.min_power_limit_watts,
            min_raw_bps=getattr(args, "min_raw_bps", None),
            throughput_probe_sec=getattr(args, "throughput_probe_sec", 5.0),
            status_interval_sec=raw_status_interval,
            worker_id=args.worker_id,
            team=getattr(args, "team", None),
        )
    except ValueError as exc:
        _write_stderr_line(f"[eccp131] Configuration error: {exc}")
        _emit_worker_event(emit_events, "error", message=str(exc), exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
        if emit_events:
            return EXIT_CODE_GPU_HEALTH_FAILED
        raise
    resolved_backend = resolve_gpu_backend(req_backend)
    eff_status_interval_sec = (
        DEFAULT_STATUS_INTERVAL_SEC
        if status_sec_val is None
        else (0.0 if status_sec_val == 0.0 else float(status_sec_val))
    )
    spec = args.gpus.strip().lower()
    try:
        explicit_ids = None if spec == "all" else parse_gpu_targets(args.gpus, backend=resolved_backend)
    except (ValueError, RuntimeError) as exc:
        _write_stderr_line(f"[eccp131] Configuration error: {exc}")
        _emit_worker_event(emit_events, "error", backend=resolved_backend, message=str(exc), exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
        if emit_events:
            return EXIT_CODE_GPU_HEALTH_FAILED
        raise
    dev_cnt = gpu_device_count_for_backend(resolved_backend)
    backend_label = _BACKEND_LABELS[resolved_backend]
    if dev_cnt <= 0:
        if req_backend == "auto" and sys.platform != "darwin":
            err_msg = (
                "No CUDA or Vulkan GPU devices detected "
                "(install current NVIDIA or AMD/Intel Vulkan 1.1+ graphics drivers)"
            )
            _write_stderr_line(f"[eccp131] GPU health check failed: {err_msg}")
            _emit_worker_event(
                emit_events,
                "error",
                backend=resolved_backend,
                message=err_msg,
                exit_code=EXIT_CODE_GPU_HEALTH_FAILED,
            )
            return EXIT_CODE_GPU_HEALTH_FAILED
        hint = (
            " (run `make` to build native/libeccp131_metal.dylib)"
            if resolved_backend == "metal"
            else (" (ensure Vulkan 1.1+ GPU graphics drivers are installed)" if resolved_backend == "vulkan" else "")
        )
        err_msg = f"No {backend_label} GPU devices detected{hint}"
        _write_stderr_line(f"[eccp131] GPU health check failed: {err_msg}")
        _emit_worker_event(
            emit_events,
            "error",
            backend=resolved_backend,
            message=err_msg,
            exit_code=EXIT_CODE_GPU_HEALTH_FAILED,
        )
        return EXIT_CODE_GPU_HEALTH_FAILED
    gpu_ids = list(range(dev_cnt)) if explicit_ids is None else explicit_ids
    for gid in gpu_ids:
        if gid >= dev_cnt:
            msg = f"Requested {backend_label} device {gid} out of range (only {dev_cnt} visible GPU(s))"
            _write_stderr_line(f"[eccp131] Configuration error: {msg}")
            _emit_worker_event(emit_events, "error", backend=resolved_backend, message=msg, exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
            if emit_events:
                return EXIT_CODE_GPU_HEALTH_FAILED
            raise ValueError(msg)
    if resolved_backend != "cuda" and args.min_power_limit_watts is not None:
        err_msg = (
            f"--min-power-limit-watts requires CUDA nvidia-smi "
            f"and is not supported on {backend_label} backend"
        )
        _write_stderr_line(f"[eccp131] GPU health check failed: {err_msg}")
        _emit_worker_event(
            emit_events,
            "error",
            backend=resolved_backend,
            message=err_msg,
            exit_code=EXIT_CODE_GPU_HEALTH_FAILED,
        )
        return EXIT_CODE_GPU_HEALTH_FAILED

    raw_work_dir = getattr(args, "work_dir", None)
    work_dir_str = raw_work_dir.strip() if isinstance(raw_work_dir, str) else (str(raw_work_dir).strip() if raw_work_dir else "")
    work_dir_path = (
        Path(work_dir_str).expanduser()
        if work_dir_str
        else (Path.home() / ".eccp131_worker")
    )

    if len(gpu_ids) == 1:
        try:
            worker = DistributedLeaseWorker(
                coordinator_url=args.coordinator,
                work_dir=work_dir_path,
                worker_id=args.worker_id,
                team=norm_team,
                auth_token=auth_token,
                device_id=gpu_ids[0],
                batch_per_thread=args.batch_per_thread,
                num_threads=args.num_threads,
                steps_per_call=args.steps_per_call,
                lease_seeds=args.lease_seeds,
                checkpoint_interval_sec=args.checkpoint_interval_sec,
                heartbeat_interval_sec=args.heartbeat_interval_sec,
                spool_flush_dps=spool_flush_dps_arg,
                spool_flush_interval_sec=spool_flush_interval_arg,
                min_power_limit_watts=args.min_power_limit_watts,
                min_raw_bps=getattr(args, "min_raw_bps", None),
                throughput_probe_sec=getattr(args, "throughput_probe_sec", 5.0),
                status_interval_sec=eff_status_interval_sec,
                allow_insecure_http=args.allow_insecure_http,
                backend=resolved_backend,
                emit_events=emit_events,
                remote_checkpoint=(getattr(args, "remote_checkpoint", False) is True),
            )
        except (ValueError, OSError) as exc:
            _write_stderr_line(f"[eccp131] Configuration error: {exc}")
            _emit_worker_event(
                emit_events,
                "error",
                device_id=gpu_ids[0],
                backend=resolved_backend,
                message=str(exc),
                exit_code=EXIT_CODE_GPU_HEALTH_FAILED,
            )
            if emit_events:
                return EXIT_CODE_GPU_HEALTH_FAILED
            raise

        def _handle_sig(_signum, _frame):
            worker.request_stop()

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _handle_sig)
        if control_stdin:
            _start_stdin_stop_watcher(worker.request_stop)
        try:
            res = worker.run(release_on_stop=args.release_on_stop)
        except SpotGpuHealthError as exc:
            _write_stderr_line(f"[eccp131] GPU health check failed: {exc}")
            _emit_worker_event(
                emit_events,
                "error",
                device_id=gpu_ids[0],
                backend=resolved_backend,
                message=str(exc),
                exit_code=EXIT_CODE_GPU_HEALTH_FAILED,
            )
            return EXIT_CODE_GPU_HEALTH_FAILED
        except (CoordinatorHTTPError, urllib.error.URLError, http.client.HTTPException, RuntimeError, OSError, ValueError) as exc:
            if _is_transient_worker_error(exc):
                _write_stderr_line(f"[eccp131] Worker transient error (will retry): {exc}")
                if emit_events:
                    return 1
                raise
            _write_stderr_line(f"[eccp131] Worker fatal error: {exc}")
            _emit_worker_event(
                emit_events,
                "error",
                device_id=gpu_ids[0],
                backend=resolved_backend,
                message=str(exc),
                exit_code=EXIT_CODE_GPU_HEALTH_FAILED,
            )
            if emit_events:
                return EXIT_CODE_GPU_HEALTH_FAILED
            raise
        print(json.dumps(res), flush=True)
        return 0 if (res.get("solved") or res.get("stopped")) else 2

    # Multi-GPU host: spawn 1 isolated child worker process per GPU and forward stop cleanly
    procs: dict[int, subprocess.Popen] = {}
    stdin_signaled: set[int] = set()
    rapid_crashes: dict[int, int] = {}
    last_spawn_t: dict[int, float] = {}
    stop_event = threading.Event()
    stopping = False
    forced_kill = False
    health_failed = False
    child_env = dict(os.environ)
    # Strip any operator admin secret before spawning worker child processes
    child_env.pop("ECCP131_ADMIN_TOKEN", None)
    if auth_token:
        child_env["ECCP131_AUTH_TOKEN"] = auth_token

    def _close_child_stdin(proc: subprocess.Popen) -> None:
        st = getattr(proc, "stdin", None)
        if st is not None:
            try:
                if not st.closed:
                    st.close()
            except (OSError, ValueError):
                pass

    def _spawn_for_gpu(gid: int) -> subprocess.Popen:
        prefix = (
            args.worker_id.strip()[:112]
            if args.worker_id
            else _sanitize_hostname_prefix(socket.gethostname(), max_len=28)
        ) or "node"
        wid = f"{prefix}-gpu{gid}"
        if getattr(sys, "frozen", False):
            base_cmd = [sys.executable]
        else:
            py_flags = ["-O", "-u"]
            if getattr(sys.flags, "dont_write_bytecode", 0):
                py_flags.insert(0, "-B")
            base_cmd = [sys.executable, *py_flags, str(Path(__file__).resolve())]
        cmd = base_cmd + [
            "worker",
            "--coordinator",
            args.coordinator,
            "--work-dir",
            str(work_dir_path / f"gpu_{gid}"),
            "--gpus",
            str(gid),
            "--backend",
            resolved_backend,
            f"--worker-id={wid}",
            "--steps-per-call",
            str(args.steps_per_call),
            "--checkpoint-interval-sec",
            str(args.checkpoint_interval_sec),
            "--heartbeat-interval-sec",
            str(args.heartbeat_interval_sec),
            "--spool-flush-dps",
            str(spool_flush_dps_arg),
            "--spool-flush-interval-sec",
            str(spool_flush_interval_arg),
            "--status-interval-sec",
            str(eff_status_interval_sec),
        ]
        if norm_team is not None:
            cmd.append(f"--team={norm_team}")
        if args.batch_per_thread is not None:
            cmd.extend(["--batch-per-thread", str(args.batch_per_thread)])
        if args.num_threads is not None:
            cmd.extend(["--num-threads", str(args.num_threads)])
        if args.lease_seeds is not None:
            cmd.extend(["--lease-seeds", str(args.lease_seeds)])
        if args.min_power_limit_watts is not None:
            cmd.extend(["--min-power-limit-watts", str(args.min_power_limit_watts)])
        min_raw_bps = getattr(args, "min_raw_bps", None)
        if min_raw_bps is not None:
            cmd.extend(["--min-raw-bps", str(min_raw_bps)])
            cmd.extend(["--throughput-probe-sec", str(getattr(args, "throughput_probe_sec", 5.0))])
        if args.release_on_stop:
            cmd.append("--release-on-stop")
        if getattr(args, "remote_checkpoint", False) is True:
            cmd.append("--remote-checkpoint")
        if args.allow_insecure_http:
            cmd.append("--allow-insecure-http")
        if emit_events:
            cmd.append("--events-json")
        if control_stdin:
            cmd.append("--control-stdin")
        popen_kwargs: dict = {"env": child_env}
        if control_stdin:
            popen_kwargs["stdin"] = subprocess.PIPE
        if sys.platform == "win32":
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            if control_stdin:
                flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            popen_kwargs["creationflags"] = flags
        last_spawn_t[gid] = time.monotonic()
        return subprocess.Popen(cmd, **popen_kwargs)

    def _signal_child_graceful(proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            _close_child_stdin(proc)
            return
        if control_stdin:
            pid_key = id(proc)
            if pid_key in stdin_signaled:
                return
            stdin_signaled.add(pid_key)
            st = getattr(proc, "stdin", None)
            if st is not None:
                try:
                    if not st.closed:
                        st.write(b'{"cmd":"stop"}\n')
                        st.flush()
                except (OSError, ValueError):
                    pass
                _close_child_stdin(proc)
                # Under CREATE_NO_WINDOW / --control-stdin, never fall through to
                # CTRL_BREAK_EVENT or Win32 TerminateProcess() mid-checkpoint.
                return
        if sys.platform == "win32" and hasattr(signal, "CTRL_BREAK_EVENT"):
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
                return
            except OSError:
                if proc.poll() is not None:
                    return
        try:
            proc.terminate()
        except OSError:
            pass

    def _request_supervisor_stop(_signum=None, _frame=None) -> None:
        nonlocal stopping
        stopping = True
        stop_event.set()

    try:
        client = CoordinatorClient(
            args.coordinator,
            auth_token=auth_token,
            timeout_sec=3.0,
            allow_insecure_http=args.allow_insecure_http,
        )
    except ValueError as exc:
        _write_stderr_line(f"[eccp131] Configuration error: {exc}")
        _emit_worker_event(emit_events, "error", backend=resolved_backend, message=str(exc), exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
        if emit_events:
            return EXIT_CODE_GPU_HEALTH_FAILED
        raise
    signal.signal(signal.SIGTERM, _request_supervisor_stop)
    signal.signal(signal.SIGINT, _request_supervisor_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _request_supervisor_stop)
    if control_stdin:
        _start_stdin_stop_watcher(_request_supervisor_stop)

    try:
        if eff_status_interval_sec > 0.0 and not stopping:
            _write_stderr_line(
                f"[eccp131] Launching {len(gpu_ids)} {backend_label} GPU worker(s) "
                f"(gpus={','.join(str(g) for g in gpu_ids)}) | "
                f"coordinator={_safe_coord_url_for_log(args.coordinator)}"
            )
        for gid in gpu_ids:
            if stopping or stop_event.is_set():
                break
            procs[gid] = _spawn_for_gpu(gid)

        def _sup_wait(sec: float) -> bool:
            if control_stdin:
                return stop_event.wait(sec)
            time.sleep(sec)
            return stopping or stop_event.is_set()

        last_status_poll_t = 0.0
        while not stopping and not stop_event.is_set():
            if _sup_wait(2.0):
                break
            now_sup = time.monotonic()
            solved_now = False
            if (now_sup - last_status_poll_t) >= 30.0 and not stopping and not stop_event.is_set():
                last_status_poll_t = now_sup
                try:
                    solved_now = bool(client.status().get("solved"))
                except Exception:
                    pass
            if solved_now:
                _request_supervisor_stop()
                break
            polled = {gid: proc.poll() for gid, proc in list(procs.items())}
            failed_gids = [gid for gid, rc in polled.items() if rc == EXIT_CODE_GPU_HEALTH_FAILED]
            if failed_gids and not stopping and not stop_event.is_set():
                health_failed = True
                err_msg = f"GPU {failed_gids[0]} failed startup health/throughput check (exit {EXIT_CODE_GPU_HEALTH_FAILED}); stopping node"
                _write_stderr_line(f"[eccp131] {err_msg}")
                _request_supervisor_stop()
                break
            for gid, rc in polled.items():
                if rc is not None and not stopping and not stop_event.is_set():
                    _close_child_stdin(procs[gid])
                    if rc == 0:
                        try:
                            if client.status().get("solved"):
                                _request_supervisor_stop()
                                break
                        except Exception:
                            pass
                    else:
                        rapid = (time.monotonic() - last_spawn_t.get(gid, 0.0)) < 30.0
                        rapid_crashes[gid] = (rapid_crashes.get(gid, 0) + 1) if rapid else 1
                        if rapid_crashes[gid] >= 3:
                            health_failed = True
                            err_msg = f"GPU {gid} exited repeatedly (exit {rc}); stopping node"
                            _write_stderr_line(f"[eccp131] {err_msg}")
                            _emit_worker_event(emit_events, "error", device_id=gid, backend=resolved_backend, message=err_msg, exit_code=EXIT_CODE_GPU_HEALTH_FAILED)
                            _request_supervisor_stop()
                            break
                    if _sup_wait(2.0):
                        break
                    if not stopping and not stop_event.is_set():
                        procs[gid] = _spawn_for_gpu(gid)
    finally:
        # Main thread exclusively signals all live children once before waiting the 15s budget
        for proc in list(procs.values()):
            _signal_child_graceful(proc)
        # Wait across all child GPU processes concurrently against a shared preemption budget
        stop_budget_sec = 30.0 if (getattr(args, "remote_checkpoint", False) is True) else 15.0
        deadline = time.monotonic() + stop_budget_sec
        for proc in list(procs.values()):
            rem = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                pass
        for proc in list(procs.values()):
            _close_child_stdin(proc)
            if proc.poll() is None:
                forced_kill = True
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
    if health_failed:
        return EXIT_CODE_GPU_HEALTH_FAILED
    return 1 if forced_kill else 0


def _run_coordinator_cli(args: argparse.Namespace) -> int:
    auth_token = args.auth_token or os.environ.get("ECCP131_AUTH_TOKEN")
    admin_token = args.admin_token or os.environ.get("ECCP131_ADMIN_TOKEN")
    is_loopback = args.host in ("127.0.0.1", "localhost", "::1")
    if not is_loopback and auth_token is None and not args.public_workers:
        raise ValueError(
            f"Refusing to bind unauthenticated coordinator to non-loopback host {args.host!r} "
            "without --auth-token (or ECCP131_AUTH_TOKEN) or explicit --public-workers"
        )
    allow_public = bool(args.public_workers) or (is_loopback and auth_token is None)

    with CoordinatorState(
        data_dir=args.data_dir,
        w=args.w,
        auth_token=auth_token,
        admin_token=admin_token,
        allow_public_workers=allow_public,
        base_seed=args.base_seed,
        default_lease_seeds=args.lease_seeds,
        max_lease_seeds=max(args.lease_seeds, args.max_lease_seeds),
        lease_ttl_sec=args.lease_ttl_sec,
        max_batch_dps=args.max_batch_dps,
        audit_samples_untrusted=args.audit_samples_untrusted,
        audit_rate_untrusted=args.audit_rate_untrusted,
        audit_samples_trusted=args.audit_samples_trusted,
        sync_audit_max_steps=args.sync_audit_max_steps,
        async_audit_queue_max=args.async_audit_queue_max,
        audit_workers=args.audit_workers,
        untrusted_probation_audits=args.untrusted_probation_audits,
        probation_after_unix=getattr(args, "probation_after_unix", None),
        max_steps_mult=args.max_steps_mult,
        hot_cache_slots=args.hot_cache_slots,
    ) as coord:
        srv = CoordinatorHTTPServer(
            (args.host, args.port),
            coord,
            max_concurrent_requests=args.max_concurrent_requests,
            trust_proxy_headers=bool(args.trust_proxy_headers),
            cors_origin=getattr(args, "cors_origin", None),
            dashboard_html_path=None if getattr(args, "no_dashboard", False) else DEFAULT_DASHBOARD_HTML,
        )
        stop_once = threading.Event()

        def _shutdown_sig(_signum, _frame):
            if not stop_once.is_set():
                stop_once.set()
                coord._cancel_flag.value = 1
                if coord.store is not None:
                    coord.store._cancel_flag.value = 1
                    coord.store._compaction_event.set()

                def _do_shutdown() -> None:
                    coord._async_audit_q.close()
                    srv.shutdown()

                threading.Thread(target=_do_shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _shutdown_sig)
        signal.signal(signal.SIGINT, _shutdown_sig)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _shutdown_sig)

        host_b, port_b = srv.server_address[:2]
        host_fmt = f"[{host_b}]" if ":" in str(host_b) else str(host_b)
        print(
            f"ECCp-131 Coordinator listening on http://{host_fmt}:{port_b} | "
            f"w={args.w} | public_workers={allow_public} | audit_workers={args.audit_workers} | "
            f"total_dps={coord.store.total_records}",
            flush=True,
        )
        try:
            srv.serve_forever(poll_interval=0.25)
        finally:
            srv.server_close()
            if not stop_once.is_set():
                coord.flush_background_tasks()
                coord.store.scan_dirty_shards(force=True, wait_collisions=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distributed coordinator & multi-GPU worker daemon for Certicom ECCp-131")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_c = sub.add_parser("coordinator", help="Run the central DP collision & seed-lease coordinator")
    ap_c.add_argument("--data-dir", required=True, help="Persistent directory for archive.dpbin, 256 radix shards, and lease state")
    ap_c.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap_c.add_argument("--port", type=int, default=13100, help="TCP port (default: 13100)")
    ap_c.add_argument("--w", type=int, default=DEFAULT_DP_WIDTH, help=f"Distinguished-point width (default: {DEFAULT_DP_WIDTH})")
    ap_c.add_argument("--auth-token", default=None, help="Bearer token for trusted private fleet workers (or set ECCP131_AUTH_TOKEN)")
    ap_c.add_argument("--admin-token", default=None, help="Explicit Bearer token required to reveal solution_hex over HTTP GET /api/v1/status (or set ECCP131_ADMIN_TOKEN)")
    ap_c.add_argument("--public-workers", action="store_true", help="Allow unauthenticated public contributors with C11 spot-replay auditing")
    ap_c.add_argument("--trust-proxy-headers", action="store_true", help="Trust X-Forwarded-For / X-Real-IP from loopback reverse proxies (127.0.0.1 / ::1)")
    ap_c.add_argument("--cors-origin", default=None, help="Optional Access-Control-Allow-Origin header for read-only GET /api/v1/status & /api/v1/leaderboard (e.g. https://eccp131.org or '*')")
    ap_c.add_argument("--no-dashboard", action="store_true", help="Disable serving static web/ HTML pages (/, /math, /gpu, /blog, /about, /privacy)")
    ap_c.add_argument("--base-seed", type=int, default=1, help="Initial 64-bit walk seed offset (default: 1)")
    ap_c.add_argument("--lease-seeds", type=int, default=1 << 22, help="Default seeds allocated per lease (default: 4,194,304)")
    ap_c.add_argument("--max-lease-seeds", type=int, default=1 << 26, help="Maximum seeds per lease (default: 67,108,864)")
    ap_c.add_argument("--lease-ttl-sec", type=float, default=14400.0, help="Lease expiration TTL in seconds without heartbeat (default: 14400 = 4 hours)")
    ap_c.add_argument("--max-batch-dps", type=int, default=4096, help="Maximum DPs per HTTP submission batch (default: 4096)")
    ap_c.add_argument("--max-concurrent-requests", type=int, default=256, help="Maximum concurrent HTTP worker threads (default: 256)")
    default_audit_workers = max(1, min(4, (os.cpu_count() or 1) // 2))
    ap_c.add_argument("--audit-samples-untrusted", type=int, default=0, help="Minimum C11 walk-replay spot audits per untrusted batch (default: 0; relies on batch-size-invariant --audit-rate-untrusted + guaranteed first-batch audit)")
    ap_c.add_argument("--audit-rate-untrusted", type=float, default=0.01, help="Batch-size-invariant Bernoulli C11 spot-audit rate on untrusted DPs (default: 0.01)")
    ap_c.add_argument("--audit-samples-trusted", type=int, default=0, help="C11 spot audits per trusted private-fleet batch (default: 0)")
    ap_c.add_argument("--sync-audit-max-steps", type=int, default=200_000, help="Max walk steps audited synchronously on HTTP thread before deferring to background audit reservoir (default: 200000)")
    ap_c.add_argument("--async-audit-queue-max", type=int, default=64, help="Bounded step-weighted A-Res reservoir size for background walk audits (default: 64)")
    ap_c.add_argument("--audit-workers", type=int, default=default_audit_workers, help=f"Parallel background C11 walk-audit threads (default: {default_audit_workers})")
    ap_c.add_argument("--untrusted-probation-audits", type=int, default=0, help="Require N passing C11 audits before displaying an untrusted worker on the public leaderboard (default: 0)")
    ap_c.add_argument("--probation-after-unix", type=float, default=None, help="Apply --untrusted-probation-audits only to workers first seen at/after this Unix timestamp (grandfathers historical workers)")
    ap_c.add_argument("--max-steps-mult", type=int, default=DEFAULT_MAX_LEN_MULT, help=f"Maximum accepted DP walk length as a multiple of 2^w (default: {DEFAULT_MAX_LEN_MULT})")
    ap_c.add_argument("--hot-cache-slots", type=int, default=1 << 20, help="Power-of-two entries in 16 B/entry hot RAM collision cache (default: 1,048,576 = 16 MiB)")

    ap_w = sub.add_parser("worker", help="Run single- or multi-GPU distributed lease worker")
    ap_w.add_argument("--coordinator", required=True, help="Coordinator base URL (e.g. https://coord.example.com or http://127.0.0.1:13100)")
    ap_w.add_argument(
        "--work-dir",
        default=None,
        help="Local directory for .dpbin spool and live GPU slot checkpoints (default: ~/.eccp131_worker)",
    )
    ap_w.add_argument("--gpus", default="all", help="Comma-separated GPU device IDs or 'all' (default: all)")
    ap_w.add_argument("--backend", choices=VALID_GPU_BACKENDS, default="auto", help="GPU backend: auto (CUDA, else Apple Metal, else Vulkan for AMD/Intel), cuda, metal, or vulkan (default: auto)")
    ap_w.add_argument("--worker-id", default=None, help="Worker identifier prefix (default: <hostname>-gpu<id>)")
    ap_w.add_argument("--team", default=None, help="Optional team/sponsor handle for public leaderboard attribution (1..64 printable ASCII, no spaces)")
    ap_w.add_argument("--auth-token", default=None, help="Bearer token for private fleet authentication (or set ECCP131_AUTH_TOKEN)")
    ap_w.add_argument("--batch-per-thread", type=int, default=None, help="Walks per GPU walker thread (default: auto by GPU arch — 12 on Blackwell sm_120, 16 on Ada sm_89 / Vulkan, 32 on Apple Silicon Metal, 12 otherwise)")
    ap_w.add_argument("--num-threads", type=int, default=None, help="Override GPU walker thread count")
    ap_w.add_argument("--steps-per-call", type=int, default=DEFAULT_STEPS_PER_CALL, help=f"Steps per GPU launch batch (default: {DEFAULT_STEPS_PER_CALL})")
    ap_w.add_argument("--lease-seeds", type=int, default=None, help="Requested seeds per lease")
    ap_w.add_argument("--checkpoint-interval-sec", type=float, default=300.0, help="Rolling GPU slot checkpoint interval in seconds (default: 300)")
    ap_w.add_argument("--heartbeat-interval-sec", type=float, default=60.0, help="Coordinator lease heartbeat interval in seconds (default: 60)")
    ap_w.add_argument("--spool-flush-dps", type=int, default=256, help="Flush local DP spool once this many DPs accumulate (default: 256)")
    ap_w.add_argument("--spool-flush-interval-sec", type=float, default=30.0, help="Maximum seconds before flushing staged DPs to coordinator (default: 30)")
    ap_w.add_argument("--status-interval-sec", type=float, default=DEFAULT_STATUS_INTERVAL_SEC, help=f"Periodic worker progress log interval on stderr in seconds (0 to disable, default: {int(DEFAULT_STATUS_INTERVAL_SEC)})")
    ap_w.add_argument("--min-power-limit-watts", type=float, default=None, help="Require GPU power limit >= watts at boot (e.g. 580 for 600W RTX 5090)")
    ap_w.add_argument("--min-raw-bps", type=float, default=None, help="Require full-GPU sustained raw throughput >= billions of steps/sec at boot (e.g. 32.0 for RTX 5090, 13.0 for RTX 5070 Ti; exits 78 on failure)")
    ap_w.add_argument("--throughput-probe-sec", type=float, default=5.0, help="Timed full-GPU throughput probe duration in seconds when --min-raw-bps is set (default: 5.0)")
    ap_w.add_argument("--release-on-stop", action="store_true", help="Release unused lease seeds to coordinator on stop instead of saving for local resume")
    ap_w.add_argument("--remote-checkpoint", action="store_true", help="Upload/park and resume GPU slot checkpoints via coordinator (requires --auth-token)")
    ap_w.add_argument("--allow-insecure-http", action="store_true", help="Allow plaintext http:// coordinator URLs on trusted private WireGuard/VPC links")
    ap_w.add_argument("--events-json", action="store_true", help="Emit structured ECCP131_EVENT JSON telemetry lines on stderr for GUI/supervisors")
    ap_w.add_argument("--control-stdin", action="store_true", help="Watch stdin for 'stop' or EOF to trigger graceful checkpoint shutdown without console signals")

    ap_s = sub.add_parser("status", help="Query coordinator campaign status")
    ap_s.add_argument("--coordinator", required=True, help="Coordinator base URL")
    ap_s.add_argument("--auth-token", default=None, help="Optional admin Bearer token (prefer ECCP131_ADMIN_TOKEN env var to keep secrets out of process argv)")
    ap_s.add_argument("--allow-insecure-http", action="store_true", help="Allow plaintext http:// coordinator URLs on trusted private links")

    ap_l = sub.add_parser("leaderboard", help="Query public verified contributor & team leaderboard")
    ap_l.add_argument("--coordinator", required=True, help="Coordinator base URL")
    ap_l.add_argument("--limit", type=int, default=50, help="Max workers/teams returned (default: 50, max: 200)")
    ap_l.add_argument("--allow-insecure-http", action="store_true", help="Allow plaintext http:// coordinator URLs on trusted private links")

    args = ap.parse_args(argv)
    if args.cmd == "coordinator":
        return _run_coordinator_cli(args)
    if args.cmd == "worker":
        return run_multi_gpu_supervisor(args)
    if args.cmd == "status":
        tok = args.auth_token or os.environ.get("ECCP131_ADMIN_TOKEN") or os.environ.get("ECCP131_AUTH_TOKEN")
        st = CoordinatorClient(
            args.coordinator, auth_token=tok, allow_insecure_http=args.allow_insecure_http
        ).status()
        print(json.dumps(st, indent=2, sort_keys=True))
        return 0
    if args.cmd == "leaderboard":
        lb = CoordinatorClient(
            args.coordinator, allow_insecure_http=args.allow_insecure_http
        ).leaderboard(limit=args.limit)
        print(json.dumps(lb, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
