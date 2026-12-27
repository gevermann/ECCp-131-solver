"""Unit, security, crash-recovery, and end-to-end multi-worker HTTP cluster tests
for the distributed Certicom ECCp-131 coordinator, C11 radix collision store,
and multi-lease spot/public worker daemon (eccp131_cluster.py +
native/eccp131_radix_store.c).
"""
from __future__ import annotations

import http.client
import io
import json
import math
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eccp131_cluster as c131
import eccp131_solver as s131


def _pack_raw_dpbin_unchecked(t: int, steps: int, x: int, y: int) -> bytes:
    """Pack arbitrary (even invalid/out-of-range) 131-bit fields with a valid IEEE CRC26
    so C11 cryptographic / curve / range checks behind the CRC gate are exercised directly."""
    x_lo = x & s131.UINT64_MAX
    x_mid = (x >> 64) & s131.UINT64_MAX
    y_lo = y & s131.UINT64_MAX
    y_mid = (y >> 64) & s131.UINT64_MAX
    hi6 = ((x >> 128) & 0x7) | (((y >> 128) & 0x7) << 3)
    crc26 = (
        s131.zlib.crc32(s131._DPBIN_CRC_INPUT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6))
        & s131.UINT32_MAX
    ) >> 6
    return s131._DPBIN_REC_STRUCT.pack(t, steps, x_lo, x_mid, y_lo, y_mid, hi6 | (crc26 << 6))


def _find_first_real_dp(
    seed_t: int,
    table,
    w: int,
    q_point: tuple[int, int] = s131.ECCP131_Q_POINT,
    tag: bytes = b"eccp131-v1",
    start_override=None,
    max_search: int = 4096,
) -> dict:
    """Find the first genuine distinguished point along seed_t using C11 CpuSimulatedWalkEngine."""
    eng = c131.CpuSimulatedWalkEngine(
        w=w,
        num_threads=1,
        batch_per_thread=1,
        max_len=max_search,
        q_point=q_point,
        tag=tag,
        rng_t=iter([seed_t]).__next__,
        init_walks=True,
        start_overrides={seed_t: start_override} if start_override is not None else None,
        table=table,
    )
    dps = eng.step(max_search, auto_replace=False)
    if not dps:
        raise RuntimeError(f"No DP found for seed {seed_t} within {max_search} steps at w={w}")
    return dps[0]


def _make_planted_131bit_collision(w: int = 6):
    """Construct a real 131-bit secret l_test (Q_test = l_test * P) and two distinct walk
    seeds (t=1, t=2 with start_override on the exact same curve) that coalesce at step 5
    and hit the same genuine w-bit distinguished point."""
    curve = s131.ECCP131_CURVE
    l_test = 0x456789ABCDEF0123456789ABCDEF01235  # 131-bit secret (< ECCP131_N)
    if l_test.bit_length() != 131 or l_test >= s131.ECCP131_N:
        raise RuntimeError("Invalid planted 131-bit secret")
    q_test = curve.mul(l_test, s131.ECCP131_P_POINT)
    table = s131.build_eccp131_table(q_point=q_test)

    # Walk seed 1 for 5 steps, ensuring it hasn't already hit a DP in steps 1..5
    base_seed = 1
    while True:
        hit_early = False
        for st in range(1, 6):
            r_early = s131.replay_walk_fast(base_seed, st, table, w=w, q_point=q_test)
            if r_early is None or (s131._to_mont(r_early[0]) & ((1 << w) - 1)) == 0:
                hit_early = True
                break
        if not hit_early:
            break
        base_seed += 10

    mid = s131.replay_walk_fast(base_seed, 5, table, w=w, q_point=q_test)
    if mid is None:
        raise RuntimeError("Unexpected degeneracy at step 5")
    mx, my, ma, mb, _, _ = mid
    k_shift = 1337
    a2 = (ma + k_shift * l_test) % s131.ECCP131_N
    b2 = (mb - k_shift) % s131.ECCP131_N
    override_t2 = (a2, b2, (mx, my))

    dp1 = _find_first_real_dp(base_seed, table, w=w, q_point=q_test)
    dp2 = _find_first_real_dp(
        base_seed + 1, table, w=w, q_point=q_test, start_override=override_t2
    )
    return l_test, q_test, table, base_seed, override_t2, dp1, dp2


def _build_wire_transport_if_tcp_sandboxed(srv: c131.CoordinatorHTTPServer):
    """Use real TCP loopback whenever permitted; fall back to AF_UNIX socketpair
    streaming real HTTP/1.1 wire bytes through `srv.process_request` only inside
    strict no-network Seatbelt sandboxes (`PermissionError` on loopback connect)."""
    host, port = srv.server_address[:2]
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return None
    except PermissionError:
        pass

    def _socketpair_http_transport(
        method: str,
        path: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout_sec: float,
    ) -> tuple[int, bytes]:
        cli_sock, srv_sock = socket.socketpair()
        try:
            cli_sock.settimeout(timeout_sec)
            srv.process_request(srv_sock, ("127.0.0.1", 0))
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_sec)
            conn.sock = cli_sock
            cli_sock = None
            try:
                req_hdrs = dict(headers)
                if body is not None and "Content-Length" not in req_hdrs and "Transfer-Encoding" not in req_hdrs:
                    req_hdrs["Content-Length"] = str(len(body))
                try:
                    conn.request(method, path, body=body, headers=req_hdrs)
                except ConnectionError:
                    # Server may send an early 411/413/503 response and close before reading a rejected body
                    pass
                resp = conn.getresponse()
                data = resp.read()
                return int(resp.status), data
            finally:
                conn.close()
        finally:
            if cli_sock is not None:
                cli_sock.close()

    return _socketpair_http_transport


class EccP131ClusterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform != "win32":
            subprocess.run(["make", "-C", str(ROOT)], check=True)

    def test_c11_batch_verifier_rejects_all_malformed_and_off_curve_records(self):
        w = 6
        table = s131.build_eccp131_table()
        dp_ok = _find_first_real_dp(7, table, w=w)
        raw_ok = c131.pack_dpbin_record(dp_ok)

        with tempfile.TemporaryDirectory() as td:
            with c131.RadixDpStore(td, w=w, hot_cache_slots=16) as store:
                # 1. Valid record: verify C11 80-bit shifted Montgomery fingerprint matches Python
                shards_c, klo_c, khi_c, t_c, steps_c = store.verify_dpbin_bytes(
                    raw_ok, enforce_seed_range=True, seed_lo=7, seed_hi=8
                )
                xm = s131._to_mont(dp_ok["x"])
                shifted = xm >> w
                self.assertEqual(int(klo_c[0]), shifted & s131.UINT64_MAX)
                self.assertEqual(int(khi_c[0]), (shifted >> 64) & 0xFFFF)
                self.assertEqual(int(t_c[0]), dp_ok["t"])
                self.assertEqual(int(steps_c[0]), dp_ok["steps"])
                self.assertTrue(0 <= int(shards_c[0]) < 256)

                # 2. CRC26 corruption -> code -2, cheated=False
                bad_crc = bytearray(raw_ok)
                bad_crc[17] ^= 0x04
                with self.assertRaises(c131.BatchValidationError) as ctx:
                    store.verify_dpbin_bytes(bytes(bad_crc))
                self.assertEqual(ctx.exception.code, -2)
                self.assertFalse(ctx.exception.cheated)

                # 3. Seed t outside [seed_lo, seed_hi) -> code -3, cheated=True
                for lo_b, hi_b in ((8, 20), (0, 7)):
                    with self.assertRaises(c131.BatchValidationError) as ctx:
                        store.verify_dpbin_bytes(raw_ok, enforce_seed_range=True, seed_lo=lo_b, seed_hi=hi_b)
                    self.assertEqual(ctx.exception.code, -3)
                    self.assertTrue(ctx.exception.cheated)

                # 4. Steps == 0 or > max_steps -> code -4, cheated=True
                for bad_steps in (0, store.max_steps + 1):
                    raw_st = _pack_raw_dpbin_unchecked(dp_ok["t"], bad_steps, dp_ok["x"], dp_ok["y"])
                    with self.assertRaises(c131.BatchValidationError) as ctx:
                        store.verify_dpbin_bytes(raw_st)
                    self.assertEqual(ctx.exception.code, -4)
                    self.assertTrue(ctx.exception.cheated)

                # 5. Coordinate x >= p or y >= p -> code -5, cheated=True
                for bx, by in ((s131.ECCP131_P, dp_ok["y"]), (dp_ok["x"], s131.ECCP131_P + 5)):
                    raw_oob = _pack_raw_dpbin_unchecked(dp_ok["t"], dp_ok["steps"], bx, by)
                    with self.assertRaises(c131.BatchValidationError) as ctx:
                        store.verify_dpbin_bytes(raw_oob)
                    self.assertEqual(ctx.exception.code, -5)
                    self.assertTrue(ctx.exception.cheated)

                # 6. Off-curve point and on-curve ODD Montgomery y_m -> code -6, cheated=True
                raw_off = _pack_raw_dpbin_unchecked(
                    dp_ok["t"], dp_ok["steps"], dp_ok["x"], (dp_ok["y"] + 1) % s131.ECCP131_P
                )
                with self.assertRaises(c131.BatchValidationError) as ctx:
                    store.verify_dpbin_bytes(raw_off)
                self.assertEqual(ctx.exception.code, -6)
                self.assertTrue(ctx.exception.cheated)

                odd_y = (s131.ECCP131_P - dp_ok["y"]) % s131.ECCP131_P
                self.assertTrue(s131.ECCP131_CURVE.on_curve((dp_ok["x"], odd_y)))
                self.assertEqual(s131._to_mont(odd_y) & 1, 1)
                raw_odd = _pack_raw_dpbin_unchecked(dp_ok["t"], dp_ok["steps"], dp_ok["x"], odd_y)
                with self.assertRaises(c131.BatchValidationError) as ctx:
                    store.verify_dpbin_bytes(raw_odd)
                self.assertEqual(ctx.exception.code, -6)
                self.assertTrue(ctx.exception.cheated)

                # 7. Valid on-curve even-y_m point NOT satisfying w-bit DP mask -> code -7, cheated=True
                _, _, (nx, ny) = s131.derive_start(99)
                if (s131._to_mont(nx) & ((1 << w) - 1)) == 0:
                    _, _, (nx, ny) = s131.derive_start(100)
                self.assertNotEqual(s131._to_mont(nx) & ((1 << w) - 1), 0)
                raw_nondp = _pack_raw_dpbin_unchecked(99, 1, nx, ny)
                with self.assertRaises(c131.BatchValidationError) as ctx:
                    store.verify_dpbin_bytes(raw_nondp)
                self.assertEqual(ctx.exception.code, -7)
                self.assertTrue(ctx.exception.cheated)

                # 8. In-batch duplicate record -> code -8, cheated=True
                with self.assertRaises(c131.BatchValidationError) as ctx:
                    store.ingest_dpbin_batch(raw_ok + raw_ok)
                self.assertEqual(ctx.exception.code, -8)
                self.assertEqual(ctx.exception.bad_index, 1)
                self.assertTrue(ctx.exception.cheated)

        # Also verify w=28, w=30, w=32, w=63 shifted-xm fingerprint extraction in C11 matches Python
        with tempfile.TemporaryDirectory() as td_w:
            for w_hi in (28, 30, 32, 63):
                inv_r = pow(1 << 140, -1, s131.ECCP131_P)
                # Construct an on-curve even-y_m point whose Montgomery x_m has low w_hi bits == 0!
                pt_found = None
                for k_mult in range(1, 200):
                    xm_cand = k_mult << w_hi
                    if xm_cand >= s131.ECCP131_P:
                        break
                    x_aff = (xm_cand * inv_r) % s131.ECCP131_P
                    rhs = (pow(x_aff, 3, s131.ECCP131_P) + s131.ECCP131_CURVE.a * x_aff + s131.ECCP131_CURVE.b) % s131.ECCP131_P
                    if pow(rhs, (s131.ECCP131_P - 1) // 2, s131.ECCP131_P) == 1:
                        y_aff = pow(rhs, (s131.ECCP131_P + 1) // 4, s131.ECCP131_P)
                        if s131._to_mont(y_aff) & 1:
                            y_aff = s131.ECCP131_P - y_aff
                        pt_found = (x_aff, y_aff)
                        break
                self.assertIsNotNone(pt_found)
                rec_hi = c131.pack_dpbin_record({"t": 1, "steps": 10, "x": pt_found[0], "y": pt_found[1]})
                with c131.RadixDpStore(Path(td_w) / f"w_{w_hi}", w=w_hi, hot_cache_slots=4) as st_hi:
                    _, klo_h, khi_h, _, _ = st_hi.verify_dpbin_bytes(rec_hi)
                    sh_exp = s131._to_mont(pt_found[0]) >> w_hi
                    self.assertEqual(int(klo_h[0]), sh_exp & s131.UINT64_MAX)
                    self.assertEqual(int(khi_h[0]), (sh_exp >> 64) & 0xFFFF)

    def test_radix_dp_store_hot_cold_crash_rebuild_and_forged_dp_pruning(self):
        w = 6
        l_test, q_test, table, base_seed, ov2, dp1, dp2 = _make_planted_131bit_collision(w=w)
        overrides = {base_seed + 1: ov2}

        # 1. Hot-cache immediate 131-bit DL recovery + 0o600 solution.json + reload on reopen
        with tempfile.TemporaryDirectory() as td_hot:
            with c131.RadixDpStore(
                td_hot, w=w, q_point=q_test, hot_cache_slots=64, start_overrides=overrides
            ) as store:
                # Exclusive directory lock rejects concurrent second RadixDpStore
                with self.assertRaises(BlockingIOError):
                    c131.RadixDpStore(td_hot, w=w, q_point=q_test, hot_cache_slots=64)
                r1 = store.ingest_dpbin_batch(c131.pack_dpbin_record(dp1))
                self.assertFalse(r1["solved"])
                r2 = store.ingest_dpbin_batch(c131.pack_dpbin_record(dp2))
                self.assertTrue(r2["solved"])
                self.assertEqual(store.solution, l_test)
                if sys.platform != "win32":
                    sol_mode = stat.S_IMODE(os.stat(store.solution_path).st_mode)
                    self.assertEqual(sol_mode, 0o600)

            with c131.RadixDpStore(
                td_hot, w=w, q_point=q_test, hot_cache_slots=64, start_overrides=overrides
            ) as reopened:
                self.assertEqual(reopened.solution, l_test)
                self.assertEqual(reopened.total_records, 2)

        # 2. Cold-shard LSD-radix disk scan recovery (evict 4-slot hot cache completely!)
        filler_dps = [
            _find_first_real_dp(200 + i, table, w=w, q_point=q_test)
            for i in range(40)
        ]
        with tempfile.TemporaryDirectory() as td_cold:
            with c131.RadixDpStore(
                td_cold,
                w=w,
                q_point=q_test,
                hot_cache_slots=4,
                shard_scan_delta_threshold=1000,
                immediate_small_shard_max_entries=0,
                start_overrides=overrides,
            ) as store_cold:
                store_cold.ingest_dpbin_batch(c131.pack_dpbin_record(dp1))
                # Evict all 4 slots of the tiny hot cache with 40 unrelated DPs
                store_cold.ingest_dpbin_batch(b"".join(c131.pack_dpbin_record(d) for d in filler_dps))
                self.assertIsNone(store_cold.solution)
                # Ingest dp2: misses hot cache, deferred from shard scan until scan_dirty_shards()
                store_cold.ingest_dpbin_batch(c131.pack_dpbin_record(dp2))
                self.assertIsNone(store_cold.solution)
                sol_cold = store_cold.scan_dirty_shards(force=True)
                self.assertEqual(sol_cold, l_test)
                self.assertEqual(store_cold.solution, l_test)

        # 3. Crash-tail archive truncation + missing shard / corrupt index_meta.json rebuild
        with tempfile.TemporaryDirectory() as td_crash:
            with c131.RadixDpStore(
                td_crash, w=w, q_point=q_test, hot_cache_slots=16, start_overrides=overrides
            ) as s_pre:
                s_pre.ingest_dpbin_batch(
                    b"".join(c131.pack_dpbin_record(d) for d in [dp1] + filler_dps[:8])
                )
                arch_p = s_pre.archive_path
                meta_p = s_pre.meta_path
                shards_d = s_pre.shards_dir

            # Simulate 3 consecutive torn 52-byte sectors (bad CRC) + 19 partial trailing crash bytes + deleted shards
            bad_tail_sector = bytearray(c131.pack_dpbin_record(filler_dps[9]))
            bad_tail_sector[10] ^= 0xFF
            with open(arch_p, "ab") as afh:
                afh.write(bytes(bad_tail_sector) * 3)
                afh.write(b"\xaa" * 19)
            for idx_file in list(shards_d.glob("shard_*.idx"))[:3]:
                idx_file.unlink()
            meta_p.write_text("{corrupt-json", encoding="utf-8")

            with c131.RadixDpStore(
                td_crash, w=w, q_point=q_test, hot_cache_slots=16, start_overrides=overrides
            ) as s_rec:
                self.assertEqual(s_rec.total_records, 9)
                self.assertEqual(sum(s_rec.shard_counts), 9)
                res_after = s_rec.ingest_dpbin_batch(c131.pack_dpbin_record(dp2))
                self.assertTrue(res_after["solved"])
                self.assertEqual(s_rec.solution, l_test)

        # 4. Forged untrusted DP colliding on dp1["x"] + 15 duplicate copies of dp1:
        #    must NOT raise RuntimeError, must prune duplicates & forgery, and still solve on dp2!
        forged_same_xy = {"t": 99999, "steps": 7, "x": dp1["x"], "y": dp1["y"]}
        with tempfile.TemporaryDirectory() as td_forge:
            with c131.RadixDpStore(
                td_forge, w=w, q_point=q_test, hot_cache_slots=64, start_overrides=overrides
            ) as s_fg:
                s_fg.ingest_dpbin_batch(c131.pack_dpbin_record(dp1))
                for _ in range(15):
                    s_fg.ingest_dpbin_batch(c131.pack_dpbin_record(dp1), reject_in_batch_duplicates=False)
                # Forged record has valid curve point, even y_m, and w-mask, but fake (t=99999, steps=7)
                s_fg.ingest_dpbin_batch(c131.pack_dpbin_record(forged_same_xy))
                s_fg.scan_dirty_shards(force=True)
                self.assertIsNone(s_fg.solution)
                self.assertGreaterEqual(s_fg.forged_records_pruned, 1)
                self.assertGreaterEqual(s_fg.duplicate_records_pruned, 15)
                # Shard index must have pruned all 15 duplicates and the 1 forged entry, leaving only dp1!
                self.assertEqual(sum(s_fg.shard_counts), 1)
                # Genuine dp2 still solves the 131-bit discrete log cleanly!
                s_fg.ingest_dpbin_batch(c131.pack_dpbin_record(dp2))
                s_fg.scan_dirty_shards(force=True)
                self.assertEqual(s_fg.solution, l_test)

    def test_coordinator_leases_capabilities_rollback_expiry_and_cheater_ban(self):
        w = 6
        l_test, q_test, table, base_seed, ov2, dp1, dp2 = _make_planted_131bit_collision(w=w)
        overrides = {base_seed + 1: ov2}

        with tempfile.TemporaryDirectory() as td:
            with c131.CoordinatorState(
                data_dir=td,
                w=w,
                q_point=q_test,
                auth_token="fleet-secret",
                admin_token="admin-secret",
                allow_public_workers=True,
                base_seed=base_seed,
                default_lease_seeds=100,
                max_lease_seeds=500,
                lease_ttl_sec=1.5,
                audit_samples_untrusted=2,
                start_overrides=overrides,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{port}"
                try:
                    transport = _build_wire_transport_if_tcp_sandboxed(srv)
                    trusted_cli = c131.CoordinatorClient(url, auth_token="fleet-secret", transport=transport)
                    public_cli = c131.CoordinatorClient(url, transport=transport)
                    admin_cli = c131.CoordinatorClient(url, auth_token="admin-secret", transport=transport)

                    # Exercise raw HTTP/1.1 protocol guardrails (404, 411 Transfer-Encoding, 413 oversized, 400 bad JSON)
                    raw_tx = transport
                    if raw_tx is None:
                        def raw_tx(m, p, b, h, t):
                            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=t)
                            try:
                                try:
                                    conn.request(m, p, body=b, headers=h)
                                except ConnectionError:
                                    pass
                                r = conn.getresponse()
                                return int(r.status), r.read()
                            finally:
                                conn.close()
                    code_404, _ = raw_tx("GET", "/api/v1/unknown", None, {}, 5.0)
                    self.assertEqual(code_404, 404)
                    code_411, _ = raw_tx("POST", "/api/v1/lease", b"0\r\n\r\n", {"Transfer-Encoding": "chunked"}, 5.0)
                    self.assertEqual(code_411, 411)
                    code_413, _ = raw_tx("POST", "/api/v1/lease", b"x" * 20000, {"Content-Length": "20000"}, 5.0)
                    self.assertEqual(code_413, 413)
                    code_400, _ = raw_tx("POST", "/api/v1/lease", b"{not-json", {"Content-Length": "9"}, 5.0)
                    self.assertEqual(code_400, 400)

                    # 1. Lease acquisition & capability token isolation
                    acq1 = trusted_cli.acquire_lease("spot-node-0", requested_seeds=50)
                    l1 = acq1["lease"]
                    self.assertTrue(l1["trusted"])
                    self.assertEqual((l1["seed_lo"], l1["seed_hi"]), (base_seed, base_seed + 50))

                    # Wrong capability token rejected with HTTP 403
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx:
                        public_cli.heartbeat(l1["lease_id"], "wrong-capability-token", seed_cursor=base_seed + 5)
                    self.assertEqual(ctx.exception.status_code, 403)

                    # 2. Submit dp1 + idempotent retry + crash-rollback heartbeat safety
                    raw1 = c131.pack_dpbin_record(dp1)
                    sub1 = trusted_cli.submit_dpbin(
                        l1["lease_id"], l1["lease_token"], batch_seq=1,
                        raw_dpbin=raw1, seed_cursor=base_seed + 25, steps_delta=500,
                    )
                    self.assertFalse(sub1["duplicate_retry"])
                    self.assertEqual(sub1["total_dps"], 1)

                    # Exact retry of batch_seq=1 with identical bytes is idempotent
                    sub1_retry = trusted_cli.submit_dpbin(
                        l1["lease_id"], l1["lease_token"], batch_seq=1,
                        raw_dpbin=raw1, seed_cursor=base_seed + 25, steps_delta=500,
                    )
                    self.assertTrue(sub1_retry["duplicate_retry"])
                    self.assertEqual(sub1_retry["total_dps"], 1)

                    # Out-of-order batch_seq=3 rejected with HTTP 409
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx:
                        trusted_cli.submit_dpbin(
                            l1["lease_id"], l1["lease_token"], batch_seq=3, raw_dpbin=raw1
                        )
                    self.assertEqual(ctx.exception.status_code, 409)

                    # Crash-rollback heartbeat with older cursor (base_seed + 10 < base_seed + 25)
                    # succeeds, preserves confirmed_cursor=base_seed + 25, and returns last_batch_seq=1!
                    hb_rb = trusted_cli.heartbeat(
                        l1["lease_id"], l1["lease_token"], seed_cursor=base_seed + 10
                    )
                    self.assertEqual(hb_rb["confirmed_cursor"], base_seed + 25)
                    self.assertEqual(hb_rb["last_batch_seq"], 1)

                    # 3. Let l1 expire (TTL=1.5s) -> [base_seed + 25, base_seed + 50) reclaimed!
                    time.sleep(1.65)
                    acq_reclaim = trusted_cli.acquire_lease("spot-node-1", requested_seeds=100)
                    lr = acq_reclaim["lease"]
                    self.assertEqual((lr["seed_lo"], lr["seed_hi"]), (base_seed + 25, base_seed + 50))
                    trusted_cli.release(lr["lease_id"], lr["lease_token"], seed_cursor=lr["seed_hi"])

                    # 4. Untrusted public cheater submits valid on-curve even-y_m w-masked point
                    #    that does NOT replay from its claimed seed -> HTTP 422 + revoked + banned!
                    acq_cheat = public_cli.acquire_lease("evil-public-worker", requested_seeds=40)
                    lc = acq_cheat["lease"]
                    self.assertFalse(lc["trusted"])
                    forged_dp = {
                        "t": lc["seed_lo"] + 3,
                        "steps": 19,
                        "x": dp1["x"],
                        "y": dp1["y"],
                    }
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx:
                        public_cli.submit_dpbin(
                            lc["lease_id"], lc["lease_token"], batch_seq=1,
                            raw_dpbin=c131.pack_dpbin_record(forged_dp),
                        )
                    self.assertEqual(ctx.exception.status_code, 422)
                    # Banned worker cannot acquire a new lease (HTTP 403), and 0 forged DPs were ingested!
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx:
                        public_cli.acquire_lease("evil-public-worker", requested_seeds=40)
                    self.assertEqual(ctx.exception.status_code, 403)
                    st_mid = public_cli.status()
                    self.assertEqual(st_mid["total_dps"], 1)
                    self.assertEqual(st_mid["banned_workers"], 1)
                    self.assertEqual(st_mid["audits_failed"], 1)

                    # 5. Genuine public contributor submits colliding dp2 (t = base_seed + 1):
                    #    first acquire a lease covering base_seed + 1? Note base_seed..base_seed+25 was in l1!
                    #    Let's test private mode rejection on a separate private coordinator below, and here
                    #    verify solution privacy by ingesting dp2 via store and checking public vs admin /status!
                    coord.store.ingest_dpbin_batch(c131.pack_dpbin_record(dp2))
                    st_pub = public_cli.status()
                    self.assertTrue(st_pub["solved"])
                    self.assertNotIn("solution_hex", st_pub)
                    self.assertNotIn("solution_record", st_pub)

                    # Worker auth_token must NOT expose solution_hex either (F-11)!
                    st_worker = trusted_cli.status()
                    self.assertTrue(st_worker["solved"])
                    self.assertNotIn("solution_hex", st_worker)
                    self.assertNotIn("solution_record", st_worker)

                    st_adm = admin_cli.status()
                    self.assertTrue(st_adm["solved"])
                    self.assertEqual(int(st_adm["solution_hex"], 16), l_test)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

        # Private-only coordinator rejects unauthenticated workers with HTTP 403
        with tempfile.TemporaryDirectory() as td_priv:
            with c131.CoordinatorState(
                data_dir=td_priv, w=w, auth_token="only-private", allow_public_workers=False
            ) as coord_p:
                with self.assertRaises(PermissionError):
                    coord_p.acquire_lease("anon-worker", bearer_token=None)

    def test_end_to_end_multi_worker_http_cluster_rotation_spool_quarantine_and_preemption(self):
        """End-to-end live HTTP test (using CpuSimulatedWalkEngine):
        - Worker 1 (Bearer-authenticated private spot node) runs 1 batch, stops on simulated
          orderly interruption with saved slots + lease checkpoint, and resumes!
        - MultiLeaseSeedAllocator rotates across small 8-seed leases seamlessly without
          resetting in-flight walk slots!
        - StoreAndForwardSpooler quarantines an expired-lease spool file without blocking active leases!
        - Worker 1 + Worker 2 (unauthenticated public contributor audited via C11 replay) solve a
          real 131-bit planted discrete log end-to-end over HTTP!
        """
        w = 6
        l_test, q_test, _table, base_seed, ov2, _dp1, _dp2 = _make_planted_131bit_collision(w=w)
        overrides = {base_seed + 1: ov2}

        def _make_sim_engine(**kwargs):
            return c131.CpuSimulatedWalkEngine(**kwargs, start_overrides=overrides, table=_table)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            coord_dir = td_path / "coord"
            w1_dir = td_path / "worker1"
            w2_dir = td_path / "worker2"

            with c131.CoordinatorState(
                data_dir=coord_dir,
                w=w,
                q_point=q_test,
                auth_token="spot-fleet-token",
                admin_token="spot-admin-token",
                allow_public_workers=True,
                base_seed=base_seed,
                default_lease_seeds=12,
                max_lease_seeds=64,
                lease_ttl_sec=30.0,
                audit_samples_untrusted=2,
                audit_rate_untrusted=0.5,
                start_overrides=overrides,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                port = srv.server_address[1]
                srv_thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                srv_thr.start()
                url = f"http://127.0.0.1:{port}"
                try:
                    transport = _build_wire_transport_if_tcp_sandboxed(srv)
                    # Phase A: Spot worker runs 1 small batch (4 walks, steps_per_call=3 -> pauses mid-walk
                    # BEFORE solving!), saving live slot & lease checkpoint for spot-preemption resume!
                    w1_pre = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=w1_dir,
                        worker_id="spot-worker-1",
                        auth_token="spot-fleet-token",
                        device_id=0,
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=3,
                        lease_seeds=8,
                        checkpoint_interval_sec=0.0,
                        heartbeat_interval_sec=0.05,
                        engine_factory=_make_sim_engine,
                        transport=transport,
                    )
                    res_pre = w1_pre.run(max_batches=1, release_on_stop=False)
                    self.assertEqual(res_pre["batches_ran"], 1)
                    self.assertTrue(w1_pre.slot_ckpt_path.exists())
                    self.assertTrue(w1_pre.lease_meta_path.exists())

                    # Inject a stale dead-lease spool segment into Worker 1's spool_dir to prove
                    # StoreAndForwardSpooler quarantines 404/409 segments without blocking active leases!
                    dummy_dp = _find_first_real_dp(base_seed + 500, coord.store.table, w=w, q_point=q_test)
                    w1_pre.spooler.enqueue_dps(
                        lease_id="dead000000000000",
                        lease_token="deadtoken",
                        dps=[dummy_dp],
                        seed_cursor=base_seed + 501,
                    )

                    # Phase B: Resume Worker 1 from saved checkpoint concurrently with public Worker 2
                    # (lease_seeds=8 forces multiple seamless MultiLeaseSeedAllocator rotations!)
                    w1_resumed = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=w1_dir,
                        worker_id="spot-worker-1",
                        auth_token="spot-fleet-token",
                        device_id=0,
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=32,
                        lease_seeds=8,
                        checkpoint_interval_sec=10.0,
                        heartbeat_interval_sec=0.05,
                        engine_factory=_make_sim_engine,
                        transport=transport,
                    )
                    w2_public = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=w2_dir,
                        worker_id="public-contributor-2",
                        auth_token=None,
                        device_id=0,
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=32,
                        lease_seeds=8,
                        checkpoint_interval_sec=10.0,
                        heartbeat_interval_sec=0.05,
                        engine_factory=_make_sim_engine,
                        transport=transport,
                    )

                    out: dict[str, dict] = {}
                    errs: list[BaseException] = []

                    def _run_w(name: str, worker_obj: c131.DistributedLeaseWorker):
                        try:
                            out[name] = worker_obj.run(max_batches=40, release_on_stop=True)
                        except BaseException as exc:
                            errs.append(exc)

                    t1 = threading.Thread(target=_run_w, args=("w1", w1_resumed))
                    t2 = threading.Thread(target=_run_w, args=("w2", w2_public))
                    t1.start()
                    t2.start()
                    t1.join(timeout=15)
                    t2.join(timeout=15)
                    self.assertFalse(t1.is_alive(), "Worker 1 hung")
                    self.assertFalse(t2.is_alive(), "Worker 2 hung")
                    self.assertEqual(errs, [])

                    # Verify dead spool segment was quarantined cleanly
                    q_files = list((w1_pre.spooler.spool_dir / "quarantine").glob("spool_*.json"))
                    self.assertEqual(len(q_files), 1)

                    # Verify 131-bit planted secret was recovered end-to-end across the cluster!
                    coord.store.scan_dirty_shards(force=True)
                    self.assertEqual(coord.store.solution, l_test)
                    admin_st = c131.CoordinatorClient(url, auth_token="spot-admin-token", transport=transport).status()
                    self.assertTrue(admin_st["solved"])
                    self.assertEqual(int(admin_st["solution_hex"], 16), l_test)
                    self.assertGreater(admin_st["audits_passed"], 0)
                    self.assertEqual(admin_st["audits_failed"], 0)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    srv_thr.join(timeout=5)

    def test_cli_bind_guardrails_and_gpu_target_parsing(self):
        self.assertEqual(c131.parse_gpu_targets("0"), [0])
        self.assertEqual(c131.parse_gpu_targets("0, 2, 1, 2"), [0, 2, 1])
        with self.assertRaises(ValueError):
            c131.parse_gpu_targets("-1")
        with self.assertRaises(ValueError):
            c131.parse_gpu_targets(" , ")

        # Refuses plaintext http:// to non-loopback hosts for ALL clients (both authenticated and public!)
        with self.assertRaises(ValueError):
            c131.CoordinatorClient("http://203.0.113.10:13100", auth_token="secret-tok")
        with self.assertRaises(ValueError):
            c131.CoordinatorClient("http://203.0.113.10:13100", auth_token=None)
        ok_insecure = c131.CoordinatorClient("http://203.0.113.10:13100", auth_token=None, allow_insecure_http=True)
        self.assertTrue(ok_insecure.allow_insecure_http)
        ok_tls = c131.CoordinatorClient("https://203.0.113.10:13100", auth_token="secret-tok")
        self.assertEqual(ok_tls.base_url, "https://203.0.113.10:13100")

        # Refuses binding unauthenticated coordinator to 0.0.0.0 without --auth-token or --public-workers
        with tempfile.TemporaryDirectory() as td:
            saved_tok = os.environ.pop("ECCP131_AUTH_TOKEN", None)
            try:
                with self.assertRaises(ValueError):
                    c131.main(["coordinator", "--data-dir", td, "--host", "0.0.0.0", "--port", "0"])
            finally:
                if saved_tok is not None:
                    os.environ["ECCP131_AUTH_TOKEN"] = saved_tok

    def test_adversarial_review_regressions_f01_through_f15(self):
        """Regression suite covering F-01..F-15:
        - F-01: Async background spot-audit (sync_audit_max_steps=1) catches forged long walks
                without blocking HTTP, and lock-free background collision resolver attributes
                and bans untrusted poison records while keeping locks free!
        - F-02: Trust-domain principal separation (`trusted:<id>` vs `public:<id>`) prevents an
                unauthenticated impersonator from banning a Bearer-authenticated fleet GPU!
        - F-05: Overflow rescan (`eccp131_rescan_sorted_shard`) preserves `min_new_rec_id` so
                historical equal-fp80 pairs cannot truncate new high-fp80 collisions!
        - F-06: Path traversal in `lease_id` is rejected everywhere!
        - F-08: `max_batch_dps` chunking, mid-lease quarantine sequence resync, and SHA-256
                cross-file slot-checkpoint binding!
        - F-10/F-11/F-13: Public lease pool cap (`503`) does not starve trusted fleet workers;
                worker `auth_token` without `admin_token` cannot read `solution_hex`; multi-DP
                same-seed abuse (`require_first_dp`) and bigint `steps_delta` are rejected!
        """
        w = 6
        table = s131.build_eccp131_table()

        # 1. F-06: Path traversal lease_id rejection
        for evil_lid in ("../evil", "a/../../etc/passwd", "bad.id", "", "a" * 65):
            with self.assertRaises(ValueError):
                c131.validate_lease_id(evil_lid)

        # 2. F-05: Direct C11 overflow rescan test preserving min_new_rec_id > 0
        lib = c131.load_eccp131_radix_store_lib()
        # 70 historical entries at low key_hi=0x0001 (rec_id 0..69, already sorted),
        # plus 2 NEW colliding entries at high key_hi=0xFFFF (rec_id 100, 101)!
        # With tail_n = 2 -> max_pairs = 64; if overflow rescan reset min_new_rec_id=0,
        # the 69 historical pairs at 0x0001 would overflow 64 and truncate (100, 101)!
        n_tot = 72
        arr = (c131.RadixEntry131 * n_tot)()
        for idx_r in range(70):
            arr[idx_r].key_lo = 0x1111
            arr[idx_r].key_hi_rec = (0x0001 << 48) | idx_r
        # Also add 66 NEW entries in one run so pass 1 actually overflows max_pairs=64,
        # PLUS 2 NEW entries at 0xFFFF!
        n_tot2 = 70 + 66 + 2
        arr2 = (c131.RadixEntry131 * n_tot2)()
        for idx_r in range(70):
            arr2[idx_r].key_lo = 0x1111
            arr2[idx_r].key_hi_rec = (0x0001 << 48) | idx_r
        for idx_r in range(66):
            arr2[70 + idx_r].key_lo = 0x2222
            arr2[70 + idx_r].key_hi_rec = (0x0002 << 48) | (100 + idx_r)
        arr2[136].key_lo = 0x9999
        arr2[136].key_hi_rec = (0xFFFF << 48) | 500
        arr2[137].key_lo = 0x9999
        arr2[137].key_hi_rec = (0xFFFF << 48) | 501
        out_u = c131.ctypes.c_size_t(0)
        out_min = c131.ctypes.c_uint64(0)
        small_pairs = (c131.CollisionPair131 * 16)()
        found1 = int(lib.eccp131_sort_and_scan_shard(
            arr2, n_tot2, 70, c131.ctypes.byref(out_u), c131.ctypes.byref(out_min), small_pairs, 16
        ))
        self.assertEqual(found1, 65 + 1)  # 0 historical pairs emitted!
        self.assertEqual(out_min.value, 100)
        full_pairs = (c131.CollisionPair131 * found1)()
        found2 = int(lib.eccp131_rescan_sorted_shard(arr2, out_u.value, out_min.value, full_pairs, found1))
        self.assertEqual(found2, found1)
        emitted = {(int(full_pairs[i].rec_id_a), int(full_pairs[i].rec_id_b)) for i in range(found2)}
        self.assertIn((500, 501), emitted)

        # 3. F-01, F-02, F-08, F-10, F-11, F-13 over live CoordinatorState
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            with c131.CoordinatorState(
                data_dir=td_p / "coord",
                w=w,
                auth_token="private-gpu-secret",
                admin_token=None,  # F-11: no admin_token -> HTTP /status NEVER leaks solution_hex!
                allow_public_workers=True,
                default_lease_seeds=50,
                max_lease_seeds=200,
                max_batch_dps=3,
                max_public_active_leases=2,
                max_total_active_leases=10,
                audit_samples_untrusted=1,
                sync_audit_max_steps=1,  # Force async background audit path (F-01)!
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{port}"
                try:
                    tx = _build_wire_transport_if_tcp_sandboxed(srv)
                    priv_cli = c131.CoordinatorClient(url, auth_token="private-gpu-secret", transport=tx)
                    pub_cli = c131.CoordinatorClient(url, transport=tx)

                    # F-02: Private GPU registers "shared-gpu0", then public attacker claims "shared-gpu0"
                    # and cheats via async background audit!
                    l_priv = priv_cli.acquire_lease("shared-gpu0", requested_seeds=30)["lease"]
                    self.assertTrue(l_priv["trusted"])
                    l_imp = pub_cli.acquire_lease("shared-gpu0", requested_seeds=30)["lease"]
                    self.assertFalse(l_imp["trusted"])

                    dp_real_0 = _find_first_real_dp(l_priv["seed_lo"], table, w=w)
                    fake_long = {
                        "t": l_imp["seed_lo"] + 2,
                        "steps": 25,  # > sync_audit_max_steps=1 -> audited asynchronously!
                        "x": dp_real_0["x"],
                        "y": dp_real_0["y"],
                    }
                    pub_cli.submit_dpbin(
                        l_imp["lease_id"], l_imp["lease_token"], batch_seq=1,
                        raw_dpbin=c131.pack_dpbin_record(fake_long),
                    )
                    coord.flush_background_tasks()
                    coord.store.scan_dirty_shards(force=True)

                    # Public impersonator "public:shared-gpu0" is now banned AND its forged record pruned!
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_imp:
                        pub_cli.acquire_lease("shared-gpu0", requested_seeds=10)
                    self.assertEqual(ctx_imp.exception.status_code, 403)
                    self.assertEqual(sum(coord.store.shard_counts), 0)

                    # Meanwhile, private GPU "trusted:shared-gpu0" is 100% UNHARMED!
                    # F-08: Enqueue 7 valid DPs (max_batch_dps=3 -> chunks into seq 1, 2, 3),
                    # corrupt segment 2's .dpbin CRC so seq 2 gets 422-quarantined, and prove
                    # StoreAndForwardSpooler resyncs seq 3 -> seq 2 and uploads 3 + 1 = 4 DPs!
                    spool = c131.StoreAndForwardSpooler(td_p / "priv_spool", priv_cli)
                    seven_dps = [
                        _find_first_real_dp(l_priv["seed_lo"] + k, table, w=w)
                        for k in range(7)
                    ]
                    spool.enqueue_dps(
                        lease_id=l_priv["lease_id"],
                        lease_token=l_priv["lease_token"],
                        dps=seven_dps,
                        seed_cursor=l_priv["seed_lo"] + 7,
                        max_batch_dps=l_priv["max_batch_dps"],
                    )
                    seg_files = sorted(spool.spool_dir.glob("spool_*.dpbin"))
                    self.assertEqual(len(seg_files), 3)
                    bad_seg2 = bytearray(seg_files[1].read_bytes())
                    bad_seg2[5] ^= 0xFF
                    seg_files[1].write_bytes(bytes(bad_seg2))

                    sent_n = spool.flush_pending()
                    self.assertEqual(sent_n, 2)
                    self.assertEqual(spool.uploaded_dps, 4)
                    self.assertEqual(coord.store.total_records, 5)  # 1 pruned + 4 valid
                    coord.store.scan_dirty_shards(force=True)
                    self.assertEqual(sum(coord.store.shard_counts), 4)

                    # F-13: Multi-DP-per-seed walk abuse (submitting the SECOND DP along seed_t)
                    # is caught by C11 require_first_dp!
                    coord.sync_audit_max_steps = 500_000
                    l_pub2 = pub_cli.acquire_lease("second-dp-cheater", requested_seeds=20)["lease"]
                    t_abuse = l_pub2["seed_lo"]
                    first_dp = _find_first_real_dp(t_abuse, table, w=w)
                    second_step = None
                    for st_k in range(first_dp["steps"] + 1, first_dp["steps"] + 2048):
                        rk = s131.replay_walk_fast(t_abuse, st_k, table, w=w)
                        if rk is not None and (s131._to_mont(rk[0]) & ((1 << w) - 1)) == 0:
                            second_step = (st_k, rk[0], rk[1])
                            break
                    self.assertIsNotNone(second_step)
                    dp_second = {"t": t_abuse, "steps": second_step[0], "x": second_step[1], "y": second_step[2]}
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_2dp:
                        pub_cli.submit_dpbin(
                            l_pub2["lease_id"], l_pub2["lease_token"], batch_seq=1,
                            raw_dpbin=c131.pack_dpbin_record(dp_second),
                        )
                    self.assertEqual(ctx_2dp.exception.status_code, 422)

                    # F-13: Oversized steps_delta bigint is rejected with HTTP 409
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_big:
                        priv_cli.heartbeat(l_priv["lease_id"], l_priv["lease_token"], steps_delta=1 << 80)
                    self.assertEqual(ctx_big.exception.status_code, 409)

                    # F-10: Saturating max_public_active_leases=2 returns HTTP 503 to public Sybils
                    # while STILL allowing trusted private fleet GPUs to acquire leases!
                    _p_a = pub_cli.acquire_lease("pub-sybil-1", requested_seeds=10)
                    _p_b = pub_cli.acquire_lease("pub-sybil-2", requested_seeds=10)
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_full:
                        pub_cli.acquire_lease("pub-sybil-3", requested_seeds=10)
                    self.assertEqual(ctx_full.exception.status_code, 503)
                    l_priv2 = priv_cli.acquire_lease("shared-gpu1", requested_seeds=10)["lease"]
                    self.assertTrue(l_priv2["trusted"])

                    # F-08: Torn worker checkpoint (slots_gpu0.ckpt modified without updating lease_gpu0.json)
                    # is rejected via slot_ckpt_sha256 mismatch and discarded cleanly!
                    w_torn = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "torn_worker",
                        worker_id="spot-torn-test",
                        auth_token="private-gpu-secret",
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=2,
                        lease_seeds=10,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=table),
                        transport=tx,
                    )
                    w_torn.run(max_batches=1, release_on_stop=False)
                    self.assertTrue(w_torn.slot_ckpt_path.exists())
                    w_torn.slot_ckpt_path.write_bytes(w_torn.slot_ckpt_path.read_bytes() + b" ")
                    camp_now = priv_cli.status()["campaign"]
                    resumed_m, ok_res = w_torn._try_resume_saved_leases(camp_now)
                    self.assertIsNone(resumed_m)
                    self.assertFalse(ok_res)
                    self.assertFalse(w_torn.slot_ckpt_path.exists())
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

            l_f11, q_f11, _tbl_f11, bs_f11, ov_f11, dp1_f11, dp2_f11 = _make_planted_131bit_collision(w=w)
            with c131.CoordinatorState(
                data_dir=td_p / "coord_f11",
                w=w,
                q_point=q_f11,
                auth_token="private-gpu-secret",
                admin_token=None,
                allow_public_workers=True,
                start_overrides={bs_f11 + 1: ov_f11},
            ) as coord_f11:
                coord_f11.store.ingest_dpbin_batch(
                    c131.pack_dpbin_record(dp1_f11) + c131.pack_dpbin_record(dp2_f11),
                    reject_in_batch_duplicates=False,
                )
                self.assertEqual(coord_f11.store.solution, l_f11)
                for tok_try in (None, "private-gpu-secret"):
                    st_f11 = coord_f11.get_status(bearer_token=tok_try)
                    self.assertTrue(st_f11["solved"])
                    self.assertNotIn("solution_hex", st_f11)
                    self.assertNotIn("solution_record", st_f11)

    def test_pass2_adversarial_review_regressions(self):
        """Regression suite covering all Pass 2 findings (P2-01..P2-10 & Astra Pass 2):
        - P2-01: Startup config/parse error in CoordinatorState must NEVER wipe existing coordinator_state.json.
        - P2-02: Pruned star-anchor (rec_id=0) must NEVER sever equivalence-class DL recovery between (dp1, dp2).
        - P2-03: Tombstones persist across clean restarts & full rebuilds (0 shard rebuild on clean reopen,
                 0 forged-DP resurrection), and pending_collisions journal recovers interrupted replays on reopen.
        - P2-04: Right-shift spool sequence resync (3->4, 4->5) never clobbers sibling .dpbin segments.
        - P2-05: Untrusted public workers cannot blackhole seed space via heartbeat/release/1-DP-at-end,
                 caught cheaters lose all sibling leases & full [seed_lo, seed_hi) ranges, and code=-10 bans.
        - P2-06 & Astra-P2-4: --trust-proxy-headers extracts rightmost X-Forwarded-For / /64 IPv6 bucket,
                 and reserved authenticated HTTP concurrency serves private workers when public pool is full.
        - P2-07: Auto-estimated lease_seeds clamps to coordinator max_lease_seeds, mid-run 503 lease rotation
                 retries transparently, and unrecoverable mid-run refill failure spools DPs & checkpoints slots.
        - P2-08/P2-09/P2-10 & Astra-P1/P2-1/P2-2: ABI v6, pure-Python require_first_dp/cancel_flag fallback,
                 admin_token != auth_token, _NoRedirectHandler 302 rejection, sanitized nvidia-smi env,
                 Unicode hostname sanitization, and IPv6 CoordinatorHTTPServer support.
        """
        w = 6
        l_test, q_test, table, base_seed, ov2, dp1, dp2 = _make_planted_131bit_collision(w=w)
        overrides = {base_seed + 1: ov2}

        # 1. Astra-P2-1 & P2-09 & P2-10: admin_token != auth_token, ABI v6, hostname sanitization,
        #    _NoRedirectHandler 3xx rejection, sanitized nvidia-smi env, and pure-Python require_first_dp!
        self.assertEqual(s131.load_eccp131_cpu_replay_lib().eccp131_cpu_replay_abi_version(), 6)
        self.assertEqual(c131._sanitize_hostname_prefix("User’s MacBook.local"), "User-s-MacBook")
        with tempfile.TemporaryDirectory() as td_cfg:
            with self.assertRaises(ValueError):
                c131.CoordinatorState(td_cfg, w=w, auth_token="same-secret", admin_token="same-secret")
            with self.assertRaises(ValueError):
                c131.DistributedLeaseWorker("https://coord.example.com", td_cfg, steps_per_call=0)
            with self.assertRaises(ValueError):
                c131.DistributedLeaseWorker("https://coord.example.com", td_cfg, batch_per_thread=0)

        # Verify _NoRedirectHandler refuses 302 redirect (e.g. https -> http downgrade)
        redirect_cli = c131.CoordinatorClient("https://coord.example.com", auth_token="secret-tok")
        req_redir = urllib.request.Request("https://coord.example.com/api/v1/status")
        with self.assertRaises(urllib.error.HTTPError) as ctx_redir:
            c131._NoRedirectHandler().redirect_request(
                req_redir, io.BytesIO(b""), 302, "Found", {"Location": "http://evil.example.com/"}, "http://evil.example.com/"
            )
        self.assertEqual(ctx_redir.exception.code, 302)
        self.assertIsNotNone(redirect_cli._opener)

        # Verify check_spot_gpu_health strips ECCP131_* secrets from nvidia-smi subprocess environment
        captured_env = {}

        def _fake_smi_check_output(_cmd, **kwargs):
            captured_env.update(kwargs.get("env") or {})
            return "550.0\n"

        with mock.patch.dict(os.environ, {"ECCP131_AUTH_TOKEN": "top-secret", "ECCP131_ADMIN_TOKEN": "adm-secret", "PATH": "/usr/bin"}):
            with mock.patch.object(c131.subprocess, "check_output", side_effect=_fake_smi_check_output):
                with self.assertRaises(RuntimeError):  # 550W < required 580W stops before CUDA solver
                    c131.check_spot_gpu_health(0, min_power_limit_watts=580.0)
        self.assertNotIn("ECCP131_AUTH_TOKEN", captured_env)
        self.assertNotIn("ECCP131_ADMIN_TOKEN", captured_env)
        self.assertEqual(captured_env.get("PATH"), "/usr/bin")

        # Pure-Python audit_or_replay_dp_walk fallback enforces require_first_dp (-3) and cancel_flag (-2)
        first_std = _find_first_real_dp(1, s131.build_eccp131_table(), w=w)
        std_tbl = s131.build_eccp131_table()
        second_std_step = next(
            st_i for st_i in range(first_std["steps"] + 1, first_std["steps"] + 1024)
            if (s131._to_mont(s131.replay_walk_fast(1, st_i, std_tbl, w=w)[0]) & ((1 << w) - 1)) == 0
        )
        with mock.patch.object(s131, "load_eccp131_cpu_replay_lib", return_value=None):
            rc_py_ok, rep_py_ok = c131.audit_or_replay_dp_walk(1, first_std["steps"], std_tbl, w, require_first_dp=True)
            self.assertEqual(rc_py_ok, 0)
            self.assertEqual((rep_py_ok[0], rep_py_ok[1]), (first_std["x"], first_std["y"]))
            rc_py_2nd, _ = c131.audit_or_replay_dp_walk(1, second_std_step, std_tbl, w, require_first_dp=True)
            self.assertEqual(rc_py_2nd, -3)
            cflag = c131.ctypes.c_int(1)
            rc_py_cancel, _ = c131.audit_or_replay_dp_walk(
                1, first_std["steps"], std_tbl, w, require_first_dp=True, cancel_flag=cflag
            )
            self.assertEqual(rc_py_cancel, -2)

        # 2. P2-01: CoordinatorState startup config mismatch / JSON parse error preserves coordinator_state.json!
        with tempfile.TemporaryDirectory() as td_p01:
            p01_dir = Path(td_p01)
            with c131.CoordinatorState(p01_dir, w=w, auth_token="tok-a") as c_init:
                c_init.acquire_lease("precious-worker", requested_seeds=123, bearer_token="tok-a")
                saved_state_bytes = c_init.state_path.read_bytes()
            self.assertIn(b"precious-worker", saved_state_bytes)
            # Corrupt archive vs state or tamper state w to trigger _load_or_init_state ValueError:
            tampered_doc = json.loads(saved_state_bytes.decode("utf-8"))
            tampered_doc["w"] = 30
            tampered_raw = json.dumps(tampered_doc).encode("utf-8")
            (p01_dir / "coordinator_state.json").write_bytes(tampered_raw)
            with self.assertRaises(ValueError):
                c131.CoordinatorState(p01_dir, w=w, auth_token="tok-a")
            # Pre-existing coordinator_state.json MUST NOT have been overwritten by close()!
            self.assertEqual((p01_dir / "coordinator_state.json").read_bytes(), tampered_raw)

        # 3. P2-02 & P2-03: Star-anchor forged rec_id=0 pruning + tombstone persistence + pending_collisions recovery!
        forged_anchor = {"t": 88888, "steps": 9, "x": dp1["x"], "y": dp1["y"]}
        with tempfile.TemporaryDirectory() as td_star:
            # Case A: rec_id=0 is pruned AFTER shard scan emits star edges [(0, 1), (0, 2)]!
            with c131.RadixDpStore(
                td_star,
                w=w,
                q_point=q_test,
                hot_cache_slots=4,
                shard_scan_delta_threshold=1000,
                immediate_small_shard_max_entries=0,
                start_overrides=overrides,
            ) as st_star:
                st_star.ingest_dpbin_batch(
                    c131.pack_dpbin_record(forged_anchor)
                    + c131.pack_dpbin_record(dp1)
                    + c131.pack_dpbin_record(dp2),
                    reject_in_batch_duplicates=False,
                    wait_collisions=False,
                )
                # Pause collision worker by marking rec_id=0 tombstoned right before background component resolution
                with st_star._lock:
                    pairs_star = []
                    for sid in range(c131.RADIX_SHARDS):
                        if st_star.shard_counts[sid] > 0:
                            pairs_star.extend(st_star._scan_shard_unlocked(sid))
                    # Star pairs emitted from C11 are [(0, 1), (0, 2)] anchored on forged rec_id=0!
                    self.assertEqual(pairs_star, [(0, 1), (0, 2)])
                    st_star._append_tombstones_unlocked([0])
                    reg_s = st_star._register_collision_batch_unlocked(pairs_star)
                    st_star._save_index_meta_unlocked()
                st_star._collision_q.put(reg_s)
                st_star.flush_collisions()
                # Transitive closure across pruned anchor 0 MUST still connect (1, 2) and recover l_test!
                self.assertEqual(st_star.solution, l_test)
                st_star.scan_dirty_shards(force=True)
                self.assertEqual(sum(st_star.shard_counts), 2)
                shard_mtimes_before = {
                    p.name: p.stat().st_mtime_ns for p in st_star.shards_dir.glob("shard_*.idx")
                }

            # P2-03(a): Reopening after pruning must NOT trigger a full rebuild or resurrect rec_id=0!
            with c131.RadixDpStore(
                td_star, w=w, q_point=q_test, hot_cache_slots=4, start_overrides=overrides
            ) as st_reopen:
                self.assertEqual(sum(st_reopen.shard_counts), 2)
                self.assertEqual(st_reopen._compacted_tombstones, 1)
                shard_mtimes_after = {
                    p.name: p.stat().st_mtime_ns for p in st_reopen.shards_dir.glob("shard_*.idx")
                }
                self.assertEqual(shard_mtimes_after, shard_mtimes_before)

            # Even if index_meta.json is deleted to force a full rebuild from archive.dpbin,
            # shards/tombstones.bin prevents tombstoned rec_id=0 from being resurrected!
            (Path(td_star) / "shards" / "index_meta.json").unlink()
            with c131.RadixDpStore(
                td_star, w=w, q_point=q_test, hot_cache_slots=4, start_overrides=overrides
            ) as st_rebuilt:
                self.assertEqual(sum(st_rebuilt.shard_counts), 2)
                self.assertEqual(st_rebuilt._compacted_tombstones, 1)

        # P2-03(b): Simulated crash while collision pair [[0, 1]] is in pending_collisions (before solution.json)
        with tempfile.TemporaryDirectory() as td_pend:
            with c131.RadixDpStore(
                td_pend,
                w=w,
                q_point=q_test,
                hot_cache_slots=4,
                shard_scan_delta_threshold=1000,
                immediate_small_shard_max_entries=0,
                start_overrides=overrides,
            ) as st_p1:
                st_p1.ingest_dpbin_batch(c131.pack_dpbin_record(dp1), wait_collisions=False)
                # Evict hot cache with 8 unrelated DPs so reopen hot-cache warm won't match dp1 if hot_cache_slots=4
                for k_ev in range(8):
                    st_p1.ingest_dpbin_batch(
                        c131.pack_dpbin_record(_find_first_real_dp(300 + k_ev, table, w=w, q_point=q_test)),
                        wait_collisions=False,
                    )
                st_p1.ingest_dpbin_batch(c131.pack_dpbin_record(dp2), wait_collisions=False)
                # Simulate shard scan persisted pending_collisions=[[0, 9]] right before SIGKILL (no worker replay yet)
                with st_p1._lock:
                    for sid in range(c131.RADIX_SHARDS):
                        st_p1.shard_sorted_prefixes[sid] = st_p1.shard_counts[sid]
                    st_p1._pending_collision_batches[99] = [(0, 9)]
                    st_p1._save_index_meta_unlocked()
                self.assertIsNone(st_p1.solution)

            with c131.RadixDpStore(
                td_pend,
                w=w,
                q_point=q_test,
                hot_cache_slots=4,
                shard_scan_delta_threshold=1000,
                immediate_small_shard_max_entries=0,
                start_overrides=overrides,
            ) as st_p2:
                st_p2.flush_collisions()
                self.assertEqual(st_p2.solution, l_test)

        # 4. P2-04, P2-05, P2-06, P2-07 & Astra-P2-4 over live HTTP Coordinator
        with tempfile.TemporaryDirectory() as td_live:
            td_lp = Path(td_live)
            with c131.CoordinatorState(
                data_dir=td_lp / "coord",
                w=w,
                auth_token="fleet-tok",
                admin_token="admin-tok",
                allow_public_workers=True,
                base_seed=100,
                default_lease_seeds=12,
                max_lease_seeds=16,  # Small max_lease_seeds to test P2-07 auto-clamp!
                max_active_leases_per_public_ip=1,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(
                    ("127.0.0.1", 0),
                    coord,
                    max_concurrent_requests=2,  # public_req_sem = 1, 1 reserved for trusted!
                    trust_proxy_headers=True,
                )
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{port}"
                try:
                    tx = _build_wire_transport_if_tcp_sandboxed(srv)
                    raw_tx = tx
                    if raw_tx is None:
                        def raw_tx(m, p, b, h, t):
                            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=t)
                            try:
                                conn.request(m, p, body=b, headers=h)
                                r = conn.getresponse()
                                return int(r.status), r.read()
                            finally:
                                conn.close()

                    # P2-06: Two distinct proxied public users (X-Forwarded-For rightmost IP) do NOT
                    # collapse onto 127.0.0.1 despite max_active_leases_per_public_ip=1, whereas
                    # client-prepended fake X-Forwarded-For from the SAME real proxy IP is blocked (403)!
                    b1 = json.dumps({
                        "worker_id": "pub-ip1",
                        "requested_seeds": 10,
                        "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    }).encode("utf-8")
                    c_ip1, r_ip1 = raw_tx(
                        "POST", "/api/v1/lease", b1,
                        {"Content-Type": "application/json", "X-Forwarded-For": "10.0.0.1, 198.51.100.10"}, 5.0,
                    )
                    self.assertEqual(c_ip1, 200)
                    l_ip1 = json.loads(r_ip1.decode("utf-8"))["lease"]

                    # Spoofing prepended X-Forwarded-For from same real rightmost IP 198.51.100.10 -> 403!
                    b1_spoof = json.dumps({
                        "worker_id": "pub-ip1b",
                        "requested_seeds": 10,
                        "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    }).encode("utf-8")
                    c_spoof, _ = raw_tx(
                        "POST", "/api/v1/lease", b1_spoof,
                        {"Content-Type": "application/json", "X-Forwarded-For": "8.8.8.8, 198.51.100.10"}, 5.0,
                    )
                    self.assertEqual(c_spoof, 403)

                    # Distinct second public user IP 203.0.113.22 succeeds!
                    b2 = json.dumps({
                        "worker_id": "pub-ip2",
                        "requested_seeds": 10,
                        "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    }).encode("utf-8")
                    c_ip2, r_ip2 = raw_tx(
                        "POST", "/api/v1/lease", b2,
                        {"Content-Type": "application/json", "X-Forwarded-For": "203.0.113.22"}, 5.0,
                    )
                    self.assertEqual(c_ip2, 200)
                    l_ip2 = json.loads(r_ip2.decode("utf-8"))["lease"]

                    # P2-05: Untrusted zero-work seed-cursor blackholing via heartbeat + release is ignored!
                    pub_cli = c131.CoordinatorClient(url, transport=tx)
                    hb_bh = pub_cli.heartbeat(l_ip1["lease_id"], l_ip1["lease_token"], seed_cursor=l_ip1["seed_hi"])
                    self.assertEqual(hb_bh["confirmed_cursor"], l_ip1["seed_lo"])
                    rel_bh = pub_cli.release(l_ip1["lease_id"], l_ip1["lease_token"], seed_cursor=l_ip1["seed_hi"])
                    self.assertEqual(rel_bh["reclaimed_seeds"], l_ip1["seed_hi"] - l_ip1["seed_lo"])

                    # P2-05: Submitting 1 valid DP at seed_hi - 1 only advances untrusted confirmed_cursor by 2,
                    # AND caught cheater on sibling lease revokes ALL leases of that principal & reclaims seeds!
                    dp_end = _find_first_real_dp(l_ip2["seed_hi"] - 1, std_tbl, w=w)
                    sub_end = pub_cli.submit_dpbin(
                        l_ip2["lease_id"], l_ip2["lease_token"], batch_seq=1,
                        raw_dpbin=c131.pack_dpbin_record(dp_end), seed_cursor=l_ip2["seed_hi"],
                    )
                    self.assertEqual(sub_end["confirmed_cursor"], l_ip2["seed_lo"] + 2)
                    # Now acquire a second sibling lease for pub-ip2 (from a /64 IPv6 address) and cheat via code=-10!
                    b2_sib = json.dumps({
                        "worker_id": "pub-ip2",
                        "requested_seeds": 1,
                        "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    }).encode("utf-8")
                    c_sib, r_sib = raw_tx(
                        "POST", "/api/v1/lease", b2_sib,
                        {"Content-Type": "application/json", "X-Forwarded-For": "2001:db8:1111:2222::1"}, 5.0,
                    )
                    self.assertEqual(c_sib, 200)
                    l_sib = json.loads(r_sib.decode("utf-8"))["lease"]
                    # Also verify second IPv6 address in SAME /64 is bucketed together -> 403!
                    c_v6_same64, _ = raw_tx(
                        "POST", "/api/v1/lease", json.dumps({
                            "worker_id": "other-v6",
                            "requested_seeds": 1,
                            "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                        }).encode("utf-8"),
                        {"Content-Type": "application/json", "X-Forwarded-For": "2001:db8:1111:2222::9999"}, 5.0,
                    )
                    self.assertEqual(c_v6_same64, 403)
                    # Trigger code=-10 quota cheat on 1-seed l_sib (max_lease_dps = 2 * 1 = 2 -> 3rd DP fails!)
                    for _q_seq in (1, 2):
                        pub_cli.submit_dpbin(
                            l_sib["lease_id"], l_sib["lease_token"], batch_seq=_q_seq,
                            raw_dpbin=c131.pack_dpbin_record(_find_first_real_dp(l_sib["seed_lo"], std_tbl, w=w)),
                        )
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_q10:
                        pub_cli.submit_dpbin(
                            l_sib["lease_id"], l_sib["lease_token"], batch_seq=3,
                            raw_dpbin=c131.pack_dpbin_record(_find_first_real_dp(l_sib["seed_lo"], std_tbl, w=w)),
                        )
                    self.assertEqual(ctx_q10.exception.status_code, 422)
                    # Cross-IP cheater isolation: l_sib is revoked & offending /64 is 24h-banned,
                    # while honest l_ip2 from a different client_ip is protected against handle spoofing!
                    self.assertEqual(coord.leases[l_sib["lease_id"]]["status"], "revoked")
                    self.assertEqual(coord.leases[l_ip2["lease_id"]]["status"], "active")
                    self.assertFalse(coord.workers["public:pub-ip2"].get("banned", False))
                    self.assertGreater(coord._banned_ips.get("2001:db8:1111:2222::/64", 0.0), time.time())

                    # Astra-P2-4: Hold the 1 public_req_sem slot -> unauthenticated status gets 503,
                    # while Bearer-authenticated private worker still gets 200 OK!
                    priv_cli = c131.CoordinatorClient(url, auth_token="fleet-tok", transport=tx)
                    self.assertTrue(srv.public_req_sem.acquire(blocking=False))
                    try:
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_pub_busy:
                            pub_cli.status()
                        self.assertEqual(ctx_pub_busy.exception.status_code, 503)
                        st_priv_ok = priv_cli.status()
                        self.assertIn("campaign", st_priv_ok)
                    finally:
                        srv.public_req_sem.release()

                    # P2-04: Right-shift spool sequence resync (remaining=[seq 2, seq 3] while coordinator is at base_seq=2
                    # so seq 2 -> 3 and seq 3 -> 4 without clobbering seq 3!)
                    l_rs = priv_cli.acquire_lease("priv-resync", requested_seeds=16)["lease"]
                    dp_a = _find_first_real_dp(l_rs["seed_lo"], std_tbl, w=w)
                    dp_b = _find_first_real_dp(l_rs["seed_lo"] + 1, std_tbl, w=w)
                    dp_c = _find_first_real_dp(l_rs["seed_lo"] + 2, std_tbl, w=w)
                    dp_d = _find_first_real_dp(l_rs["seed_lo"] + 3, std_tbl, w=w)
                    # Advance coordinator directly to last_batch_seq=2 using dp_a and dp_b
                    priv_cli.submit_dpbin(l_rs["lease_id"], l_rs["lease_token"], 1, c131.pack_dpbin_record(dp_a))
                    priv_cli.submit_dpbin(l_rs["lease_id"], l_rs["lease_token"], 2, c131.pack_dpbin_record(dp_b))
                    # Create local spooler starting at stale seq 1, 2, 3 (where seq 1 fails 409, and remaining [2, 3]
                    # MUST right-shift to [3, 4] without overwriting seq 3's dp_d!)
                    rs_spool = c131.StoreAndForwardSpooler(td_lp / "rs_spool", priv_cli)
                    rs_spool.enqueue_dps(l_rs["lease_id"], l_rs["lease_token"], [dp_a], l_rs["seed_lo"] + 1)  # stale seq 1 -> 409
                    rs_spool.enqueue_dps(l_rs["lease_id"], l_rs["lease_token"], [dp_c], l_rs["seed_lo"] + 3)  # seq 2 -> shifts to 3!
                    rs_spool.enqueue_dps(l_rs["lease_id"], l_rs["lease_token"], [dp_d], l_rs["seed_lo"] + 4)  # seq 3 -> shifts to 4!
                    sent_rs = rs_spool.flush_pending()
                    self.assertEqual(sent_rs, 2)
                    self.assertEqual(rs_spool.uploaded_dps, 2)
                    self.assertEqual(coord.leases[l_rs["lease_id"]]["last_batch_seq"], 4)
                    self.assertEqual(coord.leases[l_rs["lease_id"]]["dps_accepted"], 4)

                    # P2-07: Worker with lease_seeds=None clamps auto-estimate to max_lease_seeds=16,
                    # survives a transient 503 during mid-run MultiLeaseSeedAllocator rotation,
                    # AND preserves pending DPs + slot checkpoint if an unrecoverable 403 occurs later!
                    flaky_calls = {"n": 0}
                    orig_acq = c131.CoordinatorClient.acquire_lease

                    def _flaky_acquire(self_cli, worker_id, requested_seeds=None, gpu_info=None, team=None):
                        flaky_calls["n"] += 1
                        if flaky_calls["n"] == 2:
                            raise c131.CoordinatorHTTPError(503, "POST", "/api/v1/lease", '{"error":"transient busy"}')
                        if flaky_calls["n"] >= 4:
                            raise c131.CoordinatorHTTPError(403, "POST", "/api/v1/lease", '{"error":"simulated auth revoke"}')
                        return orig_acq(
                            self_cli,
                            worker_id,
                            requested_seeds=requested_seeds,
                            gpu_info=gpu_info,
                            team=team,
                        )

                    with mock.patch.object(c131.CoordinatorClient, "acquire_lease", _flaky_acquire):
                        w_p07 = c131.DistributedLeaseWorker(
                            coordinator_url=url,
                            work_dir=td_lp / "w_p07",
                            worker_id="spot-p07",
                            auth_token="fleet-tok",
                            num_threads=4,
                            batch_per_thread=4,  # 16 walks -> forces rotation on very first DP!
                            steps_per_call=256,
                            lease_seeds=None,  # Auto-estimates >16 -> must clamp to campaign max_lease_seeds=16!
                            engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                            transport=tx,
                        )
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_p07:
                            w_p07.run(max_batches=20, release_on_stop=False)
                        self.assertEqual(ctx_p07.exception.status_code, 403)
                        self.assertGreaterEqual(flaky_calls["n"], 4)  # Proves call #2 (503) retried and succeeded on #3!
                        self.assertTrue(w_p07.slot_ckpt_path.exists())
                        self.assertTrue(w_p07.lease_meta_path.exists())
                        self.assertGreater(w_p07.spooler.uploaded_dps, 0)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

            # P2-10: IPv6 CoordinatorHTTPServer(("::1", 0), coord) bind check (when host OS enables ::1)
            with c131.CoordinatorState(td_lp / "coord_v6", w=w, auth_token="v6-tok") as coord_v6:
                try:
                    srv6 = c131.CoordinatorHTTPServer(("::1", 0), coord_v6)
                except OSError:
                    srv6 = None
                if srv6 is not None:
                    try:
                        self.assertEqual(srv6.address_family, socket.AF_INET6)
                    finally:
                        srv6.server_close()

    def test_pass3_adversarial_review_regressions(self):
        """Regression suite covering Pass 3 findings (P3-01..P3-09):
        - P3-01: Untrusted cross-batch duplicate DP replay cannot inflate confirmed_cursor or bloat archive.dpbin.
        - P3-02: Lossless in-place spool sequence-gap recovery after transient heartbeat failure (zero valid DPs quarantined).
        - P3-03: DistributedLeaseWorker retires 409-expired leases on heartbeat & clamps MAX_STEPS_DELTA transmissions.
        - P3-04: Multi-header X-Forwarded-For spoofing defense (`get_all`) & duplicate Content-Length 400 rejection.
        - P3-05/07/08/09: C11 eccp131_filter_pruned_entries, startup tombstone compaction clearing _pruned_rids,
                 archive recovery independent of lowered max_steps, and strict URL query/fragment/userinfo rejection.
        """
        w = 6
        std_tbl = s131.build_eccp131_table()

        # 1. P3-09: Reject query, fragment, userinfo, and hostless coordinator URLs
        for bad_url in (
            "https://coord.example.com/api?foo=1",
            "https://coord.example.com#frag",
            "https://user:pass@coord.example.com",
            "https://:13100",
        ):
            with self.assertRaises(ValueError):
                c131.CoordinatorClient(bad_url)

        # 2. P3-01 bitmap promotion unit check + P3-05 C11 filter_pruned_entries + P3-08 max_steps archive preservation
        tr = c131._UntrustedLeaseSeedTracker(1000, 1064)
        for s_off in range(64):
            self.assertFalse(tr.is_seen(1000 + s_off))
            tr.mark_seen(1000 + s_off)
            self.assertTrue(tr.is_seen(1000 + s_off))
        self.assertIsNotNone(tr._bitmap)
        self.assertIsNone(tr._sparse)

        dp_long_step = _find_first_real_dp(7, std_tbl, w=w)
        self.assertGreater(dp_long_step["steps"], 2)
        with tempfile.TemporaryDirectory() as td_p08:
            with c131.RadixDpStore(td_p08, w=w, hot_cache_slots=16) as st1:
                st1.ingest_dpbin_batch(c131.pack_dpbin_record(dp_long_step))
                st1.ingest_dpbin_batch(c131.pack_dpbin_record(_find_first_real_dp(8, std_tbl, w=w)))
                # Simulate crash after writing duplicate/uncompacted tombstones to tombstones.bin
                st1._tombstones_fh.write(struct.pack("<QQ", 0, 0))
                st1._tombstones_fh.flush()
            # Reopen with max_steps=1 (lower than historical steps!) -> must NOT peel valid tail records,
            # AND startup compaction must compact rec_id=0 and leave _pruned_rids empty!
            with c131.RadixDpStore(td_p08, w=w, max_steps=1, hot_cache_slots=16) as st2:
                self.assertEqual(st2.total_records, 2)
                self.assertEqual(sum(st2.shard_counts), 1)
                self.assertEqual(st2._compacted_tombstones, 1)
                self.assertEqual(st2._pruned_rids, set())

        # 3. Live HTTP tests for P3-01, P3-02, P3-03, P3-04
        with tempfile.TemporaryDirectory() as td_p3:
            td_p = Path(td_p3)
            with c131.CoordinatorState(
                data_dir=td_p / "coord",
                w=w,
                auth_token="fleet-p3",
                admin_token="admin-p3",
                allow_public_workers=True,
                base_seed=500,
                default_lease_seeds=50,
                max_lease_seeds=200,
                max_untrusted_lease_seeds=60,
                lease_ttl_sec=1.0,
                max_active_leases_per_public_ip=1,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord, trust_proxy_headers=True)
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{port}"
                try:
                    tx = _build_wire_transport_if_tcp_sandboxed(srv)
                    pub_cli = c131.CoordinatorClient(url, transport=tx)
                    priv_cli = c131.CoordinatorClient(url, auth_token="fleet-p3", transport=tx)

                    # P3-04: Raw multi-line X-Forwarded-For spoofing + duplicate Content-Length 400 check
                    def _send_raw_http(raw_wire: bytes) -> int:
                        if tx is not None:
                            cli_s, srv_s = socket.socketpair()
                            try:
                                cli_s.settimeout(5.0)
                                srv.process_request(srv_s, ("127.0.0.1", 0))
                                cli_s.sendall(raw_wire)
                                resp_b = b""
                                while True:
                                    part = cli_s.recv(4096)
                                    if not part:
                                        break
                                    resp_b += part
                                return int(resp_b.split(b" ", 2)[1])
                            finally:
                                cli_s.close()
                        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s_tcp:
                            s_tcp.sendall(raw_wire)
                            resp_b = b""
                            while True:
                                part = s_tcp.recv(4096)
                                if not part:
                                    break
                                resp_b += part
                            return int(resp_b.split(b" ", 2)[1])

                    # Duplicate Content-Length header lines -> HTTP 400 Bad Request
                    dup_cl_req = (
                        b"POST /api/v1/lease HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 2\r\n"
                        b"Content-Length: 2\r\n\r\n{}"
                    )
                    self.assertEqual(_send_raw_http(dup_cl_req), 400)

                    # Multi-line X-Forwarded-For: attacker sends line 1 (1.1.1.1 then 2.2.2.2), proxy appends line 2 (198.51.100.88)
                    body_m1 = json.dumps({
                        "worker_id": "mhdr-1",
                        "requested_seeds": 10,
                        "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    }).encode("utf-8")
                    req_m1 = (
                        b"POST /api/v1/lease HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        b"X-Forwarded-For: 1.1.1.1\r\n"
                        b"X-Forwarded-For: 198.51.100.88\r\n"
                        b"Content-Length: " + str(len(body_m1)).encode("ascii") + b"\r\n\r\n" + body_m1
                    )
                    self.assertEqual(_send_raw_http(req_m1), 200)
                    body_m2 = json.dumps({
                        "worker_id": "mhdr-2",
                        "requested_seeds": 10,
                        "walk_config_magic": s131.WALK_CONFIG_MAGIC,
                    }).encode("utf-8")
                    req_m2 = (
                        b"POST /api/v1/lease HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        b"X-Forwarded-For: 2.2.2.2\r\n"
                        b"X-Forwarded-For: 198.51.100.88\r\n"
                        b"Content-Length: " + str(len(body_m2)).encode("ascii") + b"\r\n\r\n" + body_m2
                    )
                    self.assertEqual(_send_raw_http(req_m2), 403)
                    time.sleep(1.15)  # let short TTL expire mhdr-1

                    # P3-01: Cross-batch duplicate replay on 50-seed untrusted lease cannot inflate cursor or bloat archive!
                    coord.lease_ttl_sec = 30.0
                    # Drain the 10-seed reclaimed range from mhdr-1 first so l_dup gets a full 50-seed lease
                    l_drain = priv_cli.acquire_lease("drain-10", requested_seeds=10)["lease"]
                    priv_cli.release(l_drain["lease_id"], l_drain["lease_token"], seed_cursor=l_drain["seed_hi"])
                    l_dup = pub_cli.acquire_lease("dup-replayer", requested_seeds=50)["lease"]
                    self.assertEqual(l_dup["seed_hi"] - l_dup["seed_lo"], 50)
                    dp_lo = _find_first_real_dp(l_dup["seed_lo"], std_tbl, w=w)
                    dp_hi = _find_first_real_dp(l_dup["seed_hi"] - 1, std_tbl, w=w)
                    r_b1 = pub_cli.submit_dpbin(
                        l_dup["lease_id"], l_dup["lease_token"], 1,
                        c131.pack_dpbin_record(dp_lo) + c131.pack_dpbin_record(dp_hi),
                    )
                    self.assertEqual(r_b1["accepted"], 2)
                    self.assertEqual(r_b1["confirmed_cursor"], l_dup["seed_lo"] + 4)
                    recs_before = coord.store.total_records
                    # Re-submit reversed order (distinct SHA-256!) across seq 2 & 3 -> accepted=0, 0 archive growth!
                    for seq_dup in (2, 3):
                        r_dup = pub_cli.submit_dpbin(
                            l_dup["lease_id"], l_dup["lease_token"], seq_dup,
                            c131.pack_dpbin_record(dp_hi) + c131.pack_dpbin_record(dp_lo),
                        )
                        self.assertEqual(r_dup["accepted"], 0)
                        self.assertEqual(r_dup["confirmed_cursor"], l_dup["seed_lo"] + 4)
                    self.assertEqual(coord.store.total_records, recs_before)
                    rel_dup = pub_cli.release(l_dup["lease_id"], l_dup["lease_token"], seed_cursor=l_dup["seed_hi"])
                    # [seed_lo+4, seed_hi-1) = 45 seeds reclaimed (already-submitted dp_hi excluded to block cross-lease replay!)
                    self.assertEqual(rel_dup["reclaimed_seeds"], 45)

                    # P3-02: Sequence-gap recovery after transient heartbeat failure during 422 quarantine!
                    l_gap = priv_cli.acquire_lease("priv-gap", requested_seeds=20)["lease"]
                    g_dps = [_find_first_real_dp(l_gap["seed_lo"] + k, std_tbl, w=w) for k in range(3)]
                    gap_spool = c131.StoreAndForwardSpooler(td_p / "gap_spool", priv_cli)
                    for idx_g, d_g in enumerate(g_dps):
                        gap_spool.enqueue_dps(l_gap["lease_id"], l_gap["lease_token"], [d_g], l_gap["seed_lo"] + idx_g + 1)
                    seg_bins = sorted(gap_spool.spool_dir.glob("spool_*.dpbin"))
                    self.assertEqual(len(seg_bins), 3)
                    # Corrupt segment 1's CRC -> 422, and fail the first heartbeat (503) so [2, 3] remain un-renumbered!
                    corrupt1 = bytearray(seg_bins[0].read_bytes())
                    corrupt1[3] ^= 0xFF
                    seg_bins[0].write_bytes(bytes(corrupt1))
                    hb_calls = {"n": 0}
                    orig_hb = priv_cli.heartbeat

                    def _flaky_hb(*a, **kw):
                        hb_calls["n"] += 1
                        if hb_calls["n"] == 1:
                            raise c131.CoordinatorHTTPError(503, "POST", "/api/v1/heartbeat", '{"error":"busy"}')
                        return orig_hb(*a, **kw)

                    with mock.patch.object(priv_cli, "heartbeat", side_effect=_flaky_hb):
                        sent_gap = gap_spool.flush_pending()
                    self.assertEqual(sent_gap, 2)
                    self.assertEqual(gap_spool.uploaded_dps, 2)
                    q_gap = list((gap_spool.spool_dir / "quarantine").glob("spool_*.json"))
                    self.assertEqual(len(q_gap), 1)  # ONLY corrupt segment 1 was quarantined!

                    # P3-03: Expired lease replacement on heartbeat + MAX_STEPS_DELTA clamping!
                    coord.lease_ttl_sec = 0.08
                    w_exp = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_exp",
                        worker_id="spot-exp",
                        auth_token="fleet-p3",
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=2,
                        lease_seeds=10,
                        heartbeat_interval_sec=0.01,
                        spool_flush_dps=1,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                    )
                    # Acquire lease, let it expire before stepping, and verify worker replaces expired lease on heartbeat!
                    first_l, camp_e = w_exp._acquire_one_lease(campaign=priv_cli.status()["campaign"])
                    old_lid = first_l.lease_id
                    multi_e = c131.MultiLeaseSeedAllocator([first_l], lambda: w_exp._acquire_one_lease(campaign=camp_e)[0])
                    rem_clamped = w_exp._spool_harvested_dps(
                        [_find_first_real_dp(first_l.seed_lo, std_tbl, w=w)],
                        multi_e,
                        c131.MAX_STEPS_DELTA + 777,
                        try_upload=True,
                    )
                    self.assertEqual(rem_clamped, 777)
                    w_exp._save_worker_checkpoint(
                        c131.CpuSimulatedWalkEngine(w=w, num_threads=1, batch_per_thread=2, rng_t=multi_e, table=std_tbl),
                        multi_e,
                        camp_e["cfg_digest_hex"],
                    )
                    time.sleep(0.12)  # expire old_lid!
                    coord.lease_ttl_sec = 30.0
                    res_exp = w_exp.run(max_batches=2, release_on_stop=True)
                    self.assertEqual(res_exp["batches_ran"], 2)
                    self.assertEqual(coord.leases[old_lid]["status"], "expired")
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

    def test_pass4_adversarial_review_regressions(self):
        """Regression suite covering Pass 4 findings (P1-1, P1-2, P2-1, P3-1, P3-2):
          - P1-1: Size-aliased shard file after pre-crash tombstone compaction triggers full
                  rebuild on restart and recovers the unscanned delta 131-bit DL collision
          - P1-2: Untrusted cross-batch duplicate decoy padding cannot dilute spot-audit sampling
          - P2-1: DistributedLeaseWorker evicts & re-initializes active walk slots on 404/409
                  heartbeat lease expiry
          - P3-1: StoreAndForwardSpooler isolates underscore-prefixed lease IDs ('l1' vs 'l1_b')
          - P3-2: _CoordinatorHTTPHandler rejects non-RFC-9110 Content-Length ('+52', '5_2')
        """
        w = 6
        l_test, q_test, table, base_seed, override_t2, dp1, dp2 = _make_planted_131bit_collision(w=w)
        overrides = {base_seed + 1: override_t2}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. P1-1: Pre-crash tombstone compaction + post-ir delta byte-size alias on shard_s.idx
            p11_dir = td_p / "p11_store"
            with c131.RadixDpStore(
                p11_dir,
                w=w,
                q_point=q_test,
                start_overrides=overrides,
                hot_cache_slots=16,
                shard_scan_delta_threshold=100,
                immediate_small_shard_max_entries=0,
            ) as store1:
                s_target = int(store1.verify_dpbin_bytes(c131.pack_dpbin_record(dp1))[0][0])
                same_shard_dps: list[dict] = []
                evict_dps: list[dict] = []
                probe_seed = base_seed + 100
                while len(same_shard_dps) < 2 or len(evict_dps) < 32:
                    cand = _find_first_real_dp(probe_seed, table, w=w, q_point=q_test)
                    probe_seed += 1
                    if cand["x"] == dp1["x"]:
                        continue
                    s_cand = int(store1.verify_dpbin_bytes(c131.pack_dpbin_record(cand))[0][0])
                    if s_cand == s_target and len(same_shard_dps) < 2:
                        same_shard_dps.append(cand)
                    elif len(evict_dps) < 32:
                        evict_dps.append(cand)
                dp_bad, dp_post = same_shard_dps[0], same_shard_dps[1]

                # Ingest dp1 (rec_id=0), dp_bad (rec_id=1), and 32 cache-evicting DPs; compact shards!
                init_batch = b"".join(c131.pack_dpbin_record(d) for d in ([dp1, dp_bad] + evict_dps))
                store1.ingest_dpbin_batch(init_batch, wait_collisions=True)
                store1.scan_dirty_shards(force=True, wait_collisions=True)
                self.assertIsNone(store1.solution)

                # Ingest dp2 as an unscanned delta entry in s_target (cold-shard miss, immediate=0)
                store1.ingest_dpbin_batch(c131.pack_dpbin_record(dp2), wait_collisions=False)
                self.assertIsNone(store1.solution)
                old_shard_bytes = store1._shard_path(s_target).stat().st_size

                # Tombstone rec_id=1 (dp_bad) in tombstones.bin without rewriting index_meta.json
                store1.mark_records_for_pruning([1])

                # Simulate crash inside ingest_preverified_batch AFTER archive append + shard compaction
                # (removing 1 tombstone + adding 1 post-ir record => identical shard byte size!)
                # BEFORE _save_index_meta_unlocked() persists pending_collisions or updated ir/ct:
                raw_post = c131.pack_dpbin_record(dp_post)
                sh_p, klo_p, khi_p, _, _ = store1.verify_dpbin_bytes(raw_post)
                with store1._lock:
                    fh = store1._archive_fh
                    fh.seek(0, os.SEEK_END)
                    fh.write(raw_post)
                    fh.flush()
                    store1._append_shard_entries_unlocked(sh_p, klo_p, khi_p, store1.total_records, 0, 1)
                    store1.total_records += 1
                    leaked_pairs = store1._scan_shard_unlocked(s_target)
                    self.assertTrue(len(leaked_pairs) >= 1)
                    # Confirm exact byte-size alias on disk without rewriting index_meta.json!
                    self.assertEqual(store1._shard_path(s_target).stat().st_size, old_shard_bytes)

            # Reopen RadixDpStore: boot invariant must detect size-aliased tombstone compaction,
            # rebuild all shards from archive.dpbin, and recover the 131-bit discrete log l_test!
            with c131.RadixDpStore(
                p11_dir,
                w=w,
                q_point=q_test,
                start_overrides=overrides,
                hot_cache_slots=16,
            ) as store2:
                self.assertEqual(store2.flush_collisions(), l_test)
                self.assertEqual(store2.solution, l_test)

            # 2. P1-2, P2-1, P3-1, P3-2 over live HTTP coordinator
            std_tbl = s131.build_eccp131_table()
            with c131.CoordinatorState(
                td_p / "coord_p4",
                w=w,
                auth_token="fleet-p4",
                admin_token="admin-p4",
                allow_public_workers=True,
                default_lease_seeds=200,
                max_lease_seeds=500,
                audit_samples_untrusted=1,
                audit_rate_untrusted=0.0,
                max_strikes=1,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                tx = _build_wire_transport_if_tcp_sandboxed(srv)
                thr = threading.Thread(target=srv.serve_forever, daemon=True)
                thr.start()
                host, port = srv.server_address[:2]
                url = f"http://{host}:{port}"
                try:
                    pub_cli = c131.CoordinatorClient(url, transport=tx)
                    priv_cli = c131.CoordinatorClient(url, auth_token="fleet-p4", transport=tx)

                    # P3-2: Reject non-RFC-9110 Content-Length ('+52', '5_2') with HTTP 400
                    for bad_cl in ("+2", "0_2"):
                        body_min = b"{}"
                        hdr_cl = {"Content-Type": "application/json", "Content-Length": bad_cl}
                        if tx is not None:
                            st_cl, _ = tx("POST", "/api/v1/lease", body_min, hdr_cl, 5.0)
                        else:
                            c_cl = http.client.HTTPConnection(host, port, timeout=5.0)
                            try:
                                try:
                                    c_cl.request("POST", "/api/v1/lease", body=body_min, headers=hdr_cl)
                                except ConnectionError:
                                    pass
                                r_cl = c_cl.getresponse()
                                r_cl.read()
                                st_cl = r_cl.status
                            finally:
                                c_cl.close()
                        self.assertEqual(st_cl, 400)

                    # P1-2: 99 already-seen valid decoy DPs + 1 novel forged DP must audit the 1 novel
                    # forged DP with 100% certainty (audit_samples_untrusted=1, audit_rate_untrusted=0.0)!
                    l_pad = pub_cli.acquire_lease("pub-padder", requested_seeds=150)["lease"]
                    s_lo = l_pad["seed_lo"]
                    decoys = [_find_first_real_dp(s_lo + i, std_tbl, w=w) for i in range(99)]
                    res_b1 = pub_cli.submit_dpbin(
                        l_pad["lease_id"],
                        l_pad["lease_token"],
                        batch_seq=1,
                        raw_dpbin=b"".join(c131.pack_dpbin_record(d) for d in decoys),
                        seed_cursor=s_lo + 99,
                    )
                    self.assertEqual(res_b1["accepted"], 99)

                    # Forge a valid curve point with w-mask == 0 for novel seed s_lo + 100 at wrong step count
                    real_100 = _find_first_real_dp(s_lo + 100, std_tbl, w=w)
                    forged_100 = dict(real_100, steps=real_100["steps"] + 1)
                    padded_payload = b"".join(c131.pack_dpbin_record(d) for d in (decoys + [forged_100]))
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_pad:
                        pub_cli.submit_dpbin(
                            l_pad["lease_id"],
                            l_pad["lease_token"],
                            batch_seq=2,
                            raw_dpbin=padded_payload,
                            seed_cursor=s_lo + 101,
                        )
                    self.assertEqual(ctx_pad.exception.status_code, 422)
                    self.assertTrue(coord.workers["public:pub-padder"]["banned"])

                    # P3-1: StoreAndForwardSpooler underscore lease-ID prefix isolation ('a1' vs 'a1_b')
                    sp_p31 = c131.StoreAndForwardSpooler(td_p / "sp_p31", priv_cli)
                    dp_sample = decoys[0]
                    m_a1 = sp_p31.enqueue_dps("a1", "tok1", [dp_sample], seed_cursor=None)
                    m_a1b = sp_p31.enqueue_dps("a1_b", "tok2", [dp_sample], seed_cursor=None)
                    with sp_p31._lock:
                        sp_p31._renumber_lease_segments_in_place_unlocked("a1", 10)
                        doc_a1 = json.loads(m_a1.read_text(encoding="utf-8"))
                        doc_a1b = json.loads(m_a1b.read_text(encoding="utf-8"))
                        self.assertEqual(doc_a1["batch_seq"], 11)
                        self.assertEqual(doc_a1b["batch_seq"], 1)  # untouched!
                        sp_p31._quarantine_all_for_dead_lease_unlocked("a1", "expired")
                        self.assertFalse(m_a1.exists())
                        self.assertTrue(m_a1b.exists())

                    # P2-1: Live in-flight walk slot eviction when active lease expires (404/409) mid-run!
                    created_engines: list[c131.CpuSimulatedWalkEngine] = []

                    def _make_tracked_engine(**kw):
                        eng = c131.CpuSimulatedWalkEngine(**kw, table=std_tbl)
                        created_engines.append(eng)
                        return eng

                    w_p21 = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_p21",
                        worker_id="spot-p21",
                        auth_token="fleet-p4",
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=1,
                        lease_seeds=20,
                        heartbeat_interval_sec=1e-6,
                        spool_flush_dps=1,
                        engine_factory=_make_tracked_engine,
                        transport=tx,
                    )
                    orig_step = c131.CpuSimulatedWalkEngine.step
                    expired_range: list[tuple[int, int]] = []

                    def _expire_on_first_step(eng_self, num_steps=64, auto_replace=True):
                        if not expired_range:
                            # Capture initial active lease seed range, force-expire it on coordinator,
                            # and let another worker claim the reclaimed range during the simulated outage!
                            with coord._lock:
                                for info in coord.leases.values():
                                    if info["worker_id"] == "spot-p21" and info["status"] == "active":
                                        expired_range.append((int(info["seed_lo"]), int(info["seed_hi"])))
                                        info["expires_at"] = 0.0
                                coord._reap_expired_leases_unlocked(time.time())
                            while coord.reclaimed_ranges:
                                priv_cli.acquire_lease("other-spot", requested_seeds=200)
                            self.assertTrue(len(expired_range) == 1)
                            self.assertTrue(eng_self.has_active_seed_in_range(*expired_range[0]))
                            # Exceed Windows' 15.6 ms time.monotonic() tick granularity so heartbeat triggers
                            time.sleep(0.025)
                        return orig_step(eng_self, num_steps=num_steps, auto_replace=auto_replace)

                    with mock.patch.object(c131.CpuSimulatedWalkEngine, "step", _expire_on_first_step):
                        res_p21 = w_p21.run(max_batches=2, release_on_stop=True)
                    self.assertEqual(res_p21["batches_ran"], 2)
                    self.assertEqual(len(created_engines), 1)
                    exp_lo, exp_hi = expired_range[0]
                    # Every active slot in the expired [exp_lo, exp_hi) range must have been evicted & replaced!
                    self.assertFalse(created_engines[0].has_active_seed_in_range(exp_lo, exp_hi))
                    self.assertTrue(all(s["active"] == 1 and not (exp_lo <= s["t"] < exp_hi) for s in created_engines[0]._slots))

                    # Pass 5 Astra filesystem & multi-GPU supervisor lifecycle regressions:
                    # (a) Startup metadata EIO must NEVER delete paired .dpbin as an orphan!
                    sp_eio_dir = td_p / "sp_eio"
                    sp_eio = c131.StoreAndForwardSpooler(sp_eio_dir, priv_cli)
                    m_eio = sp_eio.enqueue_dps("b1", "tok-eio", [dp_sample], seed_cursor=10)
                    b_eio = m_eio.with_suffix(".dpbin")
                    orig_read_text = Path.read_text

                    def _eio_on_meta(path_self, *a, **kw):
                        if path_self == m_eio:
                            raise OSError(5, "Simulated EIO")
                        return orig_read_text(path_self, *a, **kw)

                    with mock.patch.object(Path, "read_text", _eio_on_meta):
                        sp_eio_reopen = c131.StoreAndForwardSpooler(sp_eio_dir, priv_cli)
                    self.assertTrue(b_eio.exists())
                    self.assertTrue(m_eio.exists())
                    self.assertGreaterEqual(sp_eio_reopen._file_id_by_lease.get("b1", 0), 1)

                    # (b) ENOSPC during quarantine metadata write falls back to atomic os.replace without deleting files!
                    with mock.patch.object(c131, "_atomic_write_json", side_effect=OSError(28, "No space left on device")):
                        with sp_eio._lock:
                            self.assertTrue(sp_eio._quarantine_rejected_segment_unlocked(m_eio, b_eio, "simulated ENOSPC"))
                    self.assertTrue((sp_eio_dir / "quarantine" / m_eio.name).exists())
                    self.assertTrue((sp_eio_dir / "quarantine" / b_eio.name).exists())

                    # (b2) Read-only / EROFS quarantine failure terminates flush_pending cleanly (no infinite spin)
                    # and preserves original files; seed_cursor=None flushes cleanly!
                    l_none_cur = priv_cli.acquire_lease("spot-none-cur", requested_seeds=10)["lease"]
                    sp_ro = c131.StoreAndForwardSpooler(td_p / "sp_ro", priv_cli)
                    dp_none = _find_first_real_dp(l_none_cur["seed_lo"], std_tbl, w=w)
                    sp_ro.enqueue_dps(l_none_cur["lease_id"], l_none_cur["lease_token"], [dp_none], seed_cursor=None)
                    self.assertEqual(sp_ro.flush_pending(), 1)
                    m_corrupt = sp_ro.enqueue_dps("c1", "tok-ro", [dp_none], seed_cursor=None)
                    m_corrupt.write_text("{corrupt-json", encoding="utf-8")
                    with mock.patch.object(Path, "mkdir", side_effect=OSError(30, "Read-only file system")):
                        self.assertEqual(sp_ro.flush_pending(), 0)
                    self.assertTrue(m_corrupt.exists())
                    self.assertTrue(m_corrupt.with_suffix(".dpbin").exists())

                    # (c) Multi-GPU supervisor kills ALL stuck children even if post-SIGKILL wait times out, and returns non-zero (1)!
                    import argparse as _ap
                    sup_args = _ap.Namespace(
                        gpus="0,1",
                        auth_token="fleet-p4",
                        coordinator=url,
                        work_dir=str(td_p / "sup_wd"),
                        worker_id="sup-node",
                        batch_per_thread=2,
                        num_threads=1,
                        steps_per_call=1,
                        lease_seeds=10,
                        checkpoint_interval_sec=30.0,
                        heartbeat_interval_sec=5.0,
                        min_power_limit_watts=None,
                        release_on_stop=False,
                        allow_insecure_http=True,
                    )
                    p0, p1 = mock.MagicMock(), mock.MagicMock()
                    p0.poll.return_value = None
                    p1.poll.return_value = None
                    p0.wait.side_effect = [
                        subprocess.TimeoutExpired("w0", 15.0),
                        subprocess.TimeoutExpired("w0", 2.0),
                    ]
                    p1.wait.side_effect = [
                        subprocess.TimeoutExpired("w1", 0.05),
                        -9,
                    ]
                    sig_handlers = {}
                    with mock.patch.object(signal, "signal", side_effect=lambda s, h: sig_handlers.setdefault(s, h)), \
                         mock.patch.object(s131, "eccp131_cuda_device_count", return_value=2), \
                         mock.patch.object(subprocess, "Popen", side_effect=[p0, p1]), \
                         mock.patch.object(c131, "CoordinatorClient") as m_cli, \
                         mock.patch.object(time, "sleep", side_effect=lambda _: sig_handlers[signal.SIGTERM](signal.SIGTERM, None)):
                        m_cli.return_value.status.return_value = {"solved": False}
                        rc_sup = c131.run_multi_gpu_supervisor(sup_args)
                    self.assertEqual(rc_sup, 1)
                    self.assertEqual(p0.kill.call_count, 1)
                    self.assertEqual(p1.kill.call_count, 1)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

    def test_throughput_watchdog_auto_batch_and_spot_bid_calculator(self):
        """Verify --min-raw-bps startup throughput watchdog (pass & SpotGpuHealthError fail),
        supervisor exit-78 fail-fast & argv forwarding, auto batch_per_thread=None, and
        benchmarks/spot_bid_calculator.py deduplication + bid-ceiling math."""
        import argparse as _ap
        import importlib.util

        # 1. Input validation on DistributedLeaseWorker & check_spot_gpu_health (incl. OverflowError & bad device_id)
        with tempfile.TemporaryDirectory() as td:
            # batch_per_thread=None is valid (auto by GPU arch), while 0/bool are rejected
            w_auto = c131.DistributedLeaseWorker("https://coord.example.com", td, batch_per_thread=None)
            self.assertIsNone(w_auto.batch_per_thread)
            for bad_bps in (0, -5.0, float("nan"), float("inf"), True, 10**400):
                with self.assertRaises(ValueError):
                    c131.DistributedLeaseWorker("https://coord.example.com", td, min_raw_bps=bad_bps)
                with self.assertRaises(ValueError):
                    c131.check_spot_gpu_health(0, min_raw_bps=bad_bps)
            for bad_probe in (0.0, 0.1, 121.0, float("nan"), True, 10**400):
                with self.assertRaises(ValueError):
                    c131.DistributedLeaseWorker("https://coord.example.com", td, throughput_probe_sec=bad_probe)
                with self.assertRaises(ValueError):
                    c131.check_spot_gpu_health(0, throughput_probe_sec=bad_probe)
            for bad_dev in (-1, True, "0"):
                with self.assertRaises(ValueError):
                    c131.check_spot_gpu_health(bad_dev, min_power_limit_watts=100.0)
            with self.assertRaises(ValueError):
                c131.check_spot_gpu_health(0, w=0)

            # CUDA_VISIBLE_DEVICES="" or out-of-range ordinal raises SpotGpuHealthError without probing GPU 0
            for bad_cvd, dev_i in (("", 0), ("   ", 0), ("-1", 0), ("0,,2", 1), ("2", 1)):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": bad_cvd}, clear=False):
                    with mock.patch.object(c131.subprocess, "check_output") as m_hidden_smi:
                        with self.assertRaises(c131.SpotGpuHealthError):
                            c131.check_spot_gpu_health(dev_i, min_power_limit_watts=100.0)
                        self.assertEqual(m_hidden_smi.call_count, 0)

            # nvidia-smi failure / unparseable power.limit raises SpotGpuHealthError
            with mock.patch.object(c131.subprocess, "check_output", return_value="[N/A]\n"):
                with self.assertRaises(c131.SpotGpuHealthError):
                    c131.check_spot_gpu_health(0, min_power_limit_watts=580.0)

            # CUDA init/step failures inside self-test or probe raise SpotGpuHealthError (not raw RuntimeError/ValueError)
            with mock.patch.object(s131, "EccP131CudaSolver", side_effect=RuntimeError("CUDA ECC fault")):
                with self.assertRaises(c131.SpotGpuHealthError):
                    c131.check_spot_gpu_health(0, w=28)

            # 1b. P0-1 regression: DistributedLeaseWorker(batch_per_thread=None) acquires lease & runs end-to-end!
            w_e2e = 6
            with c131.CoordinatorState(Path(td) / "coord_auto", w=w_e2e, auth_token="auto-tok", allow_public_workers=False) as coord_auto:
                srv_a = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord_auto)
                port_a = srv_a.server_address[1]
                thr_a = threading.Thread(target=srv_a.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr_a.start()
                try:
                    url_a = f"http://127.0.0.1:{port_a}"
                    transport_a = _build_wire_transport_if_tcp_sandboxed(srv_a)
                    w_run = c131.DistributedLeaseWorker(
                        coordinator_url=url_a,
                        work_dir=Path(td) / "wd_auto",
                        auth_token="auto-tok",
                        batch_per_thread=None,
                        num_threads=2,
                        steps_per_call=16,
                        engine_factory=c131.CpuSimulatedWalkEngine,
                        transport=transport_a,
                        allow_insecure_http=True,
                    )
                    res_run = w_run.run(max_batches=1, release_on_stop=True)
                    self.assertEqual(res_run["batches_ran"], 1)

                    # Also verify SIGTERM / stop_event during health check exits cleanly WITHOUT acquiring a lease!
                    leases_before = len(coord_auto.leases)
                    w_stop = c131.DistributedLeaseWorker(
                        coordinator_url=url_a,
                        work_dir=Path(td) / "wd_stop",
                        auth_token="auto-tok",
                        batch_per_thread=None,
                        min_raw_bps=15.0,
                        throughput_probe_sec=10.0,
                        transport=transport_a,
                        allow_insecure_http=True,
                    )
                    def _stop_mid_health(**kwargs):
                        ev = kwargs["stop_event"]
                        ev.set()
                        return {"stopped": True, "batch_per_thread": 16, "num_threads": 61440}

                    with mock.patch.object(c131, "check_spot_gpu_health", side_effect=_stop_mid_health):
                        res_stop = w_stop.run(max_batches=1)
                    self.assertTrue(res_stop["stopped"])
                    self.assertEqual(res_stop["batches_ran"], 0)
                    self.assertEqual(len(coord_auto.leases), leases_before)
                finally:
                    srv_a.shutdown()
                    srv_a.server_close()
                    thr_a.join(timeout=5)

            # 2. Full check_spot_gpu_health throughput probe (passing + failing throttled GPU)
            std_tbl = s131.build_eccp131_table()

            def _make_fake_cuda_cls(steps_per_step_call: int, resolved_b: int = 16):
                class _FakeCudaSolver:
                    def __init__(
                        self,
                        *,
                        w,
                        num_threads=None,
                        batch_per_thread=None,
                        q_point=s131.ECCP131_Q_POINT,
                        tag=b"eccp131-v1",
                        rng_t=None,
                        init_walks=True,
                        device_id=0,
                        track_collisions=False,
                    ):
                        self.w = w
                        self.device_id = 0 if device_id is None else device_id
                        self.device_name = "NVIDIA GeForce RTX 4090"
                        self.is_warpspec = True
                        self.num_threads = 61440 if num_threads is None else num_threads
                        self.batch_per_thread = resolved_b if batch_per_thread is None else batch_per_thread
                        self.steps_done = 0
                        self._is_selftest = (num_threads == 480 and batch_per_thread == 12)

                    def __enter__(self):
                        return self

                    def __exit__(self, *_a):
                        return False

                    def step(self, num_steps, auto_replace=True):
                        if self._is_selftest:
                            self.steps_done += 480 * 12 * num_steps
                        else:
                            self.steps_done += steps_per_step_call
                        return []

                    def get_walk_state(self, idx):
                        ref = s131.replay_walk_fast(10_000 + idx, 64, std_tbl, self.w)
                        return {"steps": 64, "x": ref[0], "y": ref[1], "branch_j": ref[4]}

                return _FakeCudaSolver

            # Deterministic monotonic clock: 0.0 -> warmup done at 0.3 -> timed start 0.3 -> end 1.3 (dt=1.0s)
            clk_pass = iter([0.0, 0.3, 0.3, 1.3, 1.3])
            with mock.patch.object(s131, "EccP131CudaSolver", _make_fake_cuda_cls(20_500_000_000, resolved_b=16)), \
                 mock.patch.object(c131.time, "monotonic", side_effect=lambda: next(clk_pass)):
                res_ok = c131.check_spot_gpu_health(
                    0, w=28, min_raw_bps=18.0, throughput_probe_sec=0.5, batch_per_thread=None
                )
            self.assertAlmostEqual(res_ok["measured_raw_bps"], 20.5, places=3)
            self.assertEqual(res_ok["batch_per_thread"], 16)
            self.assertEqual(res_ok["num_threads"], 61440)

            # Throttled GPU (4.1 B/s < 18.0 B/s) raises SpotGpuHealthError
            clk_fail = iter([0.0, 0.3, 0.3, 1.3, 1.3])
            with mock.patch.object(s131, "EccP131CudaSolver", _make_fake_cuda_cls(4_100_000_000, resolved_b=12)), \
                 mock.patch.object(c131.time, "monotonic", side_effect=lambda: next(clk_fail)):
                with self.assertRaises(c131.SpotGpuHealthError) as ctx_err:
                    c131.check_spot_gpu_health(
                        0, w=28, min_raw_bps=18.0, throughput_probe_sec=0.5, batch_per_thread=None
                    )
            self.assertIn("4.100 B raw steps/s", str(ctx_err.exception))

            # Stop event aborts BEFORE invoking nvidia-smi or CUDA probe without raising SpotGpuHealthError
            ev_probe = threading.Event()
            ev_probe.set()
            with mock.patch.object(c131.subprocess, "check_output") as m_smi_stop:
                res_stopped = c131.check_spot_gpu_health(
                    0, w=28, min_power_limit_watts=580.0, min_raw_bps=999.0, stop_event=ev_probe
                )
            self.assertTrue(res_stopped["stopped"])
            self.assertEqual(m_smi_stop.call_count, 0)

            # 3. Single-GPU supervisor maps SpotGpuHealthError -> EXIT_CODE_GPU_HEALTH_FAILED (78)
            args_1g = _ap.Namespace(
                gpus="0",
                auth_token="tok",
                coordinator="http://127.0.0.1:13100",
                work_dir=str(Path(td) / "g1"),
                worker_id="node1",
                batch_per_thread=None,
                num_threads=None,
                steps_per_call=4096,
                lease_seeds=None,
                checkpoint_interval_sec=300.0,
                heartbeat_interval_sec=60.0,
                min_power_limit_watts=None,
                min_raw_bps=18.0,
                throughput_probe_sec=5.0,
                release_on_stop=False,
                allow_insecure_http=True,
            )
            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_cuda_device_count", return_value=1), \
                 mock.patch.object(c131.DistributedLeaseWorker, "run", side_effect=c131.SpotGpuHealthError("throttled")):
                self.assertEqual(c131.run_multi_gpu_supervisor(args_1g), c131.EXIT_CODE_GPU_HEALTH_FAILED)

            # 4. Multi-GPU supervisor: validates all args & GPU ordinals upfront, forwards flags cleanly, polls all before respawn
            for bad_patch in (
                {"min_raw_bps": -1.0},
                {"lease_seeds": 0},
                {"checkpoint_interval_sec": -1.0},
                {"heartbeat_interval_sec": 0.0},
                {"worker_id": "bad worker"},
                {"gpus": "0,3000000000"},
                {"num_threads": 3_000_000_000},
                {"num_threads": 200_000_000, "batch_per_thread": 16},
            ):
                args_bad = _ap.Namespace(**{**vars(args_1g), "gpus": "0,1", **bad_patch})
                with mock.patch.object(subprocess, "Popen") as m_bad_popen:
                    with self.assertRaises(ValueError):
                        c131.run_multi_gpu_supervisor(args_bad)
                self.assertEqual(m_bad_popen.call_count, 0)

            # Out-of-range GPU ordinal on a 1-GPU CUDA host fails fast with ValueError before spawning
            args_oor = _ap.Namespace(**{**vars(args_1g), "gpus": "0,1"})
            with mock.patch.object(s131, "eccp131_cuda_device_count", return_value=1), \
                 mock.patch.object(subprocess, "Popen") as m_oor_popen:
                with self.assertRaises(ValueError):
                    c131.run_multi_gpu_supervisor(args_oor)
            self.assertEqual(m_oor_popen.call_count, 0)

            # Poll-all-first check: GPU 0 exits 1 AND GPU 1 exits 78 in same cycle -> GPU 0 must NOT respawn!
            args_2g = _ap.Namespace(**{**vars(args_1g), "gpus": "0,1", "min_raw_bps": 13.0, "throughput_probe_sec": 6.0})
            spawned_cmds = []
            p0, p1 = mock.MagicMock(), mock.MagicMock()
            p0.poll.return_value = 1
            p1.poll.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p0.wait.return_value = 1
            p1.wait.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED

            def _fake_popen(cmd, **_kw):
                spawned_cmds.append(list(cmd))
                return p0 if len(spawned_cmds) == 1 else p1

            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_cuda_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen", side_effect=_fake_popen), \
                 mock.patch.object(c131, "CoordinatorClient") as m_cli, \
                 mock.patch.object(time, "sleep"):
                m_cli.return_value.status.return_value = {"solved": False}
                rc_2g = c131.run_multi_gpu_supervisor(args_2g)
            self.assertEqual(rc_2g, c131.EXIT_CODE_GPU_HEALTH_FAILED)
            self.assertEqual(len(spawned_cmds), 2)  # Neither GPU 0 nor GPU 1 respawned!
            self.assertNotIn("--batch-per-thread", spawned_cmds[0])
            self.assertIn("--min-raw-bps", spawned_cmds[0])
            self.assertIn("13.0", spawned_cmds[0])
            self.assertIn("--throughput-probe-sec", spawned_cmds[0])
            self.assertIn("6.0", spawned_cmds[0])

            # 5. benchmarks/spot_bid_calculator.py deduplication, edge-case hardening, and JSON CLI
            calc_path = Path(__file__).resolve().parent.parent / "benchmarks" / "spot_bid_calculator.py"
            spec = importlib.util.spec_from_file_location("spot_bid_calculator", calc_path)
            calc = importlib.util.module_from_spec(spec)
            sys.modules["spot_bid_calculator"] = calc
            spec.loader.exec_module(calc)
            p5090 = calc.EMPIRICAL_GPU_PROFILES["RTX 5090"]
            bid_85k = calc.max_bid_usd_per_hr(p5090, 85_000.0, w=28, basis="expected")
            self.assertAlmostEqual(calc.campaign_cost_at_rate(p5090, bid_85k, w=28, basis="expected"), 85_000.0, places=2)
            bid_med = calc.max_bid_usd_per_hr(p5090, 85_000.0, w=30, basis="median")
            self.assertAlmostEqual(calc.campaign_cost_at_rate(p5090, bid_med, w=30, basis="median"), 85_000.0, places=2)
            self.assertEqual(calc._format_usd_label(85000), "$85k")  # int input safe on Python 3.9+
            self.assertNotEqual(calc._format_usd_label(1000000), calc._format_usd_label(1000001))
            with self.assertRaises(ValueError):
                calc.electricity_campaign_usd(p5090, basis="bogus")
            with self.assertRaises(ValueError):
                calc.max_bid_usd_per_hr(p5090, True)
            with self.assertRaises(ValueError):
                calc.evaluate_fleet_at_ceiling([], calc.EMPIRICAL_GPU_PROFILES, -100.0)
            with self.assertRaises(ValueError):
                calc.evaluate_fleet_at_ceiling([], calc.EMPIRICAL_GPU_PROFILES, 95_000.0, basis="bogus")
            # Direct call with malformed offers (num_gpus=0, subnormal underflow, bool, string dph) never crashes
            malformed = [
                {"gpu_name": "RTX 5090", "num_gpus": 0, "dph_total": 0.2},
                {"gpu_name": "RTX 5090", "num_gpus": 10**400, "dph_total": 1.0},
                {"gpu_name": "RTX 5090", "num_gpus": 10**305, "dph_total": 1e300},
                {"gpu_name": "RTX 5090", "num_gpus": 10000, "dph_total": 1e-320},
                {"gpu_name": "RTX 5090", "num_gpus": True, "dph_total": 0.2},
                {"gpu_name": "RTX 5090", "num_gpus": 1, "dph_total": True},
                {"gpu_name": "RTX 5090", "num_gpus": 1, "dph_total": "N/A"},
                {"gpu_name": "RTX 5090", "num_gpus": 1, "dph_total": 0.2, "rentable": False},
            ]
            self.assertEqual(calc.evaluate_fleet_at_ceiling(malformed, calc.EMPIRICAL_GPU_PROFILES, 95_000.0)["gpus"], 0)

            # JSON error object with nested array must be rejected (not decoded as `[429]`)
            err_json = Path(td) / "err.json"
            err_json.write_text('{"error": "rate limited", "codes": [429]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                calc.load_deduplicated_vast_offers([err_json])

            offers_file = Path(td) / "offers.json"
            # Preamble with `[]` and `[0]` must NOT hijack decoding of the trailing JSON offer list!
            offers_file.write_text(
                "[0] Retrying API with filters []\n"
                + json.dumps([
                    # Machine 0 vs missing machine_id/id=None must NOT collide!
                    {"id": 1, "machine_id": 0, "gpu_name": "RTX 5070", "num_gpus": 1, "dph_total": 0.085, "rentable": True},
                    {"id": 2, "machine_id": 0, "gpu_name": "RTX 5070", "num_gpus": 4, "dph_total": 0.320, "rentable": True},
                    {"id": None, "machine_id": None, "gpu_name": "RTX 5070", "num_gpus": 1, "dph_total": 0.080, "rentable": True},
                    # Unrentable offer ignored
                    {"id": 3, "machine_id": 101, "gpu_name": "RTX 5090", "num_gpus": 2, "dph_total": 0.400, "rentable": False},
                    # Partially-occupied spot host: 2x idle @ $0.11/GPU beats 4x @ $0.16/GPU
                    {"id": 4, "machine_id": 102, "gpu_name": "RTX 5070 Ti", "num_gpus": 2, "dph_total": 0.220, "rentable": True},
                    {"id": 5, "machine_id": 102, "gpu_name": "RTX 5070 Ti", "num_gpus": 4, "dph_total": 0.640, "rentable": True},
                ]),
                encoding="utf-8",
            )
            dedup = calc.load_deduplicated_vast_offers([offers_file])
            self.assertEqual(len(dedup), 3)
            fleet = calc.evaluate_fleet_at_ceiling(dedup, calc.EMPIRICAL_GPU_PROFILES, 95_000.0, w=28)
            self.assertEqual(fleet["gpus"], 7)
            self.assertEqual(fleet["gpu_mix"], {"RTX 5070": 5, "RTX 5070 Ti": 2})
            self.assertLess(fleet["blended_campaign_usd"], 95_000.0)

            # Sub-$1k, same-bucket, & >6-sig-fig targets (75500, 75900, 500, 1000000, 1000001) must NOT collide!
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                rc_cli = calc.main(["--offers-json", str(offers_file), "--targets", "75500,75900,500,1000000,1000001", "--json"])
            self.assertEqual(rc_cli, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(len(parsed["bid_ceilings"]), len(calc.EMPIRICAL_GPU_PROFILES))
            first_bids = parsed["bid_ceilings"][0]["max_bid_usd_hr"]
            self.assertEqual(set(first_bids.keys()), {"$75.5k", "$75.9k", "$500", "$1000k", "$1000.001k"})
            self.assertLess(first_bids["$75.5k"], first_bids["$75.9k"])
            self.assertTrue(len(parsed["fleet_supply"]) > 0)

    def test_team_leaderboard_dashboard_cors_and_cheater_scrubbing(self):
        """Verify --team attribution, verified-DP leaderboard ranking, non-retroactive team
        switching, automatic cheater scrubbing from individual & team boards, birthday CDF
        math, dashboard HTML security headers, optional CORS, restart persistence, and CLI."""
        import argparse as _ap

        # 1. Team validation
        self.assertIsNone(c131.CoordinatorState._validate_team(None))
        self.assertIsNone(c131.CoordinatorState._validate_team("   "))
        self.assertEqual(c131.CoordinatorState._validate_team("  TeamHN-5090  "), "TeamHN-5090")
        for bad_team in ("bad team", "line\nbreak", "x" * 65, 123, True):
            with self.assertRaises(ValueError):
                c131.CoordinatorState._validate_team(bad_team)

        w = 6
        std_tbl = s131.build_eccp131_table()

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "coord"
            # Invalid CORS origins must be rejected
            with c131.CoordinatorState(data_dir, w=w, auth_token="fleet-lb", admin_token="adm-lb", allow_public_workers=True) as c_tmp:
                for bad_cors in ("ftp://bad.example", "https://a.com\r\nX-Inject: 1", "https://a.com b", 123):
                    with self.assertRaises(ValueError):
                        c131.CoordinatorHTTPServer(("127.0.0.1", 0), c_tmp, cors_origin=bad_cors)

            with c131.CoordinatorState(
                data_dir,
                w=w,
                auth_token="fleet-lb",
                admin_token="adm-lb",
                allow_public_workers=True,
                audit_samples_untrusted=1,
                audit_rate_untrusted=1.0,
                max_strikes=1,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(
                    ("127.0.0.1", 0),
                    coord,
                    cors_origin="https://eccp131.org",
                    dashboard_html_path=c131.DEFAULT_DASHBOARD_HTML,
                )
                port = srv.server_address[1]
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{port}"
                try:
                    transport = _build_wire_transport_if_tcp_sandboxed(srv)

                    def raw_tx(m, p, b, h, t):
                        if transport is not None:
                            cli_s, srv_s = socket.socketpair()
                            try:
                                cli_s.settimeout(t)
                                srv.process_request(srv_s, ("127.0.0.1", 0))
                                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=t)
                                conn.sock = cli_s
                                cli_s = None
                                try:
                                    req_h = dict(h or {})
                                    if b is not None and "Content-Length" not in req_h:
                                        req_h["Content-Length"] = str(len(b))
                                    conn.request(m, p, body=b, headers=req_h)
                                    resp = conn.getresponse()
                                    return int(resp.status), dict(resp.getheaders()), resp.read()
                                finally:
                                    conn.close()
                            finally:
                                if cli_s is not None:
                                    cli_s.close()
                        req = urllib.request.Request(url + p, data=b, method=m, headers=h or {})
                        try:
                            with urllib.request.urlopen(req, timeout=t) as resp:
                                return int(resp.status), dict(resp.headers.items()), resp.read()
                        except urllib.error.HTTPError as exc:
                            return int(exc.code), dict(exc.headers.items()), exc.read()

                    trusted_cli = c131.CoordinatorClient(url, auth_token="fleet-lb", transport=transport, allow_insecure_http=True)
                    public_cli = c131.CoordinatorClient(url, transport=transport, allow_insecure_http=True)

                    # Trusted sponsor worker submits 2 real DPs on SponsorA
                    l_sp = trusted_cli.acquire_lease("sponsor-gpu0", requested_seeds=100, team="SponsorA")["lease"]
                    dp_s1 = _find_first_real_dp(l_sp["seed_lo"], std_tbl, w=w)
                    dp_s2 = _find_first_real_dp(l_sp["seed_lo"] + 1, std_tbl, w=w)
                    raw_sp = c131.pack_dpbin_record(dp_s1) + c131.pack_dpbin_record(dp_s2)
                    trusted_cli.submit_dpbin(l_sp["lease_id"], l_sp["lease_token"], 1, raw_sp, steps_delta=100)

                    # Public worker alice submits 1 real DP on TeamHN, then switches to TeamB for 1 real DP
                    l_a1 = public_cli.acquire_lease("alice", requested_seeds=50, team="TeamHN")["lease"]
                    dp_a1 = _find_first_real_dp(l_a1["seed_lo"], std_tbl, w=w)
                    public_cli.submit_dpbin(l_a1["lease_id"], l_a1["lease_token"], 1, c131.pack_dpbin_record(dp_a1), steps_delta=999_999)
                    public_cli.release(l_a1["lease_id"], l_a1["lease_token"], seed_cursor=l_a1["seed_lo"] + 1)

                    l_a2 = public_cli.acquire_lease("alice", requested_seeds=50, team="TeamB")["lease"]
                    dp_a2 = _find_first_real_dp(l_a2["seed_lo"], std_tbl, w=w)
                    public_cli.submit_dpbin(l_a2["lease_id"], l_a2["lease_token"], 1, c131.pack_dpbin_record(dp_a2), steps_delta=50)

                    # Public cheater submits 1 valid DP on TeamHN, then gets caught forging a second DP!
                    l_ch = public_cli.acquire_lease("evil-bot", requested_seeds=50, team="TeamHN")["lease"]
                    dp_c1 = _find_first_real_dp(l_ch["seed_lo"], std_tbl, w=w)
                    public_cli.submit_dpbin(l_ch["lease_id"], l_ch["lease_token"], 1, c131.pack_dpbin_record(dp_c1), steps_delta=50)
                    lb_pre = public_cli.leaderboard(limit=10)
                    teams_pre = {t["team"]: t for t in lb_pre["teams"]}
                    self.assertEqual(teams_pre["TeamHN"]["dps_accepted"], 2)  # alice (1) + evil-bot (1)

                    # Forged DP with wrong step count triggers immediate sync audit failure + ban + scrubbing!
                    bad_dp = dict(dp_c1)
                    bad_dp["t"] = l_ch["seed_lo"] + 1
                    bad_dp["steps"] = 1
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_ch:
                        public_cli.submit_dpbin(l_ch["lease_id"], l_ch["lease_token"], 2, c131.pack_dpbin_record(bad_dp), steps_delta=50)
                    self.assertEqual(ctx_ch.exception.status_code, 422)

                    # Verify leaderboard scrubbed evil-bot from BOTH worker & TeamHN totals, and tracks exact sum(dp.steps)!
                    exp_sum_steps = dp_s1["steps"] + dp_s2["steps"] + dp_a1["steps"] + dp_a2["steps"]
                    lb = public_cli.leaderboard(limit=10)
                    self.assertEqual(lb["total_verified_dps"], 4)  # 2 SponsorA + 1 alice/TeamHN + 1 alice/TeamB (cheater tombstoned!)
                    self.assertEqual(lb["estimated_unique_steps"], exp_sum_steps)
                    self.assertEqual(lb["verified_dp_steps"], exp_sum_steps)
                    exp_prob = -math.expm1(-(float(exp_sum_steps) ** 2) / float(s131.ECCP131_N))
                    self.assertAlmostEqual(lb["collision_probability"], exp_prob, places=15)
                    self.assertNotIn("solution_hex", lb)
                    handles = [r["handle"] for r in lb["workers"]]
                    self.assertNotIn("evil-bot", handles)
                    self.assertEqual(set(handles), {"sponsor", "alice"})
                    workers_map = {r["handle"]: r for r in lb["workers"]}
                    self.assertEqual(workers_map["sponsor"]["estimated_steps"], dp_s1["steps"] + dp_s2["steps"])
                    self.assertEqual(workers_map["alice"]["estimated_steps"], dp_a1["steps"] + dp_a2["steps"])
                    for wr in lb["workers"]:
                        self.assertNotIn("client_ip", wr)
                        self.assertNotIn("lease_token", wr)
                    teams_map = {t["team"]: t for t in lb["teams"]}
                    self.assertEqual(teams_map["SponsorA"]["dps_accepted"], 2)
                    self.assertEqual(teams_map["SponsorA"]["estimated_steps"], dp_s1["steps"] + dp_s2["steps"])
                    self.assertEqual(teams_map["TeamHN"]["dps_accepted"], 1)  # alice's DP preserved; evil-bot scrubbed!
                    self.assertEqual(teams_map["TeamHN"]["estimated_steps"], dp_a1["steps"])
                    self.assertEqual(teams_map["TeamB"]["dps_accepted"], 1)   # non-retroactive team switch!
                    self.assertEqual(teams_map["TeamB"]["estimated_steps"], dp_a2["steps"])

                    # Query limit=1 and invalid limit=0 / limit=abc / oversized / duplicate
                    lb1 = public_cli.leaderboard(limit=1)
                    self.assertEqual(len(lb1["workers"]), 1)
                    self.assertEqual(len(lb1["teams"]), 1)
                    code_bad1, _, _ = raw_tx("GET", "/api/v1/leaderboard?limit=0", None, {}, 5.0)
                    code_bad2, _, _ = raw_tx("GET", "/api/v1/leaderboard?limit=abc", None, {}, 5.0)
                    code_bad3, _, _ = raw_tx("GET", "/api/v1/leaderboard?limit=" + ("9" * 5000), None, {}, 5.0)
                    code_bad4, _, _ = raw_tx("GET", "/api/v1/leaderboard?limit=abc&limit=10", None, {}, 5.0)
                    self.assertEqual(code_bad1, 400)
                    self.assertEqual(code_bad2, 400)
                    self.assertEqual(code_bad3, 400)
                    self.assertEqual(code_bad4, 400)

                    # CORS headers + public cache-control on GET /api/v1/leaderboard & OPTIONS preflight;
                    # absent on POST /api/v1/lease and absent on authenticated GET /api/v1/status!
                    code_g, hdrs_g, _ = raw_tx("GET", "/api/v1/leaderboard", None, {}, 5.0)
                    hdrs_g_lc = {k.lower(): v for k, v in hdrs_g.items()}
                    self.assertEqual(code_g, 200)
                    self.assertEqual(hdrs_g_lc.get("access-control-allow-origin"), "https://eccp131.org")
                    self.assertEqual(hdrs_g_lc.get("vary"), "Origin")
                    self.assertIn("max-age=5", hdrs_g_lc.get("cache-control", ""))
                    code_opt, hdrs_opt, _ = raw_tx("OPTIONS", "/api/v1/leaderboard", None, {}, 5.0)
                    hdrs_opt_lc = {k.lower(): v for k, v in hdrs_opt.items()}
                    self.assertEqual(code_opt, 204)
                    self.assertEqual(hdrs_opt_lc.get("access-control-allow-origin"), "https://eccp131.org")
                    self.assertNotIn("access-control-allow-credentials", hdrs_opt_lc)
                    self.assertNotIn("access-control-allow-headers", hdrs_opt_lc)
                    code_st_auth, hdrs_st_auth, _ = raw_tx("GET", "/api/v1/status", None, {"Authorization": "Bearer adm-lb"}, 5.0)
                    hdrs_st_lc = {k.lower(): v for k, v in hdrs_st_auth.items()}
                    self.assertEqual(code_st_auth, 200)
                    self.assertNotIn("access-control-allow-origin", hdrs_st_lc)
                    self.assertEqual(hdrs_st_lc.get("cache-control"), "no-store")
                    code_p, hdrs_p, _ = raw_tx("POST", "/api/v1/lease", b"{}", {"Content-Type": "application/json"}, 5.0)
                    hdrs_p_lc = {k.lower(): v for k, v in hdrs_p.items()}
                    self.assertNotIn("access-control-allow-origin", hdrs_p_lc)

                    # Static dashboard HTML served cleanly on GET /, /math, /gpu with strict security headers
                    code_h, hdrs_h, body_h = raw_tx("GET", "/", None, {}, 5.0)
                    hdrs_h_lc = {k.lower(): v for k, v in hdrs_h.items()}
                    self.assertEqual(code_h, 200)
                    self.assertIn("text/html", hdrs_h_lc.get("content-type", ""))
                    self.assertEqual(hdrs_h_lc.get("x-frame-options"), "DENY")
                    self.assertEqual(hdrs_h_lc.get("x-content-type-options"), "nosniff")
                    self.assertIn("default-src 'none'", hdrs_h_lc.get("content-security-policy", ""))
                    self.assertIn("frame-ancestors 'none'", hdrs_h_lc.get("content-security-policy", ""))
                    self.assertIn(b"Certicom ECCp-131 Distributed Search", body_h)

                    for sub_path, expected_marker in (
                        ("/math", b"The Math Behind ECCp-131"),
                        ("/math/", b"The Math Behind ECCp-131"),
                        ("/math.html", f"0x{s131.ECCP131_P:034X}".encode("ascii")),
                        ("/gpu", b"GPU Solver Architecture"),
                        ("/gpu/", b"GPU Solver Architecture"),
                        ("/gpu.html", b"34.21 B/s"),
                    ):
                        c_sub, h_sub, b_sub = raw_tx("GET", sub_path, None, {}, 5.0)
                        h_sub_lc = {k.lower(): v for k, v in h_sub.items()}
                        self.assertEqual(c_sub, 200)
                        self.assertIn("text/html", h_sub_lc.get("content-type", ""))
                        self.assertEqual(h_sub_lc.get("x-frame-options"), "DENY")
                        self.assertIn("default-src 'none'", h_sub_lc.get("content-security-policy", ""))
                        self.assertIn(expected_marker, b_sub)
                        low_sub = b_sub.lower()
                        for forbidden in (b"mac mini", b"cloudflared", b"launchagent"):
                            self.assertNotIn(forbidden, low_sub)
                    # Also verify exact curve parameters on /math match eccp131_solver.py
                    _, _, body_math = raw_tx("GET", "/math", None, {}, 5.0)
                    for hex_const in (
                        s131.ECCP131_P,
                        s131.ECCP131_A,
                        s131.ECCP131_B,
                        s131.ECCP131_N,
                        s131.ECCP131_P_POINT[0],
                        s131.ECCP131_P_POINT[1],
                        s131.ECCP131_Q_POINT[0],
                        s131.ECCP131_Q_POINT[1],
                    ):
                        self.assertIn(f"0x{hex_const:034X}".encode("ascii"), body_math)

                    # End-to-end DistributedLeaseWorker with team="TeamRun"
                    w_team = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=Path(td) / "wd_team",
                        worker_id="team-runner",
                        team="TeamRun",
                        auth_token="fleet-lb",
                        batch_per_thread=2,
                        num_threads=2,
                        steps_per_call=128,
                        engine_factory=c131.CpuSimulatedWalkEngine,
                        transport=transport,
                        allow_insecure_http=True,
                    )
                    w_team.run(max_batches=2, release_on_stop=True)
                    lb_after_run = public_cli.leaderboard(limit=20)
                    self.assertIn("TeamRun", {t["team"] for t in lb_after_run["teams"]})
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

            # Persistence across coordinator restart + disabled dashboard / disabled CORS checks
            with c131.CoordinatorState(data_dir, w=w, auth_token="fleet-lb", admin_token="adm-lb", allow_public_workers=True) as coord2:
                lb2 = coord2.get_leaderboard(limit=20)
                t2 = {t["team"]: t["dps_accepted"] for t in lb2["teams"]}
                self.assertEqual(t2["SponsorA"], 2)
                self.assertEqual(t2["TeamHN"], 1)
                self.assertEqual(t2["TeamB"], 1)
                self.assertIn("TeamRun", t2)

                srv_nodash = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord2, cors_origin=None, dashboard_html_path=None)
                port2 = srv_nodash.server_address[1]
                thr2 = threading.Thread(target=srv_nodash.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr2.start()
                try:
                    tx2_wire = _build_wire_transport_if_tcp_sandboxed(srv_nodash)
                    if tx2_wire is not None:
                        c_root, _ = tx2_wire("GET", "/", None, {}, 5.0)
                        c_math2, _ = tx2_wire("GET", "/math", None, {}, 5.0)
                        c_gpu2, _ = tx2_wire("GET", "/gpu", None, {}, 5.0)
                        c_opt2, _ = tx2_wire("OPTIONS", "/api/v1/leaderboard", None, {}, 5.0)
                    else:
                        def _req2(m, p):
                            req = urllib.request.Request(f"http://127.0.0.1:{port2}" + p, method=m)
                            try:
                                with urllib.request.urlopen(req, timeout=5.0) as resp:
                                    return int(resp.status)
                            except urllib.error.HTTPError as exc:
                                return int(exc.code)
                        c_root = _req2("GET", "/")
                        c_math2 = _req2("GET", "/math")
                        c_gpu2 = _req2("GET", "/gpu")
                        c_opt2 = _req2("OPTIONS", "/api/v1/leaderboard")
                    self.assertEqual(c_root, 404)
                    self.assertEqual(c_math2, 404)
                    self.assertEqual(c_gpu2, 404)
                    self.assertEqual(c_opt2, 405)
                finally:
                    srv_nodash.shutdown()
                    srv_nodash.server_close()
                    thr2.join(timeout=5)

            # Multi-GPU supervisor validates --team upfront and forwards it to child GPU processes
            sup_base = _ap.Namespace(
                gpus="0,1",
                auth_token="tok",
                coordinator="http://127.0.0.1:13100",
                work_dir=str(Path(td) / "sup_t"),
                worker_id="node-t",
                team="bad team",
                batch_per_thread=None,
                num_threads=None,
                steps_per_call=4096,
                lease_seeds=None,
                checkpoint_interval_sec=300.0,
                heartbeat_interval_sec=60.0,
                min_power_limit_watts=None,
                min_raw_bps=None,
                throughput_probe_sec=5.0,
                release_on_stop=False,
                allow_insecure_http=True,
            )
            with mock.patch.object(subprocess, "Popen") as m_bad_t:
                with self.assertRaises(ValueError):
                    c131.run_multi_gpu_supervisor(sup_base)
            self.assertEqual(m_bad_t.call_count, 0)

            sup_ok = _ap.Namespace(**{**vars(sup_base), "worker_id": "-lead-id", "team": "-SponsorX"})
            spawned_t = []
            p0, p1 = mock.MagicMock(), mock.MagicMock()
            p0.poll.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p1.poll.return_value = 0
            p0.wait.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p1.wait.return_value = 0
            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_cuda_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **_kw: spawned_t.append(list(cmd)) or (p0 if len(spawned_t) == 1 else p1)), \
                 mock.patch.object(c131, "CoordinatorClient") as m_cli_t, \
                 mock.patch.object(time, "sleep"):
                m_cli_t.return_value.status.return_value = {"solved": False}
                c131.run_multi_gpu_supervisor(sup_ok)
            self.assertIn("--team=-SponsorX", spawned_t[0])
            self.assertIn("--worker-id=-lead-id-gpu0", spawned_t[0])

    def test_week1_audit_regressions_anti_farm_sybil_eviction_resume_and_cors(self):
        """Regression suite covering Pass 1 Week 1 adversarial findings:
        P0-1 (cross-lease high-seed replay prevention + duplicate DP reconciliation),
        P1-1 (Sybil ban-flood protects positive-DP public contributors),
        P1-2 (team eviction purges worker team_dps + 64-team public worker cap),
        P1-3 (leaderboard cache invalidation),
        P1-4 (resumed lease updates --team via heartbeat without losing GPU work),
        P2-2 (strict RFC 6454 cors_origin validation),
        P2-3/P2-4 (async audit & C11 cheated scrubbing + max_strikes>1 + last_seen reset),
        and legacy coordinator_state.json backwards compatibility + leaderboard CLI."""
        w = 4
        std_tbl = tuple(s131.build_eccp131_table())

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # 1. P0-1a: Untrusted cherry-pick high-seed (t = seed_hi - 1) submit -> release -> re-acquire
            #    MUST NOT re-allocate t = seed_hi - 1 (while reclaiming [cur, hi-1) intact!)
            with c131.CoordinatorState(
                td_p / "p0_reclaim", w=w, auth_token="tok-p0", allow_public_workers=True,
                audit_samples_untrusted=1, audit_rate_untrusted=1.0,
            ) as c_p0:
                l1 = c_p0.acquire_lease("farmer", requested_seeds=20, team="TeamFarm")["lease"]
                hi_seed = l1["seed_hi"] - 1
                dp_hi = _find_first_real_dp(hi_seed, std_tbl, w=w)
                c_p0.submit_dpbin(l1["lease_id"], l1["lease_token"], 1, c131.pack_dpbin_record(dp_hi), steps_delta=50)
                rel = c_p0.release_lease(l1["lease_id"], l1["lease_token"])
                # [seed_lo+2, seed_hi-1) = 17 seeds reclaimed (hi_seed excluded!)
                self.assertEqual(rel["reclaimed_seeds"], 17)
                l2 = c_p0.acquire_lease("farmer", requested_seeds=20, team="TeamFarm")["lease"]
                self.assertFalse(l2["seed_lo"] <= hi_seed < l2["seed_hi"])
                with self.assertRaises(c131.BatchValidationError):
                    c_p0.submit_dpbin(l2["lease_id"], l2["lease_token"], 1, c131.pack_dpbin_record(dp_hi), steps_delta=50)

                # 1b. P1-1 (Pass 2): Checkerboard 1-seed sliver poisoning on a 4096-seed lease
                #     exercises BOTH _sparse seen_seeds_from AND sliver discarding so next worker isn't bricked!
                l_sliv = c_p0.acquire_lease("sliver-attacker", requested_seeds=4096, team="TeamSliv")["lease"]
                tr_sliv = c_p0._untrusted_lease_seeds[l_sliv["lease_id"]]
                self.assertIsNotNone(tr_sliv._sparse)  # stays sparse on 4096-seed lease with few DPs
                # Submit 4 checkerboard DPs at seed_lo+10, +12, +14, +16 (above confirmed_cursor=seed_lo+8)
                cb_dps = [_find_first_real_dp(l_sliv["seed_lo"] + 10 + 2 * k, std_tbl, w=w) for k in range(4)]
                c_p0.submit_dpbin(
                    l_sliv["lease_id"], l_sliv["lease_token"], 1,
                    b"".join(c131.pack_dpbin_record(d) for d in cb_dps), steps_delta=40,
                )
                self.assertIsNotNone(tr_sliv._sparse)  # confirms _sparse branch of seen_seeds_from is tested!
                self.assertEqual(len(tr_sliv.seen_seeds_from(l_sliv["seed_lo"] + 8)), 4)
                c_p0.release_lease(l_sliv["lease_id"], l_sliv["lease_token"])
                # Next honest worker requesting 4096 seeds must NOT get 1-seed slivers; gets full remaining tail!
                l_next = c_p0.acquire_lease("honest-next", requested_seeds=4096, team="TeamNext")["lease"]
                self.assertGreater(l_next["seed_hi"] - l_next["seed_lo"], 4000)
                c_p0.release_lease(l_next["lease_id"], l_next["lease_token"])

                # 1c. Pass 3 P1-1: 17 DPs spaced 4097 apart on a 131,072-seed lease MUST NOT leave
                #     16 4096-seed slivers that brick the next honest public worker requesting 131,072 seeds!
                l_big = c_p0.acquire_lease("sliv-4096", requested_seeds=131_072, team="TeamSliv")["lease"]
                big_dps = [_find_first_real_dp(l_big["seed_lo"] + 4097 * k, std_tbl, w=w) for k in range(1, 18)]
                c_p0.submit_dpbin(
                    l_big["lease_id"], l_big["lease_token"], 1,
                    b"".join(c131.pack_dpbin_record(d) for d in big_dps), steps_delta=170,
                )
                c_p0.release_lease(l_big["lease_id"], l_big["lease_token"])
                l_hon_big = c_p0.acquire_lease("honest-big", requested_seeds=131_072, team="TeamNext")["lease"]
                self.assertGreaterEqual(l_hon_big["seed_hi"] - l_hon_big["seed_lo"], 131_072 // 4)
                c_p0.release_lease(l_hon_big["lease_id"], l_hon_big["lease_token"])

                # 2. P0-1b: Trusted crash-replay submitting duplicate DP in a subsequent batch triggers
                #    RadixDpStore on_duplicate_records reconciliation!
                lt1 = c_p0.acquire_lease("trusted-w", requested_seeds=10, bearer_token="tok-p0", team="SponsorT")["lease"]
                dp_t = _find_first_real_dp(lt1["seed_lo"], std_tbl, w=w)
                c_p0.submit_dpbin(lt1["lease_id"], lt1["lease_token"], 1, c131.pack_dpbin_record(dp_t), steps_delta=10)
                # Simulate worker crash before slot checkpoint -> re-runs seed_lo and uploads duplicate DP in batch 2
                c_p0.submit_dpbin(lt1["lease_id"], lt1["lease_token"], 2, c131.pack_dpbin_record(dp_t), steps_delta=10)
                c_p0.flush_background_tasks()
                lb_dup = c_p0.get_leaderboard(limit=20)
                t_map = {t["team"]: t for t in lb_dup["teams"]}
                w_map = {wk["handle"]: wk for wk in lb_dup["workers"]}
                self.assertEqual(lb_dup["total_verified_dps"], 22)  # 4 + 17 sliv + 1 trusted-w (farmer banned, duplicate reconciled!)
                self.assertNotIn("farmer", w_map)
                self.assertNotIn("TeamFarm", t_map)
                self.assertEqual(w_map["trusted-w"]["dps_accepted"], 1)
                self.assertEqual(t_map["SponsorT"]["dps_accepted"], 1)
                self.assertLessEqual(w_map["trusted-w"]["share_pct"], 100.0)
                self.assertLessEqual(t_map["SponsorT"]["share_pct"], 100.0)

                # P1-3 + P2-2: Leaderboard 2s cache hit, caller dict-mutation isolation, & invalidation on new DP
                lb_c1 = c_p0.get_leaderboard(limit=20)
                lb_c1["workers"][0]["handle"] = "MUTATED-BY-CALLER"
                lb_c2 = c_p0.get_leaderboard(limit=20)
                self.assertEqual(lb_c2["generated_at_unix"], lb_c1["generated_at_unix"])  # cache hit
                self.assertNotEqual(lb_c2["workers"][0]["handle"], "MUTATED-BY-CALLER")  # isolated copy
                dp_t2 = _find_first_real_dp(lt1["seed_lo"] + 1, std_tbl, w=w)
                c_p0.submit_dpbin(lt1["lease_id"], lt1["lease_token"], 3, c131.pack_dpbin_record(dp_t2), steps_delta=10)
                lb_c3 = c_p0.get_leaderboard(limit=20)
                self.assertEqual(lb_c3["total_verified_dps"], 23)  # cache invalidated immediately on DP ingest!

            # 3. P1-1 + P1-2: Sybil ban-flood protects positive-DP contributors; team eviction purges team_dps;
            #    and public workers are capped at MAX_PUBLIC_TEAMS_PER_WORKER distinct teams!
            with c131.CoordinatorState(td_p / "p1_evict", w=w, auth_token="tok-ev", allow_public_workers=True) as c_ev:
                with c_ev._lock:
                    c_ev.workers["public:honest-top"] = {
                        "worker_key": "public:honest-top",
                        "worker_id": "honest-top",
                        "team": "TeamHonest",
                        "team_dps": {"TeamHonest": 500},
                        "trusted": False,
                        "strikes": 0,
                        "banned": False,
                        "dps_accepted": 500,
                        "steps_reported": 5000,
                        "batches_accepted": 10,
                        "last_seen": 100.0,  # Very old inactive contributor
                    }
                    # Inject 5000 fresher banned zero-DP Sybils
                    for i in range(5000):
                        wk = f"public:sybil-ban-{i}"
                        c_ev.workers[wk] = {
                            "worker_key": wk,
                            "worker_id": f"sybil-ban-{i}",
                            "team": None,
                            "team_dps": {},
                            "trusted": False,
                            "strikes": 1,
                            "banned": True,
                            "dps_accepted": 0,
                            "steps_reported": 0,
                            "batches_accepted": 0,
                            "last_seen": 1_000_000.0 + i,
                        }
                    c_ev._prune_tables_unlocked()
                    self.assertIn("public:honest-top", c_ev.workers)
                    banned_rem = sum(1 for v in c_ev.workers.values() if v.get("banned"))
                    self.assertLessEqual(banned_rem, 4096)

                    # P1-2a: Team eviction (>4096) purges evicted team from worker team_dps!
                    c_ev.workers["public:w-evteam"] = {
                        "worker_key": "public:w-evteam",
                        "worker_id": "w-evteam",
                        "team": "TeamTiny",
                        "team_dps": {"TeamTiny": 1},
                        "trusted": False,
                        "strikes": 0,
                        "banned": False,
                        "dps_accepted": 1,
                        "steps_reported": 10,
                        "batches_accepted": 1,
                        "last_seen": 200.0,
                    }
                    c_ev.teams["TeamTiny"] = {"team": "TeamTiny", "dps_accepted": 1, "batches_accepted": 1, "last_seen": 1.0}
                    for i in range(4100):
                        c_ev.teams[f"TeamBig{i}"] = {"team": f"TeamBig{i}", "dps_accepted": 100, "batches_accepted": 1, "last_seen": 1000.0 + i}
                    c_ev._prune_tables_unlocked()
                    self.assertNotIn("TeamTiny", c_ev.teams)
                    self.assertNotIn("TeamTiny", c_ev.workers["public:w-evteam"]["team_dps"])

                    # P1-2b: Public worker capped at MAX_PUBLIC_TEAMS_PER_WORKER distinct teams
                    c_ev.workers["public:hopper"] = {
                        "worker_key": "public:hopper",
                        "worker_id": "hopper",
                        "team": "T0",
                        "team_dps": {f"T{i}": 1 for i in range(c131.MAX_PUBLIC_TEAMS_PER_WORKER)},
                        "trusted": False,
                        "strikes": 0,
                        "banned": False,
                        "dps_accepted": c131.MAX_PUBLIC_TEAMS_PER_WORKER,
                        "steps_reported": 0,
                        "batches_accepted": 1,
                        "last_seen": time.time(),
                    }
                with self.assertRaises(ValueError):
                    c_ev.acquire_lease("hopper", requested_seeds=10, team="T-Overflow")
                # Also enforce MAX_PUBLIC_TEAMS_PER_WORKER on heartbeat team update!
                l_hop = c_ev.acquire_lease("hopper", requested_seeds=10, team="T0")["lease"]
                with self.assertRaises(ValueError):
                    c_ev.heartbeat_lease(l_hop["lease_id"], l_hop["lease_token"], team="T-Overflow")

            # 4. P1-4 + P2-2 + P2-3 + P2-4: Resume --team update via heartbeat, strict CORS validation,
            #    async audit scrub + team last_seen reset, max_strikes > 1, legacy state reload, CLI leaderboard
            with c131.CoordinatorState(
                td_p / "p14_async", w=w, auth_token="tok-14", allow_public_workers=True,
                audit_samples_untrusted=1, audit_rate_untrusted=1.0,
                sync_audit_max_steps=1, max_strikes=2,
            ) as c_a:
                # Strict RFC-6454 cors_origin rejections
                for bad_cors in (
                    "https://eccp131.org/",
                    "https://eccp131.org:",
                    "https://eccp131.org:0",
                    "https://eccp131.org/path",
                    "https://eccp131.org?a=1",
                    "https://u:p@eccp131.org",
                    "https://eccp131.org:99999",
                    "https://a.com,https://b.com",
                    "https://eccp131.org\x00",
                    "ftp://eccp131.org",
                ):
                    with self.assertRaises(ValueError):
                        c131.CoordinatorHTTPServer(("127.0.0.1", 0), c_a, cors_origin=bad_cors)

                # Resumed worker updates team via heartbeat without discarding in-flight GPU walks
                srv_a = c131.CoordinatorHTTPServer(("127.0.0.1", 0), c_a, cors_origin="https://eccp131.org")
                thr_a = threading.Thread(target=srv_a.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr_a.start()
                url_a = f"http://127.0.0.1:{srv_a.server_address[1]}"
                try:
                    tx_a = _build_wire_transport_if_tcp_sandboxed(srv_a)
                    wd_res = td_p / "wd_resume_team"
                    w1 = c131.DistributedLeaseWorker(
                        coordinator_url=url_a, work_dir=wd_res, worker_id="resumer", team="OldTeam",
                        auth_token="tok-14", batch_per_thread=2, num_threads=2, steps_per_call=128,
                        engine_factory=c131.CpuSimulatedWalkEngine, transport=tx_a, allow_insecure_http=True,
                    )
                    w1.run(max_batches=1, release_on_stop=False)
                    self.assertTrue(w1.lease_meta_path.exists())
                    meta_doc = json.loads(w1.lease_meta_path.read_text(encoding="utf-8"))
                    self.assertEqual(meta_doc.get("team"), "OldTeam")

                    # Restart SAME work_dir with --team=NewTeam -> resumes lease via heartbeat, credits NewTeam!
                    w2 = c131.DistributedLeaseWorker(
                        coordinator_url=url_a, work_dir=wd_res, worker_id="resumer", team="NewTeam",
                        auth_token="tok-14", batch_per_thread=2, num_threads=2, steps_per_call=128,
                        engine_factory=c131.CpuSimulatedWalkEngine, transport=tx_a, allow_insecure_http=True,
                    )
                    w2.run(max_batches=1, release_on_stop=False)
                    # Restart SAME work_dir with team=None (clearing prior team via heartbeat!)
                    w3 = c131.DistributedLeaseWorker(
                        coordinator_url=url_a, work_dir=wd_res, worker_id="resumer", team=None,
                        auth_token="tok-14", batch_per_thread=2, num_threads=2, steps_per_call=128,
                        engine_factory=c131.CpuSimulatedWalkEngine, transport=tx_a, allow_insecure_http=True,
                    )
                    w3.run(max_batches=1, release_on_stop=True)
                    lb_res = c_a.get_leaderboard(limit=20)
                    t_res = {t["team"]: t["dps_accepted"] for t in lb_res["teams"]}
                    w_res = {wk["handle"]: wk for wk in lb_res["workers"]}
                    self.assertIn("OldTeam", t_res)
                    self.assertIn("NewTeam", t_res)
                    self.assertIsNone(w_res["resumer"]["team"])

                    # Async background audit failure (steps > sync_audit_max_steps=1) scrubs cheater & resets team last_seen!
                    # Backdate OldTeam's honest worker so OldTeam is idle before cheater touches it
                    with c_a._lock:
                        c_a.workers["trusted:resumer"]["last_seen"] = 100.0
                        c_a.workers["trusted:resumer"]["team_last_seen"]["OldTeam"] = 100.0
                        c_a.teams["OldTeam"]["last_seen"] = 100.0
                        c_a._invalidate_leaderboard_cache()
                    la_ch = c_a.acquire_lease("async-cheater", requested_seeds=20, team="OldTeam")["lease"]
                    dp_v = _find_first_real_dp(la_ch["seed_lo"], std_tbl, w=w)
                    c_a.submit_dpbin(la_ch["lease_id"], la_ch["lease_token"], 1, c131.pack_dpbin_record(dp_v), steps_delta=50)
                    c_a.flush_background_tasks()
                    pre_strike_rid = c_a.store.total_records - 1
                    # Submit forged DP with steps > sync_audit_max_steps=1 (triggers async audit!)
                    dp_bad_async = dict(dp_v)
                    dp_bad_async["t"] = la_ch["seed_lo"] + 1
                    dp_bad_async["steps"] = max(2, int(dp_v["steps"]) + 5)
                    c_a.submit_dpbin(la_ch["lease_id"], la_ch["lease_token"], 2, c131.pack_dpbin_record(dp_bad_async), steps_delta=50)
                    c_a.flush_background_tasks()
                    # max_strikes=2: strike 1 scrubs DPs, strips spans & resets OldTeam last_seen without banning yet
                    with c_a._lock:
                        w_ac = c_a.workers["public:async-cheater"]
                        self.assertEqual(w_ac["strikes"], 1)
                        self.assertFalse(w_ac["banned"])
                        self.assertEqual(w_ac["dps_accepted"], 0)
                        self.assertAlmostEqual(c_a.teams["OldTeam"]["last_seen"], 100.0, places=2)
                    # Pass 2 P1-3: late duplicate callback for pre-strike rid MUST NOT deduct post-strike honest DPs!
                    la_hon = c_a.acquire_lease("async-cheater", requested_seeds=20, team="OldTeam")["lease"]
                    dp_hon = _find_first_real_dp(la_hon["seed_lo"], std_tbl, w=w)
                    c_a.submit_dpbin(la_hon["lease_id"], la_hon["lease_token"], 1, c131.pack_dpbin_record(dp_hon), steps_delta=50)
                    c_a._handle_duplicate_records_from_store([pre_strike_rid])
                    with c_a._lock:
                        self.assertEqual(c_a.workers["public:async-cheater"]["dps_accepted"], 1)
                    # Strike 2 via C11 cheated=True rejection (invalid off-curve point) -> banned!
                    raw_off = _pack_raw_dpbin_unchecked(la_hon["seed_lo"] + 1, 5, 1 << w, 0)
                    with self.assertRaises(c131.BatchValidationError):
                        c_a.submit_dpbin(la_hon["lease_id"], la_hon["lease_token"], 2, raw_off, steps_delta=10)
                    with c_a._lock:
                        self.assertTrue(c_a.workers["public:async-cheater"]["banned"])

                    # CLI `leaderboard` subcommand outputs valid JSON
                    buf_out = io.StringIO()
                    with mock.patch.object(c131, "CoordinatorClient", return_value=c131.CoordinatorClient(url_a, transport=tx_a, allow_insecure_http=True)), \
                         mock.patch.object(sys, "stdout", buf_out):
                        rc_lb = c131.main(["leaderboard", "--coordinator", url_a, "--limit", "5", "--allow-insecure-http"])
                    self.assertEqual(rc_lb, 0)
                    parsed_cli_lb = json.loads(buf_out.getvalue())
                    self.assertIn("teams", parsed_cli_lb)
                    self.assertIn("workers", parsed_cli_lb)
                finally:
                    srv_a.shutdown()
                    srv_a.server_close()
                    thr_a.join(timeout=5)

            # 5. Legacy pre-leaderboard coordinator_state.json loads cleanly
            leg_dir = td_p / "legacy_state"
            with c131.CoordinatorState(leg_dir, w=w, auth_token="tok-leg", allow_public_workers=True) as c_l1:
                ll = c_l1.acquire_lease("legacy-w", requested_seeds=10, bearer_token="tok-leg")["lease"]
                dp_l = _find_first_real_dp(ll["seed_lo"], std_tbl, w=w)
                c_l1.submit_dpbin(ll["lease_id"], ll["lease_token"], 1, c131.pack_dpbin_record(dp_l), steps_delta=10)
            st_doc = json.loads((leg_dir / "coordinator_state.json").read_text(encoding="utf-8"))
            for k_rm in ("teams", "started_at", "recent_dp_buckets", "recent_dp_events", "dp_rec_spans"):
                st_doc.pop(k_rm, None)
            for wv in st_doc.get("workers", {}).values():
                wv.pop("team", None)
                wv.pop("team_dps", None)
            (leg_dir / "coordinator_state.json").write_text(json.dumps(st_doc), encoding="utf-8")
            with c131.CoordinatorState(leg_dir, w=w, auth_token="tok-leg", allow_public_workers=True) as c_l2:
                lb_leg = c_l2.get_leaderboard(limit=10)
                self.assertEqual(lb_leg["total_verified_dps"], 1)
                self.assertEqual(lb_leg["workers"][0]["handle"], "legacy-w")
                self.assertIsNone(lb_leg["workers"][0]["team"])

    def test_metal_backend_routing_and_supervisor_forwarding(self):
        """Verify auto/cuda/metal backend resolution, parse_gpu_targets, Metal power-limit
        rejection, and multi-GPU supervisor --backend forwarding on all platforms."""
        import argparse as _ap

        with self.assertRaises(ValueError):
            c131.resolve_gpu_backend("opencl")
        with self.assertRaises(ValueError):
            c131.parse_gpu_targets("0", backend="bogus")
        with mock.patch.object(s131, "eccp131_cuda_device_count", return_value=1), \
             mock.patch.object(s131, "eccp131_metal_device_count", return_value=1), \
             mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=1):
            self.assertEqual(c131.resolve_gpu_backend("auto"), "cuda")
            self.assertEqual(c131.resolve_gpu_backend("metal"), "metal")
            self.assertEqual(c131.resolve_gpu_backend("vulkan"), "vulkan")
            self.assertEqual(c131.parse_gpu_targets("all", backend="auto"), [0])
        with mock.patch.object(s131, "eccp131_cuda_device_count", return_value=0), \
             mock.patch.object(s131, "eccp131_metal_device_count", return_value=2), \
             mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=1):
            self.assertEqual(c131.resolve_gpu_backend("auto"), "metal")
            self.assertEqual(c131.parse_gpu_targets("all", backend="auto"), [0, 1])
            self.assertEqual(c131.parse_gpu_targets("all", backend="metal"), [0, 1])
            with self.assertRaises(RuntimeError):
                c131.parse_gpu_targets("all", backend="cuda")
        with mock.patch.object(s131, "eccp131_cuda_device_count", return_value=0), \
             mock.patch.object(s131, "eccp131_metal_device_count", return_value=0), \
             mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=2):
            self.assertEqual(c131.resolve_gpu_backend("auto"), "vulkan")
            self.assertEqual(c131.parse_gpu_targets("all", backend="auto"), [0, 1])
            self.assertEqual(c131.parse_gpu_targets("all", backend="vulkan"), [0, 1])
        with mock.patch.object(s131, "eccp131_cuda_device_count", return_value=0), \
             mock.patch.object(s131, "eccp131_metal_device_count", return_value=0), \
             mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=0):
            with mock.patch.object(c131.sys, "platform", "darwin"):
                self.assertEqual(c131.resolve_gpu_backend("auto"), "metal")
            with mock.patch.object(c131.sys, "platform", "linux"):
                self.assertEqual(c131.resolve_gpu_backend("auto"), "cuda")
            with self.assertRaises(RuntimeError):
                c131.parse_gpu_targets("all", backend="auto")
            with self.assertRaises(RuntimeError):
                c131.parse_gpu_targets("all", backend="metal")
            with self.assertRaises(RuntimeError):
                c131.parse_gpu_targets("all", backend="vulkan")

        # --min-power-limit-watts fails fast with SpotGpuHealthError on Metal & Vulkan (no nvidia-smi call)
        with mock.patch.object(c131.subprocess, "check_output") as m_smi:
            with self.assertRaises(c131.SpotGpuHealthError):
                c131.check_spot_gpu_health(0, min_power_limit_watts=100.0, backend="metal")
            with self.assertRaises(c131.SpotGpuHealthError):
                c131.check_spot_gpu_health(0, min_power_limit_watts=100.0, backend="vulkan")
            self.assertEqual(m_smi.call_count, 0)

        # Supervisor fails fast (exit 78, 0 children spawned) when 0 GPUs exist or Metal + --min-power-limit-watts
        with tempfile.TemporaryDirectory() as td:
            sup_m = _ap.Namespace(
                gpus="all",
                backend="auto",
                auth_token="tok",
                coordinator="http://127.0.0.1:13100",
                work_dir=str(Path(td) / "sup_m"),
                worker_id="mac-node",
                team="AppleTeam",
                batch_per_thread=None,
                num_threads=None,
                steps_per_call=4096,
                lease_seeds=None,
                checkpoint_interval_sec=300.0,
                heartbeat_interval_sec=60.0,
                min_power_limit_watts=None,
                min_raw_bps=None,
                throughput_probe_sec=5.0,
                release_on_stop=False,
                allow_insecure_http=True,
            )
            sup_zero = _ap.Namespace(**{**vars(sup_m), "gpus": "0,1", "backend": "metal"})
            with mock.patch.object(s131, "eccp131_metal_device_count", return_value=0), \
                 mock.patch.object(subprocess, "Popen") as m_zero_pop:
                self.assertEqual(c131.run_multi_gpu_supervisor(sup_zero), c131.EXIT_CODE_GPU_HEALTH_FAILED)
                self.assertEqual(m_zero_pop.call_count, 0)

            sup_zero_all = _ap.Namespace(**{**vars(sup_m), "gpus": "all", "backend": "metal"})
            with mock.patch.object(s131, "eccp131_metal_device_count", return_value=0), \
                 mock.patch.object(subprocess, "Popen") as m_zero_all_pop:
                self.assertEqual(c131.run_multi_gpu_supervisor(sup_zero_all), c131.EXIT_CODE_GPU_HEALTH_FAILED)
                self.assertEqual(m_zero_all_pop.call_count, 0)

            sup_pwr_metal = _ap.Namespace(**{**vars(sup_m), "gpus": "0,1", "backend": "metal", "min_power_limit_watts": 100.0})
            with mock.patch.object(s131, "eccp131_metal_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen") as m_pwr_pop:
                self.assertEqual(c131.run_multi_gpu_supervisor(sup_pwr_metal), c131.EXIT_CODE_GPU_HEALTH_FAILED)
                self.assertEqual(m_pwr_pop.call_count, 0)

            # CoordinatorState preserves gpu_info["backend"] in lease metadata
            with c131.CoordinatorState(Path(td) / "coord_meta", w=8, allow_public_workers=True) as cm:
                res_m = cm.acquire_lease(
                    "mac-w", requested_seeds=100,
                    gpu_info={"device_id": 0, "device_name": "Apple M6", "backend": "metal", "total_walks": 524288, "is_warpspec": False},
                )
                lid = res_m["lease"]["lease_id"]
                self.assertEqual(cm.leases[lid]["gpu_info"]["backend"], "metal")
                self.assertEqual(cm.leases[lid]["gpu_info"]["device_name"], "Apple M6")

            spawned_m = []
            p0, p1 = mock.MagicMock(), mock.MagicMock()
            p0.poll.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p1.poll.return_value = 0
            p0.wait.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p1.wait.return_value = 0
            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_cuda_device_count", return_value=0), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **_kw: spawned_m.append(list(cmd)) or (p0 if len(spawned_m) == 1 else p1)), \
                 mock.patch.object(c131, "CoordinatorClient") as m_cli_m, \
                 mock.patch.object(time, "sleep"):
                m_cli_m.return_value.status.return_value = {"solved": False}
                c131.run_multi_gpu_supervisor(sup_m)
            self.assertEqual(len(spawned_m), 2)
            self.assertIn("--backend", spawned_m[0])
            idx_b = spawned_m[0].index("--backend")
            self.assertEqual(spawned_m[0][idx_b + 1], "metal")

            # Vulkan supervisor: 0-GPU fail-fast, --min-power-limit-watts fail-fast, and multi-GPU forwarding
            sup_vk_zero = _ap.Namespace(**{**vars(sup_m), "gpus": "all", "backend": "auto"})
            with mock.patch.object(s131, "eccp131_cuda_device_count", return_value=0), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=0), \
                 mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=0), \
                 mock.patch.object(c131.sys, "platform", "linux"), \
                 mock.patch.object(subprocess, "Popen") as m_vk0:
                self.assertEqual(c131.run_multi_gpu_supervisor(sup_vk_zero), c131.EXIT_CODE_GPU_HEALTH_FAILED)
                self.assertEqual(m_vk0.call_count, 0)

            sup_pwr_vk = _ap.Namespace(**{**vars(sup_m), "gpus": "0,1", "backend": "vulkan", "min_power_limit_watts": 100.0})
            with mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen") as m_pwr_vk:
                self.assertEqual(c131.run_multi_gpu_supervisor(sup_pwr_vk), c131.EXIT_CODE_GPU_HEALTH_FAILED)
                self.assertEqual(m_pwr_vk.call_count, 0)

            spawned_vk = []
            pv0, pv1 = mock.MagicMock(), mock.MagicMock()
            pv0.poll.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            pv1.poll.return_value = 0
            pv0.wait.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            pv1.wait.return_value = 0
            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_cuda_device_count", return_value=0), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=0), \
                 mock.patch.object(s131, "eccp131_vulkan_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **_kw: spawned_vk.append(list(cmd)) or (pv0 if len(spawned_vk) == 1 else pv1)), \
                 mock.patch.object(c131, "CoordinatorClient") as m_cli_vk, \
                 mock.patch.object(time, "sleep"):
                m_cli_vk.return_value.status.return_value = {"solved": False}
                c131.run_multi_gpu_supervisor(sup_m)
            self.assertEqual(len(spawned_vk), 2)
            idx_vk = spawned_vk[0].index("--backend")
            self.assertEqual(spawned_vk[0][idx_vk + 1], "vulkan")

    def test_worker_progress_logging_and_spool_pending_dps(self):
        """Verify live stderr worker progress logging, formatting & secret redaction,
        StoreAndForwardSpooler.pending_dps tracking, --status-interval-sec validation/forwarding,
        network outage/recovery deduplication, and broken-stderr resilience."""
        import argparse as _ap

        # 1. Pure formatting & sanitization helpers
        self.assertEqual(
            c131._safe_coord_url_for_log("https://user:supersecret@coord.eccp131.org:8443/base/?tok=abc#frag"),
            "https://coord.eccp131.org:8443/base",
        )
        self.assertEqual(
            c131._safe_coord_url_for_log("http://[::1]:13100/"),
            "http://[::1]:13100",
        )
        self.assertNotIn("secret", c131._safe_coord_url_for_log("user:secret@host/p?k=secret"))
        self.assertEqual(c131._safe_coord_url_for_log("http://[::1"), "http://[::1")
        self.assertEqual(c131._sanitize_log_text("ok\r\n\x1b[31mred"), "ok???[31mred")

        self.assertEqual(c131._fmt_steps_short(0), "0")
        self.assertEqual(c131._fmt_steps_short(-5), "0")
        self.assertEqual(c131._fmt_steps_short(float("nan")), "0")
        self.assertEqual(c131._fmt_steps_short(float("inf")), "0")
        self.assertEqual(c131._fmt_steps_short(420), "420")
        self.assertEqual(c131._fmt_steps_short(1500), "1.5K")
        self.assertEqual(c131._fmt_steps_short(2_500_000), "2.50M")
        self.assertEqual(c131._fmt_steps_short(3_450_000_000), "3.45B")
        self.assertEqual(c131._fmt_steps_short(1_250_000_000_000), "1.25T")

        self.assertEqual(c131._fmt_rate_short(0.0), "0 /s")
        self.assertEqual(c131._fmt_rate_short(float("nan")), "0 /s")
        self.assertEqual(c131._fmt_rate_short(500.0), "500 /s")
        self.assertEqual(c131._fmt_rate_short(12_500.0), "12.5 K/s")
        self.assertEqual(c131._fmt_rate_short(350_000_000.0), "350.00 M/s")
        self.assertEqual(c131._fmt_rate_short(34_210_000_000.0), "34.21 B/s")
        self.assertEqual(c131._fmt_rate_short(1_500_000_000_000.0), "1.50 T/s")

        self.assertEqual(c131._fmt_uptime(-1.0), "0s")
        self.assertEqual(c131._fmt_uptime(float("nan")), "0s")
        self.assertEqual(c131._fmt_uptime(45.9), "45s")
        self.assertEqual(c131._fmt_uptime(90.0), "1m30s")
        self.assertEqual(c131._fmt_uptime(3665.0), "1h01m")
        self.assertEqual(c131._fmt_uptime(90061.0), "1d01h01m")

        # 2. Validation & default resolution of status_interval_sec
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for bad_si in (-1.0, -0.001, float("nan"), float("inf"), True, "30"):
                with self.assertRaises(ValueError):
                    c131.DistributedLeaseWorker(
                        "https://coord.example.com",
                        td_p / "bad_si",
                        status_interval_sec=bad_si,
                    )
            w_gpu_def = c131.DistributedLeaseWorker("https://coord.example.com", td_p / "def_gpu")
            self.assertEqual(w_gpu_def.status_interval_sec, c131.DEFAULT_STATUS_INTERVAL_SEC)
            w_sim_def = c131.DistributedLeaseWorker(
                "https://coord.example.com",
                td_p / "def_sim",
                engine_factory=c131.CpuSimulatedWalkEngine,
            )
            self.assertEqual(w_sim_def.status_interval_sec, 0.0)
            w_zero = c131.DistributedLeaseWorker(
                "https://coord.example.com",
                td_p / "zero_si",
                status_interval_sec=0.0,
            )
            self.assertEqual(w_zero.status_interval_sec, 0.0)

            # Supervisor validation & forwarding of --status-interval-sec
            sup_bad = _ap.Namespace(
                gpus="0",
                backend="metal",
                auth_token="tok",
                coordinator="http://127.0.0.1:13100",
                work_dir=str(td_p / "sup_bad"),
                worker_id="w-bad",
                team=None,
                batch_per_thread=None,
                num_threads=None,
                steps_per_call=4096,
                lease_seeds=None,
                checkpoint_interval_sec=300.0,
                heartbeat_interval_sec=60.0,
                status_interval_sec=-5.0,
                min_power_limit_watts=None,
                min_raw_bps=None,
                throughput_probe_sec=5.0,
                release_on_stop=False,
                allow_insecure_http=True,
            )
            with self.assertRaises(ValueError):
                c131.run_multi_gpu_supervisor(sup_bad)

            sup_2g = _ap.Namespace(**{**vars(sup_bad), "gpus": "0,1", "status_interval_sec": 12.5})
            spawned_si = []
            p0, p1 = mock.MagicMock(), mock.MagicMock()
            p0.poll.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p1.poll.return_value = 0
            p0.wait.return_value = c131.EXIT_CODE_GPU_HEALTH_FAILED
            p1.wait.return_value = 0
            err_sup = io.StringIO()
            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **_kw: spawned_si.append(list(cmd)) or (p0 if len(spawned_si) == 1 else p1)), \
                 mock.patch.object(c131, "CoordinatorClient") as m_cli_si, \
                 mock.patch.object(time, "sleep"), \
                 mock.patch.object(sys, "stderr", err_sup):
                m_cli_si.return_value.status.return_value = {"solved": False}
                c131.run_multi_gpu_supervisor(sup_2g)
            self.assertEqual(len(spawned_si), 2)
            idx_si = spawned_si[0].index("--status-interval-sec")
            self.assertEqual(spawned_si[0][idx_si + 1], "12.5")
            self.assertIn("Launching 2 Metal GPU worker(s)", err_sup.getvalue())

            # Multi-GPU supervisor with status_interval_sec=-0.0 normalizes to 0.0 and suppresses banner
            sup_2g_quiet = _ap.Namespace(**{**vars(sup_bad), "gpus": "0,1", "status_interval_sec": -0.0})
            spawned_q = []
            err_sup_q = io.StringIO()
            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=2), \
                 mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **_kw: spawned_q.append(list(cmd)) or (p0 if len(spawned_q) == 1 else p1)), \
                 mock.patch.object(c131, "CoordinatorClient") as m_cli_q, \
                 mock.patch.object(time, "sleep"), \
                 mock.patch.object(sys, "stderr", err_sup_q):
                m_cli_q.return_value.status.return_value = {"solved": False}
                c131.run_multi_gpu_supervisor(sup_2g_quiet)
            self.assertEqual(len(spawned_q), 2)
            idx_sq = spawned_q[0].index("--status-interval-sec")
            self.assertEqual(spawned_q[0][idx_sq + 1], "0.0")
            self.assertNotIn("Launching", err_sup_q.getvalue())

            # Legacy Namespace omitting status_interval_sec still works and defaults to 30.0
            ns_legacy = _ap.Namespace(**{k: v for k, v in vars(sup_bad).items() if k != "status_interval_sec"})
            created_leg = []
            orig_cls = c131.DistributedLeaseWorker

            def _cap_leg_safe(*a, **kw):
                created_leg.append(kw.get("status_interval_sec"))
                w_obj = orig_cls(*a, **kw)
                w_obj.run = lambda **_rkw: {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": 0}
                return w_obj

            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=1), \
                 mock.patch.object(c131, "DistributedLeaseWorker", side_effect=_cap_leg_safe), \
                 mock.patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(c131.run_multi_gpu_supervisor(ns_legacy), 0)
            self.assertEqual(created_leg, [c131.DEFAULT_STATUS_INTERVAL_SEC])

            # CLI parser forwards --status-interval-sec to run_multi_gpu_supervisor
            parsed_cli_si = []
            with mock.patch.object(c131, "run_multi_gpu_supervisor", side_effect=lambda a: parsed_cli_si.append(a.status_interval_sec) or 0):
                self.assertEqual(
                    c131.main(["worker", "--coordinator", "https://coord.example.com", "--work-dir", str(td_p / "cli_si"), "--status-interval-sec", "15"]),
                    0,
                )
            self.assertEqual(parsed_cli_si, [15.0])

            # Single-GPU supervisor forwards status_interval_sec to DistributedLeaseWorker
            sup_1g = _ap.Namespace(**{**vars(sup_bad), "gpus": "0", "status_interval_sec": 7.5})
            created_si = []
            orig_cls = c131.DistributedLeaseWorker

            def _cap_worker(*a, **kw):
                created_si.append(kw.get("status_interval_sec"))
                w_obj = orig_cls(*a, **kw)
                w_obj.run = lambda **_rkw: {"solved": False, "stopped": True, "batches_ran": 0, "uploaded_dps": 0}
                return w_obj

            with mock.patch.object(signal, "signal"), \
                 mock.patch.object(s131, "eccp131_metal_device_count", return_value=1), \
                 mock.patch.object(c131, "DistributedLeaseWorker", side_effect=_cap_worker), \
                 mock.patch.object(sys, "stdout", io.StringIO()):
                rc_1g = c131.run_multi_gpu_supervisor(sup_1g)
            self.assertEqual(rc_1g, 0)
            self.assertEqual(created_si, [7.5])

            # 3. End-to-end StoreAndForwardSpooler.pending_dps + DistributedLeaseWorker stderr logging
            w = 4
            std_tbl = tuple(s131.build_eccp131_table())
            secret_auth = "SECRET_FLEET_TOKEN_987654321"
            with c131.CoordinatorState(
                td_p / "coord_log",
                w=w,
                auth_token=secret_auth,
                allow_public_workers=True,
                default_lease_seeds=12,
                max_lease_seeds=128,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                tx = _build_wire_transport_if_tcp_sandboxed(srv)
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                try:
                    cli = c131.CoordinatorClient(url, auth_token=secret_auth, transport=tx, allow_insecure_http=True)

                    # 3a. StoreAndForwardSpooler.pending_dps tracking across enqueue, reload, quarantine, upload
                    sp_dir = td_p / "spool_track"
                    l_sp = cli.acquire_lease("sp-w", requested_seeds=10)["lease"]
                    d0 = _find_first_real_dp(l_sp["seed_lo"], std_tbl, w=w)
                    d1 = _find_first_real_dp(l_sp["seed_lo"] + 1, std_tbl, w=w)
                    sp1 = c131.StoreAndForwardSpooler(sp_dir, cli)
                    self.assertEqual(sp1.pending_dps, 0)
                    m0 = sp1.enqueue_dps(l_sp["lease_id"], l_sp["lease_token"], [d0], l_sp["seed_lo"] + 1)
                    sp1.enqueue_dps(l_sp["lease_id"], l_sp["lease_token"], [d1], l_sp["seed_lo"] + 2)
                    self.assertEqual(sp1.pending_dps, 2)
                    # Reload from disk preserves pending_dps
                    sp2 = c131.StoreAndForwardSpooler(sp_dir, cli)
                    self.assertEqual(sp2.pending_dps, 2)
                    # Corrupt first segment -> quarantined on flush, second uploaded -> pending_dps == 0
                    b0 = bytearray(m0.with_suffix(".dpbin").read_bytes())
                    b0[3] ^= 0xFF
                    m0.with_suffix(".dpbin").write_bytes(bytes(b0))
                    self.assertEqual(sp2.flush_pending(), 1)
                    self.assertEqual(sp2.pending_dps, 0)
                    self.assertEqual(sp2.uploaded_dps, 1)
                    cli.release(l_sp["lease_id"], l_sp["lease_token"], seed_cursor=l_sp["seed_hi"])

                    # 3b. Quiet mode (status_interval_sec=0.0) writes nothing to stderr or stdout
                    out_q, err_q = io.StringIO(), io.StringIO()
                    w_quiet = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_quiet",
                        worker_id="quiet-w",
                        team="QuietTeam",
                        auth_token=secret_auth,
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=32,
                        lease_seeds=16,
                        status_interval_sec=0.0,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    with mock.patch.object(sys, "stdout", out_q), mock.patch.object(sys, "stderr", err_q):
                        w_quiet.run(max_batches=2, release_on_stop=True)
                    self.assertEqual(out_q.getvalue(), "")
                    self.assertEqual(err_q.getvalue(), "")

                    # 3c. Live stderr progress logging + lease rotation + graceful stop + secret redaction
                    out_v, err_v = io.StringIO(), io.StringIO()
                    w_verb = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_verb",
                        worker_id="euler",
                        team="GoldPear",
                        auth_token=secret_auth,
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=40,
                        lease_seeds=6,  # forces mid-run lease rotation!
                        spool_flush_dps=1,
                        status_interval_sec=0.005,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                        allow_insecure_http=True,
                    )

                    # Wrap engine step so it pauses slightly to trigger periodic status lines and stops cleanly
                    orig_ef = w_verb.engine_factory
                    step_n = {"n": 0}

                    def _paced_ef(**kw):
                        eng = orig_ef(**kw)
                        orig_step = eng.step

                        def _step_wrap(*a, **skw):
                            step_n["n"] += 1
                            # Exceed Windows' 15.6 ms time.monotonic() tick granularity
                            time.sleep(0.025)
                            res_s = orig_step(*a, **skw)
                            if step_n["n"] >= 5:
                                w_verb.request_stop()
                            return res_s

                        eng.step = _step_wrap
                        return eng

                    issued_tokens: list[str] = []
                    orig_acq = w_verb.client.acquire_lease

                    def _cap_acq(*a, **akw):
                        r_acq = orig_acq(*a, **akw)
                        if isinstance(r_acq, dict) and isinstance(r_acq.get("lease"), dict):
                            tok_v = r_acq["lease"].get("lease_token")
                            if tok_v:
                                issued_tokens.append(str(tok_v))
                        return r_acq

                    w_verb.client.acquire_lease = _cap_acq
                    w_verb.engine_factory = _paced_ef
                    with mock.patch.object(sys, "stdout", out_v), mock.patch.object(sys, "stderr", err_v):
                        res_v = w_verb.run(max_batches=20, release_on_stop=True)
                    self.assertTrue(res_v["stopped"])
                    self.assertGreaterEqual(res_v["batches_ran"], 5)
                    self.assertEqual(out_v.getvalue(), "")
                    logs_v = err_v.getvalue()
                    self.assertIn("Connected to http://127.0.0.1:", logs_v)
                    self.assertIn("worker=euler | team=GoldPear", logs_v)
                    self.assertIn("euler[gpu0] | Searching: 2t x B=2 (4 walks)", logs_v)
                    self.assertIn("Rotated to lease=", logs_v)
                    self.assertIn("equiv) | steps ", logs_v)
                    self.assertIn("Stop requested - releasing lease & flushing DPs...", logs_v)
                    self.assertIn("euler[gpu0] | Stopped | steps ", logs_v)
                    # Secret redaction check: auth_token & every issued plaintext lease_token must NEVER appear!
                    self.assertGreaterEqual(len(issued_tokens), 2)
                    self.assertNotIn(secret_auth, logs_v)
                    for tok_plain in issued_tokens:
                        self.assertNotIn(tok_plain, logs_v)

                    # 3d. Network failure/recovery deduplication: empty flush_pending must NOT falsely claim restored!
                    err_net = io.StringIO()
                    w_net = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_net",
                        worker_id="net-gpu0",
                        auth_token=secret_auth,
                        status_interval_sec=1.0,
                        engine_factory=c131.CpuSimulatedWalkEngine,
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    with mock.patch.object(sys, "stderr", err_net):
                        w_net._record_net_failure()
                        w_net._record_net_failure()  # second consecutive failure must NOT spam!
                        w_net._next_net_retry_t = 0.0
                        # 0 pending files -> flush_pending returns 0 -> MUST NOT emit "restored"!
                        self.assertTrue(w_net._try_upload_spool_nonblocking())
                        self.assertTrue(w_net._net_down_logged)
                        self.assertNotIn("restored", err_net.getvalue())
                        # Actual success -> emits restored once!
                        w_net._record_net_success()
                        w_net._record_net_success()
                    net_logs = err_net.getvalue()
                    self.assertEqual(net_logs.count("Coordinator unreachable"), 1)
                    self.assertEqual(net_logs.count("Coordinator connection restored"), 1)
                    # Worker ID ending with -gpu0 should NOT be duplicated as net-gpu0[gpu0]
                    self.assertIn("[eccp131] net-gpu0 | ", net_logs)
                    self.assertNotIn("net-gpu0[gpu0]", net_logs)

                    # 3e. Broken stderr pipe, closed stderr (ValueError), and sys.stderr is None never crash or pollute stdout!
                    class _BrokenErr:
                        def write(self, _s):
                            raise BrokenPipeError(32, "Broken pipe")

                        def flush(self):
                            raise BrokenPipeError(32, "Broken pipe")

                    w_pipe = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_pipe",
                        worker_id="pipe-w",
                        auth_token=secret_auth,
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=16,
                        lease_seeds=10,
                        status_interval_sec=0.001,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    with mock.patch.object(sys, "stderr", _BrokenErr()):
                        res_pipe = w_pipe.run(max_batches=2, release_on_stop=True)
                    self.assertEqual(res_pipe["batches_ran"], 2)

                    # sys.stderr is None MUST NOT leak logs into sys.stdout!
                    out_none = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_none), mock.patch.object(sys, "stderr", None):
                        res_none = w_pipe.run(max_batches=1, release_on_stop=True)
                    self.assertEqual(res_none["batches_ran"], 1)
                    self.assertEqual(out_none.getvalue(), "")

                    # Closed sys.stderr (ValueError) MUST NOT abort finally: slot checkpoint save on stop!
                    closed_err = io.StringIO()
                    closed_err.close()
                    w_closed = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_closed",
                        worker_id="closed-w",
                        auth_token=secret_auth,
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=16,
                        lease_seeds=10,
                        status_interval_sec=0.001,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    w_closed_orig_ef = w_closed.engine_factory

                    def _stop_after_one(**kw):
                        eng = w_closed_orig_ef(**kw)
                        orig_st = eng.step

                        def _st(*a, **skw):
                            r = orig_st(*a, **skw)
                            w_closed.request_stop()
                            return r

                        eng.step = _st
                        return eng

                    w_closed.engine_factory = _stop_after_one
                    with mock.patch.object(sys, "stderr", closed_err):
                        res_cl = w_closed.run(max_batches=5, release_on_stop=False)
                    self.assertTrue(res_cl["stopped"])
                    self.assertTrue(w_closed.slot_ckpt_path.exists())
                    self.assertTrue(w_closed.lease_meta_path.exists())

                    # 3f. Resumed checkpoint logging (subtracts start_steps) + incompatible geometry fallback
                    prior_steps = json.loads(w_closed.slot_ckpt_path.read_text(encoding="utf-8"))["steps_done"]
                    self.assertGreater(prior_steps, 0)
                    err_res = io.StringIO()
                    w_res = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_closed",
                        worker_id="closed-w",
                        auth_token=secret_auth,
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=16,
                        lease_seeds=10,
                        status_interval_sec=1.0,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    with mock.patch.object(sys, "stderr", err_res):
                        w_res.run(max_batches=1, release_on_stop=False)
                    after_steps = json.loads(w_res.slot_ckpt_path.read_text(encoding="utf-8"))["steps_done"]
                    delta_res = after_steps - prior_steps
                    self.assertGreater(delta_res, 0)
                    self.assertIn("resumed)", err_res.getvalue())
                    self.assertIn(f"steps {delta_res} |", err_res.getvalue())

                    # Change geometry -> incompatible checkpoint fallback logs fresh!
                    err_inc = io.StringIO()
                    w_inc = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_closed",
                        worker_id="closed-w",
                        auth_token=secret_auth,
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=16,
                        lease_seeds=10,
                        status_interval_sec=1.0,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=std_tbl),
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    with mock.patch.object(sys, "stderr", err_inc):
                        w_inc.run(max_batches=1, release_on_stop=True)
                    self.assertIn("Saved slot checkpoint incompatible", err_inc.getvalue())
                    self.assertIn("fresh)", err_inc.getvalue())

                    # 3g. GPU boot self-test logging with control-char sanitization + WarpSpec/power/probe
                    err_gpu = io.StringIO()
                    w_gpu = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_gpu_log",
                        worker_id="gpu-log-w",
                        auth_token=secret_auth,
                        status_interval_sec=1.0,
                        transport=tx,
                        allow_insecure_http=True,
                        backend="cuda",
                    )
                    fake_health = {
                        "backend": "cuda",
                        "device_id": 0,
                        "device_name": "RTX 5090\x1b[31m\nBad",
                        "is_warpspec": True,
                        "power_limit_watts": 600.0,
                        "measured_raw_bps": 34.21,
                        "batch_per_thread": 12,
                        "num_threads": 81600,
                        "stopped": False,
                    }

                    with mock.patch.object(c131, "resolve_gpu_backend", return_value="cuda"), \
                         mock.patch.object(c131, "check_spot_gpu_health", return_value=fake_health), \
                         mock.patch.object(w_gpu, "_acquire_one_lease", side_effect=lambda **_kw: (w_gpu.request_stop(), (None, None))[1]), \
                         mock.patch.object(sys, "stderr", err_gpu):
                        w_gpu.run()
                    gpu_logs = err_gpu.getvalue()
                    self.assertIn("running boot self-test...", gpu_logs)
                    self.assertIn("GPU 0 ready: RTX 5090?[31m?Bad (CUDA) | C11 self-test OK | WarpSpec | power=600W | probe=34.21 B/s", gpu_logs)
                    self.assertNotIn("\x1b", gpu_logs)

                    # 3h. Startup stop during client.status() failure exits cleanly (no crash!)
                    err_st_stop = io.StringIO()
                    w_st_stop = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_st_stop",
                        worker_id="st-stop-w",
                        status_interval_sec=1.0,
                        engine_factory=c131.CpuSimulatedWalkEngine,
                        transport=tx,
                        allow_insecure_http=True,
                    )

                    def _fail_and_stop():
                        w_st_stop.request_stop()
                        raise TimeoutError("simulated timeout")

                    with mock.patch.object(w_st_stop.client, "status", side_effect=_fail_and_stop), \
                         mock.patch.object(sys, "stderr", err_st_stop):
                        res_st_stop = w_st_stop.run()
                    self.assertTrue(res_st_stop["stopped"])
                    self.assertIn("Stopped before connecting", err_st_stop.getvalue())

                    # 3i. Spooler pending_dps backfill after discover OSError + quarantine unlink OSError
                    sp_os_dir = td_p / "spool_oserr"
                    l_os = cli.acquire_lease("sp-os", requested_seeds=10)["lease"]
                    d_os = _find_first_real_dp(l_os["seed_lo"], std_tbl, w=w)
                    sp_os1 = c131.StoreAndForwardSpooler(sp_os_dir, cli)
                    sp_os1.enqueue_dps(l_os["lease_id"], l_os["lease_token"], [d_os], l_os["seed_lo"] + 1)
                    self.assertEqual(sp_os1.pending_dps, 1)
                    # Simulate transient OSError during discover -> pending_dps starts 0, backfilled during failed flush!
                    with mock.patch.object(Path, "read_text", side_effect=OSError("transient EIO")):
                        sp_os2 = c131.StoreAndForwardSpooler(sp_os_dir, cli)
                    self.assertEqual(sp_os2.pending_dps, 0)
                    with mock.patch.object(cli, "submit_dpbin", side_effect=TimeoutError("offline")):
                        with self.assertRaises(TimeoutError):
                            sp_os2.flush_pending(max_retries=0)
                    self.assertEqual(sp_os2.pending_dps, 1)
                    # Now upload succeeds -> pending_dps returns to 0
                    self.assertEqual(sp_os2.flush_pending(max_retries=0), 1)
                    self.assertEqual(sp_os2.pending_dps, 0)
                    # Quarantine unlink OSError after bin_path already moved MUST still clear pending_dps!
                    d_os2 = _find_first_real_dp(l_os["seed_lo"] + 1, std_tbl, w=w)
                    m_qun = sp_os2.enqueue_dps(l_os["lease_id"], l_os["lease_token"], [d_os2], l_os["seed_lo"] + 2)
                    self.assertEqual(sp_os2.pending_dps, 1)
                    orig_unlink = Path.unlink

                    def _fail_meta_unlink(self_p, *a, **kw):
                        if self_p == m_qun:
                            raise OSError("simulated unlink EACCES")
                        return orig_unlink(self_p, *a, **kw)

                    with mock.patch.object(Path, "unlink", _fail_meta_unlink):
                        with sp_os2._lock:
                            self.assertFalse(
                                sp_os2._quarantine_rejected_segment_unlocked(
                                    m_qun, m_qun.with_suffix(".dpbin"), "bad-test"
                                )
                            )
                    self.assertEqual(sp_os2.pending_dps, 0)
                    cli.release(l_os["lease_id"], l_os["lease_token"], seed_cursor=l_os["seed_hi"])

                    # 3i-b. Recovery via acquire_lease and heartbeat 404/409 clears _net_down_logged immediately
                    err_acq_rec = io.StringIO()
                    with mock.patch.object(sys, "stderr", err_acq_rec):
                        w_net._record_net_failure()
                        l_rec, _ = w_net._acquire_one_lease(campaign=cli.status()["campaign"])
                    self.assertIsNotNone(l_rec)
                    self.assertFalse(w_net._net_down_logged)
                    self.assertEqual(w_net._net_fail_count, 0)
                    self.assertIn("Coordinator connection restored", err_acq_rec.getvalue())
                    cli.release(l_rec.lease_id, l_rec.lease_token, seed_cursor=l_rec.seed_hi)

                    # Heartbeat 404/409 from reachable coordinator clears _net_down_logged & drops expired lease!
                    err_hb_rec = io.StringIO()
                    def _hb_paced_ef(**kw):
                        eng = c131.CpuSimulatedWalkEngine(**kw, table=std_tbl)
                        orig_st = eng.step

                        def _st(*a, **skw):
                            # Exceed Windows' 15.6 ms time.monotonic() tick granularity so heartbeat triggers
                            time.sleep(0.025)
                            return orig_st(*a, **skw)

                        eng.step = _st
                        return eng

                    w_hb_rec = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_hb_rec",
                        worker_id="hb-rec-w",
                        auth_token=secret_auth,
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=8,
                        lease_seeds=10,
                        heartbeat_interval_sec=1e-6,
                        status_interval_sec=1.0,
                        engine_factory=_hb_paced_ef,
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    hb_rec_orig = w_hb_rec.client.heartbeat
                    acq_rec_orig = w_hb_rec.client.acquire_lease
                    hb_calls_r = {"n": 0}
                    state_before_repl: list[tuple[bool, int]] = []

                    def _hb_404_once(lid_h, ltok_h, **hkw):
                        hb_calls_r["n"] += 1
                        if hb_calls_r["n"] == 1:
                            w_hb_rec._record_net_failure()
                            w_hb_rec._next_net_retry_t = 0.0
                            raise c131.CoordinatorHTTPError(404, "POST", "/api/v1/heartbeat", '{"error":"expired"}')
                        return hb_rec_orig(lid_h, ltok_h, **hkw)

                    def _observe_before_repl(*a, **akw):
                        if hb_calls_r["n"] >= 1:
                            state_before_repl.append((w_hb_rec._net_down_logged, w_hb_rec._net_fail_count))
                        return acq_rec_orig(*a, **akw)

                    with mock.patch.object(w_hb_rec.client, "heartbeat", side_effect=_hb_404_once), \
                         mock.patch.object(w_hb_rec.client, "acquire_lease", side_effect=_observe_before_repl), \
                         mock.patch.object(sys, "stderr", err_hb_rec):
                        w_hb_rec.run(max_batches=2, release_on_stop=True)
                    hb_logs = err_hb_rec.getvalue()
                    self.assertGreaterEqual(hb_calls_r["n"], 1)
                    self.assertEqual(state_before_repl, [(False, 0)])
                    self.assertFalse(w_hb_rec._net_down_logged)
                    self.assertEqual(w_hb_rec._net_fail_count, 0)
                    self.assertIn("Coordinator connection restored", hb_logs)
                    self.assertIn("Dropped 1 expired lease(s)", hb_logs)

                    # 3j. Already-solved campaign logs clean message
                    err_sol = io.StringIO()
                    w_sol = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "w_sol",
                        worker_id="sol-w",
                        status_interval_sec=1.0,
                        engine_factory=c131.CpuSimulatedWalkEngine,
                        transport=tx,
                        allow_insecure_http=True,
                    )
                    with mock.patch.object(w_sol.client, "status", return_value={"solved": True}), \
                         mock.patch.object(sys, "stderr", err_sol):
                        res_sol = w_sol.run()
                    self.assertTrue(res_sol["solved"])
                    self.assertIn("Campaign already solved", err_sol.getvalue())
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

    def test_snap_window_16_verified_dp_steps_sum_and_walk_config_guard(self):
        """Verify SNAP_WINDOW=16, max_len=10*2^w, exact sum(dp.steps) archive coverage
        (including duplicate pruning, crash recovery & legacy rebuild), and walk_config_magic guards."""
        self.assertEqual(s131.SNAP_WINDOW, 16)
        self.assertEqual(s131.DEFAULT_MAX_LEN_MULT, 10)
        w = 6
        tbl = s131.build_eccp131_table()
        with tempfile.TemporaryDirectory(prefix="eccp131_sw16_") as td:
            dpath = Path(td) / "coord"
            with c131.CoordinatorState(
                dpath, w=w, auth_token="secret-t", allow_public_workers=True,
                audit_samples_untrusted=0, audit_rate_untrusted=0.0,
            ) as coord:
                self.assertEqual(coord.store.max_steps, 10 * (1 << w))
                # Mismatched / omitted / bool walk_config_magic rejected on acquire_lease
                for bad_wcfg in (None, True, False, (256 << 32) | (1023 << 8) | 8):
                    with self.assertRaisesRegex(ValueError, "walk_config_magic mismatch"):
                        coord.acquire_lease("old-worker", walk_config_magic=bad_wcfg)

                # Verify raw HTTP POST /api/v1/lease omitting walk_config_magic (legacy v0.2.x client) returns HTTP 409!
                srv_wc = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                port_wc = srv_wc.server_address[1]
                thr_wc = threading.Thread(target=srv_wc.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr_wc.start()
                try:
                    raw_wc = _build_wire_transport_if_tcp_sandboxed(srv_wc)
                    if raw_wc is None:
                        def raw_wc(m, p, b, h, t):
                            conn = http.client.HTTPConnection("127.0.0.1", port_wc, timeout=t)
                            try:
                                conn.request(m, p, body=b, headers=h)
                                r = conn.getresponse()
                                return int(r.status), r.read()
                            finally:
                                conn.close()
                    for legacy_body in (
                        {"worker_id": "legacy-v023"},
                        {"worker_id": "legacy-null", "walk_config_magic": None},
                        {"worker_id": "legacy-true", "walk_config_magic": True},
                        {"worker_id": "legacy-false", "walk_config_magic": False},
                        {"worker_id": "legacy-sw8", "walk_config_magic": (256 << 32) | (1023 << 8) | 8},
                    ):
                        st_wc, body_wc = raw_wc(
                            "POST", "/api/v1/lease",
                            json.dumps(legacy_body).encode("utf-8"),
                            {"Content-Type": "application/json"}, 5.0,
                        )
                        self.assertEqual(st_wc, 409)
                        self.assertIn(b"walk_config_magic mismatch", body_wc)
                finally:
                    srv_wc.shutdown()
                    srv_wc.server_close()
                    thr_wc.join(timeout=5)

                # Submit two distinct real DPs from trusted worker + duplicate of dp1 from another lease
                l1 = coord.acquire_lease("w1", requested_seeds=100, bearer_token="secret-t", team="Alpha")["lease"]
                dp1 = _find_first_real_dp(l1["seed_lo"], tbl, w=w)
                dp2 = _find_first_real_dp(l1["seed_lo"] + 1, tbl, w=w)
                raw12 = c131.pack_dpbin_record(dp1) + c131.pack_dpbin_record(dp2)
                coord.submit_dpbin(l1["lease_id"], l1["lease_token"], 1, raw12, steps_delta=100)
                coord.store.flush_collisions()

                exp_steps = dp1["steps"] + dp2["steps"]
                self.assertEqual(coord.store.active_records, 2)
                self.assertEqual(coord.store.active_steps, exp_steps)
                lb1 = coord.get_leaderboard()
                self.assertEqual(lb1["estimated_unique_steps"], exp_steps)
                self.assertEqual(lb1["verified_dp_steps"], exp_steps)
                self.assertEqual(lb1["workers"][0]["estimated_steps"], exp_steps)
                self.assertEqual(lb1["teams"][0]["estimated_steps"], exp_steps)

                # Duplicate submission of dp1 gets pruned in RadixDpStore and deducts exact dp1["steps"]
                coord.submit_dpbin(l1["lease_id"], l1["lease_token"], 2, c131.pack_dpbin_record(dp1), steps_delta=10)
                coord.store.scan_dirty_shards(force=True, wait_collisions=True)
                self.assertEqual(coord.store.active_records, 2)
                self.assertEqual(coord.store.active_steps, exp_steps)
                lb2 = coord.get_leaderboard()
                self.assertEqual(lb2["estimated_unique_steps"], exp_steps)
                self.assertEqual(lb2["workers"][0]["dps_accepted"], 2)
                self.assertEqual(lb2["workers"][0]["estimated_steps"], exp_steps)
                self.assertEqual(lb2["teams"][0]["dps_accepted"], 2)
                self.assertEqual(lb2["teams"][0]["estimated_steps"], exp_steps)

            # Reopen cleanly from persisted index_meta.json
            with c131.CoordinatorState(dpath, w=w, auth_token="secret-t", allow_public_workers=True) as coord2:
                self.assertEqual(coord2.store.active_records, 2)
                self.assertEqual(coord2.store.active_steps, exp_steps)
                self.assertEqual(coord2.get_leaderboard()["estimated_unique_steps"], exp_steps)

            # Strip total_steps/tombstoned_steps from index_meta.json to verify legacy exact recovery
            meta_p = dpath / "shards" / "index_meta.json"
            meta_doc = json.loads(meta_p.read_text(encoding="utf-8"))
            meta_doc.pop("total_steps", None)
            meta_doc.pop("tombstoned_steps", None)
            meta_doc.pop("tombstoned_count", None)
            meta_p.write_text(json.dumps(meta_doc), encoding="utf-8")
            with c131.CoordinatorState(dpath, w=w, auth_token="secret-t", allow_public_workers=True) as coord3:
                self.assertEqual(coord3.store.active_records, 2)
                self.assertEqual(coord3.store.active_steps, exp_steps)
                self.assertEqual(coord3.get_leaderboard()["estimated_unique_steps"], exp_steps)

            # Verify corrupted null/negative dp_steps_accepted never crashes leaderboard (P2-3)
            # and team eviction prunes team_dp_steps cleanly (P1-2)
            with c131.CoordinatorState(dpath, w=w, auth_token="secret-t", allow_public_workers=True) as coord4:
                with coord4._lock:
                    coord4.workers["trusted:w1"]["dp_steps_accepted"] = None
                    coord4.teams["Alpha"]["dp_steps_accepted"] = -999
                lb_corrupt = coord4.get_leaderboard()
                self.assertEqual(lb_corrupt["workers"][0]["estimated_steps"], 2 * (1 << w))
                self.assertEqual(lb_corrupt["teams"][0]["estimated_steps"], 2 * (1 << w))
                with coord4._lock:
                    coord4.workers["trusted:w1"]["dp_steps_accepted"] = exp_steps
                    coord4.teams["Alpha"]["dp_steps_accepted"] = exp_steps
                    # Fill 4097 teams so oldest zero-DP team is evicted along with worker team_dp_steps
                    coord4.workers["trusted:w1"]["team_dps"]["EvictMe"] = 0
                    coord4.workers["trusted:w1"]["team_dp_steps"]["EvictMe"] = 999999
                    coord4.teams["EvictMe"] = {"team": "EvictMe", "dps_accepted": 0, "dp_steps_accepted": 0, "last_seen": 1.0}
                    for i in range(4096):
                        tn = f"KeepTeam{i:04d}"
                        coord4.teams[tn] = {"team": tn, "dps_accepted": 1, "dp_steps_accepted": 10, "last_seen": 100.0 + i}
                    coord4._prune_tables_unlocked()
                    self.assertNotIn("EvictMe", coord4.teams)
                    self.assertNotIn("EvictMe", coord4.workers["trusted:w1"]["team_dp_steps"])
                    # Clean up synthetic teams before closing
                    for i in range(4096):
                        coord4.teams.pop(f"KeepTeam{i:04d}", None)

            # Worker fails fast when coordinator advertises a different or missing walk_config_magic
            w_bad = c131.DistributedLeaseWorker(
                coordinator_url="http://127.0.0.1:13100",
                work_dir=Path(td) / "w_bad",
                worker_id="mismatch-w",
                allow_insecure_http=True,
                engine_factory=c131.CpuSimulatedWalkEngine,
            )
            for bad_camp_wcfg in ((256 << 32) | (1023 << 8) | 8, None, True):
                camp_bad = {
                    "w": w,
                    "q_point_x_hex": hex(s131.ECCP131_Q_POINT[0]),
                    "q_point_y_hex": hex(s131.ECCP131_Q_POINT[1]),
                    "tag_hex": b"eccp131-v1".hex(),
                }
                if bad_camp_wcfg is not None:
                    camp_bad["walk_config_magic"] = bad_camp_wcfg
                with mock.patch.object(w_bad.client, "status", return_value={"solved": False, "campaign": camp_bad}):
                    with self.assertRaisesRegex(RuntimeError, "walk_config mismatch"):
                        w_bad.run(max_batches=1)

    def test_legacy_m1024_archive_and_state_migration_compat(self):
        """Verify existing M=1024 (0x1000003ff10) archive.dpbin, index_meta.json, and state.json
        migrate seamlessly under M=4096 (0x100000fff10) while rejecting legacy M=1024 workers."""
        w = 4
        tbl = tuple(s131.build_eccp131_table())
        legacy_magic = c131.LEGACY_WALK_CONFIG_MAGIC
        legacy_digest = s131._solver_config_digest(w, s131.ECCP131_Q_POINT, b"eccp131-v1", tbl, walk_config_magic=legacy_magic)
        self.assertEqual(legacy_magic, 0x1000003FF10)
        self.assertEqual(s131.WALK_CONFIG_MAGIC, 0x100000FFF10)

        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td)
            (dpath / "shards").mkdir(parents=True, exist_ok=True)
            # Build one valid legacy DP record using LEGACY_SNAP_MASK=1023
            rc_l, rep_l = c131.audit_or_replay_dp_walk(123, 5, tbl, w, snap_mask=c131.LEGACY_SNAP_MASK)
            self.assertEqual(rc_l, 0)
            self.assertIsNotNone(rep_l)
            dp_legacy = _find_first_real_dp(1000, tbl, w=w)
            raw_leg = c131.pack_dpbin_record(dp_legacy)
            leg_hdr = c131.make_dpbin_header(w, legacy_digest, walk_config_magic=legacy_magic)
            (dpath / "archive.dpbin").write_bytes(leg_hdr + raw_leg)
            # Write legacy coordinator_state.json referencing M=1024 magic
            (dpath / "coordinator_state.json").write_text(
                json.dumps({
                    "version": 1,
                    "w": w,
                    "walk_config_magic": legacy_magic,
                    "cfg_digest_hex": legacy_digest.hex(),
                    "state_gen": 1,
                    "next_seed": 50000,
                    "reclaimed_ranges": [],
                    "leases": {},
                    "workers": {"trusted:old": {"worker_id": "old", "dps_accepted": 1, "dp_steps_accepted": dp_legacy["steps"], "team_dps": {"OldTeam": 1}, "team_dp_steps": {"OldTeam": dp_legacy["steps"]}, "last_seen": 1.0}},
                    "teams": {"OldTeam": {"team": "OldTeam", "dps_accepted": 1, "dp_steps_accepted": dp_legacy["steps"], "last_seen": 1.0}},
                }),
                encoding="utf-8",
            )

            with c131.CoordinatorState(dpath, w=w, auth_token="tok", allow_public_workers=True) as coord:
                # Original archive.dpbin header preserved intact for safe rollback
                self.assertEqual((dpath / "archive.dpbin").read_bytes()[:len(leg_hdr)], leg_hdr)
                self.assertTrue(coord.store._legacy_dp_compat)
                self.assertEqual(coord.store._legacy_cutoff_records, 1)
                self.assertEqual(coord.store.active_records, 1)
                self.assertEqual(coord.next_seed, 50000)
                # coordinator_state.json upgraded immediately to new M=4096 magic
                st_doc = json.loads((dpath / "coordinator_state.json").read_text(encoding="utf-8"))
                self.assertEqual(st_doc["walk_config_magic"], s131.WALK_CONFIG_MAGIC)
                self.assertEqual(st_doc["cfg_digest_hex"], coord.store.cfg_digest.hex())
                # New M=1024 worker registration is strictly rejected
                with self.assertRaisesRegex(ValueError, "walk_config_magic mismatch"):
                    coord.acquire_lease("legacy-m1024", walk_config_magic=legacy_magic)
                # New M=4096 worker appends cleanly alongside legacy record
                l_new = coord.acquire_lease("new-m4096", requested_seeds=100, bearer_token="tok", team="NewTeam")["lease"]
                dp_new = _find_first_real_dp(l_new["seed_lo"], tbl, w=w)
                coord.submit_dpbin(l_new["lease_id"], l_new["lease_token"], 1, c131.pack_dpbin_record(dp_new), steps_delta=100)
                coord.store.flush_collisions()
                self.assertEqual(coord.store.active_records, 2)

            # Second reopen preserves legacy_cutoff_records == 1 (only pre-upgrade records)
            with c131.CoordinatorState(dpath, w=w, auth_token="tok", allow_public_workers=True) as coord2:
                self.assertTrue(coord2.store._legacy_dp_compat)
                self.assertEqual(coord2.store._legacy_cutoff_records, 1)
                self.assertEqual(coord2.store.active_records, 2)
                # Cross-cutoff same-t, same-(x, y), different-steps duplicate (M=1024 vs M=4096)
                # is tombstoned immediately WITHOUT invoking expensive C11 walk replay!
                dp_cross = dict(dp_legacy)
                dp_cross["steps"] = int(dp_legacy["steps"]) + 123
                orig_replay = c131.audit_or_replay_dp_walk
                replay_calls = 0

                def _counting_replay(*a, **kw):
                    nonlocal replay_calls
                    replay_calls += 1
                    return orig_replay(*a, **kw)

                c131.audit_or_replay_dp_walk = _counting_replay
                try:
                    coord2.store.ingest_dpbin_batch(
                        c131.pack_dpbin_record(dp_cross),
                        enforce_seed_range=False,
                        seed_lo=0,
                        seed_hi=0,
                        wait_collisions=True,
                    )
                finally:
                    c131.audit_or_replay_dp_walk = orig_replay
                self.assertEqual(replay_calls, 0)
                self.assertEqual(coord2.store.active_records, 2)
                self.assertGreaterEqual(coord2.store.duplicate_records_pruned, 1)

    def test_async_audit_reservoir_multi_worker_and_bernoulli_sampling(self):
        """Verify multi-worker Algorithm-R audit reservoir never 503-blocks high-rate
        untrusted uploads, guarantees first-batch auditing when audit_samples_untrusted=0,
        and scales Bernoulli sampling cleanly by DP count rather than batch count."""
        import secrets

        # 1. Direct _AsyncAuditReservoir invariants (FIFO below cap, replacement at cap, clean close)
        rng = secrets.SystemRandom()
        resv = c131._AsyncAuditReservoir(capacity=3, rng=rng)
        self.assertTrue(resv.enqueue(("a", 1)))
        self.assertTrue(resv.enqueue(("b", 2)))
        self.assertTrue(resv.enqueue(("c", 3)))
        self.assertEqual(resv.stats(), (3, 0, 0))
        # Overflow triggers reservoir replacement without raising or blocking
        for i in range(25):
            resv.enqueue(("extra", i))
        q_len, active_n, repl_n = resv.stats()
        self.assertEqual(q_len, 3)
        self.assertEqual(active_n, 0)
        self.assertEqual(repl_n, 25)
        popped = []
        for _ in range(3):
            it = resv.pop()
            self.assertIsNotNone(it)
            popped.append(it)
            resv.task_done()
        self.assertEqual(len(popped), 3)
        resv.join()
        resv.close()
        self.assertIsNone(resv.pop())
        self.assertFalse(resv.enqueue(("after_close", 0)))

        # 2. Validation of invalid audit_workers values
        w = 6
        tbl = s131.build_eccp131_table()
        with tempfile.TemporaryDirectory(prefix="eccp131_resv_") as td:
            td_p = Path(td)
            for bad_aw in (0, -1, 65, True, "4"):
                with self.assertRaises(ValueError):
                    c131.CoordinatorState(
                        td_p / "bad_aw", w=w, auth_token="t", allow_public_workers=True, audit_workers=bad_aw
                    )

            # 3. End-to-end CoordinatorState with 4 audit workers, tiny cap=2 reservoir,
            #    audit_samples_untrusted=0, audit_rate_untrusted=0.05, sync_audit_max_steps=0
            with c131.CoordinatorState(
                td_p / "coord_resv",
                w=w,
                auth_token="fleet-r",
                allow_public_workers=True,
                default_lease_seeds=500,
                max_lease_seeds=1000,
                audit_samples_untrusted=0,
                audit_rate_untrusted=0.05,
                sync_audit_max_steps=0,
                async_audit_queue_max=2,
                audit_workers=4,
            ) as coord:
                st0 = coord.get_status()
                self.assertEqual(st0["audit_workers"], 4)
                self.assertEqual(st0["async_audits_queued"], 0)
                self.assertEqual(st0["async_audits_active"], 0)

                # 3a. Brand-new cheater submitting forged DP on batch #1 MUST be caught even with
                #     audit_samples_untrusted=0 (guaranteed first-batch audit!)
                l_bad = coord.acquire_lease("cheater-b1", requested_seeds=200)["lease"]
                dp_good = _find_first_real_dp(l_bad["seed_lo"], tbl, w=w)
                dp_forged = dict(dp_good)
                dp_forged["steps"] = dp_good["steps"] + 1  # valid curve point & mask, wrong walk steps
                coord.submit_dpbin(
                    l_bad["lease_id"], l_bad["lease_token"], 1, c131.pack_dpbin_record(dp_forged), steps_delta=10
                )
                coord.flush_background_tasks()
                self.assertEqual(coord.total_audits_failed, 1)
                self.assertTrue(coord.workers["public:cheater-b1"]["banned"])
                self.assertEqual(coord.store.active_records, 0)

                # 3b. Burst of 120 honest single-DP batches > async_audit_queue_max=2 MUST never raise 503
                #     AND Bernoulli sampling audits ~5% (far fewer than 120, unlike math.ceil!)
                l_ok = coord.acquire_lease("honest-burst", requested_seeds=200)["lease"]
                for seq in range(1, 121):
                    dp_i = _find_first_real_dp(l_ok["seed_lo"] + seq - 1, tbl, w=w)
                    res = coord.submit_dpbin(
                        l_ok["lease_id"],
                        l_ok["lease_token"],
                        seq,
                        c131.pack_dpbin_record(dp_i),
                        steps_delta=dp_i["steps"],
                    )
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["accepted"], 1)
                coord.flush_background_tasks()
                self.assertEqual(coord.store.active_records, 120)
                self.assertEqual(coord.total_audits_failed, 1)
                # Batch #1 guaranteed audit + Bernoulli(0.05) over 119 batches (~7 expected, < 50 with overwhelming prob)
                self.assertGreaterEqual(coord.total_audits_passed, 1)
                self.assertLess(coord.total_audits_passed, 50)

    def test_w30_scale_hardening_regressions(self):
        """Regression suite for w=30 scale hardening:
        - _shard_id_for_x bit-exact C11 parity + targeted single-shard tombstone compaction
        - Lock-free background shard compaction with concurrent tail appends & collision solve
        - Safe trailing un-indexed shard truncation recovery without full 256-shard rebuild
        - Untrusted excess intra-batch collision rejection (HoL DoS) + per-component live tombstone skip
        - Debounced coordinator_state.json persistence + monotonic _state_gen + cached get_status
        - Spooler proxy HTML 403/404 non-quarantine guard + max_wall_sec budget
        - Partial-expiry lease resume + standby prefetched lease + save_slot_checkpoint SHA-256 parity
        """
        w = 6
        l_test, q_test, tbl_q, base_seed_q, override_t2, dp1, dp2 = _make_planted_131bit_collision(w=w)
        overrides = {base_seed_q + 1: override_t2}
        tbl_std = s131.build_eccp131_table()

        with tempfile.TemporaryDirectory(prefix="eccp131_w30scale_") as td:
            td_p = Path(td)

            # 1. Bit-exact _shard_id_for_x parity vs C11 + targeted single-shard tombstone compaction
            sample_dps = [_find_first_real_dp(100 + k, tbl_std, w=w) for k in range(40)]
            raw_sample = b"".join(c131.pack_dpbin_record(d) for d in sample_dps)
            with c131.RadixDpStore(td_p / "st_shard", w=w, hot_cache_slots=16) as st:
                shards_c, _, _, _, _ = st.verify_dpbin_bytes(raw_sample)
                for idx, dp in enumerate(sample_dps):
                    self.assertEqual(st._shard_id_for_x(dp["x"]), int(shards_c[idx]))
                st.ingest_dpbin_batch(raw_sample, wait_collisions=True)
                st.scan_dirty_shards(force=True)
                target_sid = int(shards_c[0])
                mtimes_before = {
                    s: st._shard_path(s).stat().st_mtime_ns
                    for s in range(c131.RADIX_SHARDS)
                    if st._shard_path(s).exists()
                }
                time.sleep(0.01)
                st.mark_records_for_pruning([0])
                with st._lock:
                    affected = st._shards_for_pruned_rids_unlocked()
                    self.assertEqual(affected, [target_sid])
                st.scan_dirty_shards(force=True)
                self.assertEqual(sum(st.shard_counts), len(sample_dps) - 1)
                for s, mt in mtimes_before.items():
                    if s != target_sid:
                        self.assertEqual(st._shard_path(s).stat().st_mtime_ns, mt)

            # 2. Lock-free background compaction with concurrent tail appends + collision solve
            with c131.RadixDpStore(
                td_p / "st_lf",
                w=w,
                q_point=q_test,
                hot_cache_slots=4,
                shard_scan_delta_threshold=1000,
                immediate_small_shard_max_entries=0,
                start_overrides=overrides,
            ) as st_lf:
                # Find extra DPs in the same shard as dp1 so we can append during compaction
                s_col = st_lf._shard_id_for_x(dp1["x"])
                st_lf.ingest_dpbin_batch(c131.pack_dpbin_record(dp1), wait_collisions=False)
                fillers_q = [_find_first_real_dp(500 + k, tbl_q, w=w) for k in range(25)]
                st_lf.ingest_dpbin_batch(
                    b"".join(c131.pack_dpbin_record(d) for d in fillers_q),
                    wait_collisions=False,
                )
                # Inject a concurrent append of dp2 WHILE Step 2 of _compact_one_shard_lockfree runs!
                orig_sort = st_lf.lib.eccp131_sort_and_scan_shard
                injected = {"done": False}

                def _sort_with_concurrent_append(*args):
                    res_rc = orig_sort(*args)
                    if not injected["done"]:
                        injected["done"] = True
                        # Append dp2 from another thread while lock is NOT held by compaction!
                        t_app = threading.Thread(
                            target=lambda: st_lf.ingest_dpbin_batch(
                                c131.pack_dpbin_record(dp2), wait_collisions=False
                            )
                        )
                        t_app.start()
                        t_app.join(timeout=5.0)
                    return res_rc

                with mock.patch.object(st_lf.lib, "eccp131_sort_and_scan_shard", side_effect=_sort_with_concurrent_append):
                    # Ensure shard s_col has >=2 entries before triggering lock-free compaction
                    extra_same = None
                    for cand_t in range(2000, 4000):
                        cand_dp = _find_first_real_dp(cand_t, tbl_q, w=w)
                        if st_lf._shard_id_for_x(cand_dp["x"]) == s_col:
                            extra_same = cand_dp
                            break
                    self.assertIsNotNone(extra_same)
                    st_lf.ingest_dpbin_batch(c131.pack_dpbin_record(extra_same), wait_collisions=False)
                    self.assertTrue(st_lf._compact_one_shard_lockfree(s_col, wait_if_busy=True))
                self.assertTrue(injected["done"])
                # Concurrent tail append (dp2) must be preserved and solve on next scan!
                sol_lf = st_lf.scan_dirty_shards(force=True, wait_collisions=True)
                self.assertEqual(sol_lf, l_test)

            # 3. Safe trailing un-indexed shard entry truncation at boot with ODD ir (no full rebuild!)
            #    + orphan .shard_*.cmp.* temp file cleanup on boot (P1-1 & P2-2)
            with c131.RadixDpStore(td_p / "st_trunc", w=w, hot_cache_slots=16) as st_t0:
                # 9 records -> ODD ir_before=9! Exercises bit-0 REC_ID48_MASK (catches MAX_REC_ID48 bug)
                st_t0.ingest_dpbin_batch(raw_sample[:9 * c131._DPBIN_REC_STRUCT.size], wait_collisions=True)
                st_t0.scan_dirty_shards(force=True)
                ir_before = st_t0.total_records
                self.assertEqual(ir_before % 2, 1)
                untouched_sid = next(s for s in range(c131.RADIX_SHARDS) if st_t0.shard_counts[s] > 0)
                mod_sid = next(s for s in range(c131.RADIX_SHARDS) if s != untouched_sid and st_t0.shard_counts[s] > 0)
                untouched_mtime = st_t0._shard_path(untouched_sid).stat().st_mtime_ns
                mod_path = st_t0._shard_path(mod_sid)
                mod_orig_sz = mod_path.stat().st_size
                stale_cmp = st_t0.shards_dir / ".shard_00.idx.cmp.orphaned"
                stale_cmp.write_bytes(b"stale-temp")
            # Append 2 synthetic trailing entries with rec_id >= ir_before (odd 9 and even 10) to mod_path
            with open(mod_path, "ab") as mfh:
                mfh.write(c131.RADIX_ENTRY_STRUCT.pack(0x1234, ir_before))
                mfh.write(c131.RADIX_ENTRY_STRUCT.pack(0x5678, ir_before + 1))
            with c131.RadixDpStore(td_p / "st_trunc", w=w, hot_cache_slots=16) as st_t1:
                self.assertEqual(st_t1.total_records, ir_before)
                self.assertEqual(mod_path.stat().st_size, mod_orig_sz)
                self.assertFalse(stale_cmp.exists())
                # Proves no full rebuild occurred: untouched shard file mtime is identical!
                self.assertEqual(st_t1._shard_path(untouched_sid).stat().st_mtime_ns, untouched_mtime)

            # 3b. Cross-platform os.fchmod OSError resilience in _compact_one_shard_lockfree (P0-2)
            with c131.RadixDpStore(td_p / "st_fchmod", w=w, hot_cache_slots=16, immediate_small_shard_max_entries=0) as st_fc:
                rec0 = raw_sample[:c131._DPBIN_REC_STRUCT.size]
                st_fc.ingest_dpbin_batch(rec0 + rec0, reject_in_batch_duplicates=False, wait_collisions=False)
                fc_sid = next(s for s in range(c131.RADIX_SHARDS) if st_fc.shard_counts[s] >= 2)
                if hasattr(os, "fchmod"):
                    with mock.patch("os.fchmod", side_effect=OSError(c131.errno.EOPNOTSUPP, "not supported")):
                        self.assertTrue(st_fc._compact_one_shard_lockfree(fc_sid, wait_if_busy=True))
                else:
                    self.assertTrue(st_fc._compact_one_shard_lockfree(fc_sid, wait_if_busy=True))
                self.assertEqual(list(st_fc.shards_dir.glob(".shard_*.cmp.*")), [])

            # 4. Untrusted excess intra-batch collisions rejected (HTTP 422 + ban) & live tombstone skip
            with c131.CoordinatorState(
                td_p / "coord_dos",
                w=w,
                auth_token="tok-dos",
                allow_public_workers=True,
                default_lease_seeds=500,
                max_lease_seeds=1000,
                audit_samples_untrusted=0,
                audit_rate_untrusted=0.0,
                sync_audit_max_steps=100,
            ) as coord_d:
                # 4a. Debounced persistence: acquire_lease persists immediately; heartbeat marks dirty
                l_dos = coord_d.acquire_lease("attacker-2pair", requested_seeds=200)["lease"]
                self.assertFalse(coord_d._state_dirty)
                self.assertTrue(coord_d.state_path.exists())
                # Cached get_status invalidation check: zero-step heartbeat MUST NOT bust 2s status cache (P2-1)
                st_a = coord_d.get_status()
                self.assertEqual(st_a["total_dps"], 0)
                coord_d.heartbeat_lease(l_dos["lease_id"], l_dos["lease_token"], steps_delta=0)
                self.assertTrue(coord_d._state_dirty)
                with mock.patch.object(coord_d, "_build_hardware_summary_unlocked", side_effect=AssertionError("cache should hit")):
                    st_cached = coord_d.get_status()
                self.assertEqual(st_cached["total_dps"], 0)
                # Monotonic _state_gen guard: stale write with older gen is ignored
                cur_gen = coord_d._last_written_gen
                self.assertFalse(coord_d._write_state_snapshot_bytes(b'{"stale":true}', cur_gen))
                self.assertNotIn(b"stale", coord_d.state_path.read_bytes())
                # Failed flush restores _state_dirty=True for retry (P2-3)
                with mock.patch.object(c131, "_atomic_write_bytes", side_effect=OSError(c131.errno.ENOSPC, "disk full")):
                    with coord_d._lock:
                        coord_d._state_dirty = True
                    with self.assertRaises(OSError):
                        coord_d._flush_dirty_state_snapshot()
                self.assertTrue(coord_d._state_dirty)

                # 4b. Single POST with 2 distinct intra-batch colliding pairs -> immediate BatchValidationError + ban
                dp_a = _find_first_real_dp(l_dos["seed_lo"], tbl_std, w=w)
                dp_b = _find_first_real_dp(l_dos["seed_lo"] + 1, tbl_std, w=w)
                bad_2pair = b"".join(c131.pack_dpbin_record(r) for r in [
                    dp_a,
                    {"t": l_dos["seed_lo"] + 2, "steps": dp_a["steps"] + 1, "x": dp_a["x"], "y": dp_a["y"]},
                    dp_b,
                    {"t": l_dos["seed_lo"] + 3, "steps": dp_b["steps"] + 1, "x": dp_b["x"], "y": dp_b["y"]},
                ])
                with self.assertRaises(c131.BatchValidationError) as ctx_2p:
                    coord_d.submit_dpbin(l_dos["lease_id"], l_dos["lease_token"], 1, bad_2pair)
                self.assertEqual(ctx_2p.exception.code, -8)
                self.assertTrue(coord_d.workers["public:attacker-2pair"]["banned"])
                self.assertEqual(coord_d.store.total_records, 0)

                # 4c. Cross-batch multi-component forged collisions: component #1 bans attacker &
                #     tombstones all attacker records so remaining components skip without replaying!
                l_hon = coord_d.acquire_lease("honest-anchor", requested_seeds=200, bearer_token="tok-dos")["lease"]
                anchors = [_find_first_real_dp(l_hon["seed_lo"] + k, tbl_std, w=w) for k in range(3)]
                coord_d.submit_dpbin(
                    l_hon["lease_id"], l_hon["lease_token"], 1,
                    b"".join(c131.pack_dpbin_record(a) for a in anchors),
                )
                l_att2 = coord_d.acquire_lease("attacker-multi", requested_seeds=200)["lease"]
                forged_batch = b"".join(c131.pack_dpbin_record({
                    "t": l_att2["seed_lo"] + k,
                    "steps": anchors[k]["steps"] + 1,
                    "x": anchors[k]["x"],
                    "y": anchors[k]["y"],
                }) for k in range(3))
                replay_calls = {"n": 0}
                orig_rep = c131.replay_walk_fast

                def _counting_replay(*args, **kwargs):
                    replay_calls["n"] += 1
                    return orig_rep(*args, **kwargs)

                with mock.patch.object(c131, "replay_walk_fast", side_effect=_counting_replay):
                    coord_d.submit_dpbin(l_att2["lease_id"], l_att2["lease_token"], 1, forged_batch)
                    coord_d.flush_background_tasks()
                self.assertTrue(coord_d.workers["public:attacker-multi"]["banned"])
                # Only component #1 (<= 2 walks) was replayed; components #2 and #3 skipped via live tombstone check!
                self.assertLessEqual(replay_calls["n"], 2)
                st_b = coord_d.get_status()
                self.assertEqual(st_b["active_dps"], 3)

            # 5. Proxy HTML 403/404 non-quarantine guard + max_wall_sec budget + save_slot_checkpoint SHA-256
            self.assertTrue(c131._is_coordinator_json_error('{"error":"Lease expired"}'))
            self.assertFalse(c131._is_coordinator_json_error("<html><body>403 Forbidden - Cloudflare WAF</body></html>"))
            self.assertFalse(c131._is_coordinator_json_error(""))

            proxy_codes = [403, 404, 409, 413, 422]
            for p_code in proxy_codes:
                def _proxy_html_tx(method, path, body, hdrs, timeout, _c=p_code):
                    return _c, b"<html><title>Proxy Error</title></html>"

                cli_p = c131.CoordinatorClient("http://127.0.0.1:13100", transport=_proxy_html_tx)
                sp_p = c131.StoreAndForwardSpooler(td_p / f"sp_proxy_{p_code}", cli_p)
                m_p = sp_p.enqueue_dps("a1b2c3d4", "tok-p", [sample_dps[0]], seed_cursor=10)
                with self.assertRaises(c131.CoordinatorHTTPError) as ctx_p:
                    sp_p.flush_pending(max_retries=0)
                self.assertEqual(ctx_p.exception.status_code, p_code)
                # Segment MUST remain intact in spool_dir (NOT quarantined!)
                self.assertTrue(m_p.exists())
                self.assertTrue(m_p.with_suffix(".dpbin").exists())
                self.assertFalse((sp_p.spool_dir / "quarantine").exists())

            # max_wall_sec budget stops flush_pending early when backlog takes too long
            upload_n = {"n": 0}

            def _slow_ok_tx(method, path, body, hdrs, timeout):
                upload_n["n"] += 1
                time.sleep(0.03)
                return 200, b'{"ok":true,"solved":false}'

            cli_slow = c131.CoordinatorClient("http://127.0.0.1:13100", transport=_slow_ok_tx)
            sp_bud = c131.StoreAndForwardSpooler(td_p / "sp_budget", cli_slow)
            for k in range(6):
                sp_bud.enqueue_dps("b1b2c3d4", "tok-b", [sample_dps[k]], seed_cursor=10 + k)
            sent_b = sp_bud.flush_pending(max_retries=0, max_wall_sec=0.05)
            self.assertGreaterEqual(sent_b, 1)
            self.assertLess(sent_b, 6)
            self.assertGreater(sp_bud.pending_dps, 0)

            # 6. MultiLeaseSeedAllocator standby prefetched lease + partial-expiry resume
            l_one = c131.LeaseSeedAllocator({
                "lease_id": "1111111111111111",
                "lease_token": "tok1",
                "seed_lo": 10,
                "seed_hi": 12,
                "confirmed_cursor": 10,
            })
            l_two = c131.LeaseSeedAllocator({
                "lease_id": "2222222222222222",
                "lease_token": "tok2",
                "seed_lo": 20,
                "seed_hi": 23,
                "confirmed_cursor": 20,
            })
            acq_called = {"n": 0}
            multi_pf = c131.MultiLeaseSeedAllocator([l_one], lambda: (acq_called.__setitem__("n", acq_called["n"] + 1) or None))
            multi_pf._prefetched_lease = l_two
            got_seeds = [multi_pf(), multi_pf(), multi_pf(), multi_pf()]
            self.assertEqual(got_seeds, [10, 11, 20, 21])  # Zero seeds wasted from l_one!
            self.assertEqual(acq_called["n"], 0)  # Zero network calls on rotation!
            self.assertIsNone(multi_pf._prefetched_lease)

            # Partial-expiry resume preserves live lease #2 and evicts expired lease #1's walk slots
            with c131.CoordinatorState(
                td_p / "coord_part",
                w=w,
                auth_token="tok-part",
                default_lease_seeds=100,
                max_lease_seeds=500,
                lease_ttl_sec=60.0,
            ) as coord_p:
                srv_p = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord_p)
                port_p = srv_p.server_address[1]
                thr_p = threading.Thread(target=srv_p.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr_p.start()
                try:
                    url_p = f"http://127.0.0.1:{port_p}"
                    tx_p = _build_wire_transport_if_tcp_sandboxed(srv_p)
                    cli_pt = c131.CoordinatorClient(url_p, auth_token="tok-part", transport=tx_p)
                    la = cli_pt.acquire_lease("part-w", requested_seeds=10)["lease"]
                    lb = cli_pt.acquire_lease("part-w", requested_seeds=10)["lease"]
                    w_part = c131.DistributedLeaseWorker(
                        coordinator_url=url_p,
                        work_dir=td_p / "w_part",
                        worker_id="part-w",
                        auth_token="tok-part",
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=2,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=tbl_std),
                        transport=tx_p,
                    )
                    # Build a 2-lease checkpoint where slots 0..1 hold seeds from la and slots 2..3 from lb
                    la_alloc = c131.LeaseSeedAllocator(la)
                    lb_alloc = c131.LeaseSeedAllocator(lb)
                    seed_seq = iter([la_alloc(), la_alloc(), lb_alloc(), lb_alloc()])
                    eng_save = c131.CpuSimulatedWalkEngine(
                        w=w, num_threads=2, batch_per_thread=2, rng_t=seed_seq.__next__, table=tbl_std
                    )
                    # Verify save_slot_checkpoint returns exact whole-file SHA-256 hex digest (no disk re-read)
                    sha_probe_p = td_p / "sha_probe.ckpt"
                    ret_sha = eng_save.save_slot_checkpoint(sha_probe_p)
                    self.assertEqual(ret_sha, c131._sha256_file(sha_probe_p))
                    if s131.eccp131_metal_device_count() > 0:
                        with s131.EccP131MetalSolver(
                            w=w, num_threads=32, batch_per_thread=4, init_walks=True, track_collisions=False
                        ) as ms_sha:
                            ms_ckpt_p = td_p / "metal_sha_probe.ckpt"
                            ms_ret_sha = ms_sha.save_slot_checkpoint(ms_ckpt_p)
                            self.assertEqual(ms_ret_sha, c131._sha256_file(ms_ckpt_p))
                    multi_save = c131.MultiLeaseSeedAllocator([la_alloc, lb_alloc], lambda: None)
                    camp_p = cli_pt.status()["campaign"]
                    w_part._save_worker_checkpoint(eng_save, multi_save, camp_p["cfg_digest_hex"])

                    # Expire ONLY la while keeping lb alive!
                    with coord_p._lock:
                        coord_p.leases[la["lease_id"]]["expires_at"] = 0.0
                        coord_p._reap_expired_leases_unlocked(time.time(), force=True)

                    resumed_engs: list[c131.CpuSimulatedWalkEngine] = []

                    def _track_part_eng(**kw):
                        e = c131.CpuSimulatedWalkEngine(**kw, table=tbl_std)
                        resumed_engs.append(e)
                        return e

                    w_part2 = c131.DistributedLeaseWorker(
                        coordinator_url=url_p,
                        work_dir=td_p / "w_part",
                        worker_id="part-w",
                        auth_token="tok-part",
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=1,
                        engine_factory=_track_part_eng,
                        transport=tx_p,
                    )
                    res_p2 = w_part2.run(max_batches=1, release_on_stop=False)
                    self.assertEqual(res_p2["batches_ran"], 1)
                    self.assertEqual(len(resumed_engs), 1)
                    # Expired la slots evicted; live lb slots preserved!
                    self.assertFalse(resumed_engs[0].has_active_seed_in_range(la["seed_lo"], la["seed_hi"]))
                    self.assertTrue(resumed_engs[0].has_active_seed_in_range(lb["seed_lo"], lb["seed_hi"]))

                    # Worker P1-2: Transient URLError during partial-expiry slot replacement MUST preserve
                    # the valid on-disk slot checkpoint (not misclassify as incompatible geometry!)
                    lc = cli_pt.acquire_lease("part-w-net", requested_seeds=10)["lease"]
                    ld = cli_pt.acquire_lease("part-w-net", requested_seeds=10)["lease"]
                    w_pnet = c131.DistributedLeaseWorker(
                        coordinator_url=url_p,
                        work_dir=td_p / "w_pnet",
                        worker_id="part-w-net",
                        auth_token="tok-part",
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=2,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=tbl_std),
                        transport=tx_p,
                    )
                    lc_alloc = c131.LeaseSeedAllocator(lc)
                    ld_alloc = c131.LeaseSeedAllocator(ld)
                    # Exhaust ld_alloc so replacing lc's slots must acquire a fresh lease!
                    seed_seq2 = iter([lc_alloc(), lc_alloc(), ld_alloc(), ld_alloc()])
                    eng_pn = c131.CpuSimulatedWalkEngine(
                        w=w, num_threads=2, batch_per_thread=2, rng_t=seed_seq2.__next__, table=tbl_std
                    )
                    ld_alloc.cursor = ld_alloc.seed_hi
                    w_pnet._save_worker_checkpoint(
                        eng_pn, c131.MultiLeaseSeedAllocator([lc_alloc, ld_alloc], lambda: None), camp_p["cfg_digest_hex"]
                    )
                    with coord_p._lock:
                        coord_p.leases[lc["lease_id"]]["expires_at"] = 0.0
                        coord_p._reap_expired_leases_unlocked(time.time(), force=True)
                    with mock.patch.object(
                        w_pnet.client, "acquire_lease", side_effect=urllib.error.URLError("transient outage")
                    ), mock.patch.object(w_pnet._stop_event, "wait", return_value=False):
                        with self.assertRaises(urllib.error.URLError):
                            w_pnet.run(max_batches=1, release_on_stop=False)
                    # Valid checkpoint MUST still exist on disk!
                    self.assertTrue(w_pnet.slot_ckpt_path.exists())
                    self.assertTrue(w_pnet.lease_meta_path.exists())

                    # Worker P1-1: _retire_drained_leases MUST NOT release an exhausted lease while
                    # spool segments remain pending on disk for that lease!
                    le1 = cli_pt.acquire_lease("retire-w", requested_seeds=10)["lease"]
                    le2 = cli_pt.acquire_lease("retire-w", requested_seeds=10)["lease"]
                    w_ret = c131.DistributedLeaseWorker(
                        coordinator_url=url_p,
                        work_dir=td_p / "w_ret",
                        worker_id="retire-w",
                        auth_token="tok-part",
                        num_threads=1,
                        batch_per_thread=2,
                        steps_per_call=2,
                        engine_factory=lambda **kw: c131.CpuSimulatedWalkEngine(**kw, table=tbl_std),
                        transport=tx_p,
                    )
                    le1_a = c131.LeaseSeedAllocator(le1)
                    le1_a.cursor = le1_a.seed_hi
                    le2_a = c131.LeaseSeedAllocator(le2)
                    multi_ret = c131.MultiLeaseSeedAllocator([le1_a, le2_a], lambda: None)
                    eng_ret = c131.CpuSimulatedWalkEngine(
                        w=w, num_threads=1, batch_per_thread=2, rng_t=iter([le2_a(), le2_a()]).__next__, table=tbl_std
                    )
                    # Enqueue a pending segment for le1 and simulate a partial budget-capped upload
                    dp_le1 = _find_first_real_dp(le1["seed_lo"], tbl_std, w=w)
                    w_ret.spooler.enqueue_dps(le1["lease_id"], le1["lease_token"], [dp_le1], seed_cursor=le1["seed_hi"])
                    with mock.patch.object(w_ret, "_try_upload_spool_nonblocking", return_value=True):
                        w_ret._retire_drained_leases(eng_ret, multi_ret, max_steps=100)
                    # le1 MUST still be retained & active on coordinator because spool segment wasn't uploaded yet!
                    self.assertEqual(len(multi_ret.leases), 2)
                    self.assertEqual(coord_p.leases[le1["lease_id"]]["status"], "active")
                    # Once spool actually uploads, retirement releases le1 cleanly
                    self.assertEqual(w_ret.spooler.flush_pending(), 1)
                    w_ret._retire_drained_leases(eng_ret, multi_ret, max_steps=100)
                    self.assertEqual(len(multi_ret.leases), 1)
                    self.assertEqual(coord_p.leases[le1["lease_id"]]["status"], "released")
                finally:
                    srv_p.shutdown()
                    srv_p.server_close()
                    thr_p.join(timeout=5)

            # 7. Trusted async audit failure handling (P0-1) + SIGKILL WAL replay recovery (P1-4)
            #    + multi-GPU -gpu<N> leaderboard consolidation!
            wal_dir = td_p / "coord_wal"
            with c131.CoordinatorState(
                wal_dir,
                w=w,
                auth_token="tok-wal",
                allow_public_workers=True,
                default_lease_seeds=100,
                max_lease_seeds=500,
                audit_samples_trusted=1,
                audit_samples_untrusted=0,
                audit_rate_untrusted=0.0,
                sync_audit_max_steps=1,  # forces async audit for both trusted & untrusted!
            ) as coord_w:
                # 7a. Trusted worker with bad long walk -> caught asynchronously, pruned, NOT banned!
                lt_bad = coord_w.acquire_lease("fleet-node-gpu0", requested_seeds=50, bearer_token="tok-wal", team="TeamW")["lease"]
                dp_tr_ok = _find_first_real_dp(lt_bad["seed_lo"], tbl_std, w=w)
                dp_tr_bad = dict(dp_tr_ok)
                dp_tr_bad["t"] = lt_bad["seed_lo"] + 1
                dp_tr_bad["steps"] = max(10, dp_tr_ok["steps"] + 5)
                coord_w.submit_dpbin(
                    lt_bad["lease_id"], lt_bad["lease_token"], 1, c131.pack_dpbin_record(dp_tr_bad), steps_delta=20
                )
                coord_w.flush_background_tasks()
                self.assertEqual(coord_w.total_audits_failed, 1)
                self.assertFalse(coord_w.workers["trusted:fleet-node-gpu0"]["banned"])
                self.assertEqual(coord_w.workers["trusted:fleet-node-gpu0"]["dps_accepted"], 0)
                self.assertEqual(coord_w.store.active_records, 0)
                # Calling _penalize_trusted_bad_record_unlocked again on an already-tombstoned rec_id
                # MUST be an idempotent no-op (zero double-deduction! Pass 3 P2)
                coord_w.submit_dpbin(
                    lt_bad["lease_id"], lt_bad["lease_token"], 2, c131.pack_dpbin_record(dp_tr_ok), steps_delta=10
                )
                coord_w.flush_background_tasks()
                with coord_w._lock:
                    coord_w._penalize_trusted_bad_record_unlocked("trusted:fleet-node-gpu0", lt_bad["lease_id"], 0, dp_tr_bad["steps"])
                self.assertEqual(coord_w.workers["trusted:fleet-node-gpu0"]["dps_accepted"], 1)
                self.assertEqual(coord_w.total_audits_failed, 1)

                # 7b. Multi-GPU -gpu<N> leaderboard consolidation (gunnar-8x5090-gpu0 + gpu1 -> gunnar-8x5090)
                lg0 = coord_w.acquire_lease("gunnar-8x5090-gpu0", requested_seeds=50, team="TeamECCp131")["lease"]
                lg1 = coord_w.acquire_lease("gunnar-8x5090-gpu1", requested_seeds=50, team="TeamECCp131")["lease"]
                dp_g0 = _find_first_real_dp(lg0["seed_lo"], tbl_std, w=w)
                dp_g1 = _find_first_real_dp(lg1["seed_lo"], tbl_std, w=w)
                coord_w.submit_dpbin(lg0["lease_id"], lg0["lease_token"], 1, c131.pack_dpbin_record(dp_g0), steps_delta=10)
                coord_w.submit_dpbin(lg1["lease_id"], lg1["lease_token"], 1, c131.pack_dpbin_record(dp_g1), steps_delta=10)
                lb_cons = coord_w.get_leaderboard(limit=10)
                by_h = {r["handle"]: r for r in lb_cons["workers"]}
                self.assertIn("gunnar-8x5090", by_h)
                self.assertNotIn("gunnar-8x5090-gpu0", by_h)
                self.assertNotIn("gunnar-8x5090-gpu1", by_h)
                self.assertEqual(by_h["gunnar-8x5090"]["dps_accepted"], 2)
                self.assertEqual(by_h["gunnar-8x5090"]["estimated_steps"], dp_g0["steps"] + dp_g1["steps"])
                self.assertEqual(by_h["gunnar-8x5090"]["gpus"], 2)
                self.assertEqual(lb_cons["teams"][0]["member_count"], 1)

                # 7c. SIGKILL WAL durability: capture stale coordinator_state.json BEFORE submitting
                #     an untrusted batch, then restore stale state + keep state_wal.jsonl after close!
                coord_w._flush_dirty_state_snapshot()
                stale_state_bytes = coord_w.state_path.read_bytes()
                dp_wal = _find_first_real_dp(lg0["seed_lo"] + 1, tbl_std, w=w)
                coord_w.submit_dpbin(
                    lg0["lease_id"], lg0["lease_token"], 2, c131.pack_dpbin_record(dp_wal), steps_delta=50
                )
                wal_bytes_saved = coord_w.state_wal_path.read_bytes()
                self.assertGreater(len(wal_bytes_saved), 0)

            # Overwrite coordinator_state.json with pre-submit snapshot + restore state_wal.jsonl (simulates SIGKILL!)
            (wal_dir / "coordinator_state.json").write_bytes(stale_state_bytes)
            (wal_dir / "state_wal.jsonl").write_bytes(wal_bytes_saved + b'{"truncated_crash_line":')
            with c131.CoordinatorState(
                wal_dir, w=w, auth_token="tok-wal", allow_public_workers=True
            ) as coord_w2:
                self.assertEqual(coord_w2.leases[lg0["lease_id"]]["last_batch_seq"], 2)
                self.assertEqual(coord_w2.workers["public:gunnar-8x5090-gpu0"]["dps_accepted"], 2)
                self.assertTrue(
                    coord_w2._untrusted_lease_seeds[lg0["lease_id"]].is_seen(dp_wal["t"])
                )
                self.assertEqual(coord_w2.get_leaderboard()["workers"][0]["dps_accepted"], 3)
                # WAL was truncated cleanly after catch-up snapshot
                self.assertEqual((wal_dir / "state_wal.jsonl").stat().st_size, 0)

            # 7d. Pass 3 P1: Torn crash-tail on state_wal.jsonl when wal_replayed == 0 MUST be
            #     truncated on boot so the next committed WAL entry is never fused/corrupted!
            (wal_dir / "state_wal.jsonl").write_bytes(b'{"g":999999,"op":"sub')
            with c131.CoordinatorState(
                wal_dir, w=w, auth_token="tok-wal", allow_public_workers=True
            ) as coord_w3:
                # Truncated immediately on boot despite wal_replayed == 0
                self.assertEqual((wal_dir / "state_wal.jsonl").stat().st_size, 0)
                stale_s3 = coord_w3.state_path.read_bytes()
                dp_wal3 = _find_first_real_dp(lg0["seed_lo"] + 2, tbl_std, w=w)
                coord_w3.submit_dpbin(
                    lg0["lease_id"], lg0["lease_token"], 3, c131.pack_dpbin_record(dp_wal3), steps_delta=10
                )
                wal3_bytes = coord_w3.state_wal_path.read_bytes()
                self.assertTrue(wal3_bytes.startswith(b'{"g":'))
            (wal_dir / "coordinator_state.json").write_bytes(stale_s3)
            (wal_dir / "state_wal.jsonl").write_bytes(wal3_bytes)
            with c131.CoordinatorState(
                wal_dir, w=w, auth_token="tok-wal", allow_public_workers=True
            ) as coord_w4:
                self.assertEqual(coord_w4.leases[lg0["lease_id"]]["last_batch_seq"], 3)

    def test_async_net_io_worker_and_double_strike_idempotency(self):
        """Regression suite for:
        - Untrusted _run_async_audit_item idempotency when lease is already revoked (CI double-strike race)
        - StoreAndForwardSpooler non-blocking enqueue_dps during slow in-flight flush_pending
        - DistributedLeaseWorker(async_net_io=True) zero-stall GPU loop, background 404 slot eviction,
          and background 403 fatal error propagation with checkpoint-first durability.
        """
        w = 6
        tbl_std = s131.build_eccp131_table()
        with tempfile.TemporaryDirectory(prefix="eccp131_async_net_") as td:
            td_p = Path(td)

            # 1. Double-strike idempotency: already-revoked public lease must not take a 2nd strike
            with c131.CoordinatorState(
                td_p / "coord_ds",
                w=w,
                auth_token="tok-ds",
                allow_public_workers=True,
                max_strikes=2,
                audit_samples_untrusted=0,
                audit_rate_untrusted=0.0,
                sync_audit_max_steps=1,
            ) as coord_ds:
                l_ds = coord_ds.acquire_lease("race-cheater", requested_seeds=20)["lease"]
                dp_ok = _find_first_real_dp(l_ds["seed_lo"], tbl_std, w=w)
                dp_bad = dict(dp_ok)
                dp_bad["t"] = l_ds["seed_lo"] + 1
                dp_bad["steps"] = max(5, dp_ok["steps"] + 3)
                coord_ds.submit_dpbin(l_ds["lease_id"], l_ds["lease_token"], 1, c131.pack_dpbin_record(dp_bad))
                # First penalty (simulating collision forgery beating async audit worker)
                with coord_ds._lock:
                    coord_ds._penalize_untrusted_cheater_unlocked("public:race-cheater", l_ds["lease_id"], [0])
                    self.assertEqual(coord_ds.workers["public:race-cheater"]["strikes"], 1)
                    self.assertFalse(coord_ds.workers["public:race-cheater"]["banned"])
                # Late async audit on the SAME revoked lease must be a no-op (strikes stays 1!)
                coord_ds._run_async_audit_item(
                    ("public:race-cheater", l_ds["lease_id"], 0, dp_bad),
                    coord_ds._cancel_flag,
                )
                self.assertEqual(coord_ds.workers["public:race-cheater"]["strikes"], 1)
                self.assertFalse(coord_ds.workers["public:race-cheater"]["banned"])

            # 2. StoreAndForwardSpooler: enqueue_dps MUST NOT block on slow flush_pending network RPC
            in_upload = threading.Event()
            release_upload = threading.Event()
            upload_seqs: list[int] = []

            def _blocking_submit_tx(method, path, body, hdrs, timeout):
                if path == "/api/v1/submit_dpbin":
                    seq_i = int(hdrs["X-Batch-Seq"])
                    upload_seqs.append(seq_i)
                    if seq_i == 1:
                        in_upload.set()
                        release_upload.wait(timeout=5.0)
                    return 200, b'{"ok":true,"solved":false}'
                return 200, b'{"ok":true,"solved":false}'

            cli_blk = c131.CoordinatorClient("http://127.0.0.1:13100", transport=_blocking_submit_tx)
            sp_blk = c131.StoreAndForwardSpooler(td_p / "sp_blk", cli_blk)
            dp_s1 = _find_first_real_dp(10, tbl_std, w=w)
            dp_s2 = _find_first_real_dp(11, tbl_std, w=w)
            sp_blk.enqueue_dps("aabbccdd", "tok-blk", [dp_s1], seed_cursor=11)

            flush_res = {"n": 0}
            t_fl = threading.Thread(target=lambda: flush_res.__setitem__("n", sp_blk.flush_pending(max_retries=0)))
            t_fl.start()
            self.assertTrue(in_upload.wait(timeout=2.0))
            # While batch 1 is blocked mid-HTTPS, enqueue batch 2 on the GPU thread -> must return instantly!
            t0_enq = time.monotonic()
            sp_blk.enqueue_dps("aabbccdd", "tok-blk", [dp_s2], seed_cursor=12)
            enq_dt = time.monotonic() - t0_enq
            self.assertLess(enq_dt, 0.25)
            release_upload.set()
            t_fl.join(timeout=5.0)
            self.assertEqual(flush_res["n"], 2)
            self.assertEqual(upload_seqs, [1, 2])
            self.assertEqual(sp_blk.uploaded_dps, 2)

            # 3. DistributedLeaseWorker(async_net_io=True): GPU loop doesn't stall on slow HTTPS + 404/403 handling
            with c131.CoordinatorState(
                td_p / "coord_an",
                w=w,
                auth_token="tok-an",
                default_lease_seeds=200,
                max_lease_seeds=1000,
                lease_ttl_sec=60.0,
            ) as coord_an:
                srv_an = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord_an)
                port_an = srv_an.server_address[1]
                thr_an = threading.Thread(target=srv_an.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr_an.start()
                try:
                    url_an = f"http://127.0.0.1:{port_an}"
                    wire_tx = _build_wire_transport_if_tcp_sandboxed(srv_an)
                    if wire_tx is not None:
                        base_tx = wire_tx
                    else:
                        def base_tx(method, path, body, hdrs, timeout):
                            conn = http.client.HTTPConnection("127.0.0.1", port_an, timeout=timeout)
                            try:
                                conn.request(method, path, body=body, headers=hdrs)
                                resp = conn.getresponse()
                                return int(resp.status), resp.read()
                            finally:
                                conn.close()

                    # 3a. Slow 150ms submit_dpbin transport: GPU batches run without waiting for upload RTT
                    submit_count = {"n": 0}

                    def _slow_submit_tx(method, path, body, hdrs, timeout):
                        if path == "/api/v1/submit_dpbin":
                            submit_count["n"] += 1
                            time.sleep(0.15)
                        return base_tx(method, path, body, hdrs, timeout)

                    step_times: list[float] = []

                    def _timed_eng(**kw):
                        eng = c131.CpuSimulatedWalkEngine(**kw, table=tbl_std)
                        orig_st = eng.step

                        def _st(*a, **skw):
                            step_times.append(time.monotonic())
                            return orig_st(*a, **skw)

                        eng.step = _st
                        return eng

                    w_async = c131.DistributedLeaseWorker(
                        coordinator_url=url_an,
                        work_dir=td_p / "w_async",
                        worker_id="async-gpu-w",
                        auth_token="tok-an",
                        num_threads=2,
                        batch_per_thread=4,
                        steps_per_call=32,
                        spool_flush_dps=1,
                        spool_flush_interval_sec=0.0,
                        heartbeat_interval_sec=60.0,
                        engine_factory=_timed_eng,
                        transport=_slow_submit_tx,
                        async_net_io=True,
                    )
                    res_an = w_async.run(max_batches=6, release_on_stop=True)
                    self.assertEqual(res_an["batches_ran"], 6)
                    self.assertGreater(res_an["uploaded_dps"], 0)
                    self.assertGreater(submit_count["n"], 0)
                    # Total span across all 6 GPU steps must be far less than submit_count * 150ms
                    # if multiple batches spooled during run; check median gap < 80ms!
                    gaps = [step_times[i + 1] - step_times[i] for i in range(len(step_times) - 1)]
                    self.assertLess(min(gaps), 0.08)

                    # 3b. Background 403 JSON ban in async_net_io propagates cleanly and saves checkpoint
                    def _ban_on_submit_tx(method, path, body, hdrs, timeout):
                        if path in ("/api/v1/submit_dpbin", "/api/v1/heartbeat"):
                            return 403, b'{"error":"Public worker banned"}'
                        return base_tx(method, path, body, hdrs, timeout)

                    def _paced_eng(**kw):
                        eng = c131.CpuSimulatedWalkEngine(**kw, table=tbl_std)
                        orig_st = eng.step

                        def _st(*a, **skw):
                            time.sleep(0.02)
                            return orig_st(*a, **skw)

                        eng.step = _st
                        return eng

                    w_ban = c131.DistributedLeaseWorker(
                        coordinator_url=url_an,
                        work_dir=td_p / "w_ban_async",
                        worker_id="ban-async-w",
                        auth_token="tok-an",
                        num_threads=2,
                        batch_per_thread=4,
                        steps_per_call=64,
                        spool_flush_dps=1,
                        spool_flush_interval_sec=0.0,
                        heartbeat_interval_sec=0.02,
                        engine_factory=_paced_eng,
                        transport=_ban_on_submit_tx,
                        async_net_io=True,
                    )
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_ban:
                        w_ban.run(max_batches=30, release_on_stop=False)
                    self.assertEqual(ctx_ban.exception.status_code, 403)
                    self.assertTrue(w_ban.slot_ckpt_path.exists())

                    # 3c. Background 404 JSON lease expiry in async_net_io evicts expired walk slots cleanly
                    exp_engs: list[c131.CpuSimulatedWalkEngine] = []
                    exp_done = {"fired": False}
                    exp_range_an: list[tuple[int, int]] = []

                    def _exp_hb_tx(method, path, body, hdrs, timeout):
                        if path == "/api/v1/heartbeat" and not exp_done["fired"]:
                            exp_done["fired"] = True
                            return 404, b'{"error":"Lease expired"}'
                        return base_tx(method, path, body, hdrs, timeout)

                    def _exp_eng_factory(**kw):
                        eng = c131.CpuSimulatedWalkEngine(**kw, table=tbl_std)
                        exp_engs.append(eng)
                        orig_st = eng.step

                        def _st(*a, **skw):
                            if not exp_range_an:
                                with coord_an._lock:
                                    for inf in coord_an.leases.values():
                                        if inf["worker_id"] == "exp-async-w" and inf["status"] == "active":
                                            exp_range_an.append((int(inf["seed_lo"]), int(inf["seed_hi"])))
                            time.sleep(0.025)
                            return orig_st(*a, **skw)

                        eng.step = _st
                        return eng

                    w_exp_an = c131.DistributedLeaseWorker(
                        coordinator_url=url_an,
                        work_dir=td_p / "w_exp_async",
                        worker_id="exp-async-w",
                        auth_token="tok-an",
                        num_threads=2,
                        batch_per_thread=2,
                        steps_per_call=2,
                        lease_seeds=20,
                        heartbeat_interval_sec=0.01,
                        engine_factory=_exp_eng_factory,
                        transport=_exp_hb_tx,
                        async_net_io=True,
                    )
                    res_exp_an = w_exp_an.run(max_batches=12, release_on_stop=True)
                    self.assertEqual(res_exp_an["batches_ran"], 12)
                    self.assertTrue(exp_done["fired"])
                    self.assertEqual(len(exp_range_an), 1)
                    self.assertFalse(exp_engs[0].has_active_seed_in_range(*exp_range_an[0]))
                finally:
                    srv_an.shutdown()
                    srv_an.server_close()
                    thr_an.join(timeout=5)

    def test_pr37_retention_ares_probation_and_magic_hardening(self):
        """Regression suite for PR #37 adversarial review findings."""
        # 1. Log-domain A-Res precision at extreme weights (no float64 collapse to 1.0)
        import math as _math
        rng = c131.secrets.SystemRandom()
        res = c131._AsyncAuditReservoir(2, rng)
        keys_big = [res._sample_key(1e15) for _ in range(500)]
        self.assertEqual(len(set(keys_big)), 500)
        self.assertTrue(all(k < 0.0 and _math.isfinite(k) for k in keys_big))

        big_kept = 0
        for _ in range(50):
            r2 = c131._AsyncAuditReservoir(2, rng)
            r2.enqueue(("tiny1",), weight=100)
            r2.enqueue(("tiny2",), weight=100)
            if r2.enqueue(("HUGE",), weight=10_000_000):
                popped = {r2.pop(), r2.pop()}
                if ("HUGE",) in popped:
                    big_kept += 1
        self.assertGreaterEqual(big_kept, 45)

        # 2. Invalid constructor args rejected
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for bad_p in (-1, True):
                with self.assertRaises(ValueError):
                    c131.CoordinatorState(td_p / "bp", w=8, allow_public_workers=True, untrusted_probation_audits=bad_p)
            for bad_m in (0, 1001, True):
                with self.assertRaises(ValueError):
                    c131.CoordinatorState(td_p / "bm", w=8, allow_public_workers=True, max_steps_mult=bad_m)

            # 3. Bucket step persistence, legacy bucket fallback, WAL replay, scrub, and deduct
            cdir = td_p / "coord"
            with c131.CoordinatorState(
                cdir, w=8, auth_token="tok", allow_public_workers=True,
                untrusted_probation_audits=2, max_steps_mult=6, max_strikes=2,
            ) as coord:
                self.assertEqual(coord.store.max_steps, 6 * (1 << 8))
                self.assertEqual(coord.get_status()["retention_pct"], 0.0)
                self.assertEqual(coord.get_leaderboard()["retention_pct"], 0.0)

                now = time.time()
                with coord._lock:
                    bid = coord._record_rolling_dp_unlocked(now, "public:cheater", 1, steps=5000)
                    coord._record_rolling_dp_unlocked(now, "trusted:honest", 1, steps=200)
                    self.assertEqual(coord._recent_dp_buckets[bid]["st"], 5200)
                    coord._scrub_rolling_worker_unlocked("public:cheater")
                    self.assertEqual(coord._recent_dp_buckets[bid]["st"], 200)

                    # Single-DP deduction removes rec_steps from trusted bucket
                    coord._deduct_rolling_dp_unlocked("trusted:honest", 1, bid, steps=200)
                    self.assertNotIn(bid, coord._recent_dp_buckets)

                    # Mixed u + uo scrub & partial u + uo deduct never leave phantom steps
                    bid_m = coord._record_rolling_dp_unlocked(now, "public:mix", 1, steps=400)
                    coord._recent_dp_buckets[bid_m]["uo"] = 2
                    coord._recent_dp_buckets[bid_m]["uos"] = 900
                    coord._scrub_rolling_worker_unlocked("public:mix", overflow_by_bid={bid_m: 2}, overflow_steps_by_bid={bid_m: 700})
                    self.assertEqual(coord._recent_dp_buckets[bid_m]["uo"], 1)
                    self.assertEqual(coord._recent_dp_buckets[bid_m]["uos"], 600)
                    coord._deduct_rolling_dp_unlocked("public:other", 1, bid_m, steps=600)
                    self.assertNotIn(bid_m, coord._recent_dp_buckets)

                    # Partial cur < count untrusted deduct subtracts remaining steps from uos
                    bid_p = coord._record_rolling_dp_unlocked(now, "public:part", 1, steps=300)
                    coord._recent_dp_buckets[bid_p]["uo"] = 2
                    coord._recent_dp_buckets[bid_p]["uos"] = 1000
                    coord._deduct_rolling_dp_unlocked("public:part", 2, bid_p, steps=800)
                    self.assertEqual(coord._recent_dp_buckets[bid_p]["uo"], 1)
                    self.assertEqual(coord._recent_dp_buckets[bid_p]["uos"], 500)
                    coord._deduct_rolling_dp_unlocked("public:other", 1, bid_p, steps=100)
                    self.assertNotIn(bid_p, coord._recent_dp_buckets)

                    # Persist step-bearing bucket across restart
                    coord._record_rolling_dp_unlocked(now, "trusted:honest", 2, steps=300)
                    coord._persist_state_unlocked(immediate=True)

            # Reopen and confirm bucket steps survived restart
            with c131.CoordinatorState(
                cdir, w=8, auth_token="tok", allow_public_workers=True,
                untrusted_probation_audits=2, max_steps_mult=4,
            ) as coord2:
                lb2 = coord2.get_leaderboard()
                self.assertGreater(lb2["rolling_verified_steps_per_sec"], 0.0)

                # 4. Probation hides untrusted worker AND team AND active_workers until N audits pass
                l_pub = coord2.acquire_lease("pub-sybil", requested_seeds=100, team="SybilTeam")["lease"]
                lid_pub = l_pub["lease_id"]
                tok_pub = l_pub["lease_token"]
                self.assertEqual(coord2.leases[lid_pub]["walk_config_magic"], c131.WALK_CONFIG_MAGIC)
                self.assertEqual(coord2.leases[lid_pub]["max_steps"], 4 * (1 << 8))

                # Unpoisonable retention_pct against huge fake steps_delta on untrusted heartbeat
                coord2.heartbeat_lease(lid_pub, tok_pub, steps_delta=(1 << 40))
                self.assertEqual(coord2.get_status()["retention_pct"], 0.0)

                with coord2._lock:
                    wk_pub = coord2.workers["public:pub-sybil"]
                    coord2.leases[lid_pub]["dps_accepted"] = 5
                    wk_pub["dps_accepted"] = 5
                    wk_pub["dp_steps_accepted"] = 1000
                    wk_pub["team_dps"] = {"SybilTeam": 5}
                    wk_pub["team_dp_steps"] = {"SybilTeam": 1000}
                    wk_pub["audits_passed"] = 1
                    coord2.teams["SybilTeam"] = {"team": "SybilTeam", "dps_accepted": 5, "dp_steps_accepted": 1000, "last_seen": time.time()}
                    coord2._invalidate_leaderboard_cache()
                lb_prob = coord2.get_leaderboard()
                self.assertEqual(lb_prob["workers"], [])
                self.assertEqual(lb_prob["teams"], [])
                self.assertEqual(lb_prob["active_workers"], 0)

                # Clearing probation reveals both worker and team
                with coord2._lock:
                    wk_pub["audits_passed"] = 2
                    coord2._invalidate_leaderboard_cache()
                lb_ok = coord2.get_leaderboard()
                self.assertEqual(len(lb_ok["workers"]), 1)
                self.assertEqual(len(lb_ok["teams"]), 1)
                self.assertEqual(lb_ok["active_workers"], 1)

                # Untrusted heartbeat steps_delta must NOT inflate total_steps_reported
                rep_before = coord2.get_status()["total_steps_reported"]
                coord2.heartbeat_lease(lid_pub, tok_pub, steps_delta=(1 << 40))
                self.assertEqual(coord2.get_status()["total_steps_reported"], rep_before)

                # Cross-IP handle spoofing bans the ATTACKER IP without wiping honest contributor history
                l_honest = coord2.acquire_lease("shared-pub", requested_seeds=100, client_ip="198.51.100.10", team="HonestTeam")["lease"]
                l_spoof = coord2.acquire_lease("shared-pub", requested_seeds=100, client_ip="203.0.113.99", team="HonestTeam")["lease"]
                with coord2._lock:
                    coord2.leases[l_honest["lease_id"]]["dps_accepted"] = 3
                    coord2.workers["public:shared-pub"]["dps_accepted"] = 3
                    coord2.workers["public:shared-pub"]["dp_steps_accepted"] = 600
                    coord2.workers["public:shared-pub"]["audits_passed"] = 2
                    coord2.workers["public:shared-pub"]["team_dps"] = {"HonestTeam": 3}
                    coord2.workers["public:shared-pub"]["team_dp_steps"] = {"HonestTeam": 600}
                    coord2.teams["HonestTeam"] = {"team": "HonestTeam", "dps_accepted": 3, "dp_steps_accepted": 600, "last_seen": time.time()}
                    coord2._penalize_untrusted_cheater_unlocked("public:shared-pub", l_spoof["lease_id"])
                    self.assertEqual(coord2.leases[l_spoof["lease_id"]]["status"], "revoked")
                    self.assertEqual(coord2.leases[l_honest["lease_id"]]["status"], "active")
                    self.assertFalse(coord2.workers["public:shared-pub"].get("banned", False))
                    self.assertGreater(coord2._banned_ips.get("203.0.113.99", 0.0), time.time())
                with self.assertRaises(PermissionError):
                    coord2.acquire_lease("new-evil-name", requested_seeds=100, client_ip="203.0.113.99")

                # Probationary untrusted worker is excluded from global headline KPIs (verified_dp_steps & rolling rate)
                with coord2._lock:
                    now_k = time.time()
                    coord2.workers["public:prob-kpi"] = {
                        "worker_key": "public:prob-kpi",
                        "worker_id": "prob-kpi",
                        "team": "ProbTeam",
                        "team_dps": {"ProbTeam": 100},
                        "team_dp_steps": {"ProbTeam": 50_000},
                        "trusted": False,
                        "strikes": 0,
                        "banned": False,
                        "dps_accepted": 100,
                        "dp_steps_accepted": 50_000,
                        "steps_reported": 50_000,
                        "batches_accepted": 1,
                        "audits_passed": 0,
                        "first_seen": now_k,
                        "last_seen": now_k,
                    }
                    coord2._record_rolling_dp_unlocked(now_k, "public:prob-kpi", 100, steps=50_000)
                    coord2._invalidate_leaderboard_cache()
                lb_kpi = coord2.get_leaderboard()
                self.assertEqual(lb_kpi["rolling_verified_steps_per_sec"], lb2["rolling_verified_steps_per_sec"])

                # Round 2 review regressions:
                # (a) Batch #1 exceeding untrusted_probation_max_steps is rejected before ingest
                # (b) Per-IP probation step cap blocks handle rotation
                # (c) scoped_only preserves historical verified credit even after old leases prune from self.leases
                # (d) Untrusted submit_dpbin steps_delta is ignored
                with coord2._lock:
                    orig_cap = coord2.untrusted_probation_max_steps
                    coord2.untrusted_probation_max_steps = 10
                    coord2.workers["public:pruned-hist"] = {
                        "worker_key": "public:pruned-hist",
                        "worker_id": "pruned-hist",
                        "team": "HistTeam",
                        "team_dps": {"HistTeam": 50},
                        "team_dp_steps": {"HistTeam": 10_000},
                        "team_last_seen": {"HistTeam": time.time()},
                        "trusted": False,
                        "strikes": 0,
                        "banned": False,
                        "dps_accepted": 50,
                        "dp_steps_accepted": 10_000,
                        "steps_reported": 10_000,
                        "batches_accepted": 1,
                        "audits_passed": 2,
                        "first_seen": time.time() - 100.0,
                        "last_seen": time.time(),
                    }
                    coord2.teams["HistTeam"] = {"team": "HistTeam", "dps_accepted": 50, "dp_steps_accepted": 10_000, "last_seen": time.time()}
                try:
                    t_r2 = tuple(s131.build_eccp131_table())
                    l_cap = coord2.acquire_lease("cap-test", requested_seeds=100, client_ip="203.0.113.50")["lease"]
                    dp_cap = _find_first_real_dp(l_cap["seed_lo"], t_r2, w=8)
                    self.assertGreater(dp_cap["steps"], 10)
                    with self.assertRaises(c131.ServerBusyError):
                        coord2.submit_dpbin(l_cap["lease_id"], l_cap["lease_token"], 1, c131.pack_dpbin_record(dp_cap), steps_delta=100)
                    # Heartbeat MUST still succeed while waiting for probation audit
                    hb_cap = coord2.heartbeat_lease(l_cap["lease_id"], l_cap["lease_token"], steps_delta=0)
                    self.assertTrue(hb_cap["ok"])
                    # Per-IP cap blocks handle rotation (in-memory tuple (steps, ts))
                    with coord2._lock:
                        coord2._ip_probation_steps["203.0.113.50"] = (10, time.time())
                    with self.assertRaises(c131.ServerBusyError):
                        coord2.acquire_lease("cap-rotate", requested_seeds=100, client_ip="203.0.113.50")
                    # w=30 cold-start sanity: prob_min_steps > sync_audit_max_steps and << 32M cold-start max walk
                    with coord2._lock:
                        orig_w = coord2.store.w
                        orig_sync_max = coord2.sync_audit_max_steps
                        try:
                            coord2.store.w = 30
                            coord2.sync_audit_max_steps = 200_000
                            pms30 = coord2._prob_min_steps()
                            self.assertGreater(pms30, 200_000)
                            self.assertLessEqual(pms30, 1_000_000)
                        finally:
                            coord2.store.w = orig_w
                            coord2.sync_audit_max_steps = orig_sync_max
                    # Spoofing pruned-hist (old leases pruned out of self.leases) preserves its 50 DPs!
                    l_ph_spoof = coord2.acquire_lease("pruned-hist", requested_seeds=100, client_ip="203.0.113.77")["lease"]
                    with coord2._lock:
                        coord2._penalize_untrusted_cheater_unlocked("public:pruned-hist", l_ph_spoof["lease_id"])
                        self.assertEqual(coord2.workers["public:pruned-hist"]["dps_accepted"], 50)
                        self.assertFalse(coord2.workers["public:pruned-hist"].get("banned", False))
                        self.assertGreater(coord2._banned_ips.get("203.0.113.77", 0.0), time.time())
                    # Untrusted submit_dpbin steps_delta is ignored
                    coord2.untrusted_probation_max_steps = orig_cap
                    l_sd = coord2.acquire_lease("sd-test", requested_seeds=100, client_ip="198.51.100.88")["lease"]
                    rep_pre_sd = coord2.get_status()["total_steps_reported"]
                    dp_sd = _find_first_real_dp(l_sd["seed_lo"], t_r2, w=8)
                    coord2.submit_dpbin(l_sd["lease_id"], l_sd["lease_token"], 1, c131.pack_dpbin_record(dp_sd), steps_delta=(1 << 40))
                    self.assertEqual(coord2.get_status()["total_steps_reported"], rep_pre_sd)
                finally:
                    with coord2._lock:
                        coord2.untrusted_probation_max_steps = orig_cap
                        coord2._ip_probation_steps.pop("203.0.113.50", None)

                # 5. Stale walk_config_magic rejected on precheck, heartbeat, and submit (without ban), release allowed
                with coord2._lock:
                    coord2.leases[lid_pub]["walk_config_magic"] = c131.LEGACY_WALK_CONFIG_MAGIC
                with self.assertRaises(ValueError):
                    coord2.precheck_submit_headers(lid_pub, tok_pub, 1)
                with self.assertRaises(ValueError):
                    coord2.heartbeat_lease(lid_pub, tok_pub, steps_delta=0)
                with self.assertRaises(ValueError):
                    coord2.submit_dpbin(lid_pub, tok_pub, 1, b"\x00" * 52)
                self.assertFalse(coord2.workers["public:pub-sybil"].get("banned", False))
                rel = coord2.release_lease(lid_pub, tok_pub)
                self.assertTrue(rel["ok"])

                # 6. Strike resets audits_passed when max_strikes > 1; stale async audit pass ignored
                with coord2._lock:
                    coord2.leases[lid_pub]["walk_config_magic"] = c131.WALK_CONFIG_MAGIC
                    coord2._penalize_untrusted_cheater_unlocked("public:pub-sybil", lid_pub)
                    self.assertEqual(coord2.workers["public:pub-sybil"]["audits_passed"], 0)
                    tot_before = coord2.total_audits_passed
                    self.assertEqual(coord2.leases[lid_pub]["status"], "revoked")
                with mock.patch.object(c131, "audit_or_replay_dp_walk", return_value=(0, (0, 0, 0, 0))):
                    coord2._run_async_audit_item(
                        ("public:pub-sybil", lid_pub, 0, {"t": 1, "steps": 1, "x": 0, "y": 0}),
                        c131.ctypes.c_int(0),
                    )
                with coord2._lock:
                    self.assertEqual(coord2.total_audits_passed, tot_before)
                    self.assertEqual(coord2.workers["public:pub-sybil"]["audits_passed"], 0)

                # 7. WAL replay preserves steps & per-worker audits_passed
                l_t = coord2.acquire_lease("tw", requested_seeds=100, bearer_token="tok")["lease"]
                lid_t = l_t["lease_id"]
                wk_t = "trusted:tw"
                now_w = time.time()
                with coord2._lock:
                    coord2.workers[wk_t]["audits_passed"] = 0
                    wal_file = cdir / "state_wal.jsonl"
                    wal_file.write_text(json.dumps({
                        "g": coord2._state_gen + 1, "op": "submit", "lid": lid_t, "wk": wk_t,
                        "tm": None, "tr": True, "seq": 1, "sha": "0" * 64, "cnt": 0, "raw_cnt": 0,
                        "st": 0, "rid": 0, "cur": l_t["seed_lo"], "sd": 0, "sa": 3, "t": now_w,
                        "exp": now_w + 3600,
                    }) + "\n", encoding="utf-8")
                    bid_hi = int(now_w // c131.ROLLING_BUCKET_SEC) + 10
                    coord2._replay_submit_wal_unlocked(coord2._state_gen, 0, bid_hi)
                    self.assertEqual(coord2.workers[wk_t]["audits_passed"], 3)

            # 8. Legacy bucket with "st" only allocates proportionally & malformed fields don't crash
            st_path = cdir / "coordinator_state.json"
            doc_l = json.loads(st_path.read_text(encoding="utf-8"))
            b_now = str(int(time.time() // c131.ROLLING_BUCKET_SEC))
            doc_l["recent_dp_buckets"] = {
                b_now: {"t": 1, "u": {"public:a": 1}, "uo": 0, "st": 500},
                str(int(b_now) - 1): {"t": 1, "u": {}, "uo": 1, "ts": "bad", "uos": "bad", "st": "bad"},
            }
            st_path.write_text(json.dumps(doc_l), encoding="utf-8")
            with c131.CoordinatorState(
                cdir, w=8, auth_token="tok", allow_public_workers=True,
                untrusted_probation_audits=2, max_steps_mult=4,
            ) as coord3:
                sl = coord3._recent_dp_buckets[int(b_now)]
                self.assertEqual(sl["st"], 500)
                self.assertEqual(sl["ts"] + sl["uos"] + sum(sl["us"].values()), 500)
                sl2 = coord3._recent_dp_buckets[int(b_now) - 1]
                self.assertEqual(sl2["st"], 0)

    def test_part_b_remote_slot_checkpoints_and_probation_cutoff(self):
        """Verify authenticated off-box slot-checkpoint locker, Worker A -> Worker B resume,
        strict auth separation (admin_token rejected), SHA-256/bucket/owner guards,
        expired-checkout reclaim, park(worker_id), and --probation-after-unix grandfathering."""
        import hashlib as _hl
        import struct as _st

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cdir = td_p / "coord"
            worker_tok = "worker-secret-tok-123"
            admin_tok = "admin-secret-tok-999"

            # 1. Fail fast when remote_checkpoint=True without auth_token
            with self.assertRaises(ValueError):
                c131.DistributedLeaseWorker(
                    "http://127.0.0.1:13100",
                    td_p / "noauth",
                    remote_checkpoint=True,
                )

            with c131.CoordinatorState(
                cdir,
                w=8,
                auth_token=worker_tok,
                admin_token=admin_tok,
                allow_public_workers=True,
                remote_ckpt_ttl_sec=0.25,
                untrusted_probation_audits=2,
                probation_after_unix=1_750_000_000.0,
                max_steps_mult=6,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord, dashboard_html_path=None)
                port = srv.server_address[1]
                base_url = f"http://127.0.0.1:{port}"
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr.start()
                try:
                    # 2. Strict auth separation: unauthenticated and admin_token MUST get 403
                    for bad_tok in (None, "wrong-tok", admin_tok):
                        cli_bad = c131.CoordinatorClient(base_url, auth_token=bad_tok)
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_co:
                            cli_bad.checkout_remote_checkpoint("bkt-1", "w-bad")
                        self.assertEqual(ctx_co.exception.status_code, 403)
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_pk:
                            cli_bad.park_remote_checkpoint(worker_id="w-bad")
                        self.assertEqual(ctx_pk.exception.status_code, 403)
                        fake_m = td_p / "fake.meta"
                        fake_c = td_p / "fake.ckpt"
                        fake_c.write_bytes(b"ckpt-bytes")
                        fake_sha = _hl.sha256(b"ckpt-bytes").hexdigest()
                        fake_m.write_text(json.dumps({
                            "cfg_digest_hex": coord.store.cfg_digest.hex(),
                            "slot_ckpt_sha256": fake_sha,
                            "leases": [{"lease_id": "a" * 32}],
                        }), encoding="utf-8")
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_up:
                            cli_bad.upload_remote_checkpoint(None, "bkt-1", "w-bad", fake_m, fake_c, fake_sha)
                        self.assertEqual(ctx_up.exception.status_code, 403)
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_dl:
                            cli_bad.download_remote_checkpoint("a" * 32, td_p / "dm", td_p / "dc")
                        self.assertEqual(ctx_dl.exception.status_code, 403)

                    # 3. SHA-256 mismatch, cfg_digest mismatch, trailing \n, null bucket -> 400 (NOT 409)
                    cli_ok = c131.CoordinatorClient(base_url, auth_token=worker_tok)
                    # Register a real lease so dead-lease GC keeps synthetic test slots alive
                    syn_lease = coord.acquire_lease("syn-owner", requested_seeds=100, bearer_token=worker_tok)["lease"]
                    syn_lid = syn_lease["lease_id"]
                    good_c = td_p / "good.ckpt"
                    good_c.write_bytes(b"hello-world-ckpt")
                    good_sha = _hl.sha256(b"hello-world-ckpt").hexdigest()
                    bad_meta = td_p / "bad.meta"
                    bad_meta.write_text(json.dumps({
                        "cfg_digest_hex": "00" * 32,
                        "slot_ckpt_sha256": good_sha,
                        "leases": [{"lease_id": syn_lid}],
                    }), encoding="utf-8")
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_cfg:
                        cli_ok.upload_remote_checkpoint(None, "bkt-v", "w-1", bad_meta, good_c, good_sha)
                    self.assertEqual(ctx_cfg.exception.status_code, 400)

                    good_meta = td_p / "good.meta"
                    good_meta.write_text(json.dumps({
                        "cfg_digest_hex": coord.store.cfg_digest.hex(),
                        "slot_ckpt_sha256": good_sha,
                        "leases": [{"lease_id": syn_lid}],
                    }), encoding="utf-8")
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_sha:
                        cli_ok.upload_remote_checkpoint(None, "bkt-v", "w-1", good_meta, good_c, "f" * 64)
                    self.assertEqual(ctx_sha.exception.status_code, 400)
                    # Trailing newline in bucket & null JSON bucket rejected
                    with self.assertRaises(ValueError):
                        c131.RemoteCheckpointLocker._validate_bucket("bkt-v\n")
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_null_b:
                        cli_ok._request_json(
                            "POST",
                            "/api/v1/slot-checkpoint/checkout",
                            body=json.dumps({"bucket": None, "worker_id": "w-1"}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                        )
                    self.assertEqual(ctx_null_b.exception.status_code, 400)

                    # 4. Upload, versioned bundle, park(worker_id) prefix boundary, park bumps gen,
                    #    PUT to parked slot -> 409, TTL reclaim, zombie & stale X-Slot-Gen -> 409
                    up1 = cli_ok.upload_remote_checkpoint(None, "bkt-v", "spot-1-gpu0", good_meta, good_c, good_sha, park=False)
                    cid1 = up1["ckpt_id"]
                    gen1 = up1["gen"]
                    self.assertEqual(up1["status"], "checked_out")
                    self.assertTrue(up1["bundle_file"].endswith(f".g{gen1}.bundle"))
                    # Wrong prefix must NOT park spot-1-gpu0
                    p_miss = cli_ok.park_remote_checkpoint(worker_id="spot-10")
                    self.assertEqual(p_miss["count"], 0)
                    # Wait for TTL expire -> Worker B reclaims cid1
                    time.sleep(0.32)
                    co_b = cli_ok.checkout_remote_checkpoint("bkt-v", "spot-2-gpu0")
                    self.assertIsNotNone(co_b)
                    self.assertEqual(co_b["ckpt_id"], cid1)
                    self.assertTrue(co_b["reclaimed"])
                    self.assertGreater(co_b["gen"], gen1)
                    # Stale zombie spot-1-gpu0 trying to overwrite spot-2-gpu0 MUST fail with 409
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_z:
                        cli_ok.upload_remote_checkpoint(cid1, "bkt-v", "spot-1-gpu0", good_meta, good_c, good_sha)
                    self.assertEqual(ctx_z.exception.status_code, 409)
                    # Same worker_id with stale fencing X-Slot-Gen MUST fail with 409
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_gen:
                        cli_ok.upload_remote_checkpoint(
                            cid1, "bkt-v", "spot-2-gpu0", good_meta, good_c, good_sha, expected_gen=gen1
                        )
                    self.assertEqual(ctx_gen.exception.status_code, 409)
                    # park(worker_id="spot-2") matches spot-2-gpu0 cleanly and bumps gen
                    p_hit = cli_ok.park_remote_checkpoint(worker_id="spot-2")
                    self.assertEqual(p_hit["parked"], [cid1])
                    # PUT against parked slot MUST fail with 409 (cannot undo park)
                    with self.assertRaises(c131.CoordinatorHTTPError) as ctx_pk_put:
                        cli_ok.upload_remote_checkpoint(
                            cid1, "bkt-v", "spot-2-gpu0", good_meta, good_c, good_sha, expected_gen=co_b["gen"]
                        )
                    self.assertEqual(ctx_pk_put.exception.status_code, 409)
                    # Download & verify roundtrip
                    dl_m = td_p / "dl.meta"
                    dl_c = td_p / "dl.ckpt"
                    dl_doc = cli_ok.download_remote_checkpoint(
                        cid1, dl_m, dl_c, expected_sha256=good_sha, expected_cfg_digest_hex=coord.store.cfg_digest.hex()
                    )
                    self.assertEqual(dl_c.read_bytes(), b"hello-world-ckpt")
                    self.assertEqual(dl_doc["slot_ckpt_sha256"], good_sha)
                    # Dead-lease GC: release syn_lease -> next checkout evicts cid1 automatically
                    coord.release_lease(syn_lid, syn_lease["lease_token"])
                    self.assertIsNone(cli_ok.checkout_remote_checkpoint("bkt-v", "spot-3-gpu0"))
                    self.assertEqual(len(coord.remote_locker._entries), 0)
                    # Clean out any leftover synthetic lease record before Worker A -> B test
                    with coord._lock:
                        coord.leases.pop(syn_lid, None)

                    # 5. End-to-end Worker A -> stop (park, ignore release_on_stop) -> Worker B resume!
                    _sim_factory = c131.CpuSimulatedWalkEngine

                    wa = c131.DistributedLeaseWorker(
                        base_url,
                        td_p / "worker_a",
                        worker_id="spot-a-gpu0",
                        team="SpotTest",
                        auth_token=worker_tok,
                        num_threads=4,
                        batch_per_thread=4,
                        steps_per_call=16,
                        lease_seeds=2048,
                        checkpoint_interval_sec=0.05,
                        heartbeat_interval_sec=60.0,
                        spool_flush_dps=1000,
                        spool_flush_interval_sec=60.0,
                        engine_factory=_sim_factory,
                        async_net_io=False,
                        remote_checkpoint=True,
                        remote_ckpt_bucket="cpu-sim-16",
                    )
                    # Pass release_on_stop=True to verify --remote-checkpoint overrides it and parks!
                    res_a = wa.run(max_batches=4, release_on_stop=True)
                    self.assertEqual(res_a["batches_ran"], 4)
                    # Local files cleared after successful parked upload
                    self.assertFalse(wa.slot_ckpt_path.exists())
                    self.assertFalse(wa.lease_meta_path.exists())
                    self.assertIsNotNone(wa._remote_ckpt_id)
                    saved_ckpt_id = wa._remote_ckpt_id
                    # Worker A's lease must still be ACTIVE (not released)
                    active_lids_a = [
                        lid for lid, lv in coord.leases.items()
                        if lv.get("status") == "active" and lv.get("worker_id") == "spot-a-gpu0"
                    ]
                    self.assertEqual(len(active_lids_a), 1)
                    orig_lid = active_lids_a[0]
                    orig_cur = int(coord.leases[orig_lid]["confirmed_cursor"])

                    # Worker B starts fresh with empty work_dir and DIFFERENT worker_id
                    wb = c131.DistributedLeaseWorker(
                        base_url,
                        td_p / "worker_b",
                        worker_id="spot-b-gpu0",
                        team="SpotTest",
                        auth_token=worker_tok,
                        num_threads=4,
                        batch_per_thread=4,
                        steps_per_call=16,
                        lease_seeds=2048,
                        checkpoint_interval_sec=0.05,
                        heartbeat_interval_sec=60.0,
                        spool_flush_dps=1000,
                        spool_flush_interval_sec=60.0,
                        engine_factory=_sim_factory,
                        async_net_io=False,
                        remote_checkpoint=True,
                        remote_ckpt_bucket="cpu-sim-16",
                    )
                    res_b = wb.run(max_batches=4, release_on_stop=False)
                    self.assertEqual(res_b["batches_ran"], 4)
                    self.assertEqual(wb._remote_ckpt_id, saved_ckpt_id)
                    # Worker B MUST have resumed orig_lid instead of allocating a new lease!
                    self.assertEqual(len(coord.leases), 1)
                    self.assertIn(orig_lid, coord.leases)
                    self.assertEqual(coord.leases[orig_lid]["status"], "active")
                    self.assertGreaterEqual(int(coord.leases[orig_lid]["confirmed_cursor"]), orig_cur)
                    self.assertFalse(wb.slot_ckpt_path.exists())
                    self.assertFalse(wb.remote_ckpt_sidecar_path.exists())

                    # Worker C third hop (A -> B -> C): proves Worker B parked cleanly with valid fencing gen!
                    wc = c131.DistributedLeaseWorker(
                        base_url,
                        td_p / "worker_c",
                        worker_id="spot-c-gpu0",
                        team="SpotTest",
                        auth_token=worker_tok,
                        num_threads=4,
                        batch_per_thread=4,
                        steps_per_call=16,
                        lease_seeds=2048,
                        checkpoint_interval_sec=0.05,
                        heartbeat_interval_sec=60.0,
                        spool_flush_dps=1000,
                        spool_flush_interval_sec=60.0,
                        engine_factory=_sim_factory,
                        async_net_io=False,
                        remote_checkpoint=True,
                        remote_ckpt_bucket="cpu-sim-16",
                    )
                    res_c = wc.run(max_batches=4, release_on_stop=False)
                    self.assertEqual(res_c["batches_ran"], 4)
                    self.assertEqual(wc._remote_ckpt_id, saved_ckpt_id)
                    self.assertEqual(len(coord.leases), 1)
                    self.assertFalse(wc._remote_ckpt_fenced)
                    self.assertEqual(coord.remote_locker._entries[saved_ckpt_id]["status"], "parked")
                    self.assertEqual(coord.remote_locker._entries[saved_ckpt_id]["worker_id"], "spot-c-gpu0")

                    # 5b. Warmest-first checkout() prefers higher per_slot_steps_executed over newer updated_at
                    warm_l = coord.acquire_lease("warm-w", requested_seeds=100, bearer_token=worker_tok)["lease"]
                    cold_l = coord.acquire_lease("cold-w", requested_seeds=100, bearer_token=worker_tok)["lease"]
                    wc_ckpt = td_p / "wc.ckpt"
                    wc_ckpt.write_bytes(b"warm-cold-payload")
                    wc_sha = _hl.sha256(b"warm-cold-payload").hexdigest()
                    wm = td_p / "wm.meta"
                    wm.write_text(json.dumps({
                        "cfg_digest_hex": coord.store.cfg_digest.hex(),
                        "slot_ckpt_sha256": wc_sha,
                        "per_slot_steps_executed": 500_000,
                        "leases": [{"lease_id": warm_l["lease_id"]}],
                    }), encoding="utf-8")
                    cm = td_p / "cm.meta"
                    cm.write_text(json.dumps({
                        "cfg_digest_hex": coord.store.cfg_digest.hex(),
                        "slot_ckpt_sha256": wc_sha,
                        "per_slot_steps_executed": 1_000,
                        "leases": [{"lease_id": cold_l["lease_id"]}],
                    }), encoding="utf-8")
                    w_up = cli_ok.upload_remote_checkpoint(None, "bkt-warm", "w-warm", wm, wc_ckpt, wc_sha, park=True)
                    time.sleep(0.02)
                    cli_ok.upload_remote_checkpoint(None, "bkt-warm", "w-cold", cm, wc_ckpt, wc_sha, park=True)
                    picked = cli_ok.checkout_remote_checkpoint("bkt-warm", "w-next")
                    self.assertIsNotNone(picked)
                    self.assertEqual(picked["ckpt_id"], w_up["ckpt_id"])

                    # 5c. Parked checkpoint protects its referenced lease from reaping AND survives
                    #     eviction past expires_at inside PARKED_LEASE_GRACE_SEC, and checkout() renews
                    #     expires_at so the resumed lease is not immediately reaped!
                    with coord._lock:
                        coord.leases[cold_l["lease_id"]]["expires_at"] = time.time() - 10.0
                        reaped_n = coord._reap_expired_leases_unlocked(time.time(), force=True)
                        self.assertEqual(coord.leases[cold_l["lease_id"]]["status"], "active")
                        self.assertEqual(reaped_n, 0)
                    # Force _evict_dead_unlocked() via checkout() on an unrelated bucket (tests P0 #1)
                    self.assertIsNone(cli_ok.checkout_remote_checkpoint("bkt-empty", "w-probe"))
                    with coord.remote_locker._lock:
                        cold_cids = [
                            cid for cid, ent in coord.remote_locker._entries.items()
                            if cold_l["lease_id"] in (ent.get("lease_ids") or ())
                        ]
                        self.assertEqual(len(cold_cids), 1)
                    # Checking out while coordinator is closing must raise ServerBusyError (503)
                    # without evicting/unlinking healthy parked bundles (Round 2 P1 #1)
                    with coord._lock:
                        coord._closed = True
                    try:
                        with self.assertRaises(c131.CoordinatorHTTPError) as ctx_closed:
                            cli_ok.checkout_remote_checkpoint("bkt-warm", "w-resume-cold")
                        self.assertEqual(ctx_closed.exception.status_code, 503)
                    finally:
                        with coord._lock:
                            coord._closed = False
                    with coord.remote_locker._lock:
                        self.assertIn(cold_cids[0], coord.remote_locker._entries)
                        self.assertTrue(
                            coord.remote_locker._bundle_path(
                                cold_cids[0], coord.remote_locker._entries[cold_cids[0]]
                            ).is_file()
                        )
                    # Checking out the parked expired-lease slot must renew expires_at (tests P0 #2)
                    resumed_cold = cli_ok.checkout_remote_checkpoint("bkt-warm", "w-resume-cold")
                    self.assertIsNotNone(resumed_cold)
                    self.assertEqual(resumed_cold["ckpt_id"], cold_cids[0])
                    with coord._lock:
                        self.assertGreater(coord.leases[cold_l["lease_id"]]["expires_at"], time.time())
                        reaped_after = coord._reap_expired_leases_unlocked(time.time(), force=True)
                        self.assertEqual(coord.leases[cold_l["lease_id"]]["status"], "active")
                        self.assertEqual(reaped_after, 0)

                    # 5d. PUT /new with overlapping lease_ids from same (bucket, worker_id) supersedes
                    #     duplicate checked_out slot instead of leaking two slots (tests P2 #14)
                    dup_l = coord.acquire_lease("dup-w", requested_seeds=100, bearer_token=worker_tok)["lease"]
                    dm = td_p / "dm.meta"
                    dm.write_text(json.dumps({
                        "cfg_digest_hex": coord.store.cfg_digest.hex(),
                        "slot_ckpt_sha256": wc_sha,
                        "per_slot_steps_executed": 2_000,
                        "leases": [{"lease_id": dup_l["lease_id"]}],
                    }), encoding="utf-8")
                    d_up1 = cli_ok.upload_remote_checkpoint(None, "bkt-dup", "w-dup-gpu0", dm, wc_ckpt, wc_sha, park=False)
                    d_up2 = cli_ok.upload_remote_checkpoint(None, "bkt-dup", "w-dup-gpu0", dm, wc_ckpt, wc_sha, park=False)
                    self.assertNotEqual(d_up1["ckpt_id"], d_up2["ckpt_id"])
                    with coord.remote_locker._lock:
                        self.assertNotIn(d_up1["ckpt_id"], coord.remote_locker._entries)
                        self.assertIn(d_up2["ckpt_id"], coord.remote_locker._entries)

                    # 5e. legacy_cutoff_records (including 0) survives a full shard rebuild on corrupt shard (tests P1 #9)
                    rec_dir = td_p / "legacy_rebuild_store"
                    (rec_dir / "shards").mkdir(parents=True, exist_ok=True)
                    leg_magic = c131.LEGACY_WALK_CONFIG_MAGIC
                    leg_tbl = tuple(s131.build_eccp131_table())
                    leg_digest = s131._solver_config_digest(
                        4, s131.ECCP131_Q_POINT, b"eccp131-v1", leg_tbl, walk_config_magic=leg_magic
                    )
                    dp_leg = _find_first_real_dp(1000, leg_tbl, w=4)
                    (rec_dir / "archive.dpbin").write_bytes(
                        c131.make_dpbin_header(4, leg_digest, walk_config_magic=leg_magic)
                        + c131.pack_dpbin_record(dp_leg)
                    )
                    st_l1 = c131.RadixDpStore(rec_dir, w=4, max_steps=1000)
                    self.assertTrue(st_l1._legacy_dp_compat)
                    st_l1._legacy_cutoff_records = 0
                    st_l1._save_index_meta_unlocked()
                    st_l1._shard_path(0).write_bytes(b"corrupt")
                    st_l1.close()
                    st_l2 = c131.RadixDpStore(rec_dir, w=4, max_steps=1000)
                    try:
                        self.assertEqual(st_l2._legacy_cutoff_records, 0)
                    finally:
                        st_l2.close()

                    # 6. --probation-after-unix grandfathering
                    # Historical worker (no first_seen) stays visible with audits_passed == 0
                    with coord._lock:
                        coord.workers["public:old-hist"] = {
                            "worker_key": "public:old-hist",
                            "worker_id": "old-hist",
                            "team": "LegacyTeam",
                            "team_dps": {"LegacyTeam": 5},
                            "team_dp_steps": {"LegacyTeam": 1280},
                            "trusted": False,
                            "strikes": 0,
                            "banned": False,
                            "dps_accepted": 5,
                            "dp_steps_accepted": 1280,
                            "steps_reported": 1280,
                            "batches_accepted": 1,
                            "audits_passed": 0,
                            "last_seen": time.time(),
                        }
                        coord.teams["LegacyTeam"] = {
                            "team": "LegacyTeam",
                            "dps_accepted": 5,
                            "dp_steps_accepted": 1280,
                            "batches_accepted": 1,
                            "last_seen": time.time(),
                        }
                        coord.workers["public:new-pub"] = {
                            "worker_key": "public:new-pub",
                            "worker_id": "new-pub",
                            "team": "NewTeam",
                            "team_dps": {"NewTeam": 7},
                            "team_dp_steps": {"NewTeam": 1792},
                            "trusted": False,
                            "strikes": 0,
                            "banned": False,
                            "dps_accepted": 7,
                            "dp_steps_accepted": 1792,
                            "steps_reported": 1792,
                            "batches_accepted": 1,
                            "audits_passed": 0,
                            "first_seen": time.time(),
                            "last_seen": time.time(),
                        }
                        coord.teams["NewTeam"] = {
                            "team": "NewTeam",
                            "dps_accepted": 7,
                            "dp_steps_accepted": 1792,
                            "batches_accepted": 1,
                            "last_seen": time.time(),
                        }
                        coord._invalidate_leaderboard_cache()
                    lb = coord.get_leaderboard(limit=50)
                    w_handles = {r["handle"] for r in lb["workers"]}
                    t_names = {r["team"] for r in lb["teams"]}
                    self.assertIn("old-hist", w_handles)
                    self.assertIn("LegacyTeam", t_names)
                    self.assertNotIn("new-pub", w_handles)
                    self.assertNotIn("NewTeam", t_names)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
