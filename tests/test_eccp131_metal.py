"""Conformance, boundary, cycle-escape, checkpoint, isolation, DL recovery, and
distributed worker integration tests for the Apple Silicon Metal GPU solver
(native/eccp131_metal.metal + native/eccp131_metal.m + EccP131MetalSolver).
"""
import ctypes
import itertools
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eccp131_solver as s131
import eccp131_cluster as c131


class EccP131MetalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform == "darwin":
            subprocess.run(["make", "-C", str(ROOT), "metal"], check=True)
        if os.environ.get("ECCP131_REQUIRE_METAL") == "1":
            lib = s131.load_eccp131_metal_lib()
            if not lib.eccp131_metal_has_device():
                raise RuntimeError("ECCP131_REQUIRE_METAL=1 set, but no Metal GPU device is available")
            cls.has_metal = True
        else:
            cls.has_metal = s131.eccp131_metal_has_device()

    def _require_metal(self):
        if not self.has_metal:
            self.skipTest("Apple Metal GPU device not available")

    def test_metal_bit_exact_general_and_snap_wraparound(self):
        """11 threads x B=3 (crossing 32-lane SIMD boundary) x (SNAP_MASK + 64) steps must
        be 100% bit-identical to pure-Python replay_walk() and C11 replay_walk_fast()."""
        self._require_metal()
        table = s131.build_eccp131_table()
        with s131.EccP131MetalSolver(
            w=32, num_threads=11, batch_per_thread=3,
            rng_t=itertools.count(1).__next__,
        ) as solver:
            self.assertEqual(solver.device_id, 0)
            self.assertTrue(len(solver.device_name) > 0)
            self.assertFalse(solver.is_warpspec)
            solver.step(s131.SNAP_MASK + 64, auto_replace=False)
            for idx in range(33):
                st = solver.get_walk_state(idx)
                ref_fast = s131.replay_walk_fast(1 + idx, st["steps"], table, w=32)
                self.assertIsNotNone(ref_fast)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref_fast[0], ref_fast[1], ref_fast[4], ref_fast[5]),
                )
            # Spot-check against pure-Python replay_walk() as well
            for idx in (0, 10, 21, 32):
                st = solver.get_walk_state(idx)
                ref_py = s131.replay_walk(1 + idx, st["steps"], table, w=32)
                self.assertIsNotNone(ref_py)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref_py[0], ref_py[1], ref_py[4], ref_py[5]),
                )

    def test_metal_large_batch_gt63_and_multitg(self):
        """Exercise B=65 (use_reg_active=false, >63-bit mask fallback) and num_threads=65 (3 TGs)."""
        self._require_metal()
        table = s131.build_eccp131_table()
        n_thr, b_thr = 65, 65
        with s131.EccP131MetalSolver(
            w=30, num_threads=n_thr, batch_per_thread=b_thr,
            rng_t=itertools.count(500).__next__,
        ) as solver:
            solver.step(40, auto_replace=False)
            for idx in (0, 1, 31, 32, 64, 65 * 31 + 32, 65 * 63 + 17, 65 * 64 + 64):
                st = solver.get_walk_state(idx)
                ref = s131.replay_walk_fast(500 + idx, st["steps"], table, w=30)
                self.assertIsNotNone(ref)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref[0], ref[1], ref[4], ref[5]),
                )

    def test_metal_phase_locked_split_fast_catchup_dp_and_maxlen(self):
        """Verify split Fast/Snap Ping-Pong path across w in {12, 28, 30, 32}, cycle-escape
        catch-up phase alignment, DP emission + auto-refill, and exact max_len abandonment."""
        self._require_metal()
        table = s131.build_eccp131_table()

        # Specialized function-constant widths {28, 30, 32} + general w=12
        for w_val in (28, 30, 32):
            with s131.EccP131MetalSolver(
                w=w_val, num_threads=64, batch_per_thread=16,
                max_len=8192, rng_t=itertools.count(2000 + w_val * 100).__next__,
            ) as solver:
                self.assertTrue(solver.is_phase_aligned)
                # Step 4107 crosses snap window (0..16), fast window (16..4096), snap save at 4096, and second snap window!
                solver.step(4107, auto_replace=False)
                self.assertTrue(solver.is_phase_aligned)
                for idx in (0, 1, 31, 32, 63, 64 * 8 + 5, 64 * 15 + 63):
                    st = solver.get_walk_state(idx)
                    ref = s131.replay_walk_fast(st["t"], st["steps"], table, w=w_val)
                    self.assertIsNotNone(ref)
                    self.assertEqual(
                        (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                        (ref[0], ref[1], ref[4], ref[5]),
                    )
                # Advance to exact max_len=8192 -> all remaining active slots must abandon cleanly
                solver.step(8192 - 4107, auto_replace=False)
                self.assertGreater(solver.abandoned, 0)
                for idx in (0, 31, 63, 64 * 15 + 63):
                    st = solver.get_walk_state(idx)
                    self.assertEqual(st["active"], 0)
                    self.assertLessEqual(st["steps"], 8192)

        # General w=12 with frequent DPs, cycle escapes, and auto_replace=True
        with s131.EccP131MetalSolver(
            w=12, num_threads=64, batch_per_thread=16,
            max_len=4096, rng_t=itertools.count(90_000).__next__,
        ) as solver:
            dps = solver.step(s131.SNAP_MASK + 1, auto_replace=True)
            self.assertGreater(len(dps), 20)
            self.assertTrue(solver.is_phase_aligned)
            for dp in dps[:25]:
                ref = s131.replay_walk_fast(dp["t"], dp["steps"], table, w=12)
                self.assertIsNotNone(ref)
                self.assertEqual((dp["x"], dp["y"]), (ref[0], ref[1]))
                self.assertEqual(s131._to_mont(dp["x"]) & ((1 << 12) - 1), 0)

    def test_metal_degeneracy_unaligned_and_c_abi_validation(self):
        """Verify degeneracy abandonment, unaligned mixed-phase execution, C ABI error rejection,
        and event-buffer overflow poisoning on Metal."""
        self._require_metal()
        lib = s131.load_eccp131_metal_lib()
        table = s131.build_eccp131_table()

        self.assertGreaterEqual(s131.eccp131_metal_device_count(), 1)
        self.assertGreater(int(lib.eccp131_metal_recommended_threads_for_device(0)), 0)
        self.assertGreater(int(lib.eccp131_metal_recommended_batch_for_device(0)), 0)
        self.assertEqual(int(lib.eccp131_metal_recommended_threads_for_device(999)), 0)
        self.assertEqual(int(lib.eccp131_metal_recommended_batch_for_device(999)), 0)
        with self.assertRaises(RuntimeError):
            s131.EccP131MetalSolver(w=30, num_threads=1, batch_per_thread=1, device_id=999, init_walks=False)
        with self.assertRaises(ValueError):
            s131.EccP131MetalSolver(w=30, device_id=999, init_walks=False)

        # Degenerate start x1 == rx[j] abandons immediately without stepping
        rx0, ry0, _, _ = table[0]
        ry0_m = s131._to_mont(ry0)
        y_even = ry0 if (ry0_m & 1) == 0 else (-ry0) % s131.ECCP131_P
        with s131.EccP131MetalSolver(w=30, num_threads=1, batch_per_thread=2, init_walks=False) as solver:
            # Slot 0: degenerate (x1 == rx[0], branch_j=0) at steps=3 (unaligned phase)
            solver.set_slot_raw(0, rx0, y_even, seed_t=777, steps=3, active=1, branch_j=0)
            # Slot 1: normal point at steps=0 (mixed phases -> unaligned path!)
            _, _, (sx, sy) = s131.derive_start(888)
            solver.set_slot_raw(1, sx, sy, seed_t=888, steps=0, active=1)
            self.assertFalse(solver.is_phase_aligned)
            solver.step(10, auto_replace=False)
            st0 = solver.get_walk_state(0)
            st1 = solver.get_walk_state(1)
            self.assertEqual(st0["active"], 0)
            self.assertEqual(st0["steps"], 3)
            self.assertEqual(solver.abandoned, 1)
            ref1 = s131.replay_walk_fast(888, st1["steps"], table, w=30)
            self.assertIsNotNone(ref1)
            self.assertEqual((st1["x"], st1["y"], st1["branch_j"]), (ref1[0], ref1[1], ref1[4]))

            # Reject off-curve / odd-y_m / duplicate init_slots_batch via C ABI
            bad_x = s131.U160.from_int_28(s131._to_mont(1))
            bad_y = s131.U160.from_int_28(s131._to_mont(2))
            self.assertEqual(
                lib.eccp131_metal_set_slot(solver.ctx, 0, ctypes.byref(bad_x), ctypes.byref(bad_y), 1, 0, 0, 1, 0),
                -1,
            )
            dup_reqs = (s131.SlotInitReq131 * 2)()
            dup_reqs[0].idx = 0
            dup_reqs[1].idx = 0
            px_m, py_m, qx_m, qy_m, pqx_m, pqy_m = solver._gpu_init_bases
            out_inf = ctypes.c_uint32(0)
            self.assertEqual(
                lib.eccp131_metal_init_slots_batch(
                    solver.ctx, ctypes.byref(dup_reqs), 2,
                    ctypes.byref(px_m), ctypes.byref(py_m),
                    ctypes.byref(qx_m), ctypes.byref(qy_m),
                    ctypes.byref(pqx_m), ctypes.byref(pqy_m),
                    ctypes.byref(out_inf),
                ),
                -1,
            )
            # num_steps=0 is a safe no-op
            self.assertEqual(solver.step(0, auto_replace=False), [])

        # Event buffer overflow poisons context cleanly (out_err == -2 -> RuntimeError)
        with s131.EccP131MetalSolver(
            w=1, num_threads=32, batch_per_thread=4, max_events=2,
            rng_t=itertools.count(1000).__next__,
        ) as s_ov:
            with self.assertRaises(RuntimeError):
                s_ov.step(16, auto_replace=False)
            self.assertIsNone(s_ov.ctx)

    def test_metal_slot_checkpoint_roundtrip_and_corruption_rejection(self):
        """Atomic save_slot_checkpoint / load_slot_checkpoint preserves exact GPU state on
        Metal and rejects tampered/off-curve payloads atomically without altering live slots."""
        self._require_metal()
        table = s131.build_eccp131_table()
        with tempfile.TemporaryDirectory(prefix="eccp131_metal_ckpt_") as td:
            ckpt = Path(td) / "metal_slots.ckpt"
            with s131.EccP131MetalSolver(
                w=28, num_threads=16, batch_per_thread=4,
                rng_t=itertools.count(4000).__next__,
            ) as s1:
                s1.step(200, auto_replace=False)
                s1.save_slot_checkpoint(ckpt)
                s1.step(150, auto_replace=False)
                expected_states = [s1.get_walk_state(i) for i in range(64)]

            with s131.EccP131MetalSolver(
                w=28, num_threads=16, batch_per_thread=4,
                rng_t=itertools.count(9999).__next__, init_walks=False,
            ) as s2:
                s2.load_slot_checkpoint(ckpt)
                s2.step(150, auto_replace=False)
                for i in range(64):
                    self.assertEqual(s2.get_walk_state(i), expected_states[i])
                    st = s2.get_walk_state(i)
                    ref = s131.replay_walk_fast(st["t"], st["steps"], table, w=28)
                    self.assertIsNotNone(ref)
                    self.assertEqual((st["x"], st["y"], st["branch_j"]), (ref[0], ref[1], ref[4]))

                # Corrupt SHA-256 trailer -> rejected atomically without mutating live slot 0
                before0 = s2.get_walk_state(0)
                bad = bytearray(ckpt.read_bytes())
                bad[-1] ^= 0xFF
                bad_ckpt = Path(td) / "bad.ckpt"
                bad_ckpt.write_bytes(bad)
                with self.assertRaises(ValueError):
                    s2.load_slot_checkpoint(bad_ckpt)
                self.assertEqual(s2.get_walk_state(0), before0)

                # Direct C ABI import_slots rejects off-curve active point with -2
                n = s2.total_walks
                raw = bytearray(64 * n)
                c_raw = (ctypes.c_char * (64 * n)).from_buffer(raw)
                addr = ctypes.addressof(c_raw)
                lib = s131.load_eccp131_metal_lib()
                self.assertEqual(
                    lib.eccp131_metal_export_slots(
                        s2.ctx,
                        ctypes.c_void_p(addr), ctypes.c_void_p(addr + 16 * n),
                        ctypes.c_void_p(addr + 32 * n), ctypes.c_void_p(addr + 40 * n),
                        ctypes.c_void_p(addr + 48 * n), ctypes.c_void_p(addr + 56 * n),
                    ),
                    0,
                )
                # Flip bit 0 of x_lo[0] -> off-curve active slot -> -2
                raw[0] ^= 1
                self.assertEqual(
                    lib.eccp131_metal_import_slots(
                        s2.ctx,
                        ctypes.c_void_p(addr), ctypes.c_void_p(addr + 16 * n),
                        ctypes.c_void_p(addr + 32 * n), ctypes.c_void_p(addr + 40 * n),
                        ctypes.c_void_p(addr + 48 * n), ctypes.c_void_p(addr + 56 * n),
                    ),
                    -2,
                )
                self.assertEqual(s2.get_walk_state(0), before0)

    def test_metal_two_contexts_distinct_tables_isolated(self):
        """Two simultaneous Metal contexts with distinct walk tables must not interfere."""
        self._require_metal()
        t_a = s131.build_eccp131_table(tag=b"metal-ctx-a")
        t_b = s131.build_eccp131_table(tag=b"metal-ctx-b")
        with s131.EccP131MetalSolver(w=30, num_threads=4, batch_per_thread=4, tag=b"metal-ctx-a",
                                     rng_t=itertools.count(10).__next__) as sa, \
             s131.EccP131MetalSolver(w=30, num_threads=4, batch_per_thread=4, tag=b"metal-ctx-b",
                                     rng_t=itertools.count(10).__next__) as sb:
            sa.step(120, auto_replace=False)
            sb.step(120, auto_replace=False)
            for idx in range(16):
                sta, stb = sa.get_walk_state(idx), sb.get_walk_state(idx)
                ra = s131.replay_walk_fast(10 + idx, sta["steps"], t_a, w=30, tag=b"metal-ctx-a")
                rb = s131.replay_walk_fast(10 + idx, stb["steps"], t_b, w=30, tag=b"metal-ctx-b")
                self.assertEqual((sta["x"], sta["y"]), (ra[0], ra[1]))
                self.assertEqual((stb["x"], stb["y"]), (rb[0], rb[1]))
                self.assertNotEqual(sta["x"], stb["x"])

    def test_metal_end_to_end_dl_recovery_on_real_eccp131(self):
        """Plant a collision on the real 131-bit Certicom ECCp-131 curve with a known
        discrete log and recover the exact 131-bit secret using EccP131MetalSolver + AsyncDpSink."""
        self._require_metal()
        c = s131.ECCP131_CURVE
        l_secret = 0x024A7E91B3C5D8F10293847561A2B3C45D % s131.ECCP131_N
        q_test = c.mul(l_secret, s131.ECCP131_P_POINT)
        tag = b"metal-dl-test"
        w = 8
        table = s131.build_eccp131_table(q_point=q_test, tag=tag)

        # Find a seed that reaches a DP in a moderate number of steps (> 25)
        seed1 = None
        dp_steps = None
        for cand in range(1, 500):
            for step_i in range(1, 500):
                res = s131.replay_walk_fast(cand, step_i, table, w=w, q_point=q_test, tag=tag)
                if res is None:
                    break
                if (s131._to_mont(res[0]) & ((1 << w) - 1)) == 0:
                    if step_i >= 25:
                        seed1 = cand
                        dp_steps = step_i
                    break
            if seed1 is not None:
                break
        self.assertIsNotNone(seed1)

        # Plant walk 2 on the exact mid-point of walk 1 with a distinct (a2, b2) representation
        mid = s131.replay_walk_fast(seed1, 10, table, w=w, q_point=q_test, tag=tag)
        self.assertIsNotNone(mid)
        mx, my, ma, mb, _, _ = mid
        k_shift = 123456789
        a2 = (ma - k_shift * l_secret) % s131.ECCP131_N
        b2 = (mb + k_shift) % s131.ECCP131_N
        self.assertEqual(
            c.add(c.mul(a2, s131.ECCP131_P_POINT), c.mul(b2, q_test)),
            (mx, my),
        )

        with tempfile.TemporaryDirectory(prefix="eccp131_metal_dl_") as td:
            ckpt = Path(td) / "dl.dpbin"
            with s131.AsyncDpSink(
                table, w=w, q_point=q_test, tag=tag, checkpoint_path=ckpt,
                start_overrides={999999: (a2, b2, (mx, my))},
            ) as sink:
                with s131.EccP131MetalSolver(
                    w=w, num_threads=2, batch_per_thread=2,
                    q_point=q_test, tag=tag, init_walks=False, dp_sink=sink,
                ) as solver:
                    _, _, (x1, y1) = s131.derive_start(seed1, q_point=q_test, tag=tag)
                    solver.set_slot_raw(0, x1, y1, seed_t=seed1, steps=0, active=1)
                    solver.set_slot_raw(1, mx, my, seed_t=999999, steps=0, active=1)
                    solver.step(dp_steps + 20, auto_replace=False)
                sink.flush()
                self.assertEqual(sink.solution, l_secret)

    def test_metal_live_distributed_worker_and_c11_audit(self):
        """End-to-end live Apple Silicon Metal DistributedLeaseWorker against an in-process
        CoordinatorHTTPServer with mandatory C11 spot-replay auditing & team leaderboard."""
        self._require_metal()
        w = 8
        # 1. Live Metal boot health check + throughput watchdog
        health = c131.check_spot_gpu_health(
            device_id=0,
            w=w,
            backend="metal",
            min_raw_bps=0.001,
            throughput_probe_sec=0.3,
            num_threads=64,
            batch_per_thread=16,
            steps_per_call=256,
        )
        self.assertEqual(health["backend"], "metal")
        self.assertFalse(health["stopped"])
        self.assertGreater(health["measured_raw_bps"], 0.001)

        # 2. Live HTTP coordinator + Metal worker submitting real C11-audited DPs
        with tempfile.TemporaryDirectory(prefix="eccp131_metal_cluster_") as td:
            td_p = Path(td)
            with c131.CoordinatorState(
                td_p / "coord",
                w=w,
                allow_public_workers=True,
                audit_samples_untrusted=4,
                audit_rate_untrusted=1.0,
            ) as coord:
                srv = c131.CoordinatorHTTPServer(("127.0.0.1", 0), coord)
                thr = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thr.start()
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                try:
                    worker = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "worker",
                        worker_id="apple-m-test",
                        team="AppleMetalTeam",
                        device_id=0,
                        num_threads=64,
                        batch_per_thread=16,
                        steps_per_call=512,
                        lease_seeds=4096,
                        allow_insecure_http=True,
                        backend="metal",
                    )
                    res = worker.run(max_batches=2, release_on_stop=False)
                    self.assertEqual(res["batches_ran"], 2)
                    self.assertGreater(res["uploaded_dps"], 0)
                    self.assertTrue(worker.slot_ckpt_path.exists())
                    self.assertTrue(worker.lease_meta_path.exists())

                    # Resume from saved Metal slot checkpoint and run 1 more batch
                    worker2 = c131.DistributedLeaseWorker(
                        coordinator_url=url,
                        work_dir=td_p / "worker",
                        worker_id="apple-m-test",
                        team="AppleMetalTeam",
                        device_id=0,
                        num_threads=64,
                        batch_per_thread=16,
                        steps_per_call=512,
                        lease_seeds=4096,
                        allow_insecure_http=True,
                        backend="metal",
                    )
                    res2 = worker2.run(max_batches=1, release_on_stop=True)
                    self.assertEqual(res2["batches_ran"], 1)

                    coord.flush_background_tasks()
                    lb = coord.get_leaderboard(limit=10)
                    self.assertGreater(lb["total_verified_dps"], 0)
                    self.assertGreater(lb["audits_passed"], 0)
                    self.assertEqual(lb["audits_failed"], 0)
                    self.assertEqual(lb["teams"][0]["team"], "AppleMetalTeam")
                    self.assertEqual(lb["workers"][0]["handle"], "apple-m-test")
                finally:
                    srv.shutdown()
                    srv.server_close()
                    thr.join(timeout=5)

    def test_metal_pornin_inversion_boundaries(self):
        """Exercise unified 1-loop Pornin 2020 binary XGCD modular inversion on Metal across
        all 21 adversarial denominators (1, 2, p-1, limb powers of 2, m4==1/sh==-1, m2/lz==30,
        b_n<0, 9-round worst-case 2^130) in both scalar (T=1, B=1) and divergent 32-lane SIMD."""
        self._require_metal()
        p_f = s131.ECCP131_P
        c = s131.ECCP131_CURVE
        inv_r140 = pow(1 << 140, -1, p_f)
        table = s131.build_eccp131_table()

        target_dxms = [
            1, 2, 3, p_f - 1, p_f - 2,
            1 << 29, 1 << 30, (1 << 30) - 1,
            1 << 60, (1 << 60) + 1, p_f - (1 << 60),
            1 << 90, (1 << 90) - 1,
            1 << 120, (1 << 120) + 1, 1 << 121, 1 << 130,
            (1 << 140) % p_f,
            0x31fcfe00efbc6e6335b6f09e026bc35ab,  # deterministic round>=1 m4==1 (sh==-1)
            0x60e7a113ec1b8ca1f91e1d4c1ff49b79,  # deterministic m2!=0 && lz==30
            0x2bbab28c4bec3f8850f2dc1dbb389a405,  # deterministic b_n.v[4] < 0 negation
        ]
        custom_tbl = list(table)
        edge_cases = []
        for slot_i, dx_m in enumerate(target_dxms):
            pt1 = None
            pt_rx = None
            for tries in range(512):
                cand_x1m = (0x123456789ABCDEF + slot_i * 0x100003 + tries * 97) % p_f
                x1_aff = (cand_x1m * inv_r140) % p_f
                rhs1 = (pow(x1_aff, 3, p_f) + c.a * x1_aff + c.b) % p_f
                if pow(rhs1, (p_f - 1) // 2, p_f) != 1:
                    continue
                cand_rxm = (cand_x1m + dx_m) % p_f
                rx_aff = (cand_rxm * inv_r140) % p_f
                rhsr = (pow(rx_aff, 3, p_f) + c.a * rx_aff + c.b) % p_f
                if pow(rhsr, (p_f - 1) // 2, p_f) != 1:
                    continue
                y1_aff = pow(rhs1, (p_f + 1) // 4, p_f)
                if s131._to_mont(y1_aff) & 1:
                    y1_aff = p_f - y1_aff
                yr_aff = pow(rhsr, (p_f + 1) // 4, p_f)
                if s131._to_mont(yr_aff) & 1:
                    yr_aff = p_f - yr_aff
                pt1 = (x1_aff, y1_aff)
                pt_rx = (rx_aff, yr_aff)
                self.assertEqual((s131._to_mont(rx_aff) - s131._to_mont(x1_aff)) % p_f, dx_m)
                break
            self.assertIsNotNone(pt1, f"could not construct on-curve dx_m={dx_m:#x}")
            custom_tbl[slot_i] = (pt_rx[0], pt_rx[1], 1, 0)
            exp_step = s131._step_one_point(pt1, 1, 0, slot_i, custom_tbl, 28)
            self.assertIsNotNone(exp_step)
            edge_cases.append((slot_i, pt1, exp_step))

        with mock.patch.object(s131, "build_eccp131_table", return_value=custom_tbl):
            # (a) Single-lane (T=1, B=1) exact inversion for every boundary dx_m
            for slot_i, pt1, exp_step in edge_cases:
                with s131.EccP131MetalSolver(w=28, num_threads=1, batch_per_thread=1,
                                             init_walks=False) as s1:
                    s1.set_slot_raw(0, pt1[0], pt1[1], seed_t=100 + slot_i,
                                    steps=0, active=1, branch_j=slot_i)
                    s1.step(1, auto_replace=False)
                    st = s1.get_walk_state(0)
                    self.assertEqual(
                        (st["x"], st["y"], st["branch_j"]),
                        (exp_step[0][0], exp_step[0][1], exp_step[3]),
                        f"Metal Pornin single-lane mismatch for edge case #{slot_i}",
                    )

            # (b) Mixed 32-lane SIMD group: all 21 edge cases + 11 random walks diverging together
            with s131.EccP131MetalSolver(w=28, num_threads=32, batch_per_thread=1,
                                         init_walks=False) as sw32:
                rand_exp = {}
                for slot_i, pt1, exp_step in edge_cases:
                    sw32.set_slot_raw(slot_i, pt1[0], pt1[1], seed_t=200 + slot_i,
                                      steps=0, active=1, branch_j=slot_i)
                for lane in range(len(edge_cases), 32):
                    _, _, rpt = s131.derive_start(500 + lane)
                    rbr = (s131._to_mont(rpt[0]) >> 28) & 255
                    sw32.set_slot_raw(lane, rpt[0], rpt[1], seed_t=500 + lane,
                                      steps=0, active=1, branch_j=rbr)
                    rand_exp[lane] = s131._step_one_point(rpt, 1, 0, rbr, custom_tbl, 28)
                sw32.step(1, auto_replace=False)
                for slot_i, _, exp_step in edge_cases:
                    st = sw32.get_walk_state(slot_i)
                    self.assertEqual((st["x"], st["y"], st["branch_j"]),
                                     (exp_step[0][0], exp_step[0][1], exp_step[3]))
                for lane, exp_r in rand_exp.items():
                    st = sw32.get_walk_state(lane)
                    self.assertEqual((st["x"], st["y"], st["branch_j"]),
                                     (exp_r[0][0], exp_r[0][1], exp_r[3]))

    def test_metal_edge_modes_b1_w1_w63_tg_tbl_nonmult_maxlen_and_multicb(self):
        """Exercise B=1, w=1 & w=63, FC_USE_TG_TBL=1 + threadgroup prefix slots,
        non-multiple-of-1024 max_len fallback, and aggressive multi-CB step chunking."""
        self._require_metal()
        table = s131.build_eccp131_table()

        # 1. B=1 across SNAP_MASK wrap-around
        with s131.EccP131MetalSolver(w=30, num_threads=17, batch_per_thread=1,
                                     rng_t=itertools.count(3000).__next__) as sb1:
            sb1.step(s131.SNAP_MASK + 25, auto_replace=False)
            for idx in range(17):
                st = sb1.get_walk_state(idx)
                ref = s131.replay_walk_fast(3000 + idx, st["steps"], table, w=30)
                self.assertIsNotNone(ref)
                self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                 (ref[0], ref[1], ref[4], ref[5]))

        # 2. w=1 (high DP rate + simultaneous DP/cycle priority) and w=63 (64-w shift boundary)
        f3_pt = (
            862320478317845512694321610883307959905,
            1042467345752291654936317812759288572959,
        )
        with s131.EccP131MetalSolver(w=1, num_threads=1, batch_per_thread=1, init_walks=False) as sw1:
            sw1.set_slot_raw(0, f3_pt[0], f3_pt[1], seed_t=1, steps=0, active=1)
            dps1 = sw1.step(4, auto_replace=False)
            self.assertEqual(len(dps1), 1)
            self.assertEqual(dps1[0]["steps"], 4)
            self.assertEqual((dps1[0]["x"], dps1[0]["y"]), f3_pt)
            self.assertEqual(sw1.cycle_escapes, 0)
        with s131.EccP131MetalSolver(w=63, num_threads=8, batch_per_thread=4,
                                     rng_t=itertools.count(7000).__next__) as sw63:
            sw63.step(120, auto_replace=False)
            for idx in (0, 7, 15, 31):
                st = sw63.get_walk_state(idx)
                ref = s131.replay_walk_fast(7000 + idx, st["steps"], table, w=63)
                self.assertIsNotNone(ref)
                self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                 (ref[0], ref[1], ref[4], ref[5]))

        # 3. FC_USE_TG_TBL=1 + threadgroup prefix slots (sh_pref_slots=8)
        with mock.patch.dict(
            os.environ,
            {"ECCP131_METAL_TG_TBL": "1", "ECCP131_METAL_MAX_SH_PREF": "8", "ECCP131_METAL_TG_SIZE": "64"},
            clear=False,
        ):
            with s131.EccP131MetalSolver(w=30, num_threads=64, batch_per_thread=12,
                                         rng_t=itertools.count(8000).__next__) as stg:
                stg.step(1050, auto_replace=False)
                for idx in (0, 1, 31, 63, 64 * 6 + 15, 64 * 11 + 63):
                    st = stg.get_walk_state(idx)
                    ref = s131.replay_walk_fast(8000 + idx, st["steps"], table, w=30)
                    self.assertIsNotNone(ref)
                    self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                     (ref[0], ref[1], ref[4], ref[5]))

        # 4. Non-multiple max_len=1500 (forces non-split-fast path) + aggressive multi-CB chunking (16 steps/CB)
        with mock.patch.dict(os.environ, {"ECCP131_METAL_CB_STEPS": "65536"}, clear=False):
            # 4a. Non-multiple max_len=1500 (non-split-fast across >90 CBs + non-catchup cycle escapes)
            with s131.EccP131MetalSolver(w=30, num_threads=256, batch_per_thread=16,
                                         max_len=1500, rng_t=itertools.count(12000).__next__) as snm:
                snm.step(1600, auto_replace=False)
                self.assertGreater(snm.abandoned, 0)
                for idx in (0, 31, 64, 255, 256 * 8 + 11, 256 * 15 + 255):
                    st = snm.get_walk_state(idx)
                    self.assertEqual(st["active"], 0)
                    self.assertLessEqual(st["steps"], 1500)
                    ref = s131.replay_walk_fast(12000 + idx, st["steps"], table, w=30)
                    self.assertIsNotNone(ref)
                    self.assertEqual((st["x"], st["y"], st["branch_j"]), (ref[0], ref[1], ref[4]))

            # 4b. Split-fast multi-CB chunking (max_steps_per_cb=16, 1100 steps -> ~69 CBs across SNAP_MASK)
            with s131.EccP131MetalSolver(w=30, num_threads=256, batch_per_thread=16,
                                         max_len=4096, rng_t=itertools.count(22000).__next__) as smc:
                smc.step(1100, auto_replace=False)
                self.assertTrue(smc.is_phase_aligned)
                for idx in (0, 31, 64, 255, 256 * 7 + 19, 256 * 15 + 255):
                    st = smc.get_walk_state(idx)
                    ref = s131.replay_walk_fast(22000 + idx, st["steps"], table, w=30)
                    self.assertIsNotNone(ref)
                    self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                     (ref[0], ref[1], ref[4], ref[5]))

        # 5. Cooperative batch inversion modes (L=0, L=1, L=2, L=3) + shared prefixes (without TG_TBL)
        for tg_sz, inv_lvl, sh_pref in ((32, 0, 0), (64, 1, 8), (128, 2, 6), (256, 3, 0)):
            with mock.patch.dict(
                os.environ,
                {
                    "ECCP131_METAL_TG_SIZE": str(tg_sz),
                    "ECCP131_METAL_INV_LEVELS": str(inv_lvl),
                    "ECCP131_METAL_MAX_SH_PREF": str(sh_pref),
                    "ECCP131_METAL_TG_TBL": "0",
                },
                clear=False,
            ):
                with s131.EccP131MetalSolver(w=30, num_threads=137, batch_per_thread=12,
                                             rng_t=itertools.count(30000 + tg_sz).__next__) as scop:
                    scop.step(1050, auto_replace=False)
                    self.assertTrue(scop.is_phase_aligned)
                    for idx in (0, 1, 31, 63, 64, 127, 136, 137 * 7 + 33, 137 * 11 + 136):
                        st = scop.get_walk_state(idx)
                        ref = s131.replay_walk_fast(30000 + tg_sz + idx, st["steps"], table, w=30)
                        self.assertIsNotNone(ref)
                        self.assertEqual(
                            (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                            (ref[0], ref[1], ref[4], ref[5]),
                            f"Metal coop mismatch for tg={tg_sz} L={inv_lvl} sh_pref={sh_pref} idx={idx}",
                        )


if __name__ == "__main__":
    unittest.main()
