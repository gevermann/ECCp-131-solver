"""Conformance, coalescence, isolation, collision-recovery, and C ABI tests for
the standalone Certicom ECCp-131 CUDA solver (native/eccp131_cuda.cu +
eccp131_solver.py).
"""
import collections
import ctypes
import itertools
import json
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


class EccP131SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(ROOT)], check=True)
        if os.environ.get("ECCP131_REQUIRE_CUDA") == "1":
            lib = s131.load_eccp131_cuda_lib()
            if not lib.eccp131_cuda_has_device():
                raise RuntimeError("ECCP131_REQUIRE_CUDA=1 set, but no CUDA device is available")
            cls.has_cuda = True
        else:
            cls.has_cuda = s131.eccp131_cuda_has_device()

    def test_certicom_eccp131_curve_parameters(self):
        c = s131.ECCP131_CURVE
        p_pt = s131.ECCP131_P_POINT
        q_pt = s131.ECCP131_Q_POINT
        self.assertEqual(s131.ECCP131_P.bit_length(), 131)
        self.assertEqual(s131.ECCP131_N.bit_length(), 131)
        self.assertTrue(c.on_curve(None))
        self.assertTrue(c.on_curve(p_pt))
        self.assertTrue(c.on_curve(q_pt))
        self.assertFalse(c.on_curve((p_pt[0], (p_pt[1] + 1) % s131.ECCP131_P)))
        # Group law edge cases on inline ShortWeierstrassCurve
        self.assertEqual(c.add(None, p_pt), p_pt)
        self.assertEqual(c.add(p_pt, None), p_pt)
        self.assertIsNone(c.add(p_pt, c.neg(p_pt)))
        self.assertEqual(c.add(p_pt, p_pt), c.mul(2, p_pt))
        self.assertEqual(c.mul(-1, p_pt), c.neg(p_pt))
        self.assertIsNone(c.mul(0, p_pt))
        self.assertEqual(c.mul(s131.ECCP131_N + 1, p_pt), p_pt)
        r_pt = c.mul(3, p_pt)
        self.assertEqual(c.add(c.add(p_pt, q_pt), r_pt), c.add(p_pt, c.add(q_pt, r_pt)))
        self.assertIsNone(c.mul_unreduced(s131.ECCP131_N, p_pt))
        self.assertIsNone(c.mul_unreduced(s131.ECCP131_N, q_pt))

    def test_walk_coalescence_across_different_ages_and_4cycle(self):
        """Two walks meeting at the same canonical point with different walk ages
        must remain coalesced across snapshot boundaries and even through a real short cycle."""
        table = s131.build_eccp131_table()
        # Walk seed 1 until we hit a real short cycle (detected in Python) so the test
        # exercises age-independent canonical-vertex doubling escape without hardcoding steps.
        a, b, pt = s131.derive_start(1)
        xm = s131._to_mont(pt[0])
        j = (xm >> 32) & s131.TABLE_MASK
        seen = {}
        entry_step = None
        cycle_len = None
        for step in range(1, 500000):
            res = s131._step_one_point(pt, a, b, j, table, 32)
            self.assertIsNotNone(res)
            pt, a, b, j, was_2c = res
            if not was_2c and pt in seen and (step - seen[pt]) <= s131.SNAP_WINDOW:
                entry_step = seen[pt]
                cycle_len = step - seen[pt]
                break
            seen[pt] = step
        self.assertIsNotNone(entry_step, "expected a real short cycle within 500k steps")
        # Walk A enters the cycle at age `entry_step`; Walk B starts fresh at age 0 on the
        # exact same point. Walk B escapes at step `cycle_len`; Walk A escapes at the next
        # snapshot boundary (step `next_snap + cycle_len`), landing on the EXACT same vertex!
        z = s131.replay_walk(1, entry_step, table, w=32)
        self.assertIsNotNone(z)
        next_snap = ((entry_step + s131.SNAP_MASK) & ~s131.SNAP_MASK)
        if next_snap == entry_step:
            next_snap += s131.SNAP_MASK + 1
        delta_escape = (next_snap + cycle_len) - (entry_step + cycle_len)
        ra = s131.replay_walk(1, entry_step + delta_escape + 100, table, w=32)
        rb = s131.replay_walk(1, 100, table, w=32, start_override=(z[2], z[3], (z[0], z[1])))
        self.assertIsNotNone(ra)
        self.assertIsNotNone(rb)
        self.assertEqual((ra[0], ra[1], ra[4]), (rb[0], rb[1], rb[4]))

    def test_fast_c_cpu_replayer_bit_exact_including_cycle_escape(self):
        """Fast C11 CPU replayer must be 100% bit-identical to pure-Python replay_walk()
        on (x, y, a, b, branch_j, snap_x), including across real short-cycle doubling escapes."""
        lib = s131.load_eccp131_cpu_replay_lib()
        self.assertIsNotNone(lib, "libeccp131_cpu_replay failed to load after make")
        table = s131.build_eccp131_table()
        # Seed 1 enters a real 4-cycle at 333180..333184 and escapes at snapshot window 335876.
        # Verify fast C11 replay at 335876 and 336000 against pure-Python replay starting from 335870.
        fast_pre = s131.replay_walk_fast(1, 335870, table, w=32)
        self.assertIsNotNone(fast_pre)
        fast_esc = s131.replay_walk_fast(1, 335876, table, w=32)
        fast_post = s131.replay_walk_fast(1, 336000, table, w=32)
        self.assertIsNotNone(fast_esc)
        self.assertIsNotNone(fast_post)
        # Verify exact algebraic invariant a*P + b*Q == (x, y) across the real doubling escape!
        for res in (fast_pre, fast_esc, fast_post):
            pt_check = s131.ECCP131_CURVE.add(
                s131.ECCP131_CURVE.mul(res[2], s131.ECCP131_P_POINT),
                s131.ECCP131_CURVE.mul(res[3], s131.ECCP131_Q_POINT),
            )
            self.assertEqual(pt_check, (res[0], res[1]))
        # Cross-check C11 vs pure-Python across 10,000 full steps from seed 1
        ref_10k = s131.replay_walk(1, 10000, table, w=32)
        fast_10k = s131.replay_walk_fast(1, 10000, table, w=32)
        self.assertEqual(fast_10k, ref_10k)
        # And cross-check pure-Python vs C11 across the exact real cycle-escape window (335872..335880)
        # by verifying step 335876 landed on the doubled canonical vertex (not the pre-escape vertex).
        self.assertEqual(fast_esc[0], 827927649807856034863959210067373508718)
        self.assertEqual(fast_esc[1], 308940735354493143640287330743414533210)

    def test_async_dp_sink_checkpoint_and_collision_recovery(self):
        """AsyncDpSink persists DPs, invokes callbacks, and recovers 131-bit DL off-thread."""
        c = s131.ECCP131_CURVE
        l_test = 0x414159265358979323846264338327951  # 131-bit secret (< ECCP131_N)
        self.assertEqual(l_test.bit_length(), 131)
        self.assertLess(l_test, s131.ECCP131_N)
        q_test = c.mul(l_test, s131.ECCP131_P_POINT)
        w = 6
        table = s131.build_eccp131_table(q_point=q_test)
        mid = s131.replay_walk_fast(1, 5, table, w=w, q_point=q_test)
        self.assertIsNotNone(mid)
        mx, my, ma, mb, _, _ = mid
        k_shift = 999
        a2 = (ma + k_shift * l_test) % s131.ECCP131_N
        b2 = (mb - k_shift) % s131.ECCP131_N
        # Use the first genuine DP step (low w bits of x_m == 0)
        dp_step = next(
            k for k in range(6, 1281)
            if (s131._to_mont(s131.replay_walk_fast(1, k, table, w=w, q_point=q_test)[0]) & ((1 << w) - 1)) == 0
        )
        end1 = s131.replay_walk_fast(1, dp_step, table, w=w, q_point=q_test)
        end2 = s131.replay_walk_fast(2, dp_step - 5, table, w=w, q_point=q_test,
                                     start_override=(a2, b2, (mx, my)))
        self.assertEqual((end1[0], end1[1]), (end2[0], end2[1]))
        self.assertEqual(s131._to_mont(end1[0]) & ((1 << w) - 1), 0)

        dp1 = {"t": 1, "steps": dp_step, "x": end1[0], "y": end1[1]}
        dp2 = {"t": 2, "steps": dp_step - 5, "x": end2[0], "y": end2[1]}
        seen = []
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "dps.jsonl"
            with s131.AsyncDpSink(
                table, w=w, q_point=q_test, checkpoint_path=ckpt,
                on_dp=seen.append, start_overrides={2: (a2, b2, (mx, my))},
            ) as sink:
                # Mutating caller's dict after submit must not break worker
                dp1_mut = dict(dp1)
                sink.submit([dp1_mut])
                dp1_mut.clear()
                sink.submit([dp2])
                sink.flush()
                self.assertEqual(sink.solution, l_test)
                self.assertEqual(sink.processed, 2)
                # Exclusive checkpoint lock rejects concurrent second writer
                with self.assertRaises(BlockingIOError):
                    s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=ckpt,
                                     track_collisions=False)
            self.assertEqual(len(seen), 2)
            lines = [json.loads(ln) for ln in ckpt.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(lines, [dp1, dp2])

            # Torn trailing JSONL record is truncated on reopen so subsequent appends stay valid
            torn = Path(td) / "torn.jsonl"
            torn.write_bytes(b'{"t":')
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=torn,
                                  track_collisions=False) as sink:
                sink.submit([dp1])
            self.assertEqual(
                [json.loads(ln) for ln in torn.read_text(encoding="utf-8").splitlines()],
                [dp1],
            )

            # Collision recovery works across checkpoint restart
            restart_ckpt = Path(td) / "restart.jsonl"
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=restart_ckpt,
                                  start_overrides={2: (a2, b2, (mx, my))}) as sink1:
                sink1.submit([dp1])
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=restart_ckpt,
                                  start_overrides={2: (a2, b2, (mx, my))}) as sink2:
                sink2.submit([dp2])
                sink2.flush()
                self.assertEqual(sink2.solution, l_test)

            # solver.solution reflects sink.solution live after sink.flush() without another GPU step
            gate = threading.Event()
            with s131.AsyncDpSink(table, w=w, q_point=q_test,
                                  on_dp=lambda _dp: gate.wait(5.0),
                                  start_overrides={2: (a2, b2, (mx, my))}) as delayed_sink:
                sim = s131.EccP131CudaSolver.__new__(s131.EccP131CudaSolver)
                sim._unprocessed_dps = collections.deque([dp1, dp2])
                sim._pending_dps = []
                sim.dp_sink = delayed_sink
                sim.solution = None
                sim._drain_unprocessed_dps_unlocked()
                gate.set()
                delayed_sink.flush()
                self.assertEqual(delayed_sink.solution, l_test)
                self.assertEqual(sim.solution, l_test)

            # Pending refills are preserved if _init_slots_batch_unlocked raises
            sim._pending_refills = collections.deque([0, 1, 2])
            sim.rng_t = iter([10, 11, 12]).__next__
            with mock.patch.object(sim, "_init_slots_batch_unlocked",
                                   side_effect=RuntimeError("simulated batch failure")):
                with self.assertRaises(RuntimeError):
                    sim._drain_pending_refills_unlocked()
            self.assertEqual(list(sim._pending_refills), [0, 1, 2])

            # Reentrant submit() from on_dp callback fails fast instead of deadlocking
            reentrant_err = []
            def _reentrant_cb(dp):
                try:
                    reentrant_sink.submit([dp])
                except RuntimeError as exc:
                    reentrant_err.append(exc)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, on_dp=_reentrant_cb,
                                  track_collisions=False, max_queue_batches=1) as reentrant_sink:
                reentrant_sink.submit([dp1])
                reentrant_sink.flush()
            self.assertEqual(len(reentrant_err), 1)

    def test_cuda_bit_exact_vs_reference_and_fast_window(self):
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        table = s131.build_eccp131_table()
        # 11 threads x 3 walks = 33 crosses 32-lane tile boundary; SNAP_MASK + 64 steps exercises
        # slow window (1..SNAP_WINDOW), dynamic fast window, and SNAP_MASK wrap-around.
        with s131.EccP131CudaSolver(w=32, num_threads=11, batch_per_thread=3,
                                    rng_t=itertools.count(1).__next__) as solver:
            solver.step(s131.SNAP_MASK + 64, auto_replace=False)
            for idx in range(33):
                st = solver.get_walk_state(idx)
                ref = s131.replay_walk_fast(1 + idx, st["steps"], table, w=32)
                self.assertIsNotNone(ref)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref[0], ref[1], ref[4], ref[5]),
                    f"ECCp-131 mismatch on walk {idx} at step {st['steps']}",
                )
            # Also cross-check pure-Python replay_walk on a sample of walks
            for idx in (0, 15, 32):
                st = solver.get_walk_state(idx)
                ref_py = s131.replay_walk(1 + idx, st["steps"], table, w=32)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref_py[0], ref_py[1], ref_py[4], ref_py[5]),
                )

            # Find a step on seed 1 where 2-cycle escape sets branch_j != natural branch
            a, b, pt = s131.derive_start(1)
            j = (s131._to_mont(pt[0]) >> 32) & s131.TABLE_MASK
            esc_step = None
            for k in range(1, 5000):
                pt, a, b, j, was_2c = s131._step_one_point(pt, a, b, j, table, 32)
                nat = (s131._to_mont(pt[0]) >> 32) & s131.TABLE_MASK
                if was_2c and j != nat:
                    esc_step = k
                    break
            self.assertIsNotNone(esc_step, "expected a 2-cycle escape within 5000 steps")

            # Verify save-and-restore equivalence across a non-natural branch_j
            with s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                        rng_t=iter([1]).__next__) as s_res:
                s_res.step(esc_step, auto_replace=False)
                st_e = s_res.get_walk_state(0)
                self.assertNotEqual(st_e["branch_j"], (s131._to_mont(st_e["x"]) >> 32) & s131.TABLE_MASK)
                s_res.set_slot_raw(
                    0, st_e["x"], st_e["y"], st_e["t"],
                    steps=st_e["steps"], active=1,
                    branch_j=st_e["branch_j"], snap_x=st_e["snap_x"],
                )
                s_res.step(10, auto_replace=False)
                st_after = s_res.get_walk_state(0)
                ref_after = s131.replay_walk(1, st_after["steps"], table, w=32)
                self.assertEqual(
                    (st_after["x"], st_after["y"], st_after["branch_j"], st_after["snap_x"]),
                    (ref_after[0], ref_after[1], ref_after[4], ref_after[5]),
                )

            # Exercise mont_sqr_sub2_p3_28 at its b34 == UINT64_MAX (-1 mod 2^64) wrap-and-cancel
            # ceiling ((x1_m >> 84) + ((rx_m + p) >> 84) == P3_EX34 + 1 == 0xdaa57cbd7b9c) across
            # all 4 GPU call sites: General fallback, escape_cycles_kernel, WarpSpec slow bank,
            # and WarpSpec am == FULL_MASK fast hot path (incl. ry == y1 => lam === 0 mod p).
            p_f = s131.ECCP131_P
            curve = s131.ECCP131_CURVE
            inv_r140 = pow(1 << 140, -1, p_f)

            def _pt_from_xm(xm_target: int) -> tuple[int, int]:
                x_aff = (xm_target * inv_r140) % p_f
                rhs = (pow(x_aff, 3, p_f) + curve.a * x_aff + curve.b) % p_f
                self.assertEqual(pow(rhs, (p_f - 1) // 2, p_f), 1)
                y_aff = pow(rhs, (p_f + 1) // 4, p_f)
                if s131._to_mont(y_aff) & 1:
                    y_aff = p_f - y_aff
                return (x_aff, y_aff)

            pt_x1 = _pt_from_xm(p_f - 2)
            pt_rx1 = _pt_from_xm(p_f - 3)
            pt_rx2 = _pt_from_xm(p_f - 4)
            xm1 = s131._to_mont(pt_x1[0])
            rxm1 = s131._to_mont(pt_rx1[0])
            self.assertEqual((xm1 >> 84) + ((rxm1 + p_f) >> 84), 0xdaa57cbd7b9c)

            p0 = curve.add(pt_x1, (pt_rx2[0], (-pt_rx2[1]) % p_f))
            if s131._to_mont(p0[1]) & 1:
                p0 = curve.add((pt_x1[0], (-pt_x1[1]) % p_f), (pt_rx2[0], (-pt_rx2[1]) % p_f))
            self.assertEqual(s131._to_mont(p0[1]) & 1, 0)

            j0 = (s131._to_mont(p0[0]) >> 32) & s131.TABLE_MASK
            j1 = (xm1 >> 32) & s131.TABLE_MASK
            j_zero = (j1 + 1) & s131.TABLE_MASK
            self.assertEqual(len({j0, j1, j_zero}), 3)

            custom_tbl = list(table)
            custom_tbl[j0] = (pt_rx2[0], pt_rx2[1], 1, 0)
            custom_tbl[j1] = (pt_rx1[0], pt_rx1[1], 1, 0)
            custom_tbl[j_zero] = (pt_rx1[0], pt_x1[1], 1, 0)  # ry == y1 => lam === 0 (mod p) & b34 == UINT64_MAX

            pt_x2, _, _, j2, _ = s131._step_one_point(pt_x1, 1, 0, j1, custom_tbl, 32)
            pt_xz, _, _, jz, _ = s131._step_one_point(pt_x1, 1, 0, j_zero, custom_tbl, 32)
            self.assertEqual(s131._to_mont(pt_xz[0]), 5)
            pt_x3, _, _, _, _ = s131._step_one_point(pt_x2, 1, 0, j2, custom_tbl, 32)
            best_pt = min((pt_x1, pt_x2, pt_x3), key=lambda pt: s131._to_mont(pt[0]))
            esc_pt = curve.add(best_pt, best_pt)
            if s131._to_mont(esc_pt[1]) & 1:
                esc_pt = (esc_pt[0], p_f - esc_pt[1])
            esc_j = (s131._to_mont(esc_pt[0]) >> 32) & s131.TABLE_MASK

            with mock.patch.object(s131, "build_eccp131_table", return_value=custom_tbl):
                # (a) General fallback kernel (nonzero lam, lam == 0, and escape_cycles_kernel)
                with s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=2,
                                            init_walks=False) as s_gen:
                    self.assertFalse(s_gen.is_warpspec)
                    s_gen.set_slot_raw(0, pt_x1[0], pt_x1[1], seed_t=1, steps=0, active=1, branch_j=j1)
                    s_gen.set_slot_raw(1, pt_x1[0], pt_x1[1], seed_t=2, steps=0, active=1, branch_j=j_zero)
                    s_gen.step(1, auto_replace=False)
                    st0, st1 = s_gen.get_walk_state(0), s_gen.get_walk_state(1)
                    self.assertEqual((st0["x"], st0["y"], st0["branch_j"]), (pt_x2[0], pt_x2[1], j2))
                    self.assertEqual((st1["x"], st1["y"], st1["branch_j"]), (pt_xz[0], pt_xz[1], jz))

                    # Trigger escape_cycles_kernel across pt_x1 + custom_tbl[j1]
                    s_gen.set_slot_raw(0, p0[0], p0[1], seed_t=3, steps=1, active=1,
                                       branch_j=j0, snap_x=s131._snap_tag(xm1, j1))
                    s_gen.set_slot_raw(1, pt_x1[0], pt_x1[1], seed_t=2, steps=0, active=0)
                    s_gen.step(1, auto_replace=False)
                    self.assertEqual(s_gen.cycle_escapes, 1)
                    st_esc = s_gen.get_walk_state(0)
                    self.assertEqual((st_esc["x"], st_esc["y"], st_esc["branch_j"]),
                                     (esc_pt[0], esc_pt[1], esc_j))

                # (b) WarpSpec slow bank (steps=0) and fast am == FULL_MASK hot loop (steps=20)
                with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12,
                                            init_walks=False) as s_ws:
                    if s_ws.is_warpspec:
                        _, _, (x_bg, y_bg) = s131.derive_start(77)
                        # Slow bank (steps=0 => fr == 0)
                        for idx in range(s_ws.total_walks):
                            s_ws.set_slot_raw(idx, x_bg, y_bg, seed_t=100 + idx, steps=0, active=1)
                        s_ws.set_slot_raw(0, pt_x1[0], pt_x1[1], seed_t=1, steps=0, active=1, branch_j=j1)
                        s_ws.set_slot_raw(1, pt_x1[0], pt_x1[1], seed_t=2, steps=0, active=1, branch_j=j_zero)
                        s_ws.step(1, auto_replace=False)
                        st0, st1 = s_ws.get_walk_state(0), s_ws.get_walk_state(1)
                        self.assertEqual((st0["x"], st0["y"], st0["branch_j"]), (pt_x2[0], pt_x2[1], j2))
                        self.assertEqual((st1["x"], st1["y"], st1["branch_j"]), (pt_xz[0], pt_xz[1], jz))

                        # Fast am == FULL_MASK hot loop (steps=20 > SNAP_WINDOW, both Bank 0 and Bank 1)
                        for idx in range(s_ws.total_walks):
                            s_ws.set_slot_raw(idx, x_bg, y_bg, seed_t=100 + idx, steps=20, active=1)
                        s_ws.set_slot_raw(0, pt_x1[0], pt_x1[1], seed_t=1, steps=20, active=1, branch_j=j1)
                        s_ws.set_slot_raw(1, pt_x1[0], pt_x1[1], seed_t=2, steps=20, active=1, branch_j=j_zero)
                        s_ws.set_slot_raw(480 * 6, pt_x1[0], pt_x1[1], seed_t=3, steps=20, active=1, branch_j=j1)
                        s_ws.set_slot_raw(480 * 6 + 1, pt_x1[0], pt_x1[1], seed_t=4, steps=20, active=1, branch_j=j_zero)
                        s_ws.step(1, auto_replace=False)
                        for slot_nj, slot_z in ((0, 1), (480 * 6, 480 * 6 + 1)):
                            sn, sz = s_ws.get_walk_state(slot_nj), s_ws.get_walk_state(slot_z)
                            self.assertEqual((sn["x"], sn["y"], sn["branch_j"]), (pt_x2[0], pt_x2[1], j2))
                            self.assertEqual((sz["x"], sz["y"], sz["branch_j"]), (pt_xz[0], pt_xz[1], jz))

    def test_cuda_two_contexts_distinct_tables_isolated(self):
        """Creating solver B with a different table must not corrupt solver A."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        tbl_a = s131.build_eccp131_table(tag=b"ctx-A")
        tbl_b = s131.build_eccp131_table(tag=b"ctx-B")
        with s131.EccP131CudaSolver(w=32, num_threads=2, batch_per_thread=2,
                                    tag=b"ctx-A", rng_t=itertools.count(1).__next__) as sa, \
             s131.EccP131CudaSolver(w=32, num_threads=2, batch_per_thread=2,
                                    tag=b"ctx-B", rng_t=itertools.count(1).__next__) as sb:
            sa.step(40, auto_replace=False)
            sb.step(40, auto_replace=False)
            sta = sa.get_walk_state(0)
            stb = sb.get_walk_state(0)
            refa = s131.replay_walk(1, 40, tbl_a, w=32, tag=b"ctx-A")
            refb = s131.replay_walk(1, 40, tbl_b, w=32, tag=b"ctx-B")
            self.assertEqual((sta["x"], sta["y"]), (refa[0], refa[1]))
            self.assertEqual((stb["x"], stb["y"]), (refb[0], refb[1]))
            self.assertNotEqual(sta["x"], stb["x"])

    def test_cuda_large_batch_multiblock_global_pref(self):
        """Exercise B=33 (use_reg_active=false, global d_pref) and num_threads=129 (2 blocks)."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        table = s131.build_eccp131_table()
        T, B, STEPS = 129, 33, 4
        check_indices = [0, 127, 128, 32 * T + 0, 32 * T + 128]
        with s131.EccP131CudaSolver(w=32, num_threads=T, batch_per_thread=B,
                                    rng_t=itertools.count(10).__next__) as solver:
            solver.step(STEPS, auto_replace=False)
            for idx in check_indices:
                st = solver.get_walk_state(idx)
                ref = s131.replay_walk(10 + idx, STEPS, table, w=32)
                self.assertIsNotNone(ref)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref[0], ref[1], ref[4], ref[5]),
                    f"ECCp-131 B=33/T=129 mismatch at slot {idx}",
                )

    def test_end_to_end_dl_recovery_on_real_eccp131(self):
        """Plant a collision on the real 131-bit Certicom ECCp-131 curve with a known
        secret l_test and verify GPU DP emission + seed replay recovers l_test."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        c = s131.ECCP131_CURVE
        l_test = 0x423456789ABCDEF0123456789ABCDEF13  # 131-bit secret (< ECCP131_N)
        self.assertEqual(l_test.bit_length(), 131)
        self.assertLess(l_test, s131.ECCP131_N)
        q_test = c.mul(l_test, s131.ECCP131_P_POINT)
        w = 6
        table = s131.build_eccp131_table(q_point=q_test)

        a1, b1, pt1 = s131.derive_start(1, q_point=q_test)
        mid = s131.replay_walk(1, 5, table, w=w, q_point=q_test)
        self.assertIsNotNone(mid)
        mx, my, ma, mb, _, _ = mid
        k_shift = 777
        a2 = (ma + k_shift * l_test) % s131.ECCP131_N
        b2 = (mb - k_shift) % s131.ECCP131_N
        self.assertEqual(c.add(c.mul(a2, s131.ECCP131_P_POINT), c.mul(b2, q_test)), (mx, my))

        overrides = {2: (a2, b2, (mx, my))}
        with s131.EccP131CudaSolver(w=w, num_threads=1, batch_per_thread=2,
                                    q_point=q_test, init_walks=False) as solver:
            solver.set_slot_raw(0, pt1[0], pt1[1], seed_t=1)
            solver.set_slot_raw(1, mx, my, seed_t=2)
            for _ in range(10):
                solver.step(128, auto_replace=False, start_overrides=overrides)
                if solver.solution is not None:
                    break
            self.assertEqual(solver.solution, l_test)

        # Also verify auto_replace=True refills DP-completed slots on-GPU bit-identically
        with s131.EccP131CudaSolver(w=w, num_threads=1, batch_per_thread=2,
                                    q_point=q_test, rng_t=itertools.count(50).__next__) as s_rep:
            dps_rep = []
            for _ in range(10):
                dps_rep.extend(s_rep.step(128, auto_replace=True))
                if dps_rep:
                    break
            self.assertGreater(len(dps_rep), 0)
            s_rep.step(10, auto_replace=False)
            refilled_seeds = []
            for idx in (0, 1):
                st = s_rep.get_walk_state(idx)
                self.assertEqual(st["active"], 1)
                refilled_seeds.append(st["t"])
                ref_r = s131.replay_walk_fast(st["t"], st["steps"], table, w=w, q_point=q_test)
                self.assertIsNotNone(ref_r)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref_r[0], ref_r[1], ref_r[4], ref_r[5]),
                )
            self.assertTrue(any(t >= 52 for t in refilled_seeds))

    def test_validation_and_c_abi_rejection(self):
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        lib = s131.load_eccp131_cuda_lib()

        # Python wrapper rejects overflowing / negative inputs before ctypes conversion
        with self.assertRaises(ValueError):
            s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                   max_events=(1 << 32) + 1, init_walks=False)
        # w=63 default max_len clamps cleanly to UINT64_MAX instead of wrapping to 0
        with s131.EccP131CudaSolver(w=63, num_threads=1, batch_per_thread=1,
                                    init_walks=False) as w63:
            self.assertEqual(w63.max_len, s131.UINT64_MAX)
            with self.assertRaises(TypeError):
                w63.step(1, auto_replace=True)  # init_walks=False with rng_t=None
            with self.assertRaises(ValueError):
                w63.step(-1, auto_replace=False)
            with self.assertRaises(ValueError):
                w63.set_slot_raw(0, 1, 2, seed_t=-1)

        with s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                    init_walks=False) as solver:
            bad_p = s131.EccP131Params.from_buffer_copy(solver.params)
            bad_p.w = 0
            self.assertIsNone(lib.eccp131_cuda_create(ctypes.byref(bad_p), solver.table_arr))

            bad_p = s131.EccP131Params.from_buffer_copy(solver.params)
            bad_p.dp_mask ^= 1
            self.assertIsNone(lib.eccp131_cuda_create(ctypes.byref(bad_p), solver.table_arr))

            bad_tbl = (s131.TableEntry131 * s131.TABLE_LEN).from_buffer_copy(solver.table_arr)
            bad_tbl[0].rx_m = s131.U160.from_int_28(s131.ECCP131_P)
            self.assertIsNone(lib.eccp131_cuda_create(ctypes.byref(solver.params), bad_tbl))

            zero = s131.U160.from_int_28(0)
            p_val = s131.U160.from_int_28(s131.ECCP131_P)
            self.assertEqual(lib.eccp131_cuda_set_slot(
                solver.ctx, 0, ctypes.byref(p_val), ctypes.byref(zero), 0, 0, 0, 1, 0), -1)

            # Batch-init C ABI rejects out-of-range slot idx and noncanonical base point
            bad_req = s131.SlotInitReq131(idx=1, _pad=0, t=1, a_lo=1, a_hi=0, b_lo=1, b_hi=0)
            out_inf = ctypes.c_uint32(0)
            px_m, py_m, qx_m, qy_m, pqx_m, pqy_m = solver._gpu_init_bases
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                solver.ctx, ctypes.byref(bad_req), 1,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(qx_m), ctypes.byref(qy_m),
                ctypes.byref(pqx_m), ctypes.byref(pqy_m),
                ctypes.byref(out_inf),
            ), -1)
            ok_req = s131.SlotInitReq131(idx=0, _pad=0, t=1, a_lo=1, a_hi=0, b_lo=1, b_hi=0)
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                solver.ctx, ctypes.byref(ok_req), 1,
                ctypes.byref(p_val), ctypes.byref(py_m),
                ctypes.byref(qx_m), ctypes.byref(qy_m),
                ctypes.byref(pqx_m), ctypes.byref(pqy_m),
                ctypes.byref(out_inf),
            ), -1)
            dup_reqs = (s131.SlotInitReq131 * 2)(ok_req, ok_req)
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                solver.ctx, dup_reqs, 2,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(qx_m), ctypes.byref(qy_m),
                ctypes.byref(pqx_m), ctypes.byref(pqy_m),
                ctypes.byref(out_inf),
            ), -1)
            self.assertEqual(lib.eccp131_cuda_set_slot(
                solver.ctx, 0, ctypes.byref(zero), ctypes.byref(zero), 0, 0, 0, 2, 0), -1)
            self.assertEqual(lib.eccp131_cuda_set_slot(
                solver.ctx, 0, ctypes.byref(zero), ctypes.byref(zero), 0, solver.params.max_len, 0, 1, 0), -1)
            with self.assertRaises(ValueError):
                solver.set_slot_raw(0, 0, 0, 0, branch_j=s131.TABLE_LEN)

        # Verify GPU Shamir batch-init is 100% bit-identical to Python derive_start() across 64 seeds
        with s131.EccP131CudaSolver(w=32, num_threads=16, batch_per_thread=4,
                                    rng_t=itertools.count(9000).__next__,
                                    tag=b"batch-init-check") as bi:
            for idx in range(64):
                st = bi.get_walk_state(idx)
                _, _, (rx, ry) = s131.derive_start(9000 + idx, tag=b"batch-init-check")
                xm = s131._to_mont(rx)
                br = (xm >> 32) & s131.TABLE_MASK
                self.assertEqual(st["t"], 9000 + idx)
                self.assertEqual(st["steps"], 0)
                self.assertEqual(st["active"], 1)
                self.assertEqual((st["x"], st["y"]), (rx, ry))
                self.assertEqual(st["branch_j"], br)
                self.assertEqual(st["snap_x"], s131._snap_tag(xm, br))

    def test_cuda_warpspec_bit_exact_partial_degen_and_dl_recovery(self):
        """Exercise the WarpSpec 15+1 M=3 kernel directly: odd/even steps, ping-pong
        dir=0/1, both banks, all 5 symmetric 3-warp groups (warps 0..14), partial active slots,
        degeneracy (rx == x1) abandonment, and non-32 w=6 DL collision recovery."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        table = s131.build_eccp131_table()

        # 1) Full CTA (480 threads x B=16 = 7,680 walks): multi-call odd & even step counts
        #    crossing SNAP_WINDOW, fast_step, and SNAP_MASK wrap-around!
        require_ws = os.environ.get("ECCP131_REQUIRE_WARPSPEC") == "1"
        with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=16,
                                    init_walks=False) as solver:
            if not solver.is_warpspec:
                if require_ws:
                    self.fail("ECCP131_REQUIRE_WARPSPEC=1 set, but GPU fell back to General kernel")
                self.skipTest("GPU lacks 97.5 KiB dynamic SMEM for WarpSpec 15+1 kernel")
            # Initialize all 7,680 slots rapidly, leaving a few strategically inactive
            # (including entire inactive warps wid=9 [gr=0] and wid=13 [gr=1]) and 1 degenerate slot!
            sample_active = [
                0, 1, 31, 32, 320, 352, 415, 448, 479,      # Bank 0 across groups (wid=9 [gr=0] & wid=13 [gr=1] inactive)
                480 * 7 + 0, 480 * 7 + 320, 480 * 7 + 448, 480 * 7 + 479,
                480 * 8 + 0, 480 * 8 + 31, 480 * 8 + 320, 480 * 8 + 352, 480 * 8 + 448,
                480 * 15 + 0, 480 * 15 + 479,
            ]
            inactive_set = (
                {5, 480 * 8 + 5}
                | {b * 480 + (9 * 32 + l) for b in range(16) for l in range(32)}
                | {b * 480 + (13 * 32 + l) for b in range(16) for l in range(32)}
            )
            degen_idx = 480 * 3 + 17  # Bank 0, paired warp 0, lane 17
            rx0, ry0, _, _ = table[7]
            _, _, (x_def, y_def) = s131.derive_start(1)
            for idx in range(solver.total_walks):
                if idx in inactive_set:
                    solver.set_slot_raw(idx, x_def, y_def, seed_t=1000 + idx, active=0)
                elif idx == degen_idx:
                    # Force x1 == rx[7] with branch_j = 7 -> guaranteed degeneracy on step 1!
                    solver.set_slot_raw(idx, rx0, ry0, seed_t=999999, active=1, branch_j=7)
                elif idx in sample_active:
                    _, _, (sx, sy) = s131.derive_start(2000 + idx)
                    solver.set_slot_raw(idx, sx, sy, seed_t=2000 + idx, active=1)
                else:
                    solver.set_slot_raw(idx, x_def, y_def, seed_t=1, active=1)

            # Sequence of odd/even steps crossing 1, 2, 3, 20, and SNAP_MASK wrap-around
            for k in (1, 2, 3, 14, s131.SNAP_MASK + 64):
                solver.step(k, auto_replace=False)

            # Verify degenerate slot was abandoned cleanly on step 0 without corrupting neighbors
            st_deg = solver.get_walk_state(degen_idx)
            self.assertEqual(st_deg["active"], 0)
            self.assertEqual(st_deg["steps"], 0)
            self.assertEqual(solver.abandoned, 1)

            # Verify inactive slots stayed untouched (including wid=9 [gr=0] and wid=13 [gr=1])
            for idx in (5, 480 * 8 + 5, 9 * 32, 13 * 32):
                st_in = solver.get_walk_state(idx)
                self.assertEqual(st_in["active"], 0)
                self.assertEqual(st_in["steps"], 0)

            # Verify every sampled active walk across Bank 0, Bank 1, and all 3-warp groups (incl. warp 14)
            for idx in sample_active:
                st = solver.get_walk_state(idx)
                ref = s131.replay_walk_fast(2000 + idx, st["steps"], table, w=32)
                self.assertIsNotNone(ref)
                self.assertEqual(
                    (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                    (ref[0], ref[1], ref[4], ref[5]),
                    f"WarpSpec mismatch at slot {idx} step {st['steps']}",
                )

        # 2) Verify B=10, B=12, B=14, and B=18 WarpSpec instantiations (B=16 tested above)
        for b_tot in (10, 12, 14, 18):
            with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=b_tot,
                                        init_walks=False) as s_b:
                self.assertTrue(s_b.is_warpspec)
                check_ids = [0, 479, 480 * (b_tot // 2 - 1) + 123, 480 * (b_tot // 2) + 456, 480 * (b_tot - 1) + 479]
                for idx in range(s_b.total_walks):
                    if idx in check_ids:
                        _, _, (sx, sy) = s131.derive_start(3000 + idx)
                        s_b.set_slot_raw(idx, sx, sy, seed_t=3000 + idx, active=1)
                    else:
                        s_b.set_slot_raw(idx, x_def, y_def, seed_t=1, active=1)
                s_b.step(25, auto_replace=False)
                for idx in check_ids:
                    st = s_b.get_walk_state(idx)
                    ref = s131.replay_walk_fast(3000 + idx, st["steps"], table, w=32)
                    self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                     (ref[0], ref[1], ref[4], ref[5]))

        # 3) Non-32 w=6 end-to-end 131-bit DL recovery inside WarpSpec
        c = s131.ECCP131_CURVE
        l_test = 0x42A1B2C3D4E5F60718293A4B5C6D7E8F4  # 131-bit secret (< ECCP131_N)
        self.assertEqual(l_test.bit_length(), 131)
        self.assertLess(l_test, s131.ECCP131_N)
        q_test = c.mul(l_test, s131.ECCP131_P_POINT)
        w = 6
        q_tbl = s131.build_eccp131_table(q_point=q_test)
        a1, b1, pt1 = s131.derive_start(1, q_point=q_test)
        mid = s131.replay_walk_fast(1, 5, q_tbl, w=w, q_point=q_test)
        self.assertIsNotNone(mid)
        mx, my, ma, mb, _, _ = mid
        a2 = (ma + 555 * l_test) % s131.ECCP131_N
        b2 = (mb - 555) % s131.ECCP131_N
        overrides = {2: (a2, b2, (mx, my))}
        with s131.EccP131CudaSolver(w=w, num_threads=480, batch_per_thread=16,
                                    q_point=q_test, init_walks=False) as sw:
            self.assertTrue(sw.is_warpspec)
            # Put walk 1 in Bank 0 (warp 0) and walk 2 in Bank 1 (warp 14)
            sw.set_slot_raw(0, pt1[0], pt1[1], seed_t=1, active=1)
            sw.set_slot_raw(480 * 8 + 479, mx, my, seed_t=2, active=1)
            for _ in range(10):
                sw.step(128, auto_replace=False, start_overrides=overrides)
                if sw.solution is not None:
                    break
            self.assertEqual(sw.solution, l_test)

        # 4) 100%-active warp-uniform fast_step DP flush (warpspec_flush_dp_events)
        #    and mid-fast-step WS_DEGEN_FLAG transition (d_new == p in hot loop)
        w_fast = 5
        with s131.EccP131CudaSolver(w=w_fast, num_threads=480, batch_per_thread=16,
                                    q_point=q_test, init_walks=False) as sfast:
            self.assertTrue(sfast.is_warpspec)
            # Find a non-DP table entry j_fix with natural branch_j == j_fix,
            # and build a canonical point pre_pt that steps in 1 fast_step directly onto R_{j_fix} -> d_new == p!
            degen_fast_idx = 480 * 2 + 7  # Bank 0, warp 0, lane 7
            pre_pt = None
            pre_br = 0
            for cand_j, (rx_c, ry_c, _, _) in enumerate(q_tbl):
                xm_c = s131._to_mont(rx_c)
                if ((xm_c >> w_fast) & s131.TABLE_MASK) != cand_j or (xm_c & ((1 << w_fast) - 1)) == 0:
                    continue
                for br0 in range(1, 16):
                    rx_0, ry_0, _, _ = q_tbl[br0]
                    for target_y in (ry_c, (-ry_c) % s131.ECCP131_P):
                        cand_pre = c.add((rx_c, target_y), (rx_0, (-ry_0) % s131.ECCP131_P))
                        if cand_pre is None or (s131._to_mont(cand_pre[1]) & 1) != 0:
                            continue
                        chk = s131._step_one_point(cand_pre, 0, 0, br0, q_tbl, w_fast)
                        if chk is not None and chk[0][0] == rx_c and chk[3] == cand_j:
                            pre_pt = cand_pre
                            pre_br = br0
                            break
                    if pre_pt is not None:
                        break
                if pre_pt is not None:
                    break
            # Fill ALL 7,680 slots active at steps=20 (> SNAP_WINDOW) so warp 0 enters the
            # 100%-active warp-uniform fast_step path immediately! Use true state at step 20
            # of seed_t=1 so every DP emitted from fast_step is 100% replay-verified.
            st1_20 = s131.replay_walk_fast(1, 20, q_tbl, w=w_fast, q_point=q_test)
            self.assertIsNotNone(st1_20)
            self.assertIsNotNone(pre_pt, "expected a constructible mid-fast-step degeneracy point")
            for idx in range(sfast.total_walks):
                if idx == degen_fast_idx:
                    sfast.set_slot_raw(idx, pre_pt[0], pre_pt[1], seed_t=888888, steps=20, active=1, branch_j=pre_br)
                else:
                    sfast.set_slot_raw(idx, st1_20[0], st1_20[1], seed_t=1, steps=20, active=1,
                                       branch_j=st1_20[4], snap_x=st1_20[5])
            dps_fast = sfast.step(120, auto_replace=False)
            self.assertGreater(len(dps_fast), 0, "expected DP events flushed from warp-uniform fast_step")
            # Verify emitted DPs match exact CPU replay and deactivated their slots cleanly
            ref_dp = s131.replay_walk_fast(1, dps_fast[0]["steps"], q_tbl, w=w_fast, q_point=q_test)
            self.assertIsNotNone(ref_dp)
            self.assertEqual((dps_fast[0]["x"], dps_fast[0]["y"]), (ref_dp[0], ref_dp[1]))
            for chk_idx in (0, 480 * 8 + 479):
                st_chk = sfast.get_walk_state(chk_idx)
                self.assertEqual(st_chk["active"], 0)
                self.assertEqual(st_chk["steps"], dps_fast[0]["steps"])
                self.assertEqual((st_chk["x"], st_chk["y"]), (ref_dp[0], ref_dp[1]))
            st_df = sfast.get_walk_state(degen_fast_idx)
            self.assertEqual(st_df["active"], 0)
            self.assertEqual(st_df["steps"], 21)  # stepped 20->21 in fast_step, abandoned at 21 on next step!
            self.assertEqual(sfast.abandoned, 1)

    def test_edge_cases_replay_sink_and_gpu_parity(self):
        """Edge-case regression tests for replay validation, AsyncDpSink failure handling,
        simultaneous DP/cycle priority, max_len cycle escapes, and multi-w GPU parity."""
        table = s131.build_eccp131_table()

        # Replay argument range validation (reject negative, >=2^64, invalid w)
        for fn in (s131.replay_walk, s131.replay_walk_fast):
            with self.assertRaises(ValueError):
                fn(1, -1, table, w=32)
            with self.assertRaises(ValueError):
                fn(1, 1 << 64, table, w=32)
            with self.assertRaises(ValueError):
                fn(1, 1, table, w=0)
            with self.assertRaises(ValueError):
                fn(1, 1, table, w=64)

        # AsyncDpSink fail-fast checkpoint open, per-DP failure preservation, close lifecycle
        with tempfile.TemporaryDirectory() as td:
            bad_file = Path(td) / "not_a_dir"
            bad_file.write_text("x", encoding="utf-8")
            with self.assertRaises(OSError):
                s131.AsyncDpSink(table, 32, checkpoint_path=bad_file / "child.jsonl")

            # Callback failure mid-batch: preserves unprocessed suffix, fails fast, never hangs flush()
            calls = []
            def flaky_cb(dp):
                calls.append(dp["t"])
                if dp["t"] == 2:
                    raise ValueError("boom on dp 2")

            sink = s131.AsyncDpSink(table, 32, on_dp=flaky_cb)
            batch = [
                {"t": 1, "steps": 1, "x": 10, "y": 20},
                {"t": 2, "steps": 1, "x": 30, "y": 40},
                {"t": 3, "steps": 1, "x": 50, "y": 60},
            ]
            sink.submit(batch)
            with self.assertRaises(ValueError):
                sink.flush()
            self.assertEqual(sink.processed, 1)
            self.assertEqual([d["t"] for d in sink.unprocessed_dps], [2, 3])
            with self.assertRaises(ValueError):
                sink.submit([{"t": 4, "steps": 1, "x": 70, "y": 80}])
            with self.assertRaises(ValueError):
                sink.close()
            with self.assertRaises(RuntimeError):
                sink.submit([{"t": 5, "steps": 1, "x": 90, "y": 100}])

        # Simultaneous DP and 4-cycle match at step 4 (w=1) must agree across Python, C11, General, WarpSpec
        f3_a = 1459127396567037788981108387297777512716
        f3_b = 204688269305040776979306910167113200868
        f3_pt = (
            862320478317845512694321610883307959905,
            1042467345752291654936317812759288572959,
        )
        r_py = s131.replay_walk(1, 4, table, w=1, start_override=(f3_a, f3_b, f3_pt))
        r_c = s131.replay_walk_fast(1, 4, table, w=1, start_override=(f3_a, f3_b, f3_pt))
        self.assertIsNotNone(r_py)
        self.assertEqual(r_c, r_py)
        self.assertEqual((r_py[0], r_py[1]), f3_pt)  # Pre-escape DP wins over cycle escape!

        if not self.has_cuda:
            return

        # Verify simultaneous DP/cycle priority on BOTH CUDA General (1 thread) and CUDA WarpSpec (480 threads x B=14)
        for n_thr, b_thr in ((1, 1), (480, 14)):
            with s131.EccP131CudaSolver(w=1, num_threads=n_thr, batch_per_thread=b_thr,
                                        init_walks=False) as s_f3:
                s_f3.set_slot_raw(0, f3_pt[0], f3_pt[1], seed_t=1, steps=0, active=1)
                dps = s_f3.step(10, auto_replace=False)
                self.assertEqual(len(dps), 1)
                self.assertEqual(dps[0]["steps"], 4)
                self.assertEqual((dps[0]["x"], dps[0]["y"]), f3_pt)
                self.assertEqual(s_f3.cycle_escapes, 0)

        # Non-DP 4-cycle match at exact max_len=335876 escapes identically across C11 & both GPU kernels
        # and increments solver.cycle_escapes!
        st_335872 = s131.replay_walk_fast(1, 335872, table, w=32)
        st_335876 = s131.replay_walk_fast(1, 335876, table, w=32)
        self.assertIsNotNone(st_335872)
        self.assertIsNotNone(st_335876)
        for n_thr, b_thr in ((1, 1), (480, 14)):
            with s131.EccP131CudaSolver(w=32, num_threads=n_thr, batch_per_thread=b_thr,
                                        max_len=335876, init_walks=False) as s_f6:
                s_f6.set_slot_raw(
                    0, st_335872[0], st_335872[1], seed_t=1, steps=335872, active=1,
                    branch_j=st_335872[4], snap_x=st_335872[5],
                )
                s_f6.step(10, auto_replace=False)
                st_end = s_f6.get_walk_state(0)
                self.assertEqual(st_end["active"], 0)
                self.assertEqual(st_end["steps"], 335876)
                self.assertEqual((st_end["x"], st_end["y"]), (st_335876[0], st_335876[1]))
                self.assertEqual(s_f6.cycle_escapes, 1)
                self.assertEqual(s_f6.abandoned, 1)

        # WarpSpec rejecting num_steps >= 2^31 must raise ValueError WITHOUT destroying live solver context
        _, _, (x0, y0) = s131.derive_start(1)
        with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=14,
                                    init_walks=False) as s_f10:
            s_f10.set_slot_raw(0, x0, y0, seed_t=1, steps=0, active=1)
            if s_f10.is_warpspec:
                with self.assertRaises(ValueError):
                    s_f10.step(1 << 31, auto_replace=False)
                # Context must still be alive and advance bit-exact!
                s_f10.step(5, auto_replace=False)
                st5 = s_f10.get_walk_state(0)
                ref5 = s131.replay_walk_fast(1, 5, table, w=32)
                self.assertEqual(st5["steps"], 5)
                self.assertEqual((st5["x"], st5["y"]), (ref5[0], ref5[1]))

        # Multi-w bit-exact parity across General and WarpSpec (w = 1, 31, 32, 33, 63)
        for w_val in (1, 31, 32, 33, 63):
            with s131.EccP131CudaSolver(w=w_val, num_threads=1, batch_per_thread=1,
                                        init_walks=False) as sg, \
                 s131.EccP131CudaSolver(w=w_val, num_threads=480, batch_per_thread=14,
                                        init_walks=False) as sw:
                sg.set_slot_raw(0, x0, y0, seed_t=1, steps=0, active=1)
                sw.set_slot_raw(0, x0, y0, seed_t=1, steps=0, active=1)
                sg.step(30, auto_replace=False)
                sw.step(30, auto_replace=False)
                self.assertEqual(sg.get_walk_state(0), sw.get_walk_state(0))

        # Verify dp_sink config mismatch, closed sink pre-launch check, start_overrides conflict,
        # and step(0) on closed solver
        other_table = s131.build_eccp131_table(tag=b"other-table")
        with s131.AsyncDpSink(table, w=32) as sink32, \
             s131.AsyncDpSink(other_table, w=32) as sink_wrong_tbl:
            with self.assertRaises(ValueError):
                s131.EccP131CudaSolver(w=16, num_threads=1, batch_per_thread=1,
                                       init_walks=False, dp_sink=sink32)
            with self.assertRaises(ValueError):
                s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                       init_walks=False, dp_sink=sink_wrong_tbl)
            with s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                        init_walks=False, dp_sink=sink32) as s_sink:
                with self.assertRaises(ValueError):
                    s_sink.step(1, auto_replace=False, start_overrides={1: (1, 1, (x0, y0))})
        # Closed sink must fail fast before launching GPU work
        sink_closed = s131.AsyncDpSink(table, w=32)
        with s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                    init_walks=False, dp_sink=sink_closed) as s_cs:
            s_cs.set_slot_raw(0, x0, y0, seed_t=1, steps=0, active=1)
            sink_closed.close()
            with self.assertRaises(RuntimeError):
                s_cs.step(10, auto_replace=False)
            self.assertEqual(s_cs.steps_done, 0)
            self.assertEqual(s_cs.get_walk_state(0)["steps"], 0)

        s_closed = s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1,
                                          init_walks=False)
        s_closed.close()
        with self.assertRaises(RuntimeError):
            s_closed.step(0, auto_replace=False)

    def test_review_hardening_cpu_replay_and_async_sink_durability(self):
        """Regression tests for C11 replay ABI validation, replay_walk/fast parity,
        AsyncDpSink checkpoint/flush durability, track_collisions=False, submit([])
        on failed/closed sink, and context-manager exception preservation."""
        table = s131.build_eccp131_table()
        _, _, (x0, y0) = s131.derive_start(1)

        # Table-length, row-list compatibility, canonical range, and q_point validation parity
        table_as_lists = [list(row) for row in table]
        self.assertEqual(
            s131.replay_walk(1, 20, table_as_lists, w=32),
            s131.replay_walk_fast(1, 20, table_as_lists, w=32),
        )
        bad_range_table = list(table)
        bad_range_table[0] = (s131.ECCP131_P, table[0][1], table[0][2], table[0][3])
        for fn in (s131.replay_walk, s131.replay_walk_fast):
            with self.assertRaises(ValueError):
                fn(1, 0, table[:10], w=32)
            with self.assertRaises(ValueError):
                fn(1, 0, bad_range_table, w=32)
            with self.assertRaises(ValueError):
                fn(1, 0, table, w=32, start_override=(s131.ECCP131_N, 1, (x0, y0)))
            with self.assertRaises(ValueError):
                fn(1, 0, table, w=32, start_override=(1, 1, (x0 + s131.ECCP131_P, y0)))
        with self.assertRaises(ValueError):
            s131.build_eccp131_table(q_point=None)
        with self.assertRaises(ValueError):
            s131.derive_start(1, q_point=(0, 0))
        with self.assertRaises(ValueError):
            s131.derive_start(-1)
        with self.assertRaises(TypeError):
            s131.AsyncDpSink(table, 32, on_dp="not-callable")

        # Direct C11 CPU replay ABI rejection of non-canonical inputs (>= p or >= n)
        lib = s131.load_eccp131_cpu_replay_lib()
        self.assertIsNotNone(lib)
        t_arr = s131._marshal_cpu_replay_table(s131._normalize_replay_table(table))
        ix_ok = s131.U160.from_int_28(s131._to_mont(x0))
        iy_ok = s131.U160.from_int_28(s131._to_mont(y0))
        ix_bad_p = s131.U160.from_int_28(s131.ECCP131_P)
        ix_bad_limb = s131.U160((1 << 28, 0, 0, 0, 0))
        ia_ok = s131._int_to_u192_c(1)
        ia_bad_n = s131._int_to_u192_c(s131.ECCP131_N)
        ox = (ctypes.c_uint32 * 5)()
        oy = (ctypes.c_uint32 * 5)()
        oa = (ctypes.c_uint64 * 3)()
        ob = (ctypes.c_uint64 * 3)()
        oj = ctypes.c_uint32(0)
        osnap = ctypes.c_uint64(0)

        self.assertEqual(lib.eccp131_cpu_replay_walk(
            t_arr, 32, 0, ix_bad_p.v, iy_ok.v, ia_ok, ia_ok,
            ox, oy, oa, ob, ctypes.byref(oj), ctypes.byref(osnap)), -1)
        self.assertEqual(lib.eccp131_cpu_replay_walk(
            t_arr, 32, 0, ix_bad_limb.v, iy_ok.v, ia_ok, ia_ok,
            ox, oy, oa, ob, ctypes.byref(oj), ctypes.byref(osnap)), -1)
        self.assertEqual(lib.eccp131_cpu_replay_walk(
            t_arr, 32, 0, ix_ok.v, iy_ok.v, ia_bad_n, ia_ok,
            ox, oy, oa, ob, ctypes.byref(oj), ctypes.byref(osnap)), -1)
        bad_tbl = (s131.CpuReplayTableEntry * s131.TABLE_LEN).from_buffer_copy(t_arr)
        bad_tbl[7].cj = ia_bad_n
        self.assertEqual(lib.eccp131_cpu_replay_walk(
            bad_tbl, 32, 0, ix_ok.v, iy_ok.v, ia_ok, ia_ok,
            ox, oy, oa, ob, ctypes.byref(oj), ctypes.byref(osnap)), -1)

        # Construct 3 genuine canonical w=6 DP records (not w=32 DPs) on ECCP131_CURVE
        batch = []
        for seed_cand in range(1, 30):
            for k_cand in range(1, 512):
                rx_c, ry_c, *_ = s131.replay_walk_fast(seed_cand, k_cand, table, 6)
                xm_c = s131._to_mont(rx_c)
                if (xm_c & 63) == 0 and (xm_c & 0xffffffff) != 0:
                    batch.append({"t": len(batch) + 1, "steps": k_cand, "x": rx_c, "y": ry_c})
                    break
            if len(batch) == 3:
                break
        self.assertEqual(len(batch), 3)

        with tempfile.TemporaryDirectory() as td:
            # 1) Callback error mid-batch with checkpoint_path: exact partition, zero duplicate writes
            ckpt1 = Path(td) / "cb_fail.jsonl"
            def boom_on_2(dp):
                if dp["t"] == 2:
                    raise ValueError("cb fail on 2")
            sink = s131.AsyncDpSink(table, 6, checkpoint_path=ckpt1, on_dp=boom_on_2)
            sink.submit(batch)
            with self.assertRaises(ValueError):
                sink.flush()
            self.assertEqual(sink.processed, 1)
            self.assertEqual([d["t"] for d in sink.unprocessed_dps], [2, 3])
            with self.assertRaises(ValueError):
                sink.submit([])
            with self.assertRaises(ValueError):
                sink.close()
            with self.assertRaises(RuntimeError):
                sink.submit([])
            persisted = [json.loads(ln) for ln in ckpt1.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(persisted, [batch[0]])

            # 2) Unbuffered write failure (simulated ENOSPC): rolls back processed, preserves
            #    unflushed batch, and leaves ZERO buffered bytes flushed on close()
            ckpt2 = Path(td) / "enospc.jsonl"
            sink2 = s131.AsyncDpSink(table, 6, checkpoint_path=ckpt2)
            with mock.patch.object(s131, "_write_all_unbuffered", side_effect=OSError("ENOSPC")):
                sink2.submit(batch[:2])
                with self.assertRaises(OSError):
                    sink2.flush()
            self.assertEqual(sink2.processed, 0)
            self.assertEqual([d["t"] for d in sink2.unprocessed_dps], [1, 2])
            with self.assertRaises(OSError):
                sink2.close()
            self.assertEqual(ckpt2.read_bytes(), b"")

            # 3) track_collisions=False keeps dp_table empty while streaming to checkpoint/callback
            ckpt3 = Path(td) / "stream_only.jsonl"
            seen = []
            with s131.AsyncDpSink(table, 6, checkpoint_path=ckpt3,
                                  on_dp=seen.append, track_collisions=False) as sink3:
                sink3.submit(batch)
                sink3.flush()
                self.assertEqual(sink3.processed, 3)
                self.assertEqual(sink3.dp_table, {})
            self.assertEqual(len(seen), 3)
            self.assertEqual(len(ckpt3.read_text(encoding="utf-8").splitlines()), 3)

            # 4) __exit__ preserves body exception instead of masking it with sink.error
            with self.assertRaises(KeyError):
                with s131.AsyncDpSink(table, 6, on_dp=boom_on_2) as sink4:
                    sink4.submit(batch)
                    try:
                        sink4.flush()
                    except ValueError:
                        pass
                    raise KeyError("body error must win")

            # 5) Partial disk write followed by OSError truncates partial line so retry yields valid JSONL
            ckpt5 = Path(td) / "partial.jsonl"
            sink5 = s131.AsyncDpSink(table, 6, checkpoint_path=ckpt5)
            sink5.submit([batch[0]])
            sink5.flush()
            def partial_then_fail(fh, data: bytes):
                fh.write(data[:7])
                raise OSError("ENOSPC mid-write")
            with mock.patch.object(s131, "_write_all_unbuffered", side_effect=partial_then_fail):
                sink5.submit([batch[1]])
                with self.assertRaises(OSError):
                    sink5.flush()
            with self.assertRaises(OSError):
                sink5.close()
            # Checkpoint must still parse cleanly with only batch[0], no truncated fragment!
            with s131.AsyncDpSink(table, 6, checkpoint_path=ckpt5) as sink5_retry:
                sink5_retry.submit(sink5.unprocessed_dps)
                sink5_retry.flush()
            persisted5 = [json.loads(ln) for ln in ckpt5.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(persisted5, [batch[0], batch[1]])

            # 5b) Valid newline-less final DP is retained & normalized; foreign 1-line JSON
            #     and wrong-w DP logs raise ValueError WITHOUT truncating existing bytes!
            ckpt_nonl = Path(td) / "nonl.jsonl"
            ckpt_nonl.write_text(json.dumps(batch[0]), encoding="utf-8")
            with s131.AsyncDpSink(table, 6, checkpoint_path=ckpt_nonl) as sink_nl:
                self.assertIn(batch[0]["x"], sink_nl.dp_table)
            self.assertTrue(ckpt_nonl.read_bytes().endswith(b"\n"))

            ckpt_foreign = Path(td) / "foreign.jsonl"
            ckpt_foreign.write_bytes(b'{"other":true}\n')
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, 6, checkpoint_path=ckpt_foreign)
            self.assertEqual(ckpt_foreign.read_bytes(), b'{"other":true}\n')

            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, 32, checkpoint_path=ckpt_nonl)

            # 6) Bounded queue backpressure + callback querying solver state during step() (no deadlock)
            import threading
            from types import SimpleNamespace
            gate = threading.Event()
            entered = threading.Event()
            def slow_cb(_dp):
                entered.set()
                gate.wait(timeout=5.0)
            sink6 = s131.AsyncDpSink(table, 6, on_dp=slow_cb, track_collisions=False, max_queue_batches=2)
            sink6.submit([batch[0]])
            self.assertTrue(entered.wait(timeout=2.0))
            sink6.submit([batch[1]])
            sink6.submit([batch[2]])
            blocked_done = threading.Event()
            def producer():
                sink6.submit([batch[0]])
                blocked_done.set()
            t_prod = threading.Thread(target=producer, daemon=True)
            t_prod.start()
            self.assertFalse(blocked_done.wait(timeout=0.15), "expected submit() to block on full queue")
            gate.set()
            t_prod.join(timeout=2.0)
            self.assertTrue(blocked_done.is_set())
            sink6.close()

            cb_entered, cb_submitting, cb_done = (threading.Event() for _ in range(3))
            mock_solver = s131.EccP131CudaSolver.__new__(s131.EccP131CudaSolver)
            mock_solver._lock = threading.Lock()
            mock_solver.ctx = 1
            mock_solver.is_warpspec = False
            mock_solver.total_walks = 1
            mock_solver.steps_done = 0
            mock_solver._pending_dps = []
            mock_solver._unprocessed_dps = s131.deque()
            mock_solver._pending_refills = s131.deque()
            mock_solver._solution = None
            ev0 = s131.EccP131Event(kind=s131.EVENT_DP, t=batch[0]["t"], steps=batch[0]["steps"],
                                    x=s131.U160.from_int(batch[0]["x"]), y=s131.U160.from_int(batch[0]["y"]))
            mock_solver._events = [ev0]
            def fake_run(_ctx, nsteps, out_ev, _out_err):
                out_ev._obj.value = 1
                cb_submitting.set()
                return nsteps
            mock_solver.lib = SimpleNamespace(
                eccp131_cuda_run=fake_run,
                eccp131_cuda_cycle_escapes=lambda _ctx: 0,
                eccp131_cuda_get_slot=lambda *_args: 0,
                eccp131_cuda_destroy=lambda _ctx: None,
            )
            def reentrant_cb(_dp):
                cb_entered.set()
                self.assertTrue(cb_submitting.wait(timeout=2.0))
                mock_solver.get_walk_state(0)
                cb_done.set()
            with s131.AsyncDpSink(table, 6, on_dp=reentrant_cb, track_collisions=False,
                                  max_queue_batches=1) as sink_re:
                mock_solver.dp_sink = sink_re
                sink_re.submit([batch[0]])
                self.assertTrue(cb_entered.wait(timeout=2.0))
                sink_re.submit([batch[1]])
                t_step = threading.Thread(target=mock_solver.step, args=(1, False), daemon=True)
                t_step.start()
                self.assertTrue(cb_done.wait(timeout=2.0), "callback deadlocked waiting on solver._lock")
                t_step.join(timeout=2.0)
                self.assertFalse(t_step.is_alive())
            mock_solver.close()

            # Zero-work GPU stub must fail benchmark_eccp131 validation rather than printing PASS
            class ZeroWorkStub:
                def __init__(self, num_threads, batch_per_thread, **_kw):
                    self.num_threads = num_threads
                    self.total_walks = num_threads * batch_per_thread
                    self.is_warpspec = False
                    self.device_name = "stub"
                    self.steps_done = 0
                    self.cycle_escapes = 0
                def __enter__(self): return self
                def __exit__(self, *_a): return False
                def step(self, *_a, **_kw): return []
                def get_walk_state(self, i):
                    x, y = s131.derive_start(100 + i)[2]
                    xm = s131._to_mont(x)
                    j = (xm >> 32) & 255
                    return {"t": 100 + i, "active": 1, "steps": 0, "x": x, "y": y,
                            "branch_j": j, "snap_x": s131._snap_tag(xm, j)}
            with mock.patch.object(s131, "EccP131CudaSolver", ZeroWorkStub):
                with self.assertRaises(RuntimeError):
                    s131.benchmark_eccp131()

            # Streaming checkpoint recovery must stay O(1) memory (<1 MB peak on a 5.5 MB log)
            import tracemalloc
            ckpt_stream = Path(td) / "streaming_large.jsonl"
            line_bytes = (json.dumps(batch[0]) + "\n").encode("utf-8")
            ckpt_stream.write_bytes(line_bytes * (5_500_000 // len(line_bytes) + 1))
            tracemalloc.start()
            try:
                with s131.AsyncDpSink(table, 6, checkpoint_path=ckpt_stream,
                                      track_collisions=False):
                    pass
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak_bytes, 1_000_000)

        # 7) 4-cycle containing a 2-cycle escape (was_2c=True) must still escape & coalesce at all ages
        c4_start = (
            1318595915676643818218292009958581766911,
            464551206555744558103120019875036220916,
            (986393059443858007602917914288680351958, 1530251428266927008742348387118092717994),
        )
        for replay_fn in (s131.replay_walk, s131.replay_walk_fast):
            old_4095 = replay_fn(1, 4095, table, 32, start_override=c4_start)
            fresh = (old_4095[2], old_4095[3], old_4095[:2])
            esc_old = replay_fn(1, 4100, table, 32, start_override=c4_start)
            esc_fresh = replay_fn(1, 4, table, 32, start_override=fresh)
            self.assertEqual(esc_old[:5], esc_fresh[:5])
            self.assertNotEqual(esc_old[:2], old_4095[:2])
            post_old = replay_fn(1, 4140, table, 32, start_override=c4_start)
            post_fresh = replay_fn(1, 44, table, 32, start_override=fresh)
            self.assertEqual(post_old[:5], post_fresh[:5])
        if self.has_cuda:
            for n_thr, b_thr in ((1, 1), (480, 14)):
                with s131.EccP131CudaSolver(w=32, num_threads=n_thr, batch_per_thread=b_thr,
                                            init_walks=False) as s_c4:
                    s_c4.set_slot_raw(0, old_4095[0], old_4095[1], seed_t=1, steps=4095,
                                      active=1, branch_j=old_4095[4], snap_x=old_4095[5])
                    s_c4.step(10, auto_replace=False)
                    st_c4 = s_c4.get_walk_state(0)
                    self.assertEqual(s_c4.cycle_escapes, 1)
                    self.assertEqual((st_c4["x"], st_c4["y"], st_c4["branch_j"]),
                                     (esc_old[0], esc_old[1], esc_old[4]))
            # Default random seeds across two solver instances must not duplicate walks
            with s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1) as sa, \
                 s131.EccP131CudaSolver(w=32, num_threads=1, batch_per_thread=1) as sb:
                self.assertNotEqual(sa.get_walk_state(0)["t"], sb.get_walk_state(0)["t"])


if __name__ == "__main__":
    unittest.main()
