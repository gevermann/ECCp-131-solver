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
        if sys.platform != "win32":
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
        # Seed 1 enters a real 4-cycle at 333180..333184 and escapes at the next snapshot window + 4.
        # Verify fast C11 replay across pre-escape, exact escape step, and post-escape against Python.
        esc_snap = (333184 + s131.SNAP_MASK) & ~s131.SNAP_MASK
        esc_step = esc_snap + 4
        fast_pre = s131.replay_walk_fast(1, esc_snap - 2, table, w=32)
        self.assertIsNotNone(fast_pre)
        fast_esc = s131.replay_walk_fast(1, esc_step, table, w=32)
        fast_post = s131.replay_walk_fast(1, esc_step + 124, table, w=32)
        self.assertIsNotNone(fast_esc)
        self.assertIsNotNone(fast_post)
        # Verify exact algebraic invariant a*P + b*Q == (x, y) across the real doubling escape!
        for res in (fast_pre, fast_esc, fast_post):
            pt_check = s131.ECCP131_CURVE.add(
                s131.ECCP131_CURVE.mul(res[2], s131.ECCP131_P_POINT),
                s131.ECCP131_CURVE.mul(res[3], s131.ECCP131_Q_POINT),
            )
            self.assertEqual(pt_check, (res[0], res[1]))
        # Cross-check C11 vs pure-Python across 10,000 full steps from seed 1 (crosses >= 2 SNAP_MASK periods)
        ref_10k = s131.replay_walk(1, 10000, table, w=32)
        fast_10k = s131.replay_walk_fast(1, 10000, table, w=32)
        self.assertEqual(fast_10k, ref_10k)
        # Cross-check age-independent canonical doubled vertex at esc_step
        self.assertEqual(fast_esc[0], 827927649807856034863959210067373508718)
        self.assertEqual(fast_esc[1], 308940735354493143640287330743414533210)
        # Also verify w=28 and w=30 branch specializations in C11 match pure-Python across 5,000 steps
        for w_spec in (28, 30):
            self.assertEqual(
                s131.replay_walk(1, 5000, table, w=w_spec),
                s131.replay_walk_fast(1, 5000, table, w=w_spec),
            )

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

            # Also exercise mont_mul_sub_p_28 at its bi(i=4) == UINT64_MAX (-1 mod 2^64) wrap-and-cancel
            # ceiling (y1_m == p - 1 => (y1_m >> 84) == P1_EX34 + 1 == 0x48e1d43f2934) across General,
            # escape_cycles_kernel, WarpSpec slow bank, and WarpSpec am == FULL_MASK fast hot path (both banks)!
            pt_ymax = (
                1295853576791484237468969606830257685684,
                1471339956170518378107908566837496417864,
            )
            self.assertTrue(curve.on_curve(pt_ymax))
            self.assertEqual(s131._to_mont(pt_ymax[1]), p_f - 1)
            jy1 = (s131._to_mont(pt_ymax[0]) >> 28) & s131.TABLE_MASK
            jy_zero = (jy1 + 1) & s131.TABLE_MASK
            tbl_y = list(table)
            tbl_y[jy1] = (pt_rx1[0], pt_rx1[1], 1, 0)
            tbl_y[jy_zero] = (pt_rx1[0], pt_ymax[1], 1, 0)  # ry == y1 => lam === 0 & y1_m == p - 1
            pty_2, _, _, jy2, _ = s131._step_one_point(pt_ymax, 1, 0, jy1, tbl_y, 28)
            pty_z, _, _, jyz, _ = s131._step_one_point(pt_ymax, 1, 0, jy_zero, tbl_y, 28)
            pty_dbl, _ = s131.canonicalize_point(curve.add(pt_ymax, pt_ymax))
            jy_dbl = (s131._to_mont(pty_dbl[0]) >> 28) & s131.TABLE_MASK
            snap_ymax = s131._snap_tag(s131._to_mont(pt_ymax[0]), jy1)
            with mock.patch.object(s131, "build_eccp131_table", return_value=tbl_y):
                with s131.EccP131CudaSolver(w=28, num_threads=1, batch_per_thread=2, init_walks=False) as sg_y:
                    sg_y.set_slot_raw(0, pt_ymax[0], pt_ymax[1], seed_t=1, steps=0, active=1, branch_j=jy1)
                    sg_y.set_slot_raw(1, pt_ymax[0], pt_ymax[1], seed_t=2, steps=0, active=1, branch_j=jy_zero)
                    sg_y.step(1, auto_replace=False)
                    s0, s1 = sg_y.get_walk_state(0), sg_y.get_walk_state(1)
                    self.assertEqual((s0["x"], s0["y"], s0["branch_j"]), (pty_2[0], pty_2[1], jy2))
                    self.assertEqual((s1["x"], s1["y"], s1["branch_j"]), (pty_z[0], pty_z[1], jyz))
                    # Construct an exact 2-step cycle pt_ymax <-> p2_cyc (with neg=False on both steps and
                    # x_m(pt_ymax) < x_m(p2_cyc)) so escape_cycles_kernel selects pt_ymax as canonical minimum
                    # vertex and doubles pt_ymax (y1_m == p - 1) via mont_mul_sub_p_28!
                    _, _, p2_cyc = s131.derive_start(1)
                    j2_cyc = (s131._to_mont(p2_cyc[0]) >> 28) & s131.TABLE_MASK
                    r1_cyc = curve.add(p2_cyc, (pt_ymax[0], (-pt_ymax[1]) % p_f))
                    r2_cyc = curve.add(pt_ymax, (p2_cyc[0], (-p2_cyc[1]) % p_f))
                tbl_cyc = list(table)
                tbl_cyc[jy1] = (r1_cyc[0], r1_cyc[1], 1, 0)
                tbl_cyc[j2_cyc] = (r2_cyc[0], r2_cyc[1], 1, 0)
                with mock.patch.object(s131, "build_eccp131_table", return_value=tbl_cyc):
                    with s131.EccP131CudaSolver(w=28, num_threads=1, batch_per_thread=1, init_walks=False) as sg_esc:
                        sg_esc.set_slot_raw(0, pt_ymax[0], pt_ymax[1], seed_t=1,
                                            steps=s131.SNAP_MASK, active=1, branch_j=jy1, snap_x=snap_ymax)
                        sg_esc.step(3, auto_replace=False)
                        se = sg_esc.get_walk_state(0)
                        self.assertEqual(sg_esc.cycle_escapes, 1)
                        self.assertEqual((se["x"], se["y"], se["branch_j"]), (pty_dbl[0], pty_dbl[1], jy_dbl))
                with s131.EccP131CudaSolver(w=28, num_threads=480, batch_per_thread=12, init_walks=False) as sw_y:
                    if sw_y.is_warpspec:
                        _, _, (x_bg, y_bg) = s131.derive_start(88)
                        b1_base = 480 * 6
                        for step_init in (0, 20):
                            for idx in range(sw_y.total_walks):
                                sw_y.set_slot_raw(idx, x_bg, y_bg, seed_t=100 + idx, steps=step_init, active=1)
                            sw_y.set_slot_raw(0, pt_ymax[0], pt_ymax[1], seed_t=1, steps=step_init, active=1, branch_j=jy1)
                            sw_y.set_slot_raw(1, pt_ymax[0], pt_ymax[1], seed_t=2, steps=step_init, active=1, branch_j=jy_zero)
                            sw_y.set_slot_raw(b1_base, pt_ymax[0], pt_ymax[1], seed_t=3, steps=step_init, active=1, branch_j=jy1)
                            sw_y.set_slot_raw(b1_base + 1, pt_ymax[0], pt_ymax[1], seed_t=4, steps=step_init, active=1, branch_j=jy_zero)
                            sw_y.step(1, auto_replace=False)
                            for base in (0, b1_base):
                                s0, s1 = sw_y.get_walk_state(base), sw_y.get_walk_state(base + 1)
                                self.assertEqual((s0["x"], s0["y"], s0["branch_j"]), (pty_2[0], pty_2[1], jy2))
                                self.assertEqual((s1["x"], s1["y"], s1["branch_j"]), (pty_z[0], pty_z[1], jyz))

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
            # (including entire inactive warps wid=0 [gr=0], wid=12 [gr=0], and wid=13 [gr=1]) and 1 degenerate slot!
            sample_active = [
                32, 33, 63, 224, 320, 352, 448, 479,         # Bank 0 across groups (wid=0, wid=12, wid=13 inactive)
                480 * 7 + 32, 480 * 7 + 320, 480 * 7 + 448, 480 * 7 + 479,
                480 * 8 + 32, 480 * 8 + 63, 480 * 8 + 320, 480 * 8 + 352, 480 * 8 + 448,
                480 * 15 + 32, 480 * 15 + 479,
            ]
            inactive_set = (
                {37, 480 * 8 + 37}
                | {b * 480 + (0 * 32 + l) for b in range(16) for l in range(32)}
                | {b * 480 + (12 * 32 + l) for b in range(16) for l in range(32)}
                | {b * 480 + (13 * 32 + l) for b in range(16) for l in range(32)}
            )
            degen_idx = 480 * 3 + 49  # Bank 0, paired warp 1, lane 17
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

            # Verify inactive slots stayed untouched (including wid=0 [gr=0], wid=12 [solo], and wid=13 [gr=1])
            for idx in (37, 480 * 8 + 37, 0 * 32, 12 * 32, 13 * 32):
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

        # Non-DP 4-cycle match at exact max_len=esc_step escapes identically across C11 & both GPU kernels
        # and increments solver.cycle_escapes!
        esc_snap = (333184 + s131.SNAP_MASK) & ~s131.SNAP_MASK
        esc_step = esc_snap + 4
        st_pre_esc = s131.replay_walk_fast(1, esc_snap, table, w=32)
        st_at_esc = s131.replay_walk_fast(1, esc_step, table, w=32)
        self.assertIsNotNone(st_pre_esc)
        self.assertIsNotNone(st_at_esc)
        for n_thr, b_thr in ((1, 1), (480, 14)):
            with s131.EccP131CudaSolver(w=32, num_threads=n_thr, batch_per_thread=b_thr,
                                        max_len=esc_step, init_walks=False) as s_f6:
                s_f6.set_slot_raw(
                    0, st_pre_esc[0], st_pre_esc[1], seed_t=1, steps=esc_snap, active=1,
                    branch_j=st_pre_esc[4], snap_x=st_pre_esc[5],
                )
                s_f6.step(10, auto_replace=False)
                st_end = s_f6.get_walk_state(0)
                self.assertEqual(st_end["active"], 0)
                self.assertEqual(st_end["steps"], esc_step)
                self.assertEqual((st_end["x"], st_end["y"]), (st_at_esc[0], st_at_esc[1]))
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

        # Multi-w bit-exact parity across General and WarpSpec (w = 1, 28, 30, 31, 32, 33, 63) + device_id=0
        self.assertGreaterEqual(s131.eccp131_cuda_device_count(), 1)
        with self.assertRaises((ValueError, RuntimeError)):
            s131.EccP131CudaSolver(w=30, num_threads=1, batch_per_thread=1, device_id=999, init_walks=False)
        for w_val in (1, 28, 30, 31, 32, 33, 63):
            with s131.EccP131CudaSolver(w=w_val, num_threads=1, batch_per_thread=1,
                                        init_walks=False, device_id=0) as sg, \
                 s131.EccP131CudaSolver(w=w_val, num_threads=480, batch_per_thread=14,
                                        init_walks=False, device_id=0) as sw:
                self.assertEqual(sg.device_id, 0)
                self.assertEqual(sw.device_id, 0)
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
                def __init__(self, num_threads, batch_per_thread, w=s131.DEFAULT_DP_WIDTH, **_kw):
                    self.w = w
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
                    j = (xm >> self.w) & 255
                    return {"t": 100 + i, "active": 1, "steps": 0, "x": x, "y": y,
                            "branch_j": j, "snap_x": s131._snap_tag(xm, j)}
            with mock.patch.object(s131, "EccP131CudaSolver", ZeroWorkStub):
                with self.assertRaisesRegex(RuntimeError, "unexpected General self-test"):
                    s131.benchmark_eccp131(backend="cuda")
            with mock.patch.object(s131, "EccP131MetalSolver", ZeroWorkStub):
                with self.assertRaisesRegex(RuntimeError, "unexpected General self-test"):
                    s131.benchmark_eccp131(backend="metal")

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
        s_pre = ((3094 + s131.SNAP_MASK) & ~s131.SNAP_MASK) - 1
        for replay_fn in (s131.replay_walk, s131.replay_walk_fast):
            old_pre = replay_fn(1, s_pre, table, 32, start_override=c4_start)
            fresh = (old_pre[2], old_pre[3], old_pre[:2])
            esc_old = replay_fn(1, s_pre + 5, table, 32, start_override=c4_start)
            esc_fresh = replay_fn(1, 4, table, 32, start_override=fresh)
            self.assertEqual(esc_old[:5], esc_fresh[:5])
            self.assertNotEqual(esc_old[:2], old_pre[:2])
            post_old = replay_fn(1, s_pre + 45, table, 32, start_override=c4_start)
            post_fresh = replay_fn(1, 44, table, 32, start_override=fresh)
            self.assertEqual(post_old[:5], post_fresh[:5])
        if self.has_cuda:
            for n_thr, b_thr in ((1, 1), (480, 14)):
                with s131.EccP131CudaSolver(w=32, num_threads=n_thr, batch_per_thread=b_thr,
                                            init_walks=False) as s_c4:
                    s_c4.set_slot_raw(0, old_pre[0], old_pre[1], seed_t=1, steps=s_pre,
                                      active=1, branch_j=old_pre[4], snap_x=old_pre[5])
                    s_c4.step(10, auto_replace=False)
                    st_c4 = s_c4.get_walk_state(0)
                    self.assertEqual(s_c4.cycle_escapes, 1)
                    if s_c4.is_warpspec and s_c4.is_phase_aligned:
                        # Phase-locked WarpSpec escapes at s_pre+5 and catches up cleanly to s_pre+10
                        self.assertEqual(st_c4["steps"], s_pre + 10)
                        exp_c4 = s131.replay_walk_fast(1, s_pre + 10, table, 32, start_override=c4_start)
                        self.assertEqual((st_c4["x"], st_c4["y"], st_c4["branch_j"], st_c4["snap_x"]),
                                         (exp_c4[0], exp_c4[1], exp_c4[4], exp_c4[5]))
                    else:
                        self.assertEqual(st_c4["steps"], s_pre + 5)
                        self.assertEqual((st_c4["x"], st_c4["y"], st_c4["branch_j"]),
                                         (esc_old[0], esc_old[1], esc_old[4]))
            # Default random seeds across two solver instances must not duplicate walks, and default w == 28
            with s131.EccP131CudaSolver(num_threads=1, batch_per_thread=1) as sa, \
                 s131.EccP131CudaSolver(num_threads=1, batch_per_thread=1) as sb:
                self.assertEqual(sa.w, 28)
                self.assertNotEqual(sa.get_walk_state(0)["t"], sb.get_walk_state(0)["t"])

    def test_binary_dp_sink_and_live_gpu_slot_checkpoint(self):
        """Verify binary .dpbin AsyncDpSink durability/streaming/recovery and atomic
        live GPU walk-slot checkpoint save/load + corruption rejection."""
        import hashlib
        import struct
        import tracemalloc

        c = s131.ECCP131_CURVE
        l_test = 0x414159265358979323846264338327951
        q_test = c.mul(l_test, s131.ECCP131_P_POINT)
        w = 6
        table = s131.build_eccp131_table(q_point=q_test)
        mid = s131.replay_walk_fast(1, 5, table, w=w, q_point=q_test)
        self.assertIsNotNone(mid)
        mx, my, ma, mb, _, _ = mid
        a2 = (ma + 999 * l_test) % s131.ECCP131_N
        b2 = (mb - 999) % s131.ECCP131_N
        dp_step = next(
            k for k in range(6, 1281)
            if (s131._to_mont(s131.replay_walk_fast(1, k, table, w=w, q_point=q_test)[0]) & ((1 << w) - 1)) == 0
        )
        end1 = s131.replay_walk_fast(1, dp_step, table, w=w, q_point=q_test)
        end2 = s131.replay_walk_fast(2, dp_step - 5, table, w=w, q_point=q_test,
                                     start_override=(a2, b2, (mx, my)))
        dp1 = {"t": 1, "steps": dp_step, "x": end1[0], "y": end1[1]}
        dp2 = {"t": 2, "steps": dp_step - 5, "x": end2[0], "y": end2[1]}

        with tempfile.TemporaryDirectory() as td:
            # 1) Binary .dpbin persistence + collision recovery across restart
            bin_ckpt = Path(td) / "campaign.dpbin"
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=bin_ckpt,
                                  start_overrides={2: (a2, b2, (mx, my))}) as sink1:
                self.assertEqual(sink1.checkpoint_format, "binary")
                sink1.submit([dp1])
            self.assertEqual(bin_ckpt.stat().st_size, 32 + 52)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=bin_ckpt,
                                  start_overrides={2: (a2, b2, (mx, my))}) as sink2:
                self.assertIn(dp1["x"], sink2.dp_table)
                sink2.submit([dp2])
                sink2.flush()
                self.assertEqual(sink2.solution, l_test)
            self.assertEqual(bin_ckpt.stat().st_size, 32 + 2 * 52)

            # 2) Mismatched w or foreign file in binary mode raises ValueError WITHOUT modifying bytes
            raw_before = bin_ckpt.read_bytes()
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=28, q_point=q_test, checkpoint_path=bin_ckpt)
            self.assertEqual(bin_ckpt.read_bytes(), raw_before)

            foreign_bin = Path(td) / "foreign.dpbin"
            foreign_bin.write_bytes(b'{"other":true}\n')
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=foreign_bin)
            self.assertEqual(foreign_bin.read_bytes(), b'{"other":true}\n')

            # 3) Torn partial header, torn partial record (17 B), and torn 52 B trailing CRC-bad sector repair cleanly,
            #    while mid-file CRC corruption raises ValueError without truncating!
            torn_hdr = Path(td) / "torn_hdr.dpbin"
            torn_hdr.write_bytes(raw_before[:11])
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=torn_hdr, track_collisions=False) as sh:
                sh.submit([dp1])
            self.assertEqual(torn_hdr.stat().st_size, 32 + 52)

            torn_tail = Path(td) / "torn_tail.dpbin"
            torn_tail.write_bytes(raw_before[:32 + 52] + b"\xaa" * 19)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=torn_tail) as st:
                self.assertEqual(len(st.dp_table), 1)
            self.assertEqual(torn_tail.stat().st_size, 32 + 52)

            torn_sector = Path(td) / "torn_sector.dpbin"
            bad_last = bytearray(raw_before)
            bad_last[-1] ^= 0x80  # flip CRC bit in final 52 B record
            torn_sector.write_bytes(bytes(bad_last))
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=torn_sector) as ss:
                self.assertEqual(len(ss.dp_table), 1)
            self.assertEqual(torn_sector.stat().st_size, 32 + 52)

            mid_corrupt = Path(td) / "mid_corrupt.dpbin"
            bad_mid = bytearray(raw_before)
            bad_mid[32 + 51] ^= 0x80  # flip CRC bit in record 1 of 2
            mid_corrupt.write_bytes(bytes(bad_mid))
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=mid_corrupt)
            self.assertEqual(mid_corrupt.read_bytes(), bytes(bad_mid))

            # 3b) Auto-detect magic on non-.dpbin extension (.dat), protect 1-byte foreign .dpbin and foreign
            #     binary/non-JSON files in JSONL mode without truncating, reject CRC-valid off-curve trailing
            #     .dpbin record without truncating, and roll back partial .dpbin batch writes on ENOSPC!
            dat_bin = Path(td) / "campaign_dps.dat"
            dat_bin.write_bytes(raw_before)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=dat_bin,
                                  start_overrides={2: (a2, b2, (mx, my))}) as sdat:
                self.assertEqual(sdat.checkpoint_format, "binary")
                self.assertEqual(len(sdat.dp_table), 1)
                self.assertEqual(sdat.solution, l_test)
            self.assertEqual(dat_bin.read_bytes(), raw_before)

            one_byte_foreign = Path(td) / "one_byte.dpbin"
            one_byte_foreign.write_bytes(b"E")
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=one_byte_foreign)
            self.assertEqual(one_byte_foreign.read_bytes(), b"E")

            foreign_jsonl = Path(td) / "slots_foreign.ckpt"
            foreign_payload = b"ECCP131SLOTS\x00\x01\x02\x03\x04\x05"
            foreign_jsonl.write_bytes(foreign_payload)
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=foreign_jsonl)
            self.assertEqual(foreign_jsonl.read_bytes(), foreign_payload)

            crc_valid_offcurve = Path(td) / "crc_valid_offcurve.dpbin"
            bad_x = dp1["x"]
            bad_y = (dp1["y"] + 1) % s131.ECCP131_P
            hi6_bad = ((bad_x >> 128) & 0x7) | (((bad_y >> 128) & 0x7) << 3)
            crc26_bad = (s131.zlib.crc32(s131._DPBIN_CRC_INPUT.pack(
                1, 10, bad_x & s131.UINT64_MAX, (bad_x >> 64) & s131.UINT64_MAX,
                bad_y & s131.UINT64_MAX, (bad_y >> 64) & s131.UINT64_MAX, hi6_bad,
            )) & s131.UINT32_MAX) >> 6
            bad_rec52 = s131._DPBIN_REC_STRUCT.pack(
                1, 10, bad_x & s131.UINT64_MAX, (bad_x >> 64) & s131.UINT64_MAX,
                bad_y & s131.UINT64_MAX, (bad_y >> 64) & s131.UINT64_MAX, hi6_bad | (crc26_bad << 6),
            )
            oc_payload = raw_before[:32 + 52] + bad_rec52
            crc_valid_offcurve.write_bytes(oc_payload)
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=crc_valid_offcurve)
            self.assertEqual(crc_valid_offcurve.read_bytes(), oc_payload)

            enospc_bin = Path(td) / "enospc.dpbin"
            enospc_bin.write_bytes(raw_before[:32 + 52])

            def _partial_enospc(fh, data: bytes):
                fh.write(data[:19])
                raise OSError(28, "No space left on device")

            s_err = s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=enospc_bin, track_collisions=False)
            try:
                with mock.patch.object(s131, "_write_all_unbuffered", side_effect=_partial_enospc):
                    s_err.submit([dp2])
                    with self.assertRaises(OSError):
                        s_err.flush()
            finally:
                try:
                    s_err.close()
                except OSError:
                    pass
            self.assertEqual(enospc_bin.read_bytes(), raw_before[:32 + 52])
            self.assertEqual(s_err.processed, 0)
            self.assertEqual(s_err.unprocessed_dps, [dp2])

            # 4) Streaming O(1) memory (<1 MB peak) on a 5.5 MB .dpbin checkpoint
            big_bin = Path(td) / "big.dpbin"
            hdr_b = raw_before[:32]
            rec_b = raw_before[32:84]
            big_bin.write_bytes(hdr_b + rec_b * (5_500_000 // 52 + 1))
            tracemalloc.start()
            try:
                with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=big_bin, track_collisions=False) as s_big:
                    self.assertEqual(s_big.recovered_records, 5_500_000 // 52 + 1)
                _, peak_b = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak_b, 1_000_000)

            # 4b) Foreign JSONL preservation across ambiguous/impossible JSON prefixes, blank lines, and binary bytes
            for idx_fg, fg_bytes in enumerate((
                b"{not a checkpoint}",
                b"{",
                b'{"',
                b'{"t',
                b'{"t"',
                b'{"other": 123',
                b'{"t":000123',
                b'{"t": 000123',
                b'{"t":18446744073709551616,',
                b'{"t":1,"steps":1,"x":' + str(s131.ECCP131_P).encode("ascii"),
                b"\nforeign-data",
                b"\n\x80\x00\x01",
                b"   ",
                b"   \n",
                b"\n",
                b"foreign-data",
            )):
                fg_path = Path(td) / f"foreign_guard_{idx_fg}.jsonl"
                fg_path.write_bytes(fg_bytes)
                with self.assertRaises(ValueError):
                    s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=fg_path, track_collisions=False)
                self.assertEqual(fg_path.read_bytes(), fg_bytes)

            dp1_json = json.dumps(dp1).encode("utf-8")
            for cut in (5, 8, 25, len(dp1_json) - 1):
                torn_p = Path(td) / f"torn_prefix_{cut}.jsonl"
                torn_p.write_bytes(dp1_json[:cut])
                with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=torn_p, track_collisions=False) as sp:
                    self.assertEqual(sp.recovered_records, 0)
                    sp.submit([dp1])
                self.assertEqual([json.loads(ln) for ln in torn_p.read_text(encoding="utf-8").splitlines()], [dp1])

            # 4c) Short reads, premature body EOF, and non-blocking None (EAGAIN) MUST NOT truncate records
            import io
            import threading
            from types import SimpleNamespace

            class ShortReadBytesIO(io.BytesIO):
                def read(self, n=-1):
                    if n is None or n < 0:
                        return super().read(5)
                    return super().read(min(n, 5))

            short_fh = ShortReadBytesIO(raw_before)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, track_collisions=False, checkpoint_format="binary") as s_sr:
                s_sr._recover_and_load_binary_checkpoint(short_fh)
                self.assertEqual(s_sr.recovered_records, 2)
            self.assertEqual(short_fh.getvalue(), raw_before)

            class PrematureEofBytesIO(io.BytesIO):
                def read(self, n=-1):
                    if self.tell() == 0:
                        return super().read(12)
                    return b""

            eof_fh = PrematureEofBytesIO(raw_before)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, track_collisions=False, checkpoint_format="binary") as s_pe:
                with self.assertRaises(ValueError):
                    s_pe._recover_and_load_binary_checkpoint(eof_fh)
            self.assertEqual(eof_fh.getvalue(), raw_before)

            class PrematureBodyEofBytesIO(io.BytesIO):
                def __init__(self, initial: bytes, cutoff: int):
                    super().__init__(initial)
                    self.cutoff = cutoff

                def read(self, n=-1):
                    pos = self.tell()
                    if pos >= self.cutoff:
                        return b""
                    cap = self.cutoff - pos
                    return super().read(cap if (n is None or n < 0) else min(n, cap))

            body_eof_bin = PrematureBodyEofBytesIO(raw_before, cutoff=32 + 60)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, track_collisions=False, checkpoint_format="binary") as s_pbe:
                with self.assertRaises(OSError):
                    s_pbe._recover_and_load_binary_checkpoint(body_eof_bin)
            self.assertEqual(body_eof_bin.getvalue(), raw_before)

            two_jsonl = dp1_json + b"\n" + json.dumps(dp2).encode("utf-8") + b"\n"
            body_eof_jl = PrematureBodyEofBytesIO(two_jsonl, cutoff=len(dp1_json) + 12)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, track_collisions=False) as s_jbe:
                with self.assertRaises(OSError):
                    s_jbe._recover_and_load_checkpoint(body_eof_jl)
            self.assertEqual(body_eof_jl.getvalue(), two_jsonl)

            class EagainBytesIO(io.BytesIO):
                def read(self, _n=-1):
                    return None

                def readinto(self, _b):
                    return None

            with self.assertRaises(BlockingIOError):
                s131._read_exact(EagainBytesIO(b"abc"), 3)
            with self.assertRaises(BlockingIOError):
                s131._read_into_exact(EagainBytesIO(b"abc"), bytearray(3))

            # 4d) JSONL writer validation, 65535/65536 newline-less boundary consistency, and <1 MB memory
            #     ceiling on both 60 KiB whitespace-padded lines and 65 KiB adversarial JSON array bombs
            bad_jsonl = Path(td) / "reject_bad_write.jsonl"
            s_jw = s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=bad_jsonl, track_collisions=False)
            try:
                s_jw.submit([{"other": True}])
                with self.assertRaises(ValueError):
                    s_jw.flush()
            finally:
                with self.assertRaises(ValueError):
                    s_jw.close()
            self.assertEqual(bad_jsonl.read_bytes(), b"")

            extra_key_jsonl = Path(td) / "reject_extra_key.jsonl"
            s_ek = s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=extra_key_jsonl, track_collisions=False)
            try:
                s_ek.submit([{**dp1, "extra": "x" * 100}])
                with self.assertRaises(ValueError):
                    s_ek.flush()
            finally:
                with self.assertRaises(ValueError):
                    s_ek.close()
            self.assertEqual(extra_key_jsonl.read_bytes(), b"")

            oversized_chunk_jsonl = Path(td) / "oversized_same_chunk.jsonl"
            oversized_line = (b" " * 70_000) + dp1_json + b"\n"
            oversized_chunk_jsonl.write_bytes(oversized_line)
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=oversized_chunk_jsonl, track_collisions=False)
            self.assertEqual(oversized_chunk_jsonl.read_bytes(), oversized_line)

            # Exactly 65,536 B without '\n' must be rejected without mutating to 65,537 B;
            # 65,535 B without '\n' normalizes to 65,536 B and reopens cleanly!
            edge_65536 = Path(td) / "edge_65536_nonl.jsonl"
            payload_65536 = (b" " * (65536 - len(dp1_json))) + dp1_json
            self.assertEqual(len(payload_65536), 65536)
            edge_65536.write_bytes(payload_65536)
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=edge_65536, track_collisions=False)
            self.assertEqual(edge_65536.read_bytes(), payload_65536)

            edge_65535 = Path(td) / "edge_65535_nonl.jsonl"
            payload_65535 = (b" " * (65535 - len(dp1_json))) + dp1_json
            self.assertEqual(len(payload_65535), 65535)
            edge_65535.write_bytes(payload_65535)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=edge_65535, track_collisions=False) as se1:
                self.assertEqual(se1.recovered_records, 1)
            self.assertEqual(edge_65535.stat().st_size, 65536)
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=edge_65535, track_collisions=False) as se2:
                self.assertEqual(se2.recovered_records, 1)

            array_bomb_jsonl = Path(td) / "array_bomb.jsonl"
            bomb_bytes = b"[" + (b"{}," * 21840) + b"{}]\n"
            self.assertLessEqual(len(bomb_bytes), 65536)
            array_bomb_jsonl.write_bytes(bomb_bytes)
            tracemalloc.start()
            try:
                with self.assertRaises(ValueError):
                    s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=array_bomb_jsonl, track_collisions=False)
                _, peak_bomb = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak_bomb, 1_000_000)

            padded_60k_jsonl = Path(td) / "padded_60k.jsonl"
            padded_line = (b" " * 60_000) + dp1_json + b"\n"
            padded_60k_jsonl.write_bytes(padded_line * 80)
            tracemalloc.start()
            try:
                with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=padded_60k_jsonl,
                                      track_collisions=False) as s_p60:
                    self.assertEqual(s_p60.recovered_records, 80)
                _, peak_p60 = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak_p60, 1_000_000)

            # 4e) Partial-write rollback accounting when initial seek fails or rollback truncate fails,
            #     plus persist-before-callback ensuring zero callback side effects on write failure
            cb_calls_on_enospc = []
            enospc_nocb = Path(td) / "enospc_nocb.dpbin"
            enospc_nocb.write_bytes(hdr_b)
            s_ncb = s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=enospc_nocb,
                                     on_dp=cb_calls_on_enospc.append, track_collisions=False)
            try:
                with mock.patch.object(s131, "_write_all_unbuffered", side_effect=_partial_enospc):
                    s_ncb.submit([dp1, dp2])
                    with self.assertRaises(OSError):
                        s_ncb.flush()
            finally:
                with self.assertRaises(OSError):
                    s_ncb.close()
            self.assertEqual(cb_calls_on_enospc, [])
            self.assertEqual(enospc_nocb.read_bytes(), hdr_b)
            self.assertEqual(s_ncb.processed, 0)
            self.assertEqual(s_ncb.unprocessed_dps, [dp1, dp2])

            class FailSeekAndTruncateIO(io.BytesIO):
                def __init__(self, initial: bytes, fail_seek: bool, fail_trunc: bool):
                    super().__init__(initial)
                    self.fail_seek = fail_seek
                    self.fail_trunc = fail_trunc

                def seek(self, pos, whence=0):
                    if self.fail_seek:
                        raise OSError("ESPIPE on seek")
                    return super().seek(pos, whence)

                def truncate(self, pos=None):
                    if self.fail_trunc:
                        raise OSError("EIO on truncate")
                    return super().truncate(pos)

            def _write_60_then_enospc(fh, data: bytes):
                fh.write(data[:60])
                raise OSError(28, "ENOSPC after 60 B")

            # Initial seek fails -> 0 bytes written, 0 processed, 2 returned for retry
            fake_seek_io = FailSeekAndTruncateIO(hdr_b, fail_seek=False, fail_trunc=False)
            with mock.patch.object(s131, "fcntl", None), \
                 mock.patch("builtins.open", return_value=fake_seek_io):
                s_fseek = s131.AsyncDpSink(
                    table, w=w, q_point=q_test, checkpoint_path=Path(td) / "fseek.dpbin",
                    track_collisions=False, checkpoint_format="binary",
                )
            fake_seek_io.fail_seek = True
            try:
                with mock.patch.object(s131, "_write_all_unbuffered", side_effect=_write_60_then_enospc):
                    s_fseek.submit([dp1, dp2])
                    with self.assertRaises(OSError):
                        s_fseek.flush()
            finally:
                with self.assertRaises(OSError):
                    s_fseek.close()
            self.assertEqual(s_fseek.processed, 0)
            self.assertEqual(s_fseek.unprocessed_dps, [dp1, dp2])

            # 60 B written (1 complete 52 B record + 8 B torn) + truncate fails -> rollback_failed=True,
            # processed=0, persisted_unprocessed_dps=[dp1], unprocessed_dps=[dp2]
            class NoCloseFailTruncIO(FailSeekAndTruncateIO):
                def close(self):
                    self.was_closed = True

            fake_trunc_io = NoCloseFailTruncIO(hdr_b, fail_seek=False, fail_trunc=False)
            with mock.patch.object(s131, "fcntl", None), \
                 mock.patch("builtins.open", return_value=fake_trunc_io):
                s_ftrunc = s131.AsyncDpSink(
                    table, w=w, q_point=q_test, checkpoint_path=Path(td) / "ftrunc.dpbin",
                    track_collisions=False, checkpoint_format="binary",
                )
            fake_trunc_io.fail_trunc = True
            try:
                with mock.patch.object(s131, "_write_all_unbuffered", side_effect=_write_60_then_enospc):
                    s_ftrunc.submit([dp1, dp2])
                    with self.assertRaises(OSError):
                        s_ftrunc.flush()
            finally:
                with self.assertRaises(OSError):
                    s_ftrunc.close()
            self.assertTrue(s_ftrunc.rollback_failed)
            self.assertFalse(s_ftrunc.rollback_state_unknown)
            self.assertEqual(len(fake_trunc_io.getvalue()), 32 + 60)
            self.assertEqual(s_ftrunc.processed, 0)
            self.assertEqual(s_ftrunc.persisted_unprocessed_dps, [dp1])
            self.assertEqual(s_ftrunc.unprocessed_dps, [dp2])

            # Callback failure on record 0 + truncate failure: processed stays 0 (not 2!),
            # persisted_unprocessed_dps=[dp1, dp2], unprocessed_dps=[]
            fake_cb_trunc_io = NoCloseFailTruncIO(hdr_b, fail_seek=False, fail_trunc=False)
            with mock.patch.object(s131, "fcntl", None), \
                 mock.patch("builtins.open", return_value=fake_cb_trunc_io):
                s_cb_trunc = s131.AsyncDpSink(
                    table, w=w, q_point=q_test, checkpoint_path=Path(td) / "cbtrunc.dpbin",
                    on_dp=lambda _d: (_ for _ in ()).throw(RuntimeError("cb boom")),
                    track_collisions=False, checkpoint_format="binary",
                )
            fake_cb_trunc_io.fail_trunc = True
            try:
                s_cb_trunc.submit([dp1, dp2])
                with self.assertRaises(RuntimeError):
                    s_cb_trunc.flush()
            finally:
                with self.assertRaises(RuntimeError):
                    s_cb_trunc.close()
            self.assertTrue(s_cb_trunc.rollback_failed)
            self.assertEqual(s_cb_trunc.processed, 0)
            self.assertEqual(s_cb_trunc.persisted_unprocessed_dps, [dp1, dp2])
            self.assertEqual(s_cb_trunc.unprocessed_dps, [])

            # Partial write + truncate failure + post-error seek failure -> rollback_state_unknown=True
            class FailPostWriteSeekIO(NoCloseFailTruncIO):
                def __init__(self, initial: bytes):
                    super().__init__(initial, fail_seek=False, fail_trunc=False)
                    self.post_write_fail = False

                def seek(self, pos, whence=0):
                    if self.post_write_fail:
                        raise OSError("EIO on post-error seek")
                    return super().seek(pos, whence)

            fake_unk_io = FailPostWriteSeekIO(hdr_b)
            with mock.patch.object(s131, "fcntl", None), \
                 mock.patch("builtins.open", return_value=fake_unk_io):
                s_unk = s131.AsyncDpSink(
                    table, w=w, q_point=q_test, checkpoint_path=Path(td) / "unk.dpbin",
                    track_collisions=False, checkpoint_format="binary",
                )
            fake_unk_io.fail_trunc = True

            def _write_60_then_break_seek(fh, data: bytes):
                fh.write(data[:60])
                fh.post_write_fail = True
                raise OSError(28, "ENOSPC + broken metadata")

            try:
                with mock.patch.object(s131, "_write_all_unbuffered", side_effect=_write_60_then_break_seek):
                    s_unk.submit([dp1, dp2])
                    with self.assertRaises(OSError) as cm_unk:
                        s_unk.flush()
            finally:
                with self.assertRaises(OSError):
                    s_unk.close()
            self.assertTrue(s_unk.rollback_failed)
            self.assertTrue(s_unk.rollback_state_unknown)
            self.assertEqual(s_unk.processed, 0)
            self.assertEqual(s_unk.persisted_unprocessed_dps, [])
            self.assertEqual(s_unk.unprocessed_dps, [dp1, dp2])
            if hasattr(cm_unk.exception, "__notes__"):
                self.assertTrue(any("unknown" in n for n in cm_unk.exception.__notes__))

            # 4f) Reentrant on_dp callback calling save_slot_checkpoint / load_slot_checkpoint / step
            #     cannot deadlock when another thread holds _step_lock inside save_slot_checkpoint -> sink.flush()!
            cb_in_re, saver_started, release_cb = (threading.Event() for _ in range(3))
            cb_re_errors = []
            slot_mock_path = Path(td) / "mock_reentrant.ckpt"
            dp_mock_path = Path(td) / "mock_reentrant.dpbin"
            mock_s = s131.EccP131CudaSolver.__new__(s131.EccP131CudaSolver)
            mock_s._step_lock = threading.Lock()
            mock_s._lock = threading.Lock()
            mock_s.ctx = 1
            mock_s.w = w
            mock_s.q_point = q_test
            mock_s.tag = b"eccp131-v1"
            mock_s.table = table
            mock_s.num_threads = 1
            mock_s.batch_per_thread = 1
            mock_s.total_walks = 1
            mock_s.max_len = 1000
            mock_s.is_warpspec = False
            mock_s.rng_t = lambda: 1
            mock_s.steps_done = 0
            mock_s.abandoned = 0
            mock_s.cycle_escapes = 0
            mock_s._pending_refills = s131.deque()
            mock_s._unprocessed_dps = s131.deque()
            mock_s._pending_dps = []
            mock_s._solution = None
            mock_s.lib = SimpleNamespace(
                eccp131_cuda_export_slots=lambda *_a: 0,
                eccp131_cuda_cycle_escapes=lambda _c: 0,
                eccp131_cuda_set_slot=lambda *_a: 0,
                eccp131_cuda_destroy=lambda _c: None,
            )

            # Active slot validation in set_slot_raw rejects off-curve (0, 0) and odd-y_m on-curve points,
            # while allowing inactive slots (active=0)
            with self.assertRaises(ValueError):
                mock_s.set_slot_raw(0, 0, 0, seed_t=1, active=1)
            odd_ym_x = 0x145E0FCB3271BCF7708B10D75205F93E5
            odd_ym_y = 0x47BF3630CB283A506F53D0BB49DB0A96F
            self.assertTrue(c.on_curve((odd_ym_x, odd_ym_y)))
            self.assertEqual(s131._to_mont(odd_ym_y) & 1, 1)
            with self.assertRaises(ValueError):
                mock_s.set_slot_raw(0, odd_ym_x, odd_ym_y, seed_t=1, active=1)
            mock_s.set_slot_raw(0, odd_ym_x, odd_ym_y, seed_t=1, active=0)

            def _deadlock_probe_cb(_dp):
                cb_in_re.set()
                release_cb.wait(timeout=3.0)
                for fn in (
                    lambda: mock_s.save_slot_checkpoint(slot_mock_path),
                    lambda: mock_s.load_slot_checkpoint(slot_mock_path),
                    lambda: mock_s.step(1, auto_replace=False),
                    lambda: mock_s.set_slot_raw(0, odd_ym_x, odd_ym_y, seed_t=1, active=0),
                ):
                    try:
                        fn()
                    except RuntimeError as exc:
                        cb_re_errors.append(str(exc))

            fsync_fds = []
            real_fsync = os.fsync

            def _spy_fsync(fd):
                fsync_fds.append(fd)
                return real_fsync(fd)

            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=dp_mock_path,
                                  on_dp=_deadlock_probe_cb, track_collisions=False) as sink_dl:
                mock_s.dp_sink = sink_dl
                sink_dl.submit([dp1])
                self.assertTrue(cb_in_re.wait(timeout=2.0))
                orig_flush = sink_dl.flush

                def _signaling_flush(*a, **kw):
                    saver_started.set()
                    return orig_flush(*a, **kw)

                with mock.patch("os.fsync", side_effect=_spy_fsync), \
                     mock.patch.object(sink_dl, "flush", side_effect=_signaling_flush):
                    saver_err = []

                    def _run_saver():
                        try:
                            mock_s.save_slot_checkpoint(slot_mock_path)
                        except BaseException as exc:
                            saver_err.append(exc)

                    t_save = threading.Thread(target=_run_saver, daemon=True)
                    t_save.start()
                    self.assertTrue(saver_started.wait(timeout=2.0))
                    release_cb.set()
                    t_save.join(timeout=3.0)
                    self.assertFalse(t_save.is_alive(), "save_slot_checkpoint deadlocked with reentrant on_dp")
                    self.assertEqual(saver_err, [])
                    self.assertEqual(len(cb_re_errors), 4)
                    self.assertTrue(slot_mock_path.exists())
                    self.assertGreaterEqual(len(fsync_fds), 2)

                # save_slot_checkpoint must refuse to clobber active dp_sink path, independently locked
                # AsyncDpSink path, or non-empty non-slot-checkpoint files!
                dp_bytes_pre = dp_mock_path.read_bytes()
                with self.assertRaises(ValueError):
                    mock_s.save_slot_checkpoint(dp_mock_path)
                self.assertEqual(dp_mock_path.read_bytes(), dp_bytes_pre)

                other_locked = Path(td) / "independent_locked.dpbin"
                with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=other_locked,
                                      track_collisions=False) as other_sink:
                    other_sink.submit([dp1])
                    other_sink.flush(fsync=True)
                    locked_bytes = other_locked.read_bytes()
                    with self.assertRaises(BlockingIOError):
                        mock_s.save_slot_checkpoint(other_locked)
                    self.assertEqual(other_locked.read_bytes(), locked_bytes)

                foreign_target = Path(td) / "important_user_file.txt"
                foreign_target.write_bytes(b"do not overwrite me")
                with self.assertRaises(ValueError):
                    mock_s.save_slot_checkpoint(foreign_target)
                self.assertEqual(foreign_target.read_bytes(), b"do not overwrite me")

                # EIO during directory fsync must propagate on POSIX (win32 no-ops cleanly)
                with mock.patch("os.fsync", side_effect=OSError(s131.errno.EIO, "disk I/O error")):
                    if sys.platform == "win32":
                        s131._fsync_parent_dir(slot_mock_path)
                    else:
                        with self.assertRaises(OSError):
                            s131._fsync_parent_dir(slot_mock_path)

            # Calling flush(fsync=True) after close() must raise RuntimeError rather than silently doing 0 fsyncs
            with self.assertRaises(RuntimeError):
                sink_dl.flush(fsync=True)
            # Overwriting an existing valid .ckpt exercises held advisory flock across os.replace
            mock_s.dp_sink = None
            mock_s.save_slot_checkpoint(slot_mock_path)
            mock_s.close()

            # Unclosed AsyncDpSink dropped on exception / scope exit must be GC-finalized cleanly
            # (releasing flock, FD, and _ACTIVE_CHECKPOINT_PATHS / _ACTIVE_CHECKPOINT_INODES)
            import gc
            import warnings
            gc_ckpt = Path(td) / "gc_unclosed.dpbin"

            def _drop_unclosed_sink():
                _s_leak = s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=gc_ckpt,
                                           track_collisions=False)
                raise ValueError("caller failed before entering context manager")

            with self.assertRaises(ValueError):
                _drop_unclosed_sink()
            gc.collect()
            gc.collect()
            with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=gc_ckpt,
                                  track_collisions=False) as s_reopen_gc:
                s_reopen_gc.submit([dp1])
                s_reopen_gc.flush()
                self.assertEqual(s_reopen_gc.processed, 1)

            # Multi-record JSONL checkpoint with torn trailing bytes containing '[' (0x5b) must
            # truncate the torn tail cleanly, whereas balanced non-DP JSON array raises ValueError
            for idx_tb, torn_tail_b in enumerate((b'{"t": 2, "steps": \xff[\x80', b"[[[")):
                tb_path = Path(td) / f"torn_bracket_tail_{idx_tb}.jsonl"
                tb_path.write_bytes(dp1_json + b"\n" + torn_tail_b)
                with s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=tb_path,
                                      track_collisions=False) as s_tb:
                    self.assertEqual(s_tb.recovered_records, 1)
                self.assertEqual(tb_path.read_bytes(), dp1_json + b"\n")

            bal_non_dp = Path(td) / "balanced_non_dp.jsonl"
            bal_payload = dp1_json + b"\n[{}, {}]"
            bal_non_dp.write_bytes(bal_payload)
            with self.assertRaises(ValueError):
                s131.AsyncDpSink(table, w=w, q_point=q_test, checkpoint_path=bal_non_dp, track_collisions=False)
            self.assertEqual(bal_non_dp.read_bytes(), bal_payload)

            # 4g) Strict parameter validation in benchmark_eccp131 & benchmarks/soak_600w.py + -i GPU scoping
            for bad_args in (
                {"iters": 0},
                {"iters": True},
                {"iters": float("nan")},
                {"iters": float("inf")},
                {"min_seconds": True},
                {"min_seconds": -0.1},
                {"min_seconds": float("nan")},
                {"min_seconds": 10 ** 400},
                {"warmup_seconds": False},
                {"warmup_seconds": float("inf")},
                {"warmup_seconds": 10 ** 400},
                {"w": True},
            ):
                with self.assertRaises(ValueError):
                    s131.benchmark_eccp131(**bad_args)

            from benchmarks import soak_600w
            for bad_soak in (
                {"prewarm_sec": 0.0},
                {"prewarm_sec": True},
                {"prewarm_sec": float("nan")},
                {"prewarm_sec": 10 ** 400},
                {"measure_sec": False},
                {"measure_sec": -1.0},
                {"measure_sec": 10 ** 400},
                {"dp_format": "csv"},
            ):
                with self.assertRaises(ValueError):
                    soak_600w.run_soak(**bad_soak)

            for bad_smi in (
                "nan, 67, 2678, P0",
                "inf, 67, 2678, P0",
                "-5.0, 67, 2678, P0",
                "599.0, nan, 2678, P0",
                "599.0, -300.0, 2678, P0",
                "599.0, 67, -10, P0",
            ):
                with self.assertRaises(ValueError):
                    soak_600w._parse_smi_csv_row(bad_smi)
            self.assertEqual(soak_600w._parse_smi_csv_row("599.9, 65.51, 2678.0, P0"), (599.9, 66, 2678, "P0"))
            self.assertEqual(soak_600w._format_window_label(600.0, upper=False), "10-Minute")
            self.assertEqual(soak_600w._format_window_label(300.0, upper=True), "5-MINUTE")
            self.assertEqual(soak_600w._format_window_label(45.0, upper=False), "45-Second")

            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
                self.assertEqual(soak_600w._default_smi_gpu_target(), "2")
                with mock.patch.object(soak_600w.subprocess, "check_output", return_value="599.9, 67, 2678, P0\n") as m_co:
                    pw, tp, ck, ps = soak_600w.sample_smi_once()
                    self.assertEqual((pw, tp, ck, ps), (599.9, 67, 2678, "P0"))
                    cmd_passed = m_co.call_args[0][0]
                    self.assertIn("-i", cmd_passed)
                    self.assertEqual(cmd_passed[cmd_passed.index("-i") + 1], "2")

                fake_stdout = io.StringIO("600.0, 66, 2680, P0\n")
                fake_proc = SimpleNamespace(
                    stdout=fake_stdout,
                    terminate=lambda: None,
                    wait=lambda timeout=None: 0,
                    kill=lambda: None,
                )
                with warnings.catch_warnings(record=True) as w_rec:
                    warnings.simplefilter("always", ResourceWarning)
                    with mock.patch.object(soak_600w.subprocess, "Popen", return_value=fake_proc):
                        mon = soak_600w.SmiMonitor(interval_sec=2)
                        mon.close()
                    self.assertTrue(fake_stdout.closed)
                    self.assertEqual([x for x in w_rec if issubclass(x.category, ResourceWarning)], [])

            if not self.has_cuda:
                return

            # 5) Live GPU walk-slot checkpoint save/load round-trip + atomic corruption rejection
            slot_ckpt = Path(td) / "slots.ckpt"
            with s131.EccP131CudaSolver(w=28, num_threads=480, batch_per_thread=12,
                                        rng_t=itertools.count(7000).__next__) as s_orig:
                # Advance past a snapshot boundary and disable auto_replace on 1 call with small w?
                # Here w=28: step SNAP_MASK + 20 steps, deactivate slot 5 manually, and queue a pending refill!
                s_orig.step(s131.SNAP_MASK + 20, auto_replace=True)
                st3 = s_orig.get_walk_state(3)
                s_orig.set_slot_raw(5, st3["x"], st3["y"], seed_t=55555, steps=0, active=0)
                s_orig._pending_refills.append(5)
                s_orig.save_slot_checkpoint(slot_ckpt)
                pre_states = [s_orig.get_walk_state(i) for i in (0, 3, 5, 384, 479, 480 * 6, 480 * 11 + 479)]
                s_orig.step(200, auto_replace=True)
                exp_after = [s_orig.get_walk_state(i) for i in (0, 3, 5, 384, 479, 480 * 6, 480 * 11 + 479)]
                exp_steps_done = s_orig.steps_done

            with s131.EccP131CudaSolver(w=28, num_threads=480, batch_per_thread=12,
                                        rng_t=itertools.count(7000 + 480 * 12).__next__,
                                        init_walks=False) as s_restored:
                s_restored.load_slot_checkpoint(slot_ckpt)
                self.assertEqual(list(s_restored._pending_refills), [5])
                got_pre = [s_restored.get_walk_state(i) for i in (0, 3, 5, 384, 479, 480 * 6, 480 * 11 + 479)]
                self.assertEqual(got_pre, pre_states)

                # Verify tampered SHA-256, wrong-w solver, and re-signed off-curve active point all fail
                # ATOMICALLY without corrupting s_restored's live GPU state!
                good_bytes = slot_ckpt.read_bytes()
                tampered_sha = Path(td) / "bad_sha.ckpt"
                b_sha = bytearray(good_bytes)
                b_sha[-1] ^= 0x01
                tampered_sha.write_bytes(bytes(b_sha))
                with self.assertRaises(ValueError):
                    s_restored.load_slot_checkpoint(tampered_sha)

                with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12, init_walks=False) as s_w32:
                    with self.assertRaises(ValueError):
                        s_w32.load_slot_checkpoint(slot_ckpt)

                # Corrupt slot 0 x_lo.x ^= 1 (off-curve active point!) and re-sign trailing SHA-256
                # to test C++ host_u140_on_curve atomic rejection!
                off_curve_ckpt = Path(td) / "off_curve.ckpt"
                b_oc = bytearray(good_bytes[:-32])
                hdr_sz = s131._SLOT_CKPT_HDR_STRUCT.size
                x0_limb0 = struct.unpack_from("<I", b_oc, hdr_sz)[0]
                struct.pack_into("<I", b_oc, hdr_sz, (x0_limb0 ^ 1) & 0x0FFFFFFF)
                off_curve_ckpt.write_bytes(bytes(b_oc) + hashlib.sha256(b_oc).digest())
                with self.assertRaises(ValueError):
                    s_restored.load_slot_checkpoint(off_curve_ckpt)

                # Negate slot 0 y_m -> p - y_m (on-curve, but ODD Montgomery y_m!) and re-sign SHA-256
                # to test C++ canonical even-y_m atomic rejection!
                odd_y_ckpt = Path(td) / "odd_ym.ckpt"
                b_oy = bytearray(good_bytes[:-32])
                n_slots = s_restored.total_walks
                y_lo_off = hdr_sz + 16 * n_slots
                xy4_off = hdr_sz + 32 * n_slots
                y0_l0, y0_l1, y0_l2, y0_l3 = struct.unpack_from("<IIII", b_oy, y_lo_off)
                xy4_x0, xy4_y0 = struct.unpack_from("<II", b_oy, xy4_off)
                ym0_int = y0_l0 | (y0_l1 << 28) | (y0_l2 << 56) | (y0_l3 << 84) | ((xy4_y0 & 0x00FFFFFF) << 112)
                ym0_neg = (s131.ECCP131_P - ym0_int) % s131.ECCP131_P
                self.assertEqual(ym0_neg & 1, 1)
                struct.pack_into(
                    "<IIII", b_oy, y_lo_off,
                    ym0_neg & 0x0FFFFFFF,
                    (ym0_neg >> 28) & 0x0FFFFFFF,
                    (ym0_neg >> 56) & 0x0FFFFFFF,
                    (ym0_neg >> 84) & 0x0FFFFFFF,
                )
                struct.pack_into("<II", b_oy, xy4_off, xy4_x0, (xy4_y0 & 0xFF000000) | ((ym0_neg >> 112) & 0x00FFFFFF))
                odd_y_ckpt.write_bytes(bytes(b_oy) + hashlib.sha256(b_oy).digest())
                with self.assertRaises(ValueError):
                    s_restored.load_slot_checkpoint(odd_y_ckpt)

                # Reject checkpoint listing an ACTIVE slot (slot 0) inside _pending_refills!
                active_refill_ckpt = Path(td) / "active_refill.ckpt"
                b_ar = bytearray(good_bytes[:-36]) + struct.pack("<I", 0)
                active_refill_ckpt.write_bytes(bytes(b_ar) + hashlib.sha256(b_ar).digest())
                with self.assertRaises(ValueError):
                    s_restored.load_slot_checkpoint(active_refill_ckpt)

                # Verify queued host patch + stale _unprocessed_dps/_pending_dps are cleared on valid reload!
                s_restored.set_slot_raw(0, s131.ECCP131_P_POINT[0], s131.ECCP131_P_POINT[1],
                                        seed_t=999999, steps=0, active=0)
                s_restored._unprocessed_dps.append(dp1)
                s_restored._pending_dps.append(dp2)
                s_restored.load_slot_checkpoint(slot_ckpt)
                self.assertEqual(len(s_restored._unprocessed_dps), 0)
                self.assertEqual(len(s_restored._pending_dps), 0)
                self.assertEqual([s_restored.get_walk_state(i) for i in (0, 3, 5, 384, 479, 480 * 6, 480 * 11 + 479)],
                                 pre_states)

                # Live GPU slots in s_restored must remain 100% intact after all rejected loads!
                s_restored.step(200, auto_replace=True)
                self.assertEqual(s_restored.steps_done, exp_steps_done)
                got_after = [s_restored.get_walk_state(i) for i in (0, 3, 5, 384, 479, 480 * 6, 480 * 11 + 479)]
                self.assertEqual(got_after, exp_after)

            # 6) Small 1-walk (64 B payload, pymalloc 8-mod-16 alignment stress) slot checkpoint + small-w bench check
            tiny_ckpt = Path(td) / "tiny1.ckpt"
            for _ in range(4):
                with s131.EccP131CudaSolver(w=28, num_threads=1, batch_per_thread=1,
                                            rng_t=itertools.count(4242).__next__) as s_tiny:
                    s_tiny.step(17, auto_replace=True)
                    st_tiny = s_tiny.get_walk_state(0)
                    s_tiny.save_slot_checkpoint(tiny_ckpt)
                    s_tiny.step(1, auto_replace=False)
                    s_tiny.set_slot_raw(0, s131.ECCP131_P_POINT[0], s131.ECCP131_P_POINT[1],
                                        seed_t=1, steps=0, active=0)
                    s_tiny.load_slot_checkpoint(tiny_ckpt)
                    self.assertEqual(s_tiny.get_walk_state(0), st_tiny)

    def test_cuda_phase_locked_split_fast_catchup_dp_and_maxlen(self):
        """Verify the phase-locked split Fast/Snap WarpSpec path stays aligned and 100%
        bit-identical to CPU replay across real 4-cycle escape + catchup, DP refills,
        exact m==0 max_len abandon, and slot checkpoint restore."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        table = s131.build_eccp131_table()
        period = s131.SNAP_MASK + 1
        esc_snap = (333184 + s131.SNAP_MASK) & ~s131.SNAP_MASK
        self.assertEqual(esc_snap & s131.SNAP_MASK, 0)
        pre_cycle = s131.replay_walk_fast(1, esc_snap, table, w=32)
        self.assertIsNotNone(pre_cycle)

        # 1) Real 4-cycle escape + catchup + (1024-SNAP_WINDOW)-step pure-fast kernel + slot checkpoint alignment
        require_ws = os.environ.get("ECCP131_REQUIRE_WARPSPEC") == "1"
        with tempfile.TemporaryDirectory(prefix="eccp131_phase_") as td:
            ck = Path(td) / "aligned.ckpt"
            with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12,
                                        rng_t=itertools.count(8000).__next__) as s:
                if not s.is_warpspec:
                    if require_ws:
                        self.fail("ECCP131_REQUIRE_WARPSPEC=1 set, but GPU fell back to General kernel")
                    self.skipTest("GPU lacks WarpSpec 15+1 SMEM")
                self.assertTrue(s.is_phase_aligned)
                # Put seed 1 at exact phase-0 boundary right before its real 4-cycle (m=4)
                s.set_slot_raw(
                    0, pre_cycle[0], pre_cycle[1], seed_t=1,
                    steps=esc_snap, active=1, branch_j=pre_cycle[4], snap_x=pre_cycle[5],
                )
                s.step(period, auto_replace=True)
                self.assertTrue(s.is_phase_aligned)
                self.assertGreaterEqual(s.cycle_escapes, 1)
                st0 = s.get_walk_state(0)
                self.assertEqual(st0["active"], 1)
                self.assertEqual(st0["steps"], esc_snap + period)
                ref0 = s131.replay_walk_fast(1, esc_snap + period, table, w=32)
                self.assertEqual((st0["x"], st0["y"], st0["branch_j"], st0["snap_x"]),
                                 (ref0[0], ref0[1], ref0[4], ref0[5]))
                for idx in (1, 31, 479, 480 * 6, 480 * 11 + 479):
                    st = s.get_walk_state(idx)
                    self.assertEqual(st["steps"], period)
                    ref = s131.replay_walk_fast(8000 + idx, period, table, w=32)
                    self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                     (ref[0], ref[1], ref[4], ref[5]))

                # Multi-macro-cycle call (2 * period) + checkpoint save/restore must stay aligned
                s.step(2 * period, auto_replace=True)
                self.assertTrue(s.is_phase_aligned)
                st0_2 = s.get_walk_state(0)
                self.assertEqual(st0_2["steps"], esc_snap + 3 * period)
                ref0_2 = s131.replay_walk_fast(1, esc_snap + 3 * period, table, w=32)
                self.assertEqual((st0_2["x"], st0_2["y"], st0_2["branch_j"], st0_2["snap_x"]),
                                 (ref0_2[0], ref0_2[1], ref0_2[4], ref0_2[5]))
                s.save_slot_checkpoint(ck)

            with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12,
                                        rng_t=itertools.count(50000).__next__,
                                        init_walks=False) as s_res:
                s_res.load_slot_checkpoint(ck)
                self.assertTrue(s_res.is_phase_aligned)
                s_res.step(period, auto_replace=True)
                self.assertTrue(s_res.is_phase_aligned)
                st0_3 = s_res.get_walk_state(0)
                ref0_3 = s131.replay_walk_fast(1, esc_snap + 4 * period, table, w=32)
                self.assertEqual((st0_3["x"], st0_3["y"], st0_3["branch_j"], st0_3["snap_x"]),
                                 (ref0_3[0], ref0_3[1], ref0_3[4], ref0_3[5]))

        # 2) Frequent DP refills at w=11 (max_len=20480, multiple of period) stay 100% aligned & exact
        with s131.EccP131CudaSolver(w=11, num_threads=480, batch_per_thread=12,
                                    rng_t=itertools.count(90000).__next__) as s_dp:
            dps1 = s_dp.step(period, auto_replace=True)
            self.assertGreater(len(dps1), 50)
            self.assertTrue(s_dp.is_phase_aligned)
            for dp in dps1[:16]:
                ref_dp = s131.replay_walk_fast(dp["t"], dp["steps"], table, w=11)
                self.assertIsNotNone(ref_dp)
                self.assertEqual((dp["x"], dp["y"]), (ref_dp[0], ref_dp[1]))
            dps2 = s_dp.step(period, auto_replace=True)
            self.assertGreater(len(dps2), 50)
            self.assertTrue(s_dp.is_phase_aligned)
            for idx in (0, 17, 480 * 5 + 31, 480 * 11 + 479):
                st = s_dp.get_walk_state(idx)
                self.assertEqual(st["steps"] & s131.SNAP_MASK, 0)
                ref = s131.replay_walk_fast(st["t"], st["steps"], table, w=11)
                self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                 (ref[0], ref[1], ref[4], ref[5]))

        # 3) Exact m==0 max_len abandon in the epilogue of eccp131_walk_warpspec_fast_kernel,
        #    verifying active_count reaches 0 and resets is_phase_aligned -> False
        with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=10,
                                    max_len=period, rng_t=itertools.count(120000).__next__) as s_ml:
            self.assertTrue(s_ml.is_warpspec)
            self.assertTrue(s_ml.is_phase_aligned)
            dps_ml = s_ml.step(period, auto_replace=False)
            self.assertEqual(s_ml.abandoned + len(dps_ml), s_ml.total_walks)
            self.assertFalse(s_ml.is_phase_aligned)
            st_ml = s_ml.get_walk_state(480 * 9 + 479)
            self.assertEqual(st_ml["active"], 0)
            self.assertEqual(st_ml["steps"], period)
            ref_ml = s131.replay_walk_fast(120000 + 480 * 9 + 479, period, table, w=32)
            self.assertEqual((st_ml["x"], st_ml["y"], st_ml["branch_j"], st_ml["snap_x"]),
                             (ref_ml[0], ref_ml[1], ref_ml[4], ref_ml[5]))

        # 4) B=14 (FastPrefHiRegs slot-5 packed h4[24..27]) and B=16/18 (global d_pref_hi overflow)
        #    with deliberate partial-active banks exercising warpspec_fast_partial_bank + save_snap_on_exit
        for b_thr, seed_base in ((14, 150000), (16, 160000), (18, 170000)):
            with s131.EccP131CudaSolver(w=11, num_threads=480, batch_per_thread=b_thr,
                                        rng_t=itertools.count(seed_base).__next__) as s_b:
                self.assertTrue(s_b.is_warpspec)
                self.assertTrue(s_b.is_phase_aligned)
                inactive_slots = {0, 480 * (b_thr // 2) + 31, 480 * (b_thr - 1) + 479}
                p_pt = s131.ECCP131_P_POINT
                for sidx in inactive_slots:
                    s_b.set_slot_raw(sidx, p_pt[0], p_pt[1], seed_t=seed_base + sidx, steps=0, active=0)
                self.assertTrue(s_b.is_phase_aligned)
                dps_b = s_b.step(period, auto_replace=True)
                self.assertGreater(len(dps_b), 40)
                self.assertTrue(s_b.is_phase_aligned)
                for dp in dps_b[:12]:
                    ref_dp = s131.replay_walk_fast(dp["t"], dp["steps"], table, w=11)
                    self.assertIsNotNone(ref_dp)
                    self.assertEqual((dp["x"], dp["y"]), (ref_dp[0], ref_dp[1]))
                probe_b = [
                    1, 480 * 5 + 1, 480 * 6 + 31,
                    480 * (b_thr // 2) + 1,
                    480 * (b_thr - 1) + 1,
                    480 * (b_thr - 1) + 478,
                ]
                for sidx in probe_b:
                    st = s_b.get_walk_state(sidx)
                    self.assertEqual(st["active"], 1)
                    self.assertEqual(st["steps"] & s131.SNAP_MASK, 0)
                    ref = s131.replay_walk_fast(st["t"], st["steps"], table, w=11)
                    self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                     (ref[0], ref[1], ref[4], ref[5]))

        # 5) 100%-active hot-loop (am == FULL_MASK) AND partial-bank coverage in warpspec_fast_kernel:
        #    - exact m==0 DP/max_len priority + snap_buf update in BOTH warpspec_flush_dp_events & partial_bank
        #    - true mid-fast WS_DEGEN_FLAG transition (hot-loop -> partial_bank) & prologue WS_DEGEN_FLAG
        dp_cases = []
        seen_dp_x = set()
        for cand_t in range(1, 500):
            for k_try in range(20, 400):
                r_try = s131.replay_walk_fast(cand_t, k_try, table, w=8)
                if r_try is not None and (s131._to_mont(r_try[0]) & 0xFF) == 0 and r_try[0] not in seen_dp_x:
                    if all((s131._to_mont(s131.replay_walk_fast(cand_t, kk, table, w=8)[0]) & 0xFF) != 0
                           for kk in range(k_try - 10, k_try)):
                        pre_c = s131.replay_walk_fast(cand_t, k_try - 10, table, w=8)
                        exp_c = r_try
                        snap_c = s131._snap_tag(s131._to_mont(exp_c[0]), exp_c[4])
                        dp_cases.append((cand_t, pre_c, exp_c, snap_c))
                        seen_dp_x.add(r_try[0])
                        break
            if len(dp_cases) == 3:
                break
        self.assertEqual(len(dp_cases), 3)
        non_dp_seed = None
        for cand_t in range(dp_cases[-1][0] + 1, dp_cases[-1][0] + 500):
            if all((s131._to_mont(s131.replay_walk_fast(cand_t, kk, table, w=8)[0]) & 0xFF) != 0
                   for kk in range(11, 21)):
                non_dp_seed = cand_t
                break
        self.assertIsNotNone(non_dp_seed)
        pre_nondp = s131.replay_walk_fast(non_dp_seed, 10, table, w=8)
        exp_nondp = s131.replay_walk_fast(non_dp_seed, 20, table, w=8)
        exp_nondp_snap = s131._snap_tag(s131._to_mont(exp_nondp[0]), exp_nondp[4])
        rx0, ry0, _, _ = table[0]
        if s131._to_mont(ry0) & 1:
            ry0 = (s131.ECCP131_P - ry0) % s131.ECCP131_P

        # Construct a canonical point 1 step before a non-DP fixed-branch table entry for true mid-fast WS_DEGEN_FLAG
        c = s131.ECCP131_CURVE
        pre_degen_pt, pre_degen_br = None, 0
        for cand_j, (rx_c, ry_c, _, _) in enumerate(table):
            xm_c = s131._to_mont(rx_c)
            if ((xm_c >> 8) & s131.TABLE_MASK) != cand_j or (xm_c & 0xFF) == 0:
                continue
            for br0 in range(1, 32):
                rx_b, ry_b, _, _ = table[br0]
                for target_y in (ry_c, (-ry_c) % s131.ECCP131_P):
                    cand_pre = c.add((rx_c, target_y), (rx_b, (-ry_b) % s131.ECCP131_P))
                    if cand_pre is None or (s131._to_mont(cand_pre[1]) & 1) != 0:
                        continue
                    chk = s131._step_one_point(cand_pre, 0, 0, br0, table, 8)
                    if chk is not None and chk[0][0] == rx_c and chk[3] == cand_j:
                        pre_degen_pt, pre_degen_br = cand_pre, br0
                        break
                if pre_degen_pt is not None:
                    break
            if pre_degen_pt is not None:
                break
        self.assertIsNotNone(pre_degen_pt)

        with s131.EccP131CudaSolver(w=8, num_threads=480, batch_per_thread=14,
                                    max_len=period, init_walks=False) as s_edge:
            self.assertFalse(s_edge.is_phase_aligned)
            # Fill ALL 6,720 slots active at steps=period-10 so every warp starts am == FULL_MASK!
            for sidx in range(s_edge.total_walks):
                s_edge.set_slot_raw(sidx, pre_nondp[0], pre_nondp[1], seed_t=non_dp_seed,
                                    steps=period - 10, active=1, branch_j=pre_nondp[4], snap_x=pre_nondp[5])
            # Warp 0 Bank 0 (slot 0) & Bank 1 (slot 480*7): 100%-active hot loop -> warpspec_flush_dp_events at m==0==max_len
            dp_full_b0 = 0
            dp_full_b1 = 480 * 7
            # Warp 1 Bank 0 (tid=32): starts am==FULL_MASK -> mid-fast WS_DEGEN_FLAG on step 0 -> partial_bank abandon at step 1
            degen_mid_slot = 480 * 2 + 32
            # Warp 2 Bank 0 (tid=64 & 65): prologue WS_DEGEN_FLAG forces partial_bank; tid=65 tests partial_bank m==0 DP!
            degen_pro_slot = 480 * 1 + 64
            dp_part_slot = 480 * 1 + 65
            dp_slots = (dp_full_b0, dp_full_b1, dp_part_slot)
            expected_by_t = {}
            for dp_sidx, (dt, pre_c, exp_c, snap_c) in zip(dp_slots, dp_cases):
                s_edge.set_slot_raw(dp_sidx, pre_c[0], pre_c[1], seed_t=dt,
                                    steps=period - 10, active=1, branch_j=pre_c[4], snap_x=pre_c[5])
                expected_by_t[dt] = (dp_sidx, exp_c, snap_c)
            s_edge.set_slot_raw(degen_mid_slot, pre_degen_pt[0], pre_degen_pt[1], seed_t=888888,
                                steps=period - 10, active=1, branch_j=pre_degen_br, snap_x=0)
            s_edge.set_slot_raw(degen_pro_slot, rx0, ry0, seed_t=999999,
                                steps=period - 10, active=1, branch_j=0, snap_x=0)
            self.assertTrue(s_edge.is_phase_aligned)
            dps_edge = s_edge.step(10, auto_replace=False)
            self.assertEqual(len(dps_edge), 3)
            self.assertEqual({d["t"] for d in dps_edge}, set(expected_by_t.keys()))
            for d in dps_edge:
                dp_sidx, exp_c, snap_c = expected_by_t[d["t"]]
                self.assertEqual(d["steps"], period)
                self.assertEqual((d["x"], d["y"]), (exp_c[0], exp_c[1]))
                st_d = s_edge.get_walk_state(dp_sidx)
                self.assertEqual((st_d["active"], st_d["steps"]), (0, period))
                self.assertEqual((st_d["x"], st_d["y"], st_d["branch_j"], st_d["snap_x"]),
                                 (exp_c[0], exp_c[1], exp_c[4], snap_c))
            self.assertEqual(s_edge.abandoned, s_edge.total_walks - 3)
            self.assertFalse(s_edge.is_phase_aligned)  # all 6,720 active slots deactivated -> reset
            for nb_sidx in (1, 480 * 7 + 1, degen_mid_slot + 1, dp_part_slot + 1):
                st_n = s_edge.get_walk_state(nb_sidx)
                self.assertEqual((st_n["active"], st_n["steps"]), (0, period))
                self.assertEqual((st_n["x"], st_n["y"], st_n["branch_j"], st_n["snap_x"]),
                                 (exp_nondp[0], exp_nondp[1], exp_nondp[4], exp_nondp_snap))
            st_mid = s_edge.get_walk_state(degen_mid_slot)
            st_pro = s_edge.get_walk_state(degen_pro_slot)
            self.assertEqual((st_mid["active"], st_mid["steps"]), (0, period - 9))
            self.assertEqual((st_pro["active"], st_pro["steps"]), (0, period - 10))

        # 6) Split-SNAP_WINDOW catch-up (step(3) then step(SNAP_WINDOW - 3) across m=4 cycle, then fast phase)
        #    + low-w (w=5) snap+catchup DP verification + non-multiple max_len fallback
        with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=14,
                                    init_walks=False) as s_split:
            s_split.set_slot_raw(0, pre_cycle[0], pre_cycle[1], seed_t=1,
                                 steps=esc_snap, active=1, branch_j=pre_cycle[4], snap_x=pre_cycle[5])
            _, _, (x_nb, y_nb) = s131.derive_start(42)
            s_split.set_slot_raw(1, x_nb, y_nb, seed_t=42, steps=0, active=1)
            self.assertTrue(s_split.is_phase_aligned)
            s_split.step(3, auto_replace=False)
            self.assertTrue(s_split.is_phase_aligned)
            self.assertEqual(s_split.cycle_escapes, 0)
            s_split.step(s131.SNAP_WINDOW - 3, auto_replace=False)
            self.assertTrue(s_split.is_phase_aligned)
            self.assertEqual(s_split.cycle_escapes, 1)
            st_s0 = s_split.get_walk_state(0)
            ref_s0 = s131.replay_walk_fast(1, esc_snap + s131.SNAP_WINDOW, table, w=32)
            self.assertEqual(st_s0["steps"], esc_snap + s131.SNAP_WINDOW)
            self.assertEqual((st_s0["x"], st_s0["y"], st_s0["branch_j"], st_s0["snap_x"]),
                             (ref_s0[0], ref_s0[1], ref_s0[4], ref_s0[5]))
            s_split.step(period - s131.SNAP_WINDOW, auto_replace=False)
            self.assertTrue(s_split.is_phase_aligned)
            st_s0_end = s_split.get_walk_state(0)
            ref_s0_end = s131.replay_walk_fast(1, esc_snap + period, table, w=32)
            self.assertEqual(st_s0_end["steps"], esc_snap + period)
            self.assertEqual((st_s0_end["x"], st_s0_end["y"], st_s0_end["branch_j"], st_s0_end["snap_x"]),
                             (ref_s0_end[0], ref_s0_end[1], ref_s0_end[4], ref_s0_end[5]))

        # High-DP-rate (w=5) snap+catchup window: every emitted DP and sampled survivor matches C11 replay
        with s131.EccP131CudaSolver(w=5, num_threads=480, batch_per_thread=12,
                                    max_len=period, rng_t=itertools.count(210000).__next__) as s_w5:
            dps_w5 = s_w5.step(s131.SNAP_WINDOW, auto_replace=False)
            self.assertGreater(len(dps_w5), 500)
            self.assertTrue(s_w5.is_phase_aligned)
            for dp in dps_w5:
                ref_dp = s131.replay_walk_fast(dp["t"], dp["steps"], table, w=5)
                self.assertIsNotNone(ref_dp)
                self.assertEqual((dp["x"], dp["y"]), (ref_dp[0], ref_dp[1]))
            for sidx in range(0, 480 * 12, 193):
                st = s_w5.get_walk_state(sidx)
                if st["active"] == 1:
                    self.assertEqual(st["steps"], s131.SNAP_WINDOW)
                    ref = s131.replay_walk_fast(st["t"], s131.SNAP_WINDOW, table, w=5)
                    self.assertEqual((st["x"], st["y"], st["branch_j"], st["snap_x"]),
                                     (ref[0], ref[1], ref[4], ref[5]))

        # Deterministic catch-up edge cases: immediate post-escape DP (seed 163), mid-catchup DP (seed 1),
        # and secondary short-cycle escape during catch-up (half-point of vert[1] -> real 4-cycle -> escape 2)
        def _sim_m2_escape(seed_t: int, w_val: int):
            _, _, p0 = s131.derive_start(seed_t)
            j0 = (s131._to_mont(p0[0]) >> w_val) & 255
            p1, _, _, j1, _ = s131._step_one_point(p0, 0, 0, j0, table, w_val)
            snap1 = s131._snap_tag(s131._to_mont(p1[0]), j1)
            cp, cj = p1, j1
            best_p, best_xm = p1, s131._to_mont(p1[0])
            for _ in range(2):
                cp, _, _, cj, _ = s131._step_one_point(cp, 0, 0, cj, table, w_val)
                xm = s131._to_mont(cp[0])
                if xm < best_xm:
                    best_xm, best_p = xm, cp
            esc = c.add(best_p, best_p)
            if s131._to_mont(esc[1]) & 1:
                esc = (esc[0], (-esc[1]) % s131.ECCP131_P)
            return p0, j0, snap1, esc

        imm_p0, imm_j0, imm_snap, imm_esc = _sim_m2_escape(163, 5)
        mid_p0, mid_j0, mid_snap, mid_esc = _sim_m2_escape(1, 5)
        mid_ej = (s131._to_mont(mid_esc[0]) >> 5) & 255
        mid_dp_pt, _, _, _, _ = s131._step_one_point(mid_esc, 0, 0, mid_ej, table, 5)
        self.assertEqual(s131._to_mont(imm_esc[0]) & 0x1F, 0)
        self.assertEqual(s131._to_mont(mid_dp_pt[0]) & 0x1F, 0)

        with s131.EccP131CudaSolver(w=5, num_threads=480, batch_per_thread=12,
                                    max_len=period, init_walks=False) as s_cu:
            s_cu.set_slot_raw(0, imm_p0[0], imm_p0[1], seed_t=163, steps=1,
                              active=1, branch_j=imm_j0, snap_x=imm_snap)
            s_cu.set_slot_raw(1, mid_p0[0], mid_p0[1], seed_t=1, steps=1,
                              active=1, branch_j=mid_j0, snap_x=mid_snap)
            dps_cu = s_cu.step(s131.SNAP_WINDOW - 1, auto_replace=False)
            self.assertEqual(s_cu.cycle_escapes, 2)
            self.assertFalse(s_cu.is_phase_aligned)
            by_t = {d["t"]: d for d in dps_cu}
            self.assertEqual(set(by_t.keys()), {163, 1})
            self.assertEqual((by_t[163]["steps"], by_t[163]["x"], by_t[163]["y"]),
                             (2, imm_esc[0], imm_esc[1]))
            self.assertEqual((by_t[1]["steps"], by_t[1]["x"], by_t[1]["y"]),
                             (3, mid_dp_pt[0], mid_dp_pt[1]))

        # Secondary cycle during catch-up: step from pre_h (steps=1) -> hp (m=2 escape -> vert[1])
        # -> 4 catch-up steps -> returns to vert[1] at m_step=6 (secondary escape -> esc2) -> (SNAP_WINDOW - 6) steps to m=SNAP_WINDOW
        v1_pt, _, _, v1_j, _ = s131._step_one_point((pre_cycle[0], pre_cycle[1]), 0, 0, pre_cycle[4], table, 32)
        hp = c.mul((s131.ECCP131_N + 1) // 2, v1_pt)
        if s131._to_mont(hp[1]) & 1:
            hp = (hp[0], (-hp[1]) % s131.ECCP131_P)
        hj = (s131._to_mont(hp[0]) >> 32) & 255
        pre_h, pre_h_br = None, 0
        for br_h in range(256):
            rx_h, ry_h, _, _ = table[br_h]
            for ty in (hp[1], (-hp[1]) % s131.ECCP131_P):
                cand = c.add((hp[0], ty), (rx_h, (-ry_h) % s131.ECCP131_P))
                if cand is None or (s131._to_mont(cand[1]) & 1):
                    continue
                r_h = s131._step_one_point(cand, 0, 0, br_h, table, 32)
                if r_h is not None and r_h[0] == hp and r_h[3] == hj:
                    pre_h, pre_h_br = cand, br_h
                    break
            if pre_h is not None:
                break
        self.assertIsNotNone(pre_h)
        with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=14,
                                    init_walks=False) as s_sec:
            s_sec.set_slot_raw(0, pre_h[0], pre_h[1], seed_t=777, steps=1, active=1,
                               branch_j=pre_h_br, snap_x=s131._snap_tag(s131._to_mont(hp[0]), hj))
            s_sec.step(s131.SNAP_WINDOW - 1, auto_replace=False)
            self.assertEqual(s_sec.cycle_escapes, 2)
            self.assertTrue(s_sec.is_phase_aligned)
            st_sec = s_sec.get_walk_state(0)
            ref_sec = s131.replay_walk_fast(1, esc_snap + s131.SNAP_WINDOW - 2, table, w=32)
            self.assertEqual((st_sec["active"], st_sec["steps"]), (1, s131.SNAP_WINDOW))
            self.assertEqual((st_sec["x"], st_sec["y"], st_sec["branch_j"], st_sec["snap_x"]),
                             (ref_sec[0], ref_sec[1], ref_sec[4], ref_sec[5]))

        # Non-multiple max_len falls back cleanly from split-fast to unified WarpSpec
        with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12,
                                    max_len=period + 5, init_walks=False) as s_nm:
            s_nm.set_slot_raw(0, x_nb, y_nb, seed_t=42, steps=0, active=1)
            s_nm.step(period + 5, auto_replace=False)
            self.assertEqual(s_nm.abandoned, 1)
            st_nm = s_nm.get_walk_state(0)
            ref_nm = s131.replay_walk_fast(42, period + 5, table, w=32)
            self.assertEqual((st_nm["active"], st_nm["steps"]), (0, period + 5))
            self.assertEqual((st_nm["x"], st_nm["y"], st_nm["branch_j"]), (ref_nm[0], ref_nm[1], ref_nm[4]))

        # 7) Pre-flush is_phase_aligned transitions, deactivation reset, and mixed-phase import_slots
        with tempfile.TemporaryDirectory(prefix="eccp131_align_") as td_al:
            mixed_ck = Path(td_al) / "mixed.ckpt"
            with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12,
                                        init_walks=False) as s_al:
                self.assertFalse(s_al.is_phase_aligned)
                s_al.set_slot_raw(0, x_nb, y_nb, seed_t=42, steps=0, active=1)
                self.assertTrue(s_al.is_phase_aligned)
                # Queuing conflicting phase immediately reflects False BEFORE flush
                s_al.set_slot_raw(1, x_nb, y_nb, seed_t=43, steps=5, active=1)
                self.assertFalse(s_al.is_phase_aligned)
                # Fixing slot 1 in pending queue restores True BEFORE flush
                s_al.set_slot_raw(1, x_nb, y_nb, seed_t=43, steps=0, active=1)
                self.assertTrue(s_al.is_phase_aligned)
                s_al.step(1, auto_replace=False)
                self.assertTrue(s_al.is_phase_aligned)
                # Deactivating slot 0 keeps slot 1 aligned; deactivating slot 1 resets to False
                s_al.set_slot_raw(0, x_nb, y_nb, seed_t=42, steps=0, active=0)
                self.assertTrue(s_al.is_phase_aligned)
                s_al.set_slot_raw(1, x_nb, y_nb, seed_t=43, steps=0, active=0)
                self.assertFalse(s_al.is_phase_aligned)
                # Activating slot 2 at phase 7 aligns cleanly at new phase BEFORE flush
                s_al.set_slot_raw(2, x_nb, y_nb, seed_t=44, steps=7, active=1)
                self.assertTrue(s_al.is_phase_aligned)
                s_al.step(1, auto_replace=False)
                self.assertTrue(s_al.is_phase_aligned)
                # Create a mixed-phase checkpoint and verify import_slots marks aligned=False
                s_al.set_slot_raw(3, x_nb, y_nb, seed_t=45, steps=3, active=1)
                self.assertFalse(s_al.is_phase_aligned)
                s_al.save_slot_checkpoint(mixed_ck)
            with s131.EccP131CudaSolver(w=32, num_threads=480, batch_per_thread=12,
                                        init_walks=False) as s_al2:
                s_al2.load_slot_checkpoint(mixed_ck)
                self.assertFalse(s_al2.is_phase_aligned)

    def test_cuda_pornin_inversion_boundaries(self):
        """Exercise unified 1-loop Pornin 2020 binary XGCD modular inversion on extreme
        denominators (1, 2, p-1, p-2, limb-boundary powers of 2, deterministic m4==1/sh==-1,
        m2/lz==30, b_n<0, 9-round worst-case 2^130, and mixed-warp divergence)."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        p_f = s131.ECCP131_P
        c = s131.ECCP131_CURVE
        inv_r140 = pow(1 << 140, -1, p_f)
        table = s131.build_eccp131_table()

        # 1) Construct real on-curve (x1, rx) pairs whose exact Montgomery denominator
        #    (rx_m - x1_m) mod p hits Pornin edge cases: small/near-p values, limb powers
        #    of 2 (incl. 9-round worst-case 2^130), and deterministic vectors hitting
        #    extract_pornin62 m4==1 (sh==-1), m2 (lz==30), and b_n.v[4] < 0 negation.
        #    Test both single-lane (B=1, T=1: direct inversion of exact dx_m) and
        #    mixed-warp (T=32, B=1: all 21 edge cases + 11 random lanes diverging together).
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
            # Find an on-curve pt1 such that rx_m = (x1_m + dx_m) % p also lifts to a curve point!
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
            # (a) Single-thread exact inversion of every individual edge-case dx_m
            for slot_i, pt1, exp_step in edge_cases:
                with s131.EccP131CudaSolver(w=28, num_threads=1, batch_per_thread=1,
                                            init_walks=False) as s1:
                    s1.set_slot_raw(0, pt1[0], pt1[1], seed_t=100 + slot_i,
                                    steps=0, active=1, branch_j=slot_i)
                    s1.step(1, auto_replace=False)
                    st = s1.get_walk_state(0)
                    self.assertEqual(
                        (st["x"], st["y"], st["branch_j"]),
                        (exp_step[0][0], exp_step[0][1], exp_step[3]),
                        f"Pornin single-lane mismatch for edge case #{slot_i}",
                    )

            # (b) Mixed 32-lane warp: all 21 edge cases + 11 random walks diverging together
            with s131.EccP131CudaSolver(w=28, num_threads=32, batch_per_thread=1,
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

    def test_cuda_warpspec_unrolled_fast_boundaries(self):
        """Verify single-copy unrolled pure-fast WarpSpec (am == FULL_MASK) +
        L1::no_allocate streaming stores bit-identically across all specialized
        B in {10, 12, 14, 16, 18} and w in {28, 30, 32} (both dir=0 and dir=1)."""
        if not self.has_cuda:
            self.skipTest("CUDA device not available")
        table = s131.build_eccp131_table()
        require_ws = os.environ.get("ECCP131_REQUIRE_WARPSPEC") == "1"
        for b_tot, w_val in ((10, 28), (12, 28), (12, 30), (12, 32), (14, 28), (16, 30), (18, 32)):
            with s131.EccP131CudaSolver(w=w_val, num_threads=480, batch_per_thread=b_tot,
                                        rng_t=itertools.count(80000 + b_tot * 1000 + w_val).__next__) as sws:
                if not sws.is_warpspec:
                    if require_ws:
                        self.fail(f"ECCP131_REQUIRE_WARPSPEC=1 set, but B={b_tot} w={w_val} fell back")
                    self.skipTest("GPU lacks 97.5 KiB dynamic SMEM for WarpSpec 15+1 kernel")
                # Step 29 from phase 0: 16 snap steps (0 -> 16) + 13 pure-fast unrolled steps (16 -> 29, dir=0 & dir=1)
                sws.step(29, auto_replace=False)
                self.assertTrue(sws.is_phase_aligned)
                half = b_tot // 2
                probes = sorted({
                    0, 1, 31, 32, 479,
                    480 * (half - 1), 480 * (half - 1) + 479,
                    480 * half, 480 * half + 32,
                    480 * (b_tot - 1), 480 * (b_tot - 1) + 479,
                })
                for sidx in probes:
                    st = sws.get_walk_state(sidx)
                    ref = s131.replay_walk_fast(st["t"], st["steps"], table, w=w_val)
                    self.assertIsNotNone(ref)
                    self.assertEqual(
                        (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                        (ref[0], ref[1], ref[4], ref[5]),
                        f"unrolled pure-fast mismatch at B={b_tot} w={w_val} slot={sidx}",
                    )

    def test_arch_aware_default_batch_sizing(self):
        """Verify architecture-aware default WarpSpec batch selection (B=12 on sm_120,
        B=16 on Ada sm_89, B=12 fallback), legacy ABI-v11 nvidia-smi fallback secret
        sanitization, and native C ABI query when CUDA is present."""
        from unittest import mock

        # Pure-Python compute-capability table
        self.assertEqual(s131.recommended_batch_for_compute_cap(12, 0), 12)
        self.assertEqual(s131.recommended_batch_for_compute_cap(10, 0), 12)
        self.assertEqual(s131.recommended_batch_for_compute_cap(9, 0), 12)
        self.assertEqual(s131.recommended_batch_for_compute_cap(8, 9), 16)
        self.assertEqual(s131.recommended_batch_for_compute_cap(8, 6), 12)
        self.assertEqual(s131.recommended_batch_for_compute_cap(8, 0), 12)
        for bad_cc in ((0, 0), (-1, 0), (8, -1), (True, 9), (8.0, 9)):
            with self.assertRaises(ValueError):
                s131.recommended_batch_for_compute_cap(*bad_cc)

        # Native C symbol path
        class _FakeNativeLib:
            def __init__(self, b_ret):
                self._b_ret = b_ret
                self.seen_dev = None

            def eccp131_cuda_recommended_batch_for_device(self, dev):
                self.seen_dev = dev
                return self._b_ret

        lib_ada = _FakeNativeLib(16)
        self.assertEqual(s131.eccp131_cuda_recommended_batch_for_device(0, lib=lib_ada), 16)
        self.assertEqual(lib_ada.seen_dev, 0)
        lib_bw = _FakeNativeLib(12)
        self.assertEqual(s131.eccp131_cuda_recommended_batch_for_device(None, lib=lib_bw), 12)
        self.assertEqual(lib_bw.seen_dev, -1)
        with self.assertRaises(ValueError):
            s131.eccp131_cuda_recommended_batch_for_device(99, lib=_FakeNativeLib(0))
        with self.assertRaises(ValueError):
            s131.eccp131_cuda_recommended_batch_for_device(-1, lib=lib_bw)
        with self.assertRaises(ValueError):
            s131.eccp131_cuda_recommended_batch_for_device(True, lib=lib_bw)

        # Legacy ABI-v11 fallback path (no eccp131_cuda_recommended_batch_for_device symbol)
        class _FakeLegacyLib:
            def __init__(self, thr_ret):
                self._thr_ret = thr_ret

            def eccp131_cuda_recommended_threads_for_device(self, _dev):
                return self._thr_ret

        captured_env = {}
        captured_cmd = []

        def _fake_smi(cmd, **kwargs):
            captured_cmd[:] = list(cmd)
            captured_env.clear()
            captured_env.update(kwargs.get("env") or {})
            return "8.9\n"

        with mock.patch.dict(
            os.environ,
            {
                "CUDA_VISIBLE_DEVICES": "GPU-ada-uuid,GPU-bw-uuid",
                "ECCP131_AUTH_TOKEN": "secret-worker",
                "ECCP131_ADMIN_TOKEN": "secret-admin",
            },
            clear=False,
        ):
            with mock.patch.object(s131.subprocess, "check_output", side_effect=_fake_smi):
                self.assertEqual(
                    s131.eccp131_cuda_recommended_batch_for_device(0, lib=_FakeLegacyLib(61440)),
                    16,
                )
        self.assertNotIn("ECCP131_AUTH_TOKEN", captured_env)
        self.assertNotIn("ECCP131_ADMIN_TOKEN", captured_env)
        self.assertIn("GPU-ada-uuid", captured_cmd)

        # Malformed or failing nvidia-smi falls back cleanly to 12; invalid device raises ValueError
        with mock.patch.object(s131.subprocess, "check_output", return_value="-1.9\n"):
            self.assertEqual(
                s131.eccp131_cuda_recommended_batch_for_device(0, lib=_FakeLegacyLib(40320)),
                12,
            )
        with mock.patch.object(s131.subprocess, "check_output", side_effect=OSError("no smi")):
            self.assertEqual(
                s131.eccp131_cuda_recommended_batch_for_device(0, lib=_FakeLegacyLib(40320)),
                12,
            )
        with self.assertRaises(ValueError):
            s131.eccp131_cuda_recommended_batch_for_device(99, lib=_FakeLegacyLib(0))

        # CUDA_VISIBLE_DEVICES="" / "-1" / "-2,0" / "NoDevFiles,0" / "0,,2" / out-of-range must NOT probe hidden GPUs
        for bad_cvd, dev_idx in (("", 0), ("   ", 0), ("-1", 0), ("-2,0", 1), ("NoDevFiles,0", 1), ("0,,2", 1), ("2", 1)):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": bad_cvd}, clear=False):
                with mock.patch.object(s131.subprocess, "check_output") as m_smi_hidden:
                    self.assertEqual(
                        s131.eccp131_cuda_recommended_batch_for_device(dev_idx, lib=_FakeLegacyLib(40320)),
                        12,
                    )
                    self.assertEqual(m_smi_hidden.call_count, 0)

        # Legacy library with eccp131_cuda_device_count() == 0 skips nvidia-smi fallback
        class _FakeZeroGpuLegacyLib(_FakeLegacyLib):
            def eccp131_cuda_device_count(self):
                return 0

        with mock.patch.object(s131.subprocess, "check_output") as m_smi_zero:
            self.assertEqual(
                s131.eccp131_cuda_recommended_batch_for_device(0, lib=_FakeZeroGpuLegacyLib(81600)),
                12,
            )
            self.assertEqual(m_smi_zero.call_count, 0)

        # Live CUDA check when running on a CUDA host
        if s131.eccp131_cuda_has_device():
            lib = s131.load_eccp131_cuda_lib()
            cc = int(lib.eccp131_cuda_device_compute_cap(0))
            self.assertGreater(cc, 0)
            rec_b = int(lib.eccp131_cuda_recommended_batch_for_device(0))
            self.assertEqual(rec_b, 16 if cc == 89 else 12)
            self.assertEqual(int(lib.eccp131_cuda_recommended_batch_for_device(999)), 0)

    def test_metal_helper_validation(self):
        """Validate Metal helper APIs and backend argument checks across all platforms."""
        class _FakeMetalLib:
            def __init__(self, b_ret):
                self._b_ret = b_ret
                self.seen_dev = None

            def eccp131_metal_recommended_batch_for_device(self, dev):
                self.seen_dev = dev
                return self._b_ret

        lib_ok = _FakeMetalLib(32)
        self.assertEqual(s131.eccp131_metal_recommended_batch_for_device(0, lib=lib_ok), 32)
        self.assertEqual(lib_ok.seen_dev, 0)
        self.assertEqual(s131.eccp131_metal_recommended_batch_for_device(None, lib=lib_ok), 32)
        self.assertEqual(lib_ok.seen_dev, -1)
        with self.assertRaises(ValueError):
            s131.eccp131_metal_recommended_batch_for_device(99, lib=_FakeMetalLib(0))
        with self.assertRaises(ValueError):
            s131.eccp131_metal_recommended_batch_for_device(-1, lib=lib_ok)
        with self.assertRaises(ValueError):
            s131.eccp131_metal_recommended_batch_for_device(True, lib=lib_ok)
        with self.assertRaises(ValueError):
            s131.benchmark_eccp131(backend="opencl")
        self.assertEqual(s131.EccP131MetalSolver._abi_prefix, "eccp131_metal")
        self.assertFalse(s131.EccP131MetalSolver._has_warpspec)

    def test_cuda_par16_init_and_warpspec_fast_partial_bank(self):
        """Exercise 16-thread parallel byte-sliced Shamir init (odd/even counts, block=32 vs
        block=128 threshold, jac_add_28 doubling/inverse branches, divergent infinity return,
        and cached-base invalidation on base change) and the predicated WarpSpec
        warpspec_fast_partial_bank path across B in {10, 12, 14, 16, 18} and w in {12, 28}."""
        if not s131.eccp131_cuda_has_device():
            self.skipTest("CUDA device not available")
        table = s131.build_eccp131_table()

        # 1) par16 init: odd/even counts across block=32 (n<=512) and block=128 (n>512),
        #    full state bit-parity, jac_add_28 doubling/inverse branches, and base-cache invalidation.
        with s131.EccP131CudaSolver(
            w=28, num_threads=64, batch_per_thread=10,
            init_walks=False, tag=b"par16-edge",
        ) as sv:
            for cnt in (1, 2, 3, 15, 16, 17, 37, 513):
                pairs = [(i, 100000 + cnt * 1000 + i) for i in range(cnt)]
                sv._init_slots_batch_unlocked(pairs)
                for i in sorted({0, cnt // 2, cnt - 1}):
                    seed_i = 100000 + cnt * 1000 + i
                    st = sv.get_walk_state(i)
                    _, _, (rx, ry) = s131.derive_start(seed_i, tag=b"par16-edge")
                    xm = s131._to_mont(rx)
                    br = (xm >> 28) & s131.TABLE_MASK
                    self.assertEqual(
                        (st["x"], st["y"], st["t"], st["steps"], st["active"], st["branch_j"], st["snap_x"]),
                        (rx, ry, seed_i, 0, 1, br, s131._snap_tag(xm, br)),
                    )

            # Direct C ABI check:
            # (a) trivial infinity (a=0, b=0),
            # (b) jac_add_28 doubling branch (Q = 256*P, a=256, b=1 -> byte1=256*P + byte0=256*P),
            # (c) jac_add_28 inverse branch + divergent Z==0 return in same warp
            #     (Q = -256*P, walk0: a=256, b=1 -> O; walk1: a=1, b=0 -> P),
            # (d) base-cache invalidation on a general second Q point.
            lib = sv.lib
            px_m, py_m, qx_m, qy_m, pqx_m, pqy_m = sv._gpu_init_bases
            inf_req = s131.SlotInitReq131(idx=5, _pad=0, t=42, a_lo=0, a_hi=0, b_lo=0, b_hi=0)
            out_inf = ctypes.c_uint32(0)
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                sv.ctx, ctypes.byref(inf_req), 1,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(qx_m), ctypes.byref(qy_m),
                ctypes.byref(pqx_m), ctypes.byref(pqy_m),
                ctypes.byref(out_inf),
            ), 0)
            self.assertEqual(out_inf.value, 1)
            self.assertEqual(sv.get_walk_state(5)["active"], 0)

            def _u160_pt(pt):
                return (
                    s131.U160.from_int_28(s131._to_mont(pt[0])),
                    s131.U160.from_int_28(s131._to_mont(pt[1])),
                )

            p256 = s131.ECCP131_CURVE.mul(256, s131.ECCP131_P_POINT)
            pp256 = s131.ECCP131_CURVE.add(s131.ECCP131_P_POINT, p256)
            q_dx, q_dy = _u160_pt(p256)
            pq_dx, pq_dy = _u160_pt(pp256)
            dbl_req = s131.SlotInitReq131(idx=6, _pad=0, t=606, a_lo=256, a_hi=0, b_lo=1, b_hi=0)
            out_inf.value = 0
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                sv.ctx, ctypes.byref(dbl_req), 1,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(q_dx), ctypes.byref(q_dy),
                ctypes.byref(pq_dx), ctypes.byref(pq_dy),
                ctypes.byref(out_inf),
            ), 0)
            self.assertEqual(out_inf.value, 0)
            exp_512 = s131.ECCP131_CURVE.mul(512, s131.ECCP131_P_POINT)
            ex512, ey512 = exp_512
            if s131._to_mont(ey512) & 1:
                ey512 = s131.ECCP131_P - ey512
            st6 = sv.get_walk_state(6)
            self.assertEqual((st6["x"], st6["y"], st6["t"], st6["active"]), (ex512, ey512, 606, 1))

            neg_p256 = (p256[0], (s131.ECCP131_P - p256[1]) % s131.ECCP131_P)
            p_neg256 = s131.ECCP131_CURVE.add(s131.ECCP131_P_POINT, neg_p256)
            q_ix, q_iy = _u160_pt(neg_p256)
            pq_ix, pq_iy = _u160_pt(p_neg256)
            inv_reqs = (s131.SlotInitReq131 * 2)(
                s131.SlotInitReq131(idx=8, _pad=0, t=808, a_lo=256, a_hi=0, b_lo=1, b_hi=0),
                s131.SlotInitReq131(idx=9, _pad=0, t=909, a_lo=1, a_hi=0, b_lo=0, b_hi=0),
            )
            out_inf.value = 0
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                sv.ctx, inv_reqs, 2,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(q_ix), ctypes.byref(q_iy),
                ctypes.byref(pq_ix), ctypes.byref(pq_iy),
                ctypes.byref(out_inf),
            ), 0)
            self.assertEqual(out_inf.value, 1)
            self.assertEqual(sv.get_walk_state(8)["active"], 0)
            epx, epy = s131.ECCP131_P_POINT
            if s131._to_mont(epy) & 1:
                epy = s131.ECCP131_P - epy
            st9 = sv.get_walk_state(9)
            self.assertEqual((st9["x"], st9["y"], st9["t"], st9["active"]), (epx, epy, 909, 1))

            q2 = s131.ECCP131_CURVE.add(s131.ECCP131_Q_POINT, s131.ECCP131_Q_POINT)
            pq2 = s131.ECCP131_CURVE.add(s131.ECCP131_P_POINT, q2)
            q2x_m, q2y_m = _u160_pt(q2)
            pq2x_m, pq2y_m = _u160_pt(pq2)
            a_val = 0x0102030405060708090a0b0c0d0e0f10
            b_val = 0x1112131415161718191a1b1c1d1e1f20
            req2 = s131.SlotInitReq131(
                idx=7, _pad=0, t=777,
                a_lo=a_val & ((1 << 64) - 1), a_hi=a_val >> 64,
                b_lo=b_val & ((1 << 64) - 1), b_hi=b_val >> 64,
            )
            out_inf.value = 0
            self.assertEqual(lib.eccp131_cuda_init_slots_batch(
                sv.ctx, ctypes.byref(req2), 1,
                ctypes.byref(px_m), ctypes.byref(py_m),
                ctypes.byref(q2x_m), ctypes.byref(q2y_m),
                ctypes.byref(pq2x_m), ctypes.byref(pq2y_m),
                ctypes.byref(out_inf),
            ), 0)
            self.assertEqual(out_inf.value, 0)
            exp_pt = s131.ECCP131_CURVE.add(
                s131.ECCP131_CURVE.mul(a_val, s131.ECCP131_P_POINT),
                s131.ECCP131_CURVE.mul(b_val, q2),
            )
            ex, ey = exp_pt
            if s131._to_mont(ey) & 1:
                ey = s131.ECCP131_P - ey
            st7 = sv.get_walk_state(7)
            self.assertEqual((st7["x"], st7["y"], st7["t"], st7["active"]), (ex, ey, 777, 1))

        # 2) Predicated warpspec_fast_partial_bank across B in {10, 12, 14, 16, 18} (w=12)
        #    plus W_MODE=28 (B=12, w=28) covering the x3.v[0]==0u maybe_rare fast check:
        #    covers direct_smem (B=10,12), global-prefix overflow (B=14,16,18), warp-uniform
        #    am==0 early exit, single-lane am==0 inside an active warp, partial no_degen lanes,
        #    STG gating on inactive slots, live DPs replayed against CPU, exact steps_done
        #    accounting, and degenerate x1==rx[0] fallback inside warpspec_fast_kernel.
        require_ws = os.environ.get("ECCP131_REQUIRE_WARPSPEC") == "1"
        for b_val, w_val in ((10, 12), (12, 12), (14, 12), (16, 12), (18, 12), (12, 28)):
            with s131.EccP131CudaSolver(
                w=w_val, num_threads=480, batch_per_thread=b_val,
                rng_t=itertools.count(50000 + b_val * 10000 + w_val * 100).__next__,
            ) as ws:
                if require_ws:
                    self.assertTrue(ws.is_warpspec, f"Expected WarpSpec for B={b_val} w={w_val}")
                if not ws.is_warpspec:
                    continue
                b_bank = b_val // 2
                inactive_saved = {}
                # Deactivate entire warp 0 bank 0 (warp-uniform am==0 early exit)
                for bi in range(b_bank):
                    for lane in range(32):
                        idx = bi * 480 + lane
                        st = ws.get_walk_state(idx)
                        ws.set_slot_raw(idx, st["x"], st["y"], st["t"],
                                        steps=0, active=0, branch_j=st["branch_j"])
                        if idx == 0:
                            inactive_saved[idx] = (st["x"], st["y"], 0, st["branch_j"])
                # Deactivate all bank-0 slots on single lane wtid=35 inside warp 1 (mixed am==0 lane!)
                for bi in range(b_bank):
                    idx = bi * 480 + 35
                    st = ws.get_walk_state(idx)
                    ws.set_slot_raw(idx, st["x"], st["y"], st["t"],
                                    steps=0, active=0, branch_j=st["branch_j"])
                    if bi == 0:
                        inactive_saved[idx] = (st["x"], st["y"], 0, st["branch_j"])
                # Deactivate a single slot in warp 1 bank 0 (wtid=33) & warp 2 bank 1 (wtid=67)
                for idx in (480 + 33, b_bank * 480 + 67):
                    st = ws.get_walk_state(idx)
                    ws.set_slot_raw(idx, st["x"], st["y"], st["t"],
                                    steps=0, active=0, branch_j=st["branch_j"])
                    inactive_saved[idx] = (st["x"], st["y"], 0, st["branch_j"])

                # Step past SNAP_WINDOW so aligned_phase == SNAP_WINDOW and the next step() call
                # enters eccp131_walk_warpspec_fast_kernel + warpspec_fast_partial_bank directly.
                ws.step(s131.SNAP_WINDOW, auto_replace=False)
                self.assertTrue(ws.is_phase_aligned)
                # Inject degenerate slot (x1 == rx[0], canonical even y_m) at steps=SNAP_WINDOW in warp 3 bank 0
                # to exercise warpspec_fast_partial_bank's degenerate fallback inside fast_kernel!
                degen_idx = 2 * 480 + 99
                rx0, ry0, _, _ = table[0]
                if s131._to_mont(ry0) & 1:
                    ry0 = s131.ECCP131_P - ry0
                ws.set_slot_raw(degen_idx, rx0, ry0, 999999, steps=s131.SNAP_WINDOW, active=1, branch_j=0)

                # Run deep into warpspec_fast_kernel + fast_partial_bank
                n_fast = 1032 if w_val == 12 else 64
                dps = ws.step(n_fast, auto_replace=False)
                self.assertTrue(ws.is_phase_aligned)
                if w_val == 12:
                    self.assertGreater(len(dps), 0)
                    # Verify emitted DPs (flushed from warpspec_fast_partial_bank) against CPU replay
                    for dp in dps[:8]:
                        ref = s131.replay_walk_fast(dp["t"], dp["steps"], table, w=w_val)
                        self.assertEqual((dp["x"], dp["y"]), (ref[0], ref[1]),
                                         f"DP replay mismatch B={b_val} t={dp['t']}")
                self.assertEqual(ws.get_walk_state(degen_idx)["active"], 0)
                self.assertEqual(ws.abandoned, 1)

                # Verify explicitly deactivated slots stayed inactive with unchanged state (STG gating)
                for idx, exp_saved in inactive_saved.items():
                    st = ws.get_walk_state(idx)
                    self.assertEqual((st["x"], st["y"], st["steps"], st["branch_j"], st["active"]),
                                     (*exp_saved, 0),
                                     f"Inactive slot mutated B={b_val} w={w_val} idx={idx}")

                # Spot-check active siblings on the EXACT partial/degen lanes (33, 35, 67, 99) + full lanes
                checked = 0
                for idx in (
                    33, 2 * 480 + 33, b_bank * 480 + 35,
                    (b_bank + 1) * 480 + 67, 99, 480 + 99,
                    32, 480 + 34, (b_val - 1) * 480 + 479,
                ):
                    st = ws.get_walk_state(idx)
                    if st["active"]:
                        ref = s131.replay_walk_fast(st["t"], st["steps"], table, w=w_val)
                        self.assertEqual(
                            (st["x"], st["y"], st["branch_j"], st["snap_x"]),
                            (ref[0], ref[1], ref[4], ref[5]),
                            f"WarpSpec fast_partial mismatch B={b_val} w={w_val} idx={idx}",
                        )
                        checked += 1
                self.assertGreaterEqual(checked, 4)

                # Verify exact steps_done accounting (steps_added == __popc(am)) via export_slots on B=12 w=12
                if b_val == 12 and w_val == 12:
                    n_all = 480 * b_val
                    raw_buf = (ctypes.c_char * (64 * n_all))()
                    base_addr = ctypes.addressof(raw_buf)
                    rc = ws.lib.eccp131_cuda_export_slots(
                        ws.ctx,
                        ctypes.c_void_p(base_addr),
                        ctypes.c_void_p(base_addr + 16 * n_all),
                        ctypes.c_void_p(base_addr + 32 * n_all),
                        ctypes.c_void_p(base_addr + 40 * n_all),
                        ctypes.c_void_p(base_addr + 48 * n_all),
                        ctypes.c_void_p(base_addr + 56 * n_all),
                    )
                    self.assertEqual(rc, 0)
                    steps_bytes = bytes(raw_buf[48 * n_all:56 * n_all])
                    # Each slot's steps includes the SNAP_WINDOW steps executed before degen_idx was overwritten
                    total_slot_steps = sum(int.from_bytes(steps_bytes[i * 8:(i + 1) * 8], "little")
                                           for i in range(n_all))
                    self.assertEqual(ws.steps_done, total_slot_steps)

    def test_snap_window_16_cycle_escape_boundary_python_and_c11(self):
        """Verify SNAP_WINDOW=16 escapes cycles at m=10 and m=16 identically across Python,
        C11 incremental stepper, Metal, and Vulkan while ignoring matches at m=17 (> SNAP_WINDOW)."""
        self.assertEqual(s131.SNAP_WINDOW, 16)
        self.assertEqual(s131.DEFAULT_MAX_LEN_MULT, 10)
        w = 32
        table = s131.build_eccp131_table()
        _, _, p0 = s131.derive_start(12345)
        j0 = (s131._to_mont(p0[0]) >> w) & 255
        p1, _, _, j1, _ = s131._step_one_point(p0, 0, 0, j0, table, w)
        stag1 = s131._snap_tag(s131._to_mont(p1[0]), j1)

        c_tbl = s131._marshal_cpu_replay_table(tuple(table))
        lib = s131.load_eccp131_cpu_replay_lib()
        self.assertIsNotNone(lib)
        self.assertEqual(lib.eccp131_cpu_replay_walk_config(), s131.WALK_CONFIG_MAGIC)

        def _c11_step_one(pt, steps_start, snap_x_in, j_in):
            xm = s131.U160.from_int_28(s131._to_mont(pt[0]))
            ym = s131.U160.from_int_28(s131._to_mont(pt[1]))
            cx = (ctypes.c_uint32 * 5)(*xm.v)
            cy = (ctypes.c_uint32 * 5)(*ym.v)
            cst = ctypes.c_uint64(steps_start)
            csn = ctypes.c_uint64(snap_x_in)
            cj = ctypes.c_uint32(j_in)
            otaken = ctypes.c_uint64(0)
            ox = (ctypes.c_uint32 * 5)()
            oy = (ctypes.c_uint32 * 5)()
            rc = lib.eccp131_cpu_step_slot(
                c_tbl, w, 10000, 1, cx, cy,
                ctypes.byref(cst), ctypes.byref(csn), ctypes.byref(cj),
                ctypes.byref(otaken), ox, oy,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(int(otaken.value), 1)
            r_inv = pow(1 << 140, -1, s131.ECCP131_P)
            out_x = (sum(int(cx[k]) << (28 * k) for k in range(5)) * r_inv) % s131.ECCP131_P
            out_y = (sum(int(cy[k]) << (28 * k) for k in range(5)) * r_inv) % s131.ECCP131_P
            return (out_x, out_y), int(cst.value), int(csn.value), int(cj.value)

        expected_by_m = {}
        for m_hit in (10, 16):
            pt_c, st_c, sn_c, j_c = _c11_step_one(p0, m_hit - 1, stag1, j0)
            esc_py = s131.canonical_cycle_escape(p1, 0, 0, j1, m_hit, table, w)
            self.assertIsNotNone(esc_py)
            self.assertEqual(st_c, m_hit)
            self.assertEqual((pt_c, j_c, sn_c), (esc_py[0], esc_py[3], esc_py[4]))
            expected_by_m[m_hit] = (esc_py[0], esc_py[3], esc_py[4])

        # At m = 17 (> SNAP_WINDOW=16), snap match must NOT trigger cycle escape
        pt_17, st_17, sn_17, j_17 = _c11_step_one(p0, 16, stag1, j0)
        self.assertEqual(st_17, 17)
        self.assertEqual((pt_17, j_17, sn_17), (p1, j1, stag1))
        expected_by_m[17] = (p1, j1, stag1)

        # Cross-check CUDA, Metal, and Vulkan GPU backends if present on this host
        for cls, probe_fn in (
            (s131.EccP131CudaSolver, s131.eccp131_cuda_device_count),
            (s131.EccP131MetalSolver, s131.eccp131_metal_device_count),
            (s131.EccP131VulkanSolver, s131.eccp131_vulkan_device_count),
        ):
            if probe_fn() <= 0:
                continue
            with cls(w=w, num_threads=64, batch_per_thread=4, max_len=10240, init_walks=False) as gpu_s:
                for slot_i, m_hit in enumerate((10, 16, 17)):
                    gpu_s.set_slot_raw(slot_i, p0[0], p0[1], seed_t=12345 + slot_i,
                                       steps=m_hit - 1, active=1, branch_j=j0, snap_x=stag1)
                gpu_s.step(1, auto_replace=False)
                self.assertEqual(gpu_s.cycle_escapes, 2)
                for slot_i, m_hit in enumerate((10, 16, 17)):
                    st = gpu_s.get_walk_state(slot_i)
                    exp_pt, exp_j, exp_sn = expected_by_m[m_hit]
                    self.assertEqual(st["steps"], m_hit)
                    self.assertEqual(((st["x"], st["y"]), st["branch_j"], st["snap_x"]), (exp_pt, exp_j, exp_sn))


if __name__ == "__main__":
    unittest.main()
