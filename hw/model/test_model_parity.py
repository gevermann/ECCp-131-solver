#!/usr/bin/env python3
"""Verify hw/model/mont_ref.py is 100% bit-exact against:
  1. Production C11 native/libeccp131_cpu_replay.dylib (Certicom ECCp-131, R=2^140)
     across ALL hardware limb widths LIMB_W in {16, 32, 64}!
  2. Arbitrary prime fields up to 256 bits, including secp256k1 (R=2^256) and
     non-power-of-2 primes!
"""
from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import eccp131_solver as s131
from hw.model import mont_ref as mr


class TestGoldenHardwareModelParity(unittest.TestCase):
    def test_variable_shift_cios_mont_mul_all_limb_widths_and_curves(self):
        rng = random.Random(20261224)
        configs = [
            mr.make_eccp131_config(16),
            mr.make_eccp131_config(32),
            mr.make_eccp131_config(64),
            mr.make_secp256k1_config(16),
            mr.make_secp256k1_config(32),
            mr.make_secp256k1_config(64),
            # Arbitrary 192-bit NIST P-192 prime with LIMB_W=32 (L=6, K=32)
            mr.CurveHardwareConfig(
                name="P-192",
                p=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFFFFFFFFFFFF,
                a_m=0,
                limb_w=32,
                num_limbs=6,
                last_bits=32,
                dp_w=16,
            ),
            # Arbitrary 64-bit prime with LIMB_W=16 (L=5, K=4 -> R=2^68)
            mr.CurveHardwareConfig(
                name="Prime-64",
                p=(1 << 64) - 59,
                a_m=0,
                limb_w=16,
                num_limbs=5,
                last_bits=4,
                dp_w=8,
            ),
        ]
        for cfg in configs:
            r_inv = pow(2, -cfg.r_bits, cfg.p)
            edge_vals = [0, 1, 2, cfg.p - 1, cfg.p - 2, cfg.r_mod_p, cfg.r2_mod_p]
            samples = [(a, b) for a in edge_vals for b in edge_vals]
            for _ in range(150):
                samples.append((rng.randrange(cfg.p), rng.randrange(cfg.p)))
            for a, b in samples:
                got = mr.cios_mont_mul(
                    a, b, p=cfg.p, mu=cfg.mu,
                    limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits,
                )
                exp = (a * b * r_inv) % cfg.p
                self.assertEqual(got, exp, f"MontMul mismatch on {cfg.name} (W={cfg.limb_w})")

    def test_kaliski_mont_inv_all_curves_and_cycle_bounds(self):
        rng = random.Random(1310256)
        for cfg in (mr.make_eccp131_config(32), mr.make_secp256k1_config(64)):
            self.assertEqual(mr.kaliski_mont_inv(0, p=cfg.p, r2_mod_p=cfg.r2_mod_p), (0, 0))
            max_cycles = 0
            vals = [1, 2, cfg.p - 1, cfg.p - 2, cfg.r_mod_p, cfg.r2_mod_p] + [
                rng.randrange(1, cfg.p) for _ in range(150)
            ]
            for a_m in vals:
                inv_m, cyc = mr.kaliski_mont_inv(a_m, p=cfg.p, r2_mod_p=cfg.r2_mod_p)
                max_cycles = max(max_cycles, cyc)
                # Verify a_m * inv_m * R^(-1) == R (mod P)
                prod = mr.cios_mont_mul(
                    a_m, inv_m, p=cfg.p, mu=cfg.mu,
                    limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits,
                )
                self.assertEqual(prod, cfg.r_mod_p, f"MontInv failed on {cfg.name} for a_m={hex(a_m)}")
                self.assertLessEqual(cyc, 2 * cfg.p.bit_length(), f"Cycle bound exceeded on {cfg.name}")
            self.assertGreater(max_cycles, 0)

    def test_bit_exact_parity_vs_production_c11_eccp131_replayer(self):
        """Run multi-hundred-step walks on real Certicom ECCp-131 across W=16, 32, 64
        and verify bit-for-bit equality against native/libeccp131_cpu_replay.dylib!"""
        table = s131.build_eccp131_table()
        r_mod_p = pow(2, 140, s131.ECCP131_P)
        table_rx_m = [(row[0] * r_mod_p) % s131.ECCP131_P for row in table]
        table_ry_m = [(row[1] * r_mod_p) % s131.ECCP131_P for row in table]

        dp_w = 10
        for limb_w in (16, 32, 64):
            cfg = mr.make_eccp131_config(limb_w=limb_w, dp_w=dp_w)
            for seed in range(1, 13):
                _a0, _b0, pt0 = s131.derive_start(seed)
                x0_m = cfg.to_mont(pt0[0])
                y0_m = cfg.to_mont(pt0[1])
                res_hw = mr.hw_run_walk(cfg, table_rx_m, table_ry_m, x0_m, y0_m, max_steps=8192)
                self.assertEqual(res_hw["status"], "dp", f"seed={seed} did not hit w={dp_w} DP")
                rep = s131.replay_walk_fast(
                    seed_t=seed,
                    target_steps=int(res_hw["steps"]),
                    table=table,
                    w=dp_w,
                )
                self.assertIsNotNone(rep, f"C11 replay failed for seed={seed}")
                x_c, y_c, _a_c, _b_c, j_c, _snap_c = rep
                self.assertEqual(res_hw["x_norm"], x_c, f"x mismatch on W={limb_w}, seed={seed}")
                self.assertEqual(res_hw["y_norm"], y_c, f"y mismatch on W={limb_w}, seed={seed}")
                self.assertEqual(res_hw["j"], j_c, f"branch_j mismatch on W={limb_w}, seed={seed}")

    def test_secp256k1_curve_point_invariance_over_200_steps(self):
        """Verify generic 256-bit secp256k1 Pollard's rho stays on y^2 = x^3 + 7 (mod p) for 200 steps."""
        cfg = mr.make_secp256k1_config(limb_w=64, dp_w=8)
        p = cfg.p
        gx = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
        gy = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

        def _secp_add(p1, p2):
            if p1 is None:
                return p2
            if p2 is None:
                return p1
            x1, y1 = p1
            x2, y2 = p2
            if x1 == x2:
                if (y1 + y2) % p == 0:
                    return None
                lam = (3 * x1 * x1 * pow(2 * y1, -1, p)) % p
            else:
                lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
            x3 = (lam * lam - x1 - x2) % p
            y3 = (lam * (x1 - x3) - y1) % p
            return (x3, y3)

        def _secp_mul(k, pt):
            acc = None
            cur = pt
            while k > 0:
                if k & 1:
                    acc = _secp_add(acc, cur)
                cur = _secp_add(cur, cur)
                k >>= 1
            return acc

        # Build 256-entry deterministic secp256k1 walk table
        rx_m, ry_m = [], []
        cur = (gx, gy)
        for idx in range(256):
            rx_m.append(cfg.to_mont(cur[0]))
            ry_m.append(cfg.to_mont(cur[1]))
            cur = _secp_add(cur, (gx, gy))

        pt0 = _secp_mul(1234567, (gx, gy))
        x_m, y_m = cfg.to_mont(pt0[0]), cfg.to_mont(pt0[1])
        if y_m & 1:
            y_m = mr.mod_neg(y_m, p)
        j = mr.branch_index(x_m, cfg.dp_w)
        for _ in range(200):
            ok, x_m, y_m, j = mr.hw_step_one(cfg, rx_m, ry_m, x_m, y_m, j)
            self.assertTrue(ok)
            xn, yn = cfg.from_mont(x_m), cfg.from_mont(y_m)
            self.assertEqual((yn * yn) % p, (pow(xn, 3, p) + 7) % p)


if __name__ == "__main__":
    unittest.main()
