"""Golden bit-exact hardware reference model for the generic prime-field ECC ASIC.

Models the exact cycle-level arithmetic algorithms implemented in hw/rtl/:
  1. Variable-shift CIOS Montgomery multiplication:
       MontMul(a, b; P, MU, L, K) = a * b * 2^(-((L-1)*W + K)) mod P
     Supports ANY odd prime P up to MAX_BITS (default 256) and ANY limb width
     W in {16, 32, 64}, while matching Certicom ECCp-131's exact R = 2^140
     Montgomery domain bit-for-bit (K = 12 for W=16/L=9, W=32/L=5, W=64/L=3)
     AND standard 256-bit curves like secp256k1 (W=64/L=4/K=64 -> R = 2^256).
  2. Kaliski / binary modular inversion (zero multipliers):
       MontInv(a_m; P, R2_MOD_P) = a_m^(-1) * R^2 mod P = (a^(-1) * R) mod P
     Uses only shift-and-add operations, returning canonical output in [0, P-1].
  3. Generic affine elliptic-curve Pollard's rho step on y^2 = x^3 + a*x + b (mod P)
     with optional negation map (even-y_m), stateless 2-cycle escape, and
     canonical-vertex doubling escape — bit-identical to native/eccp131_cpu_replay.c!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class CurveHardwareConfig:
    """CSR configuration registers loaded into the ASIC over SPI."""

    name: str
    p: int                # Odd prime modulus P (< 2^MAX_BITS)
    a_m: int              # Curve coefficient a in Montgomery domain: (a * R) mod P
    limb_w: int           # Hardware limb width W in {16, 32, 64}
    num_limbs: int        # Active limbs L (>= 2, L * W <= MAX_BITS)
    last_bits: int        # Final CIOS reduction shift K in [1, W]; R = 2^((L-1)*W + K)
    dp_w: int             # Distinguished-point trailing zero bits w in [1, 63]
    use_neg_map: bool = True
    snap_mask: int = 1023
    snap_window: int = 16
    table_bits: int = 8   # 256-entry walk table (2^8)

    @property
    def r_bits(self) -> int:
        return (self.num_limbs - 1) * self.limb_w + self.last_bits

    @property
    def r_mod_p(self) -> int:
        return pow(2, self.r_bits, self.p)

    @property
    def r2_mod_p(self) -> int:
        return pow(2, 2 * self.r_bits, self.p)

    @property
    def mu(self) -> int:
        """-P^(-1) mod 2^W (Montgomery reduction multiplier)."""
        mask = (1 << self.limb_w) - 1
        return (-pow(self.p, -1, 1 << self.limb_w)) & mask

    def to_mont(self, x: int) -> int:
        return (x * self.r_mod_p) % self.p

    def from_mont(self, x_m: int) -> int:
        return (x_m * pow(2, -self.r_bits, self.p)) % self.p


def make_eccp131_config(limb_w: int = 32, dp_w: int = 28) -> CurveHardwareConfig:
    """Certicom ECCp-131 configuration with exact R = 2^140 matching eccp131_cpu_replay.c."""
    p = 0x048E1D43F293469E33194C43186B3ABC0B
    a = 0x0381177E0A0C53E2F7638564B98E7C9471
    if limb_w == 16:
        num_limbs, last_bits = 9, 12   # 8*16 + 12 = 140
    elif limb_w == 32:
        num_limbs, last_bits = 5, 12   # 4*32 + 12 = 140
    elif limb_w == 64:
        num_limbs, last_bits = 3, 12   # 2*64 + 12 = 140
    else:
        raise ValueError(f"Unsupported limb_w={limb_w}; expected 16, 32, or 64")
    r_mod_p = pow(2, 140, p)
    return CurveHardwareConfig(
        name="ECCp-131",
        p=p,
        a_m=(a * r_mod_p) % p,
        limb_w=limb_w,
        num_limbs=num_limbs,
        last_bits=last_bits,
        dp_w=dp_w,
        use_neg_map=True,
        snap_mask=1023,
        snap_window=16,
        table_bits=8,
    )


def make_secp256k1_config(limb_w: int = 64, dp_w: int = 28) -> CurveHardwareConfig:
    """secp256k1 (Bitcoin / Kangaroo puzzles) configuration with R = 2^256."""
    p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    a = 0
    if limb_w == 16:
        num_limbs, last_bits = 16, 16  # 256
    elif limb_w == 32:
        num_limbs, last_bits = 8, 32   # 256
    elif limb_w == 64:
        num_limbs, last_bits = 4, 64   # 256
    else:
        raise ValueError(f"Unsupported limb_w={limb_w}; expected 16, 32, or 64")
    return CurveHardwareConfig(
        name="secp256k1",
        p=p,
        a_m=a,
        limb_w=limb_w,
        num_limbs=num_limbs,
        last_bits=last_bits,
        dp_w=dp_w,
        use_neg_map=True,
        snap_mask=1023,
        snap_window=16,
        table_bits=8,
    )


def mod_add(a: int, b: int, p: int) -> int:
    s = a + b
    return s - p if s >= p else s


def mod_sub(a: int, b: int, p: int) -> int:
    d = a - b
    return d + p if d < 0 else d


def mod_neg(a: int, p: int) -> int:
    return 0 if a == 0 else (p - a)


def cios_mont_mul(
    a: int,
    b: int,
    *,
    p: int,
    mu: int,
    limb_w: int,
    num_limbs: int,
    last_bits: int,
) -> int:
    """Bit-exact model of hw/rtl/ecc_mont_mul.sv.

    Performs variable-shift CIOS Montgomery multiplication:
      - Iterations i = 0 .. L-2: standard W-bit CIOS reduction
      - Final iteration i = L-1: K-bit (last_bits) reduction using the same mu
    Requires 0 <= a, b < p and p < 2^((L-1)*W + K - 1) (always holds for
    ECCp-131 at 140 bits and any prime < 2^(R_bits - 1); note for full
    256-bit primes like secp256k1 where p > 2^255, an extra top carry bit
    in T is tracked cleanly so T < 2*p holds for ALL odd p < 2^R_bits!).
    """
    if not (1 <= last_bits <= limb_w):
        raise ValueError(f"last_bits={last_bits} must be in [1, {limb_w}]")
    w_mask = (1 << limb_w) - 1
    k_mask = (1 << last_bits) - 1
    t = 0
    for i in range(num_limbs):
        ai = (a >> (i * limb_w)) & w_mask
        t = t + ai * b
        if i < num_limbs - 1:
            m = ((t & w_mask) * mu) & w_mask
            t = (t + m * p) >> limb_w
        else:
            m = ((t & k_mask) * (mu & k_mask)) & k_mask
            t = (t + m * p) >> last_bits
    if t >= p:
        t -= p
    # Sanity invariant: 0 <= t < p (even for p close to 2^R_bits, t < 2p before sub)
    if t >= p:
        t -= p
    return t


def kaliski_mont_inv(a_m: int, *, p: int, r2_mod_p: int) -> tuple[int, int]:
    """Bit-exact model of hw/rtl/ecc_mod_inv.sv (hardware binary modular inverter).

    Computes (a_m^(-1) * R^2 mod P, cycle_count) using ONLY shift-and-add:
      Invariant: a_m * x1 == u * R^2 (mod P),  a_m * x2 == v * R^2 (mod P)
      Start:     u = a_m, v = P, x1 = R2_MOD_P, x2 = 0
      Each cycle strictly reduces (bit_length(u) + bit_length(v)) by >= 1,
      so termination is guaranteed in <= 2 * bit_length(P) cycles!
    Returns (0, 0) if a_m == 0 (degenerate guard).
    """
    if a_m == 0:
        return 0, 0
    u = a_m
    v = p
    x1 = r2_mod_p
    x2 = 0
    cycles = 0

    def _halve(x: int) -> int:
        return ((x + p) >> 1) if (x & 1) else (x >> 1)

    while u != 1 and v != 1:
        cycles += 1
        if (u & 1) == 0:
            u >>= 1
            x1 = _halve(x1)
        elif (v & 1) == 0:
            v >>= 1
            x2 = _halve(x2)
        elif u >= v:
            # Both odd -> (u - v) is guaranteed even; fold sub + shift into 1 cycle!
            u = (u - v) >> 1
            x1 = _halve(mod_sub(x1, x2, p))
        else:
            v = (v - u) >> 1
            x2 = _halve(mod_sub(x2, x1, p))
    return (x1 if u == 1 else x2), cycles


def branch_index(x_m: int, dp_w: int, table_bits: int = 8) -> int:
    return (x_m >> dp_w) & ((1 << table_bits) - 1)


def snap_tag(x_m: int, j: int, table_bits: int = 8) -> int:
    lo64 = x_m & ((1 << 64) - 1)
    tmask = (1 << table_bits) - 1
    return ((lo64 << table_bits) | (j & tmask)) & ((1 << 64) - 1)


def hw_step_one(
    cfg: CurveHardwareConfig,
    table_rx_m: Sequence[int],
    table_ry_m: Sequence[int],
    x_m: int,
    y_m: int,
    j: int,
) -> tuple[bool, int, int, int]:
    """Single affine Pollard's rho step in Montgomery domain (exact RTL contract).

    Returns (ok, next_x_m, next_y_m, next_j). ok=False indicates degeneracy (rx_m == x_m).
    """
    p = cfg.p
    mu = cfg.mu
    r2 = cfg.r2_mod_p
    tmask = (1 << cfg.table_bits) - 1

    rx_m = table_rx_m[j]
    ry_m = table_ry_m[j]
    if rx_m == x_m:
        return False, x_m, y_m, j

    dx_m = mod_sub(rx_m, x_m, p)
    inv_dx, _ = kaliski_mont_inv(dx_m, p=p, r2_mod_p=r2)
    dy_m = mod_sub(ry_m, y_m, p)
    lam_m = cios_mont_mul(
        dy_m, inv_dx, p=p, mu=mu, limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits
    )
    lam2_m = cios_mont_mul(
        lam_m, lam_m, p=p, mu=mu, limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits
    )

    x3_m = mod_sub(mod_sub(lam2_m, x_m, p), rx_m, p)
    t_y = cios_mont_mul(
        lam_m,
        mod_sub(x_m, x3_m, p),
        p=p,
        mu=mu,
        limb_w=cfg.limb_w,
        num_limbs=cfg.num_limbs,
        last_bits=cfg.last_bits,
    )
    y3_m = mod_sub(t_y, y_m, p)

    negated = cfg.use_neg_map and ((y3_m & 1) != 0)
    if negated:
        y3_m = mod_neg(y3_m, p)

    j_new = branch_index(x3_m, cfg.dp_w, cfg.table_bits)
    if negated and j_new == j:
        # Stateless 2-cycle escape (exact match to eccp131_cpu_replay.c)
        if x3_m < x_m:
            x_m, y_m = x3_m, y3_m
        return True, x_m, y_m, (j + 1) & tmask
    return True, x3_m, y3_m, j_new


def hw_canonical_cycle_escape(
    cfg: CurveHardwareConfig,
    table_rx_m: Sequence[int],
    table_ry_m: Sequence[int],
    cycle_len: int,
    x_m: int,
    y_m: int,
    j: int,
) -> tuple[bool, int, int, int, int]:
    """Canonical-vertex doubling escape (exact match to eccp131_cpu_replay.c)."""
    p = cfg.p
    mu = cfg.mu
    r2 = cfg.r2_mod_p

    best_x, best_y = x_m, y_m
    cur_x, cur_y, cur_j = x_m, y_m, j
    for _ in range(cycle_len):
        ok, cur_x, cur_y, cur_j = hw_step_one(cfg, table_rx_m, table_ry_m, cur_x, cur_y, cur_j)
        if not ok:
            return False, x_m, y_m, j, 0
        if cur_x < best_x:
            best_x, best_y = cur_x, cur_y

    den_m = mod_add(best_y, best_y, p)
    if den_m == 0:
        return False, x_m, y_m, j, 0
    x2_m = cios_mont_mul(
        best_x, best_x, p=p, mu=mu, limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits
    )
    x2_3 = mod_add(mod_add(x2_m, x2_m, p), x2_m, p)
    num_m = mod_add(x2_3, cfg.a_m, p)
    inv_den, _ = kaliski_mont_inv(den_m, p=p, r2_mod_p=r2)
    lam_m = cios_mont_mul(
        num_m, inv_den, p=p, mu=mu, limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits
    )
    lam2_m = cios_mont_mul(
        lam_m, lam_m, p=p, mu=mu, limb_w=cfg.limb_w, num_limbs=cfg.num_limbs, last_bits=cfg.last_bits
    )
    esc_x = mod_sub(mod_sub(lam2_m, best_x, p), best_x, p)
    t_y = cios_mont_mul(
        lam_m,
        mod_sub(best_x, esc_x, p),
        p=p,
        mu=mu,
        limb_w=cfg.limb_w,
        num_limbs=cfg.num_limbs,
        last_bits=cfg.last_bits,
    )
    esc_y = mod_sub(t_y, best_y, p)
    if cfg.use_neg_map and ((esc_y & 1) != 0):
        esc_y = mod_neg(esc_y, p)
    esc_j = branch_index(esc_x, cfg.dp_w, cfg.table_bits)
    return True, esc_x, esc_y, esc_j, snap_tag(esc_x, esc_j, cfg.table_bits)


def hw_run_walk(
    cfg: CurveHardwareConfig,
    table_rx_m: Sequence[int],
    table_ry_m: Sequence[int],
    init_x_m: int,
    init_y_m: int,
    max_steps: int,
) -> dict[str, int | bool]:
    """Run a walk up to max_steps stopping on first Distinguished Point (or degeneracy)."""
    x_m = init_x_m
    y_m = init_y_m
    j = branch_index(x_m, cfg.dp_w, cfg.table_bits)
    snap = snap_tag(x_m, j, cfg.table_bits)
    dp_mask = (1 << cfg.dp_w) - 1
    escapes = 0

    for step in range(1, max_steps + 1):
        ok, x_m, y_m, j = hw_step_one(cfg, table_rx_m, table_ry_m, x_m, y_m, j)
        if not ok:
            return {"status": "degenerate", "steps": step - 1, "x_m": x_m, "y_m": y_m, "j": j, "escapes": escapes}
        if (x_m & dp_mask) == 0:
            return {
                "status": "dp",
                "steps": step,
                "x_m": x_m,
                "y_m": y_m,
                "x_norm": cfg.from_mont(x_m),
                "y_norm": cfg.from_mont(y_m),
                "j": j,
                "escapes": escapes,
            }
        m = step & cfg.snap_mask
        stag = snap_tag(x_m, j, cfg.table_bits)
        if m == 0:
            snap = stag
        elif m <= cfg.snap_window and stag == snap:
            ok, x_m, y_m, j, snap = hw_canonical_cycle_escape(cfg, table_rx_m, table_ry_m, m, x_m, y_m, j)
            if not ok:
                return {"status": "degenerate", "steps": step, "x_m": x_m, "y_m": y_m, "j": j, "escapes": escapes}
            escapes += 1
            if (x_m & dp_mask) == 0:
                return {
                    "status": "dp",
                    "steps": step,
                    "x_m": x_m,
                    "y_m": y_m,
                    "x_norm": cfg.from_mont(x_m),
                    "y_norm": cfg.from_mont(y_m),
                    "j": j,
                    "escapes": escapes,
                }
    return {
        "status": "max_steps",
        "steps": max_steps,
        "x_m": x_m,
        "y_m": y_m,
        "x_norm": cfg.from_mont(x_m),
        "y_norm": cfg.from_mont(y_m),
        "j": j,
        "escapes": escapes,
    }
