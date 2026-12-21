/*
 * Clean-slate Track B C11 reference implementation (textbook 5x32 Montgomery, R = 2^160).
 *
 * Intentionally simple and unopinionated baseline matching `kernel.cu` bit-for-bit.
 * Implements `eccp131_trackb_abi.h` with zero external dependencies.
 */
#include "eccp131_trackb_abi.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define TB_TABLE_LEN   256u
#define TB_TABLE_MASK  255u
#define TB_SNAP_MASK   1023u
#define TB_SNAP_WINDOW 8u
#define TB_N0INV32     0x985b105du

static const tb_u160 C_P   = {{TB_P0,  TB_P1,  TB_P2,  TB_P3,  TB_P4}};
static const tb_u160 C_PM2 = {{TB_P0 - 2u, TB_P1, TB_P2, TB_P3, TB_P4}};
static const tb_u160 C_N   = {{TB_N0,  TB_N1,  TB_N2,  TB_N3,  TB_N4}};
static const tb_u160 C_PX  = {{TB_PX0, TB_PX1, TB_PX2, TB_PX3, TB_PX4}};
static const tb_u160 C_PY  = {{TB_PY0, TB_PY1, TB_PY2, TB_PY3, TB_PY4}};
static const tb_u160 C_R1  = {{0x32b6d0c7u, 0x6e7743dau, 0x4c1a8f0bu, 0x88c614d6u, 0x00000000u}};
static const tb_u160 C_R2  = {{0x92600513u, 0xf95d709fu, 0xb65ef639u, 0xf3d6fa1fu, 0x00000003u}};
static const tb_u160 C_A_M = {{0xcee8709au, 0xe7f7f250u, 0xa8ec1522u, 0xacd15fe1u, 0x00000000u}};

/* ---- 5x32-bit helpers ---- */

static inline bool u160_is_zero(tb_u160 a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0u;
}

static inline bool u160_eq(tb_u160 a, tb_u160 b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) |
            (a.v[3] ^ b.v[3]) | (a.v[4] ^ b.v[4])) == 0u;
}

static inline bool u160_lt(tb_u160 a, tb_u160 b) {
    for (int i = 4; i >= 0; i--) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

static inline bool u160_ge(tb_u160 a, tb_u160 b) {
    return !u160_lt(a, b);
}

static inline tb_u160 u160_add_raw(tb_u160 a, tb_u160 b) {
    tb_u160 r;
    uint64_t c = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t s = (uint64_t)a.v[i] + b.v[i] + c;
        r.v[i] = (uint32_t)s;
        c = s >> 32;
    }
    return r;
}

static inline tb_u160 u160_sub_raw(tb_u160 a, tb_u160 b) {
    tb_u160 r;
    uint64_t bw = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t ai = a.v[i];
        uint64_t bi = (uint64_t)b.v[i] + bw;
        r.v[i] = (uint32_t)(ai - bi);
        bw = (ai < bi) ? 1ULL : 0ULL;
    }
    return r;
}

/* ---- Field arithmetic mod p (Montgomery R = 2^160) ---- */

static inline tb_u160 fp_add(tb_u160 a, tb_u160 b) {
    tb_u160 r = u160_add_raw(a, b);
    if (u160_ge(r, C_P)) r = u160_sub_raw(r, C_P);
    return r;
}

static inline tb_u160 fp_sub(tb_u160 a, tb_u160 b) {
    if (u160_ge(a, b)) return u160_sub_raw(a, b);
    return u160_sub_raw(u160_add_raw(a, C_P), b);
}

static inline tb_u160 fp_neg(tb_u160 a) {
    if (u160_is_zero(a)) return a;
    return u160_sub_raw(C_P, a);
}

static tb_u160 mont_mul(tb_u160 a, tb_u160 b) {
    uint32_t t[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    for (int i = 0; i < 5; i++) {
        uint64_t carry = 0;
        for (int j = 0; j < 5; j++) {
            uint64_t prod = (uint64_t)a.v[i] * b.v[j] + t[j] + carry;
            t[j] = (uint32_t)prod;
            carry = prod >> 32;
        }
        uint64_t s = (uint64_t)t[5] + carry;
        t[5] = (uint32_t)s;
        uint32_t t6 = (uint32_t)(s >> 32);

        uint32_t m = t[0] * TB_N0INV32;
        uint64_t c2 = ((uint64_t)m * C_P.v[0] + t[0]) >> 32;
        for (int j = 1; j < 5; j++) {
            uint64_t red = (uint64_t)m * C_P.v[j] + t[j] + c2;
            t[j - 1] = (uint32_t)red;
            c2 = red >> 32;
        }
        uint64_t red5 = (uint64_t)t[5] + c2;
        t[4] = (uint32_t)red5;
        t[5] = t6 + (uint32_t)(red5 >> 32);
    }
    tb_u160 r = {{t[0], t[1], t[2], t[3], t[4]}};
    if (u160_ge(r, C_P)) r = u160_sub_raw(r, C_P);
    return r;
}

static inline tb_u160 to_mont(tb_u160 x) {
    return mont_mul(x, C_R2);
}

static inline tb_u160 from_mont(tb_u160 xm) {
    const tb_u160 one = {{1u, 0u, 0u, 0u, 0u}};
    return mont_mul(xm, one);
}

static tb_u160 mont_inv(tb_u160 a_m) {
    if (u160_is_zero(a_m)) return a_m;
    tb_u160 res = C_R1;
    tb_u160 base = a_m;
    for (int bit = 0; bit < 131; bit++) {
        uint32_t w = C_PM2.v[bit >> 5];
        if ((w >> (bit & 31)) & 1u) {
            res = mont_mul(res, base);
        }
        base = mont_mul(base, base);
    }
    return res;
}

/* ---- Scalar arithmetic mod n ---- */

static inline tb_u160 sc_add(tb_u160 a, tb_u160 b) {
    tb_u160 r = u160_add_raw(a, b);
    if (u160_ge(r, C_N)) r = u160_sub_raw(r, C_N);
    return r;
}

static inline tb_u160 sc_neg(tb_u160 a) {
    if (u160_is_zero(a)) return a;
    return u160_sub_raw(C_N, a);
}

/* ---- Affine EC arithmetic in Montgomery form ---- */

typedef struct {
    tb_u160 x;
    tb_u160 y;
    bool inf;
} ec_pt;

static ec_pt ec_add_m(ec_pt p1, ec_pt p2) {
    if (p1.inf) return p2;
    if (p2.inf) return p1;
    if (u160_eq(p1.x, p2.x)) {
        if (u160_is_zero(fp_add(p1.y, p2.y))) {
            ec_pt o = {{{0}}, {{0}}, true};
            return o;
        }
        tb_u160 x2 = mont_mul(p1.x, p1.x);
        tb_u160 num = fp_add(fp_add(fp_add(x2, x2), x2), C_A_M);
        tb_u160 den = fp_add(p1.y, p1.y);
        tb_u160 lam = mont_mul(num, mont_inv(den));
        tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), p1.x), p1.x);
        tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(p1.x, x3)), p1.y);
        ec_pt r = {x3, y3, false};
        return r;
    }
    tb_u160 lam = mont_mul(fp_sub(p2.y, p1.y), mont_inv(fp_sub(p2.x, p1.x)));
    tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), p1.x), p2.x);
    tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(p1.x, x3)), p1.y);
    ec_pt r = {x3, y3, false};
    return r;
}

static ec_pt ec_mul_m(tb_u160 k, ec_pt base) {
    ec_pt acc = {{{0}}, {{0}}, true};
    ec_pt add = base;
    for (int bit = 0; bit < 131; bit++) {
        if ((k.v[bit >> 5] >> (bit & 31)) & 1u) {
            acc = ec_add_m(acc, add);
        }
        add = ec_add_m(add, add);
    }
    return acc;
}

/* ---- Deterministic walk table cache keyed by Q ---- */

typedef struct {
    tb_u160 rx_m;
    tb_u160 ry_m;
    tb_u160 cj;
    tb_u160 dj;
} TbTableEntry;

static _Thread_local bool g_cache_valid = false;
static _Thread_local tb_u160 g_cache_qx;
static _Thread_local tb_u160 g_cache_qy;
static _Thread_local TbTableEntry g_table[TB_TABLE_LEN];

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void ensure_table(tb_u160 qx, tb_u160 qy) {
    if (g_cache_valid && u160_eq(g_cache_qx, qx) && u160_eq(g_cache_qy, qy)) {
        return;
    }
    ec_pt pm = {to_mont(C_PX), to_mont(C_PY), false};
    ec_pt qm = {to_mont(qx), to_mont(qy), false};
    uint64_t rng = 0xecc13157a47e2026ULL;
    for (uint32_t j = 0; j < TB_TABLE_LEN; j++) {
        for (;;) {
            uint64_t c0 = splitmix64(&rng), c1 = splitmix64(&rng);
            uint64_t d0 = splitmix64(&rng), d1 = splitmix64(&rng);
            tb_u160 cj = {{(uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32), 0u}};
            tb_u160 dj = {{(uint32_t)d0, (uint32_t)(d0 >> 32), (uint32_t)d1, (uint32_t)(d1 >> 32), 0u}};
            if (u160_is_zero(cj)) cj.v[0] = 1u;
            if (u160_is_zero(dj)) dj.v[0] = 1u;
            ec_pt pt = ec_add_m(ec_mul_m(cj, pm), ec_mul_m(dj, qm));
            if (!pt.inf) {
                g_table[j].rx_m = pt.x;
                g_table[j].ry_m = pt.y;
                g_table[j].cj = cj;
                g_table[j].dj = dj;
                break;
            }
        }
    }
    g_cache_qx = qx;
    g_cache_qy = qy;
    g_cache_valid = true;
}

/* ---- Walk semantics ---- */

static inline uint64_t u160_lo64(tb_u160 x) {
    return (uint64_t)x.v[0] | ((uint64_t)x.v[1] << 32);
}

static inline uint32_t branch_of_xm(tb_u160 x_m, uint32_t w) {
    uint64_t lo = (uint64_t)x_m.v[0] | ((uint64_t)x_m.v[1] << 32);
    uint64_t hi = (uint64_t)x_m.v[2] | ((uint64_t)x_m.v[3] << 32);
    uint64_t shifted = (lo >> w) | (hi << (64u - w));
    return (uint32_t)shifted & TB_TABLE_MASK;
}

static inline bool is_dp_xm(tb_u160 x_m, uint32_t w) {
    uint64_t mask = (1ULL << w) - 1ULL;
    return (u160_lo64(x_m) & mask) == 0ULL;
}

static inline uint64_t snap_tag_xm(tb_u160 x_m, uint32_t j) {
    return (u160_lo64(x_m) << 8) | (uint64_t)(j & TB_TABLE_MASK);
}

static int step_one(uint32_t w, tb_u160 *x_m, tb_u160 *y_m, tb_u160 *a_s, tb_u160 *b_s, uint32_t *j_io) {
    uint32_t j = *j_io;
    tb_u160 rx_m = g_table[j].rx_m;
    tb_u160 ry_m = g_table[j].ry_m;
    if (u160_eq(rx_m, *x_m)) return -1;

    tb_u160 dx = fp_sub(rx_m, *x_m);
    tb_u160 dy = fp_sub(ry_m, *y_m);
    tb_u160 lam = mont_mul(dy, mont_inv(dx));
    tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), *x_m), rx_m);
    tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(*x_m, x3)), *y_m);

    tb_u160 a_nxt = sc_add(*a_s, g_table[j].cj);
    tb_u160 b_nxt = sc_add(*b_s, g_table[j].dj);

    bool negated = (y3.v[0] & 1u) != 0u;
    if (negated) {
        y3 = fp_neg(y3);
        a_nxt = sc_neg(a_nxt);
        b_nxt = sc_neg(b_nxt);
    }

    uint32_t jn = branch_of_xm(x3, w);
    if (negated && jn == j) {
        if (u160_lt(x3, *x_m)) {
            *x_m = x3;
            *y_m = y3;
            *a_s = a_nxt;
            *b_s = b_nxt;
        }
        *j_io = (j + 1u) & TB_TABLE_MASK;
    } else {
        *x_m = x3;
        *y_m = y3;
        *a_s = a_nxt;
        *b_s = b_nxt;
        *j_io = jn;
    }
    return 0;
}

static int escape_cycle(uint32_t w, uint32_t cycle_len,
                        tb_u160 *x_m, tb_u160 *y_m, tb_u160 *a_s, tb_u160 *b_s,
                        uint32_t *j_io, uint64_t *snap_io) {
    tb_u160 best_x = *x_m, best_y = *y_m, best_a = *a_s, best_b = *b_s;
    tb_u160 cx = *x_m, cy = *y_m, ca = *a_s, cb = *b_s;
    uint32_t cj = *j_io;
    for (uint32_t k = 0; k < cycle_len; k++) {
        if (step_one(w, &cx, &cy, &ca, &cb, &cj) != 0) return -1;
        if (u160_lt(cx, best_x)) {
            best_x = cx; best_y = cy; best_a = ca; best_b = cb;
        }
    }
    ec_pt bp = {best_x, best_y, false};
    ec_pt dbl = ec_add_m(bp, bp);
    if (dbl.inf) return -1;

    tb_u160 ea = sc_add(best_a, best_a);
    tb_u160 eb = sc_add(best_b, best_b);
    if (dbl.y.v[0] & 1u) {
        dbl.y = fp_neg(dbl.y);
        ea = sc_neg(ea);
        eb = sc_neg(eb);
    }
    uint32_t ej = branch_of_xm(dbl.x, w);
    *x_m = dbl.x;
    *y_m = dbl.y;
    *a_s = ea;
    *b_s = eb;
    *j_io = ej;
    *snap_io = snap_tag_xm(dbl.x, ej);
    return 0;
}

/* ---- Exported Track B CPU ABI ---- */

uint32_t trackb_cpu_abi_version(void) {
    return ECCP131_TRACKB_ABI_VERSION;
}

int trackb_cpu_get_info(uint32_t w, TrackBInfo *out_info) {
    if (!out_info || w < 1u || w > 63u) return -1;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = ECCP131_TRACKB_ABI_VERSION;
    out_info->w = w;
    out_info->table_len = TB_TABLE_LEN;
    out_info->snap_mask = TB_SNAP_MASK;
    out_info->negation_map = 1u;
    out_info->total_walks = 0u;
    strncpy(out_info->arch_tag, "baseline-5x32-r160", sizeof(out_info->arch_tag) - 1u);
    return 0;
}

int trackb_cpu_is_dp(uint32_t w, const tb_u160 *x_norm, const tb_u160 *y_norm) {
    (void)y_norm;
    if (!x_norm || w < 1u || w > 63u || !u160_lt(*x_norm, C_P)) return 0;
    return is_dp_xm(to_mont(*x_norm), w) ? 1 : 0;
}

int trackb_cpu_canonicalize(const tb_u160 *x_norm, const tb_u160 *y_norm,
                            tb_u160 *out_y_norm, int *out_negated) {
    if (!x_norm || !y_norm || !out_y_norm || !out_negated) return -1;
    if (!u160_lt(*x_norm, C_P) || !u160_lt(*y_norm, C_P)) return -1;
    tb_u160 ym = to_mont(*y_norm);
    if (ym.v[0] & 1u) {
        *out_y_norm = fp_neg(*y_norm);
        *out_negated = 1;
    } else {
        *out_y_norm = *y_norm;
        *out_negated = 0;
    }
    return 0;
}

int trackb_cpu_replay_walk(
    const tb_u160 *q_x,
    const tb_u160 *q_y,
    uint32_t w,
    const tb_u160 *init_a,
    const tb_u160 *init_b,
    uint64_t target_steps,
    int stop_on_first_dp,
    uint64_t *out_steps_taken,
    int *out_hit_dp,
    tb_u160 *out_x,
    tb_u160 *out_y,
    tb_u160 *out_a,
    tb_u160 *out_b,
    uint64_t *out_trace_x64,
    uint32_t max_trace_steps
) {
    if (!q_x || !q_y || !init_a || !init_b || !out_steps_taken || !out_hit_dp ||
        !out_x || !out_y || !out_a || !out_b) {
        return -1;
    }
    if (w < 1u || w > 63u || !u160_lt(*q_x, C_P) || !u160_lt(*q_y, C_P) ||
        !u160_lt(*init_a, C_N) || !u160_lt(*init_b, C_N)) {
        return -1;
    }
    ensure_table(*q_x, *q_y);

    ec_pt pm = {to_mont(C_PX), to_mont(C_PY), false};
    ec_pt qm = {to_mont(*q_x), to_mont(*q_y), false};
    ec_pt start = ec_add_m(ec_mul_m(*init_a, pm), ec_mul_m(*init_b, qm));
    if (start.inf) return -1;

    tb_u160 x_m = start.x;
    tb_u160 y_m = start.y;
    tb_u160 a_s = *init_a;
    tb_u160 b_s = *init_b;
    if (y_m.v[0] & 1u) {
        y_m = fp_neg(y_m);
        a_s = sc_neg(a_s);
        b_s = sc_neg(b_s);
    }

    uint32_t j = branch_of_xm(x_m, w);
    uint64_t snap_x = snap_tag_xm(x_m, j);
    uint64_t steps_taken = 0ULL;
    int hit_dp = 0;

    for (uint64_t step = 0ULL; step < target_steps; ) {
        step++;
        if (step_one(w, &x_m, &y_m, &a_s, &b_s, &j) != 0) return -1;
        steps_taken = step;

        bool dp_now = is_dp_xm(x_m, w);
        uint32_t m = (uint32_t)(step & TB_SNAP_MASK);
        uint64_t stag = snap_tag_xm(x_m, j);
        if (m == 0u) {
            snap_x = stag;
        } else if (m <= TB_SNAP_WINDOW && stag == snap_x) {
            if (!(dp_now && (stop_on_first_dp || step == target_steps))) {
                if (escape_cycle(w, m, &x_m, &y_m, &a_s, &b_s, &j, &snap_x) != 0) return -1;
                dp_now = is_dp_xm(x_m, w);
            }
        }
        if (out_trace_x64 && (step - 1ULL) < (uint64_t)max_trace_steps) {
            tb_u160 xn = from_mont(x_m);
            out_trace_x64[step - 1ULL] = u160_lo64(xn);
        }
        if (dp_now && stop_on_first_dp) {
            hit_dp = 1;
            break;
        }
    }

    *out_steps_taken = steps_taken;
    *out_hit_dp = hit_dp;
    *out_x = from_mont(x_m);
    *out_y = from_mont(y_m);
    *out_a = a_s;
    *out_b = b_s;
    return 0;
}
