/*
 * Track AB C11 reference implementation (5x28-bit Montgomery R = 2^140,
 * bit-exact mirror of Track A's WarpSpec GPU walk under Track B's unlocked ABI).
 */
#include "eccp131_trackb_abi.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define AB_MASK28      0x0fffffffu
#define AB_MASK30      0x3fffffffu
#define AB_TABLE_LEN   256u
#define AB_TABLE_MASK  255u
#define AB_SNAP_MASK   1023u
#define AB_SNAP_WINDOW 8u

static const uint32_t P0 = 0x0b3abc0bu;
static const uint32_t P1 = 0x04c43186u;
static const uint32_t P2 = 0x069e3319u;
static const uint32_t P3 = 0x043f2934u;
static const uint32_t P4 = 0x00048e1du;

static const uint32_t P2_0 = 0x06757816u;
static const uint32_t P2_1 = 0x0988630du;
static const uint32_t P2_2 = 0x0d3c6632u;
static const uint32_t P2_3 = 0x087e5268u;
static const uint32_t P2_4 = 0x00091c3au;

static const uint32_t N0INV28 = 0x085b105du;
static const uint32_t PINV30  = (0u - 0x985b105du) & 0x3fffffffu;

static const uint32_t R2_0 = 0x089f60e3u;
static const uint32_t R2_1 = 0x0c6c15eau;
static const uint32_t R2_2 = 0x084fd30eu;
static const uint32_t R2_3 = 0x0213db8bu;
static const uint32_t R2_4 = 0x00034be4u;

static const uint32_t R3_0 = 0x0b40f7f9u;
static const uint32_t R3_1 = 0x073cd867u;
static const uint32_t R3_2 = 0x0f4f4e87u;
static const uint32_t R3_3 = 0x082553b3u;
static const uint32_t R3_4 = 0x0003ed77u;

static const uint32_t A_M0 = 0x099c805fu;
static const uint32_t A_M1 = 0x0e2a2234u;
static const uint32_t A_M2 = 0x01010b35u;
static const uint32_t A_M3 = 0x0a92e521u;
static const uint32_t A_M4 = 0x00026dc2u;

static const uint32_t P30_0 = (0x0b3abc0bu | (0x04c43186u << 28)) & 0x3fffffffu;
static const uint32_t P30_1 = ((0x04c43186u >> 2) | (0x069e3319u << 26)) & 0x3fffffffu;
static const uint32_t P30_2 = ((0x069e3319u >> 4) | (0x043f2934u << 24)) & 0x3fffffffu;
static const uint32_t P30_3 = ((0x043f2934u >> 6) | (0x00048e1du << 22)) & 0x3fffffffu;
static const uint32_t P30_4 = (0x00048e1du >> 8);

static const tb_u160 C_P  = {{TB_P0,  TB_P1,  TB_P2,  TB_P3,  TB_P4}};
static const tb_u160 C_N  = {{TB_N0,  TB_N1,  TB_N2,  TB_N3,  TB_N4}};
static const tb_u160 C_PX = {{TB_PX0, TB_PX1, TB_PX2, TB_PX3, TB_PX4}};
static const tb_u160 C_PY = {{TB_PY0, TB_PY1, TB_PY2, TB_PY3, TB_PY4}};

typedef struct {
    uint32_t v[5];
} u140m;

typedef struct {
    int32_t v[5];
} s150;

/* ---- 5x32-bit helpers (normal coordinates & scalars mod n) ---- */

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

static inline tb_u160 fp_neg_norm(tb_u160 a) {
    if (u160_is_zero(a)) return a;
    return u160_sub_raw(C_P, a);
}

static inline tb_u160 sc_add(tb_u160 a, tb_u160 b) {
    tb_u160 r = u160_add_raw(a, b);
    if (u160_ge(r, C_N)) r = u160_sub_raw(r, C_N);
    return r;
}

static inline tb_u160 sc_neg(tb_u160 a) {
    if (u160_is_zero(a)) return a;
    return u160_sub_raw(C_N, a);
}

static inline uint64_t u160_lo64(tb_u160 x) {
    return (uint64_t)x.v[0] | ((uint64_t)x.v[1] << 32);
}

/* ---- 5x28-bit Montgomery field arithmetic (R = 2^140) ---- */

static inline u140m u160_to_u140(tb_u160 a) {
    u140m r;
    r.v[0] = a.v[0] & AB_MASK28;
    r.v[1] = ((a.v[0] >> 28) | (a.v[1] << 4)) & AB_MASK28;
    r.v[2] = ((a.v[1] >> 24) | (a.v[2] << 8)) & AB_MASK28;
    r.v[3] = ((a.v[2] >> 20) | (a.v[3] << 12)) & AB_MASK28;
    r.v[4] = ((a.v[3] >> 16) | (a.v[4] << 16)) & AB_MASK28;
    return r;
}

static inline tb_u160 u140_to_u160_packed(u140m a) {
    tb_u160 r;
    r.v[0] = a.v[0] | (a.v[1] << 28);
    r.v[1] = (a.v[1] >> 4) | (a.v[2] << 24);
    r.v[2] = (a.v[2] >> 8) | (a.v[3] << 20);
    r.v[3] = (a.v[3] >> 12) | (a.v[4] << 16);
    r.v[4] = (a.v[4] >> 16);
    return r;
}

static inline u140m u140_to_u150(u140m a) {
    u140m r;
    r.v[0] = (a.v[0] | (a.v[1] << 28)) & AB_MASK30;
    r.v[1] = ((a.v[1] >> 2) | (a.v[2] << 26)) & AB_MASK30;
    r.v[2] = ((a.v[2] >> 4) | (a.v[3] << 24)) & AB_MASK30;
    r.v[3] = ((a.v[3] >> 6) | (a.v[4] << 22)) & AB_MASK30;
    r.v[4] = (a.v[4] >> 8);
    return r;
}

static inline u140m u150_to_u140(u140m a) {
    u140m r;
    r.v[0] = a.v[0] & AB_MASK28;
    r.v[1] = ((a.v[0] >> 28) | (a.v[1] << 2)) & AB_MASK28;
    r.v[2] = ((a.v[1] >> 26) | (a.v[2] << 4)) & AB_MASK28;
    r.v[3] = ((a.v[2] >> 24) | (a.v[3] << 6)) & AB_MASK28;
    r.v[4] = ((a.v[3] >> 22) | (a.v[4] << 8)) & AB_MASK28;
    return r;
}

static inline bool u140_is_zero(u140m a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0u;
}

static inline bool u140_eq(u140m a, u140m b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) |
            (a.v[3] ^ b.v[3]) | (a.v[4] ^ b.v[4])) == 0u;
}

static inline bool u140_ge(u140m a, u140m b) {
    if (a.v[4] != b.v[4]) return a.v[4] > b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}

static inline bool u140_lt(u140m a, u140m b) {
    if (a.v[4] != b.v[4]) return a.v[4] < b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] < b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[0] < b.v[0];
}

static inline u140m u150_sub(u140m a, u140m b) {
    u140m r;
    uint32_t bw = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t d = a.v[i] - b.v[i] - bw;
        r.v[i] = d & AB_MASK30;
        bw = (d >> 31);
    }
    return r;
}

static inline u140m sub_if_ge_p(u140m a) {
    uint32_t d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P0 - bw; d0 = t & AB_MASK28; bw = t >> 31;
    t = a.v[1] - P1 - bw; d1 = t & AB_MASK28; bw = t >> 31;
    t = a.v[2] - P2 - bw; d2 = t & AB_MASK28; bw = t >> 31;
    t = a.v[3] - P3 - bw; d3 = t & AB_MASK28; bw = t >> 31;
    t = a.v[4] - P4 - bw; d4 = t & AB_MASK28; bw = t >> 31;
    u140m r = {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
    return r;
}

static inline u140m sub_if_ge_p2(u140m a) {
    uint32_t d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P2_0 - bw; d0 = t & AB_MASK28; bw = t >> 31;
    t = a.v[1] - P2_1 - bw; d1 = t & AB_MASK28; bw = t >> 31;
    t = a.v[2] - P2_2 - bw; d2 = t & AB_MASK28; bw = t >> 31;
    t = a.v[3] - P2_3 - bw; d3 = t & AB_MASK28; bw = t >> 31;
    t = a.v[4] - P2_4 - bw; d4 = t & AB_MASK28; bw = t >> 31;
    u140m r = {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
    return r;
}

static inline u140m add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u, t;
    t = a.v[0] + b.v[0] + c; r.v[0] = t & AB_MASK28; c = t >> 28;
    t = a.v[1] + b.v[1] + c; r.v[1] = t & AB_MASK28; c = t >> 28;
    t = a.v[2] + b.v[2] + c; r.v[2] = t & AB_MASK28; c = t >> 28;
    t = a.v[3] + b.v[3] + c; r.v[3] = t & AB_MASK28; c = t >> 28;
    t = a.v[4] + b.v[4] + c; r.v[4] = t & AB_MASK28;
    return sub_if_ge_p(r);
}

static inline u140m sub_p2_28(u140m a, u140m b) {
    u140m r;
    int32_t c = 0, t;
    t = (int32_t)a.v[0] + (int32_t)P2_0 - (int32_t)b.v[0] + c; r.v[0] = (uint32_t)t & AB_MASK28; c = t >> 28;
    t = (int32_t)a.v[1] + (int32_t)P2_1 - (int32_t)b.v[1] + c; r.v[1] = (uint32_t)t & AB_MASK28; c = t >> 28;
    t = (int32_t)a.v[2] + (int32_t)P2_2 - (int32_t)b.v[2] + c; r.v[2] = (uint32_t)t & AB_MASK28; c = t >> 28;
    t = (int32_t)a.v[3] + (int32_t)P2_3 - (int32_t)b.v[3] + c; r.v[3] = (uint32_t)t & AB_MASK28; c = t >> 28;
    t = (int32_t)a.v[4] + (int32_t)P2_4 - (int32_t)b.v[4] + c; r.v[4] = (uint32_t)t & AB_MASK28;
    return r;
}

static inline u140m sub2_p2_28(u140m a, u140m b, u140m c_in) {
    u140m r;
    int32_t carry = 0, t;
    t = (int32_t)a.v[0] + (int32_t)P2_0 - (int32_t)b.v[0] - (int32_t)c_in.v[0] + carry; r.v[0] = (uint32_t)t & AB_MASK28; carry = t >> 28;
    t = (int32_t)a.v[1] + (int32_t)P2_1 - (int32_t)b.v[1] - (int32_t)c_in.v[1] + carry; r.v[1] = (uint32_t)t & AB_MASK28; carry = t >> 28;
    t = (int32_t)a.v[2] + (int32_t)P2_2 - (int32_t)b.v[2] - (int32_t)c_in.v[2] + carry; r.v[2] = (uint32_t)t & AB_MASK28; carry = t >> 28;
    t = (int32_t)a.v[3] + (int32_t)P2_3 - (int32_t)b.v[3] - (int32_t)c_in.v[3] + carry; r.v[3] = (uint32_t)t & AB_MASK28; carry = t >> 28;
    t = (int32_t)a.v[4] + (int32_t)P2_4 - (int32_t)b.v[4] - (int32_t)c_in.v[4] + carry; r.v[4] = (uint32_t)t & AB_MASK28;
    return r;
}

static inline u140m sub_mod_p_28(u140m a, u140m b) {
    return sub_if_ge_p(sub_if_ge_p2(sub_p2_28(a, b)));
}

static inline u140m mod_neg28(u140m a) {
    if (u140_is_zero(a)) return a;
    u140m r;
    uint32_t bw = 0u, t;
    t = P0 - a.v[0] - bw; r.v[0] = t & AB_MASK28; bw = t >> 31;
    t = P1 - a.v[1] - bw; r.v[1] = t & AB_MASK28; bw = t >> 31;
    t = P2 - a.v[2] - bw; r.v[2] = t & AB_MASK28; bw = t >> 31;
    t = P3 - a.v[3] - bw; r.v[3] = t & AB_MASK28; bw = t >> 31;
    t = P4 - a.v[4] - bw; r.v[4] = t & AB_MASK28;
    return r;
}

static inline u140m mont_mul28(u140m a, u140m b) {
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t ai = (uint64_t)a.v[i];
        t0 += ai * b.v[0];
        t1 += ai * b.v[1];
        t2 += ai * b.v[2];
        t3 += ai * b.v[3];
        t4 += ai * b.v[4];
        uint64_t m = ((uint32_t)t0 * N0INV28) & AB_MASK28;
        t0 += m * P0;
        t1 += m * P1 + (t0 >> 28);
        t2 += m * P2;
        t3 += m * P3;
        t4 += m * P4;
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = 0;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & AB_MASK28; t1 += (t0 >> 28);
    r.v[1] = (uint32_t)t1 & AB_MASK28; t2 += (t1 >> 28);
    r.v[2] = (uint32_t)t2 & AB_MASK28; t3 += (t2 >> 28);
    r.v[3] = (uint32_t)t3 & AB_MASK28;
    r.v[4] = (uint32_t)(t3 >> 28);
    return r;
}

static inline u140m mont_sqr28(u140m a) {
    return mont_mul28(a, a);
}

static inline u140m mont_reduce28(u140m a) {
    uint64_t t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = a.v[4];
    for (int i = 0; i < 5; i++) {
        uint64_t m = ((uint32_t)t0 * N0INV28) & AB_MASK28;
        t0 += m * P0;
        t1 += m * P1 + (t0 >> 28);
        t2 += m * P2;
        t3 += m * P3;
        t4 += m * P4;
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = 0;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & AB_MASK28; t1 += (t0 >> 28);
    r.v[1] = (uint32_t)t1 & AB_MASK28; t2 += (t1 >> 28);
    r.v[2] = (uint32_t)t2 & AB_MASK28; t3 += (t2 >> 28);
    r.v[3] = (uint32_t)t3 & AB_MASK28;
    r.v[4] = (uint32_t)(t3 >> 28);
    return sub_if_ge_p(r);
}

static inline u140m to_mont28(tb_u160 x) {
    const u140m r2 = {{R2_0, R2_1, R2_2, R2_3, R2_4}};
    return sub_if_ge_p(mont_mul28(u160_to_u140(x), r2));
}

static inline tb_u160 from_mont28(u140m xm) {
    return u140_to_u160_packed(mont_reduce28(xm));
}

static inline void s150_update_de(
    s150 *d_out, s150 *e_out,
    const s150 *d, const s150 *e,
    int32_t u, int32_t v, int32_t q, int32_t r
) {
    int32_t d_neg = d->v[4] >> 31;
    int32_t e_neg = e->v[4] >> 31;
    int32_t md = (u & d_neg) + (v & e_neg);
    int32_t me = (q & d_neg) + (r & e_neg);

    int64_t cd = (int64_t)u * d->v[0] + (int64_t)v * e->v[0];
    int64_t ce = (int64_t)q * d->v[0] + (int64_t)r * e->v[0];
    md -= (int32_t)(((PINV30 * (uint32_t)cd) + (uint32_t)md) & AB_MASK30);
    me -= (int32_t)(((PINV30 * (uint32_t)ce) + (uint32_t)me) & AB_MASK30);
    cd = (cd + (int64_t)P30_0 * md) >> 30;
    ce = (ce + (int64_t)P30_0 * me) >> 30;

    cd += (int64_t)u * d->v[1] + (int64_t)v * e->v[1] + (int64_t)P30_1 * md;
    ce += (int64_t)q * d->v[1] + (int64_t)r * e->v[1] + (int64_t)P30_1 * me;
    d_out->v[0] = (int32_t)cd & (int32_t)AB_MASK30; cd >>= 30;
    e_out->v[0] = (int32_t)ce & (int32_t)AB_MASK30; ce >>= 30;

    cd += (int64_t)u * d->v[2] + (int64_t)v * e->v[2] + (int64_t)P30_2 * md;
    ce += (int64_t)q * d->v[2] + (int64_t)r * e->v[2] + (int64_t)P30_2 * me;
    d_out->v[1] = (int32_t)cd & (int32_t)AB_MASK30; cd >>= 30;
    e_out->v[1] = (int32_t)ce & (int32_t)AB_MASK30; ce >>= 30;

    cd += (int64_t)u * d->v[3] + (int64_t)v * e->v[3] + (int64_t)P30_3 * md;
    ce += (int64_t)q * d->v[3] + (int64_t)r * e->v[3] + (int64_t)P30_3 * me;
    d_out->v[2] = (int32_t)cd & (int32_t)AB_MASK30; cd >>= 30;
    e_out->v[2] = (int32_t)ce & (int32_t)AB_MASK30; ce >>= 30;

    cd += (int64_t)u * d->v[4] + (int64_t)v * e->v[4] + (int64_t)P30_4 * md;
    ce += (int64_t)q * d->v[4] + (int64_t)r * e->v[4] + (int64_t)P30_4 * me;
    d_out->v[3] = (int32_t)cd & (int32_t)AB_MASK30; d_out->v[4] = (int32_t)(cd >> 30);
    e_out->v[3] = (int32_t)ce & (int32_t)AB_MASK30; e_out->v[4] = (int32_t)(ce >> 30);
}

static inline void s150_update_fg(
    s150 *f_out, s150 *g_out,
    const s150 *f, const s150 *g,
    int32_t u, int32_t v, int32_t q, int32_t r
) {
    int64_t cf = ((int64_t)u * f->v[0] + (int64_t)v * g->v[0]) >> 30;
    int64_t cg = ((int64_t)q * f->v[0] + (int64_t)r * g->v[0]) >> 30;

    cf += (int64_t)u * f->v[1] + (int64_t)v * g->v[1];
    cg += (int64_t)q * f->v[1] + (int64_t)r * g->v[1];
    f_out->v[0] = (int32_t)cf & (int32_t)AB_MASK30; cf >>= 30;
    g_out->v[0] = (int32_t)cg & (int32_t)AB_MASK30; cg >>= 30;

    cf += (int64_t)u * f->v[2] + (int64_t)v * g->v[2];
    cg += (int64_t)q * f->v[2] + (int64_t)r * g->v[2];
    f_out->v[1] = (int32_t)cf & (int32_t)AB_MASK30; cf >>= 30;
    g_out->v[1] = (int32_t)cg & (int32_t)AB_MASK30; cg >>= 30;

    cf += (int64_t)u * f->v[3] + (int64_t)v * g->v[3];
    cg += (int64_t)q * f->v[3] + (int64_t)r * g->v[3];
    f_out->v[2] = (int32_t)cf & (int32_t)AB_MASK30; cf >>= 30;
    g_out->v[2] = (int32_t)cg & (int32_t)AB_MASK30; cg >>= 30;

    cf += (int64_t)u * f->v[4] + (int64_t)v * g->v[4];
    cg += (int64_t)q * f->v[4] + (int64_t)r * g->v[4];
    f_out->v[3] = (int32_t)cf & (int32_t)AB_MASK30; f_out->v[4] = (int32_t)(cf >> 30);
    g_out->v[3] = (int32_t)cg & (int32_t)AB_MASK30; g_out->v[4] = (int32_t)(cg >> 30);
}

static u140m divsteps30_eccp131(u140m a_in) {
    u140m a30 = u140_to_u150(a_in);
    const u140m p30 = {{P30_0, P30_1, P30_2, P30_3, P30_4}};

    s150 f = {{(int32_t)P30_0, (int32_t)P30_1, (int32_t)P30_2, (int32_t)P30_3, (int32_t)P30_4}};
    s150 g = {{(int32_t)a30.v[0], (int32_t)a30.v[1], (int32_t)a30.v[2],
               (int32_t)a30.v[3], (int32_t)a30.v[4]}};
    s150 d = {{0, 0, 0, 0, 0}};
    s150 e = {{1, 0, 0, 0, 0}};
    int32_t delta = 1;

    for (int round = 0; round < 13; round++) {
        uint32_t fl = (uint32_t)f.v[0];
        uint32_t gl = (uint32_t)g.v[0];
        int32_t u = 1, v = 0, q = 0, r = 1;
        int rem = 30;
        while (rem > 0) {
            if ((gl & 1u) == 0u) {
                int z = (gl == 0u) ? rem : __builtin_ctz(gl);
                if (z > rem) z = rem;
                delta += z;
                gl >>= z;
                u = (int32_t)((uint32_t)u << z);
                v = (int32_t)((uint32_t)v << z);
                rem -= z;
            } else {
                if (delta > 0) {
                    delta = -delta;
                    uint32_t tf = fl; fl = gl; gl = 0u - tf;
                    int32_t tu = u; u = q; q = -tu;
                    int32_t tv = v; v = r; r = -tv;
                }
                delta++;
                gl += fl;
                q += u;
                r += v;
                gl >>= 1;
                u = (int32_t)((uint32_t)u << 1);
                v = (int32_t)((uint32_t)v << 1);
                rem--;
            }
        }
        s150 f_n, g_n, d_n, e_n;
        s150_update_fg(&f_n, &g_n, &f, &g, u, v, q, r);
        s150_update_de(&d_n, &e_n, &d, &e, u, v, q, r);
        f = f_n; g = g_n; d = d_n; e = e_n;
    }

    if (f.v[4] < 0) {
        int64_t carry = 0;
        for (int i = 0; i < 5; i++) {
            int64_t val = -(int64_t)d.v[i] + carry;
            if (i < 4) {
                d.v[i] = (int32_t)(val & (int64_t)AB_MASK30);
                carry = val >> 30;
            } else {
                d.v[i] = (int32_t)val;
            }
        }
    }
    for (int pass = 0; pass < 2; pass++) {
        if (d.v[4] < 0) {
            int64_t carry = 0;
            for (int i = 0; i < 5; i++) {
                int64_t val = (int64_t)d.v[i] + (int64_t)p30.v[i] + carry;
                if (i < 4) {
                    d.v[i] = (int32_t)(val & (int64_t)AB_MASK30);
                    carry = val >> 30;
                } else {
                    d.v[i] = (int32_t)val;
                }
            }
        }
    }
    u140m du = {{(uint32_t)d.v[0], (uint32_t)d.v[1], (uint32_t)d.v[2],
                 (uint32_t)d.v[3], (uint32_t)d.v[4]}};
    if (u140_ge(du, p30)) du = u150_sub(du, p30);
    return u150_to_u140(du);
}

static inline u140m mont_inv28(u140m a_m) {
    const u140m r3 = {{R3_0, R3_1, R3_2, R3_3, R3_4}};
    u140m c = sub_if_ge_p(sub_if_ge_p2(a_m));
    if (u140_is_zero(c)) return c;
    return sub_if_ge_p(mont_mul28(divsteps30_eccp131(c), r3));
}

/* ---- Affine EC arithmetic in 5x28 Montgomery form ---- */

typedef struct {
    u140m x;
    u140m y;
    bool  inf;
} ec_pt28;

static ec_pt28 ec_add_m28(ec_pt28 p1, ec_pt28 p2) {
    if (p1.inf) return p2;
    if (p2.inf) return p1;
    if (u140_eq(p1.x, p2.x)) {
        if (u140_is_zero(add_mod_p_28(p1.y, p2.y))) {
            ec_pt28 o = {{{0}}, {{0}}, true};
            return o;
        }
        const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
        u140m x2 = sub_if_ge_p(mont_sqr28(p1.x));
        u140m num = add_mod_p_28(add_mod_p_28(add_mod_p_28(x2, x2), x2), a_m);
        u140m den = add_mod_p_28(p1.y, p1.y);
        u140m lam = sub_if_ge_p(mont_mul28(num, mont_inv28(den)));
        u140m x3 = sub_mod_p_28(sub_mod_p_28(sub_if_ge_p(mont_sqr28(lam)), p1.x), p1.x);
        u140m y3 = sub_mod_p_28(sub_if_ge_p(mont_mul28(lam, sub_mod_p_28(p1.x, x3))), p1.y);
        ec_pt28 r = {x3, y3, false};
        return r;
    }
    u140m lam = sub_if_ge_p(mont_mul28(sub_mod_p_28(p2.y, p1.y), mont_inv28(sub_mod_p_28(p2.x, p1.x))));
    u140m x3 = sub_mod_p_28(sub_mod_p_28(sub_if_ge_p(mont_sqr28(lam)), p1.x), p2.x);
    u140m y3 = sub_mod_p_28(sub_if_ge_p(mont_mul28(lam, sub_mod_p_28(p1.x, x3))), p1.y);
    ec_pt28 r = {x3, y3, false};
    return r;
}

static ec_pt28 ec_mul_m28(tb_u160 k, ec_pt28 base) {
    ec_pt28 acc = {{{0}}, {{0}}, true};
    ec_pt28 add = base;
    for (int bit = 0; bit < 131; bit++) {
        if ((k.v[bit >> 5] >> (bit & 31)) & 1u) {
            acc = ec_add_m28(acc, add);
        }
        add = ec_add_m28(add, add);
    }
    return acc;
}

/* ---- Deterministic 256-entry walk table keyed by Q ---- */

typedef struct {
    u140m   rx_m;
    u140m   ry_m;
    tb_u160 cj;
    tb_u160 dj;
} AbTableEntry;

static _Thread_local bool         g_cache_valid = false;
static _Thread_local tb_u160      g_cache_qx;
static _Thread_local tb_u160      g_cache_qy;
static _Thread_local AbTableEntry g_table[AB_TABLE_LEN];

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
    ec_pt28 pm = {to_mont28(C_PX), to_mont28(C_PY), false};
    ec_pt28 qm = {to_mont28(qx), to_mont28(qy), false};
    uint64_t rng = 0xecc13157a47e2026ULL;
    for (uint32_t j = 0u; j < AB_TABLE_LEN; j++) {
        for (;;) {
            uint64_t c0 = splitmix64(&rng), c1 = splitmix64(&rng);
            uint64_t d0 = splitmix64(&rng), d1 = splitmix64(&rng);
            tb_u160 cj = {{(uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32), 0u}};
            tb_u160 dj = {{(uint32_t)d0, (uint32_t)(d0 >> 32), (uint32_t)d1, (uint32_t)(d1 >> 32), 0u}};
            if (u160_is_zero(cj)) cj.v[0] = 1u;
            if (u160_is_zero(dj)) dj.v[0] = 1u;
            ec_pt28 pt = ec_add_m28(ec_mul_m28(cj, pm), ec_mul_m28(dj, qm));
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

/* ---- Walk semantics matching eccp131_cuda.cu bit-for-bit ---- */

static inline uint64_t u140_lo64(u140m x) {
    return (uint64_t)x.v[0] | ((uint64_t)x.v[1] << 28) | ((uint64_t)x.v[2] << 56);
}

static inline uint64_t snap_tag28(u140m x, uint32_t j) {
    return (u140_lo64(x) << 8) | (uint64_t)(j & AB_TABLE_MASK);
}

static inline uint32_t branch_index28(u140m x_m, uint32_t w) {
    if (w == 28u) return x_m.v[1] & AB_TABLE_MASK;
    if (w == 30u) return (x_m.v[1] >> 2) & AB_TABLE_MASK;
    if (w == 32u) return (x_m.v[1] >> 4) & AB_TABLE_MASK;
    uint64_t lo = u140_lo64(x_m);
    uint64_t hi = (uint64_t)(x_m.v[2] >> 8) | ((uint64_t)x_m.v[3] << 20) | ((uint64_t)x_m.v[4] << 48);
    uint64_t shifted = (lo >> w) | (hi << (64u - w));
    return (uint32_t)shifted & AB_TABLE_MASK;
}

static inline bool is_dp28(u140m x_m, uint32_t w) {
    uint64_t mask = (1ULL << w) - 1ULL;
    return (u140_lo64(x_m) & mask) == 0ULL;
}

static int step_one(uint32_t w, u140m *x_m, u140m *y_m, tb_u160 *a_s, tb_u160 *b_s, uint32_t *j_io) {
    uint32_t j = *j_io;
    u140m rx_m = g_table[j].rx_m;
    u140m ry_m = g_table[j].ry_m;
    if (u140_eq(rx_m, *x_m)) return -1;

    u140m dx_m = sub_p2_28(rx_m, *x_m);
    u140m inv_dx = mont_inv28(dx_m);
    u140m dy_m = sub_p2_28(ry_m, *y_m);
    u140m lam_m = mont_mul28(dy_m, inv_dx);
    u140m lam2_m = mont_sqr28(lam_m);

    u140m x3_m = sub_if_ge_p(sub_if_ge_p2(sub2_p2_28(lam2_m, *x_m, rx_m)));
    u140m t_y = mont_mul28(lam_m, sub_p2_28(*x_m, x3_m));
    u140m y3_m = sub_if_ge_p(sub_if_ge_p2(sub_p2_28(t_y, *y_m)));

    tb_u160 a_nxt = sc_add(*a_s, g_table[j].cj);
    tb_u160 b_nxt = sc_add(*b_s, g_table[j].dj);

    bool negated = (y3_m.v[0] & 1u) != 0u;
    if (negated) {
        y3_m = mod_neg28(y3_m);
        a_nxt = sc_neg(a_nxt);
        b_nxt = sc_neg(b_nxt);
    }

    uint32_t j_new = branch_index28(x3_m, w);
    if (negated && j_new == j) {
        if (u140_lt(x3_m, *x_m)) {
            *x_m = x3_m;
            *y_m = y3_m;
            *a_s = a_nxt;
            *b_s = b_nxt;
        }
        *j_io = (j + 1u) & AB_TABLE_MASK;
    } else {
        *x_m = x3_m;
        *y_m = y3_m;
        *a_s = a_nxt;
        *b_s = b_nxt;
        *j_io = j_new;
    }
    return 0;
}

static int escape_cycle(
    uint32_t w, uint32_t cycle_len,
    u140m *x_m, u140m *y_m, tb_u160 *a_s, tb_u160 *b_s,
    uint32_t *j_io, uint64_t *snap_io
) {
    u140m best_x = *x_m, best_y = *y_m;
    tb_u160 best_a = *a_s, best_b = *b_s;
    u140m cx = *x_m, cy = *y_m;
    tb_u160 ca = *a_s, cb = *b_s;
    uint32_t cj = *j_io;

    for (uint32_t k = 0u; k < cycle_len; k++) {
        if (step_one(w, &cx, &cy, &ca, &cb, &cj) != 0) return -1;
        if (u140_lt(cx, best_x)) {
            best_x = cx; best_y = cy;
            best_a = ca; best_b = cb;
        }
    }

    u140m den_m = add_mod_p_28(best_y, best_y);
    if (u140_is_zero(den_m)) return -1;
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    u140m x2_m = sub_if_ge_p(mont_sqr28(best_x));
    u140m x2_2 = add_mod_p_28(x2_m, x2_m);
    u140m x2_3 = add_mod_p_28(x2_2, x2_m);
    u140m num_m = add_mod_p_28(x2_3, a_m);
    u140m lam_m = mont_mul28(num_m, mont_inv28(den_m));
    u140m lam2_m = mont_sqr28(lam_m);

    u140m esc_x = sub_if_ge_p(sub_if_ge_p2(sub2_p2_28(lam2_m, best_x, best_x)));
    u140m t_y = mont_mul28(lam_m, sub_p2_28(best_x, esc_x));
    u140m esc_y = sub_if_ge_p(sub_if_ge_p2(sub_p2_28(t_y, best_y)));

    tb_u160 esc_a = sc_add(best_a, best_a);
    tb_u160 esc_b = sc_add(best_b, best_b);
    if (esc_y.v[0] & 1u) {
        esc_y = mod_neg28(esc_y);
        esc_a = sc_neg(esc_a);
        esc_b = sc_neg(esc_b);
    }

    uint32_t esc_j = branch_index28(esc_x, w);
    *x_m = esc_x;
    *y_m = esc_y;
    *a_s = esc_a;
    *b_s = esc_b;
    *j_io = esc_j;
    *snap_io = snap_tag28(esc_x, esc_j);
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
    out_info->table_len = AB_TABLE_LEN;
    out_info->snap_mask = AB_SNAP_MASK;
    out_info->negation_map = 1u;
    out_info->total_walks = 0u;
    strncpy(out_info->arch_tag, "warpspec-5x28-r140-seed", sizeof(out_info->arch_tag) - 1u);
    return 0;
}

int trackb_cpu_is_dp(uint32_t w, const tb_u160 *x_norm, const tb_u160 *y_norm) {
    (void)y_norm;
    if (!x_norm || w < 1u || w > 63u || !u160_lt(*x_norm, C_P)) return 0;
    return is_dp28(to_mont28(*x_norm), w) ? 1 : 0;
}

int trackb_cpu_canonicalize(
    const tb_u160 *x_norm,
    const tb_u160 *y_norm,
    tb_u160 *out_y_norm,
    int *out_negated
) {
    if (!x_norm || !y_norm || !out_y_norm || !out_negated) return -1;
    if (!u160_lt(*x_norm, C_P) || !u160_lt(*y_norm, C_P)) return -1;
    u140m ym = to_mont28(*y_norm);
    if (ym.v[0] & 1u) {
        *out_y_norm = fp_neg_norm(*y_norm);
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

    ec_pt28 pm = {to_mont28(C_PX), to_mont28(C_PY), false};
    ec_pt28 qm = {to_mont28(*q_x), to_mont28(*q_y), false};
    ec_pt28 start = ec_add_m28(ec_mul_m28(*init_a, pm), ec_mul_m28(*init_b, qm));
    if (start.inf) return -1;

    u140m x_m = start.x;
    u140m y_m = start.y;
    tb_u160 a_s = *init_a;
    tb_u160 b_s = *init_b;
    if (y_m.v[0] & 1u) {
        y_m = mod_neg28(y_m);
        a_s = sc_neg(a_s);
        b_s = sc_neg(b_s);
    }

    uint32_t j = branch_index28(x_m, w);
    uint64_t snap_x = snap_tag28(x_m, j);
    uint64_t steps_taken = 0ULL;
    int hit_dp = 0;

    for (uint64_t step = 0ULL; step < target_steps; ) {
        step++;
        if (step_one(w, &x_m, &y_m, &a_s, &b_s, &j) != 0) return -1;
        steps_taken = step;

        bool dp_now = is_dp28(x_m, w);
        uint32_t m = (uint32_t)(step & AB_SNAP_MASK);
        uint64_t stag = snap_tag28(x_m, j);
        if (m == 0u) {
            snap_x = stag;
        } else if (m <= AB_SNAP_WINDOW && stag == snap_x) {
            if (!(dp_now && (stop_on_first_dp || step == target_steps))) {
                if (escape_cycle(w, m, &x_m, &y_m, &a_s, &b_s, &j, &snap_x) != 0) return -1;
                dp_now = is_dp28(x_m, w);
            }
        }
        if (out_trace_x64 && (step - 1ULL) < (uint64_t)max_trace_steps) {
            tb_u160 xn = from_mont28(x_m);
            out_trace_x64[step - 1ULL] = u160_lo64(xn);
        }
        if (dp_now && stop_on_first_dp) {
            hit_dp = 1;
            break;
        }
    }

    *out_steps_taken = steps_taken;
    *out_hit_dp = hit_dp;
    *out_x = from_mont28(x_m);
    *out_y = from_mont28(y_m);
    *out_a = a_s;
    *out_b = b_s;
    return 0;
}
