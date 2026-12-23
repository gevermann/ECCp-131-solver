/*
 * Fast C11 CPU replayer for Certicom ECCp-131 (challenge-2009.pdf, p. 48).
 *
 * Bit-identical to eccp131_cuda.cu (5x28-bit Montgomery R = 2^140, even-y_m
 * negation map, stateless 2-cycle escape, and canonical-vertex doubling escape),
 * while also tracking (a, b) mod n for fast collision scalar recovery.
 */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define ECCP131_API __declspec(dllexport)
#else
#define ECCP131_API
#endif

#ifdef _MSC_VER
#include <intrin.h>
#pragma intrinsic(_BitScanForward)
static inline int eccp131_ctz32(uint32_t x) {
    unsigned long idx = 0;
    return _BitScanForward(&idx, (unsigned long)x) ? (int)idx : 32;
}
#else
static inline int eccp131_ctz32(uint32_t x) {
    return (x == 0u) ? 32 : __builtin_ctz(x);
}
#endif

#define ECCP131_CPU_REPLAY_ABI_VERSION 6u

static const uint32_t MASK28      = 0x0fffffffu;
static const uint32_t MASK30      = 0x3fffffffu;
static const uint32_t TABLE_MASK  = 255u;
static const uint64_t SNAP_MASK   = 1023ULL;
static const uint32_t SNAP_WINDOW = 16u;

/* Certicom ECCp-131 prime p in 5x28-bit little-endian limbs */
static const uint32_t P0  = 0x0b3abc0bu;
static const uint32_t P1  = 0x04c43186u;
static const uint32_t P2  = 0x069e3319u;
static const uint32_t P3  = 0x043f2934u;
static const uint32_t P4  = 0x00048e1du;

static const uint32_t P2_0 = 0x06757816u;
static const uint32_t P2_1 = 0x0988630du;
static const uint32_t P2_2 = 0x0d3c6632u;
static const uint32_t P2_3 = 0x087e5268u;
static const uint32_t P2_4 = 0x00091c3au;

static const uint32_t N0INV28 = 0x085b105du;
static const uint32_t PINV30  = (0u - 0x985b105du) & 0x3fffffffu;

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

/* Certicom ECCp-131 group order n in 3x64-bit little-endian limbs */
static const uint64_t N64_0 = 0x7f7ed728f6b8e6f1ULL;
static const uint64_t N64_1 = 0x8e1d43f293469e31ULL;
static const uint64_t N64_2 = 0x0000000000000004ULL;

typedef struct {
    uint32_t v[5];
} u140m;

typedef struct {
    int32_t v[5];
} s150;

typedef struct {
    uint64_t v[3];
} u192;

typedef struct {
    uint32_t rx_m[5];
    uint32_t ry_m[5];
    uint64_t cj[3];
    uint64_t dj[3];
} CpuReplayTableEntry;

/* ---- Scalar mod n helpers (3x64-bit) ---- */

static inline bool u192_ge_n(u192 a) {
    if (a.v[2] != N64_2) return a.v[2] > N64_2;
    if (a.v[1] != N64_1) return a.v[1] > N64_1;
    return a.v[0] >= N64_0;
}

static inline u192 u192_sub_n(u192 a) {
    uint64_t d0 = a.v[0] - N64_0;
    uint64_t bw0 = (a.v[0] < N64_0) ? 1ULL : 0ULL;
    uint64_t t1 = a.v[1] - bw0;
    uint64_t bw1a = (a.v[1] < bw0) ? 1ULL : 0ULL;
    uint64_t d1 = t1 - N64_1;
    uint64_t bw1 = bw1a + ((t1 < N64_1) ? 1ULL : 0ULL);
    u192 r;
    r.v[0] = d0;
    r.v[1] = d1;
    r.v[2] = a.v[2] - N64_2 - bw1;
    return r;
}

static inline u192 scalar_add_n(u192 a, u192 b) {
    uint64_t s0 = a.v[0] + b.v[0];
    uint64_t c0 = (s0 < a.v[0]) ? 1ULL : 0ULL;
    uint64_t t1 = a.v[1] + b.v[1];
    uint64_t c1a = (t1 < a.v[1]) ? 1ULL : 0ULL;
    uint64_t s1 = t1 + c0;
    uint64_t c1 = c1a + ((s1 < t1) ? 1ULL : 0ULL);
    u192 r;
    r.v[0] = s0;
    r.v[1] = s1;
    r.v[2] = a.v[2] + b.v[2] + c1;
    if (u192_ge_n(r)) r = u192_sub_n(r);
    return r;
}

static inline u192 scalar_neg_n(u192 a) {
    if ((a.v[0] | a.v[1] | a.v[2]) == 0ULL) return a;
    uint64_t d0 = N64_0 - a.v[0];
    uint64_t bw0 = (N64_0 < a.v[0]) ? 1ULL : 0ULL;
    uint64_t t1 = N64_1 - bw0;
    uint64_t bw1a = (N64_1 < bw0) ? 1ULL : 0ULL;
    uint64_t d1 = t1 - a.v[1];
    uint64_t bw1 = bw1a + ((t1 < a.v[1]) ? 1ULL : 0ULL);
    u192 r;
    r.v[0] = d0;
    r.v[1] = d1;
    r.v[2] = N64_2 - a.v[2] - bw1;
    return r;
}

/* ---- Field 5x28-bit Montgomery arithmetic (bit-identical to eccp131_cuda.cu) ---- */

static inline u140m u140_to_u150(u140m a) {
    u140m r;
    r.v[0] = (a.v[0] | (a.v[1] << 28)) & MASK30;
    r.v[1] = ((a.v[1] >> 2) | (a.v[2] << 26)) & MASK30;
    r.v[2] = ((a.v[2] >> 4) | (a.v[3] << 24)) & MASK30;
    r.v[3] = ((a.v[3] >> 6) | (a.v[4] << 22)) & MASK30;
    r.v[4] = (a.v[4] >> 8);
    return r;
}

static inline u140m u150_to_u140(u140m a) {
    u140m r;
    r.v[0] = a.v[0] & MASK28;
    r.v[1] = ((a.v[0] >> 28) | (a.v[1] << 2)) & MASK28;
    r.v[2] = ((a.v[1] >> 26) | (a.v[2] << 4)) & MASK28;
    r.v[3] = ((a.v[2] >> 24) | (a.v[3] << 6)) & MASK28;
    r.v[4] = ((a.v[3] >> 22) | (a.v[4] << 8)) & MASK28;
    return r;
}

static inline u140m u140_to_u160_packed(u140m a) {
    u140m r;
    r.v[0] = a.v[0] | (a.v[1] << 28);
    r.v[1] = (a.v[1] >> 4) | (a.v[2] << 24);
    r.v[2] = (a.v[2] >> 8) | (a.v[3] << 20);
    r.v[3] = (a.v[3] >> 12) | (a.v[4] << 16);
    r.v[4] = (a.v[4] >> 16);
    return r;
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
        r.v[i] = d & MASK30;
        bw = (d >> 31);
    }
    return r;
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
    md -= (int32_t)(((PINV30 * (uint32_t)cd) + (uint32_t)md) & MASK30);
    me -= (int32_t)(((PINV30 * (uint32_t)ce) + (uint32_t)me) & MASK30);
    cd = (cd + (int64_t)P30_0 * md) >> 30;
    ce = (ce + (int64_t)P30_0 * me) >> 30;

    cd += (int64_t)u * d->v[1] + (int64_t)v * e->v[1] + (int64_t)P30_1 * md;
    ce += (int64_t)q * d->v[1] + (int64_t)r * e->v[1] + (int64_t)P30_1 * me;
    d_out->v[0] = (int32_t)cd & (int32_t)MASK30; cd >>= 30;
    e_out->v[0] = (int32_t)ce & (int32_t)MASK30; ce >>= 30;

    cd += (int64_t)u * d->v[2] + (int64_t)v * e->v[2] + (int64_t)P30_2 * md;
    ce += (int64_t)q * d->v[2] + (int64_t)r * e->v[2] + (int64_t)P30_2 * me;
    d_out->v[1] = (int32_t)cd & (int32_t)MASK30; cd >>= 30;
    e_out->v[1] = (int32_t)ce & (int32_t)MASK30; ce >>= 30;

    cd += (int64_t)u * d->v[3] + (int64_t)v * e->v[3] + (int64_t)P30_3 * md;
    ce += (int64_t)q * d->v[3] + (int64_t)r * e->v[3] + (int64_t)P30_3 * me;
    d_out->v[2] = (int32_t)cd & (int32_t)MASK30; cd >>= 30;
    e_out->v[2] = (int32_t)ce & (int32_t)MASK30; ce >>= 30;

    cd += (int64_t)u * d->v[4] + (int64_t)v * e->v[4] + (int64_t)P30_4 * md;
    ce += (int64_t)q * d->v[4] + (int64_t)r * e->v[4] + (int64_t)P30_4 * me;
    d_out->v[3] = (int32_t)cd & (int32_t)MASK30; d_out->v[4] = (int32_t)(cd >> 30);
    e_out->v[3] = (int32_t)ce & (int32_t)MASK30; e_out->v[4] = (int32_t)(ce >> 30);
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
    f_out->v[0] = (int32_t)cf & (int32_t)MASK30; cf >>= 30;
    g_out->v[0] = (int32_t)cg & (int32_t)MASK30; cg >>= 30;

    cf += (int64_t)u * f->v[2] + (int64_t)v * g->v[2];
    cg += (int64_t)q * f->v[2] + (int64_t)r * g->v[2];
    f_out->v[1] = (int32_t)cf & (int32_t)MASK30; cf >>= 30;
    g_out->v[1] = (int32_t)cg & (int32_t)MASK30; cg >>= 30;

    cf += (int64_t)u * f->v[3] + (int64_t)v * g->v[3];
    cg += (int64_t)q * f->v[3] + (int64_t)r * g->v[3];
    f_out->v[2] = (int32_t)cf & (int32_t)MASK30; cf >>= 30;
    g_out->v[2] = (int32_t)cg & (int32_t)MASK30; cg >>= 30;

    cf += (int64_t)u * f->v[4] + (int64_t)v * g->v[4];
    cg += (int64_t)q * f->v[4] + (int64_t)r * g->v[4];
    f_out->v[3] = (int32_t)cf & (int32_t)MASK30; f_out->v[4] = (int32_t)(cf >> 30);
    g_out->v[3] = (int32_t)cg & (int32_t)MASK30; g_out->v[4] = (int32_t)(cg >> 30);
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
                int z = (gl == 0u) ? rem : eccp131_ctz32(gl);
                if (z > rem) z = rem;
                delta += z;
                gl >>= z;
                u = (int32_t)((uint32_t)u << z);
                v = (int32_t)((uint32_t)v << z);
                rem -= z;
            } else {
                if (delta > 0) {
                    delta = -delta;
                    uint32_t tf = fl; fl = gl; gl = (uint32_t)(-(int32_t)tf);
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
                d.v[i] = (int32_t)(val & (int64_t)MASK30);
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
                    d.v[i] = (int32_t)(val & (int64_t)MASK30);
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

static inline u140m sub_p2_28(u140m a, u140m b) {
    u140m r;
    int32_t c = 0, t;
    t = (int32_t)a.v[0] + (int32_t)P2_0 - (int32_t)b.v[0] + c; r.v[0] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[1] + (int32_t)P2_1 - (int32_t)b.v[1] + c; r.v[1] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[2] + (int32_t)P2_2 - (int32_t)b.v[2] + c; r.v[2] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[3] + (int32_t)P2_3 - (int32_t)b.v[3] + c; r.v[3] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[4] + (int32_t)P2_4 - (int32_t)b.v[4] + c; r.v[4] = (uint32_t)t & MASK28;
    return r;
}

static inline u140m sub2_p2_28(u140m a, u140m b, u140m c_in) {
    u140m r;
    int32_t carry = 0, t;
    t = (int32_t)a.v[0] + (int32_t)P2_0 - (int32_t)b.v[0] - (int32_t)c_in.v[0] + carry; r.v[0] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[1] + (int32_t)P2_1 - (int32_t)b.v[1] - (int32_t)c_in.v[1] + carry; r.v[1] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[2] + (int32_t)P2_2 - (int32_t)b.v[2] - (int32_t)c_in.v[2] + carry; r.v[2] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[3] + (int32_t)P2_3 - (int32_t)b.v[3] - (int32_t)c_in.v[3] + carry; r.v[3] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[4] + (int32_t)P2_4 - (int32_t)b.v[4] - (int32_t)c_in.v[4] + carry; r.v[4] = (uint32_t)t & MASK28;
    return r;
}

static inline u140m sub_if_ge_p2(u140m a) {
    uint32_t d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P2_0 - bw; d0 = t & MASK28; bw = t >> 31;
    t = a.v[1] - P2_1 - bw; d1 = t & MASK28; bw = t >> 31;
    t = a.v[2] - P2_2 - bw; d2 = t & MASK28; bw = t >> 31;
    t = a.v[3] - P2_3 - bw; d3 = t & MASK28; bw = t >> 31;
    t = a.v[4] - P2_4 - bw; d4 = t & MASK28; bw = t >> 31;
    u140m r = {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
    return r;
}

static inline u140m sub_if_ge_p(u140m a) {
    uint32_t d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P0 - bw; d0 = t & MASK28; bw = t >> 31;
    t = a.v[1] - P1 - bw; d1 = t & MASK28; bw = t >> 31;
    t = a.v[2] - P2 - bw; d2 = t & MASK28; bw = t >> 31;
    t = a.v[3] - P3 - bw; d3 = t & MASK28; bw = t >> 31;
    t = a.v[4] - P4 - bw; d4 = t & MASK28; bw = t >> 31;
    u140m r = {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
    return r;
}

static inline u140m add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u, t;
    t = a.v[0] + b.v[0] + c; r.v[0] = t & MASK28; c = t >> 28;
    t = a.v[1] + b.v[1] + c; r.v[1] = t & MASK28; c = t >> 28;
    t = a.v[2] + b.v[2] + c; r.v[2] = t & MASK28; c = t >> 28;
    t = a.v[3] + b.v[3] + c; r.v[3] = t & MASK28; c = t >> 28;
    t = a.v[4] + b.v[4] + c; r.v[4] = t & MASK28;
    return sub_if_ge_p(r);
}

static inline u140m mod_neg28(u140m a) {
    if ((a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0u) return a;
    u140m r;
    uint32_t bw = 0u, t;
    t = P0 - a.v[0] - bw; r.v[0] = t & MASK28; bw = t >> 31;
    t = P1 - a.v[1] - bw; r.v[1] = t & MASK28; bw = t >> 31;
    t = P2 - a.v[2] - bw; r.v[2] = t & MASK28; bw = t >> 31;
    t = P3 - a.v[3] - bw; r.v[3] = t & MASK28; bw = t >> 31;
    t = P4 - a.v[4] - bw; r.v[4] = t & MASK28;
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
        uint64_t m = ((uint32_t)t0 * N0INV28) & MASK28;
        t0 += m * P0;
        t1 += m * P1 + (t0 >> 28);
        t2 += m * P2;
        t3 += m * P3;
        t4 += m * P4;
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = 0;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & MASK28; t1 += (t0 >> 28);
    r.v[1] = (uint32_t)t1 & MASK28; t2 += (t1 >> 28);
    r.v[2] = (uint32_t)t2 & MASK28; t3 += (t2 >> 28);
    r.v[3] = (uint32_t)t3 & MASK28;
    r.v[4] = (uint32_t)(t3 >> 28);
    return r;
}

static inline u140m mont_sqr28(u140m a) {
    uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint64_t a0x2 = a0 << 1, a1x2 = a1 << 1, a2x2 = a2 << 1, a3x2 = a3 << 1;

    uint64_t t0 = a0 * a0;
    uint64_t t1 = a0x2 * a1;
    uint64_t t2 = a0x2 * a2 + a1 * a1;
    uint64_t t3 = a0x2 * a3 + a1x2 * a2;
    uint64_t t4 = a0x2 * a4 + a1x2 * a3 + a2 * a2;
    uint64_t t5 = a1x2 * a4 + a2x2 * a3;
    uint64_t t6 = a2x2 * a4 + a3 * a3;
    uint64_t t7 = a3x2 * a4;
    uint64_t t8 = a4 * a4;

    uint64_t m;
    m = ((uint32_t)t0 * N0INV28) & MASK28;
    t0 += m * P0; t1 += m * P1 + (t0 >> 28); t2 += m * P2; t3 += m * P3; t4 += m * P4;
    m = ((uint32_t)t1 * N0INV28) & MASK28;
    t1 += m * P0; t2 += m * P1 + (t1 >> 28); t3 += m * P2; t4 += m * P3; t5 += m * P4;
    m = ((uint32_t)t2 * N0INV28) & MASK28;
    t2 += m * P0; t3 += m * P1 + (t2 >> 28); t4 += m * P2; t5 += m * P3; t6 += m * P4;
    m = ((uint32_t)t3 * N0INV28) & MASK28;
    t3 += m * P0; t4 += m * P1 + (t3 >> 28); t5 += m * P2; t6 += m * P3; t7 += m * P4;
    m = ((uint32_t)t4 * N0INV28) & MASK28;
    t4 += m * P0; t5 += m * P1 + (t4 >> 28); t6 += m * P2; t7 += m * P3; t8 += m * P4;

    u140m r;
    r.v[0] = (uint32_t)t5 & MASK28; t6 += (t5 >> 28);
    r.v[1] = (uint32_t)t6 & MASK28; t7 += (t6 >> 28);
    r.v[2] = (uint32_t)t7 & MASK28; t8 += (t7 >> 28);
    r.v[3] = (uint32_t)t8 & MASK28;
    r.v[4] = (uint32_t)(t8 >> 28);
    return r;
}

static inline u140m mont_reduce28(u140m a) {
    uint64_t t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = a.v[4];
    for (int i = 0; i < 5; i++) {
        uint64_t m = ((uint32_t)t0 * N0INV28) & MASK28;
        t0 += m * P0;
        t1 += m * P1 + (t0 >> 28);
        t2 += m * P2;
        t3 += m * P3;
        t4 += m * P4;
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = 0;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & MASK28; t1 += (t0 >> 28);
    r.v[1] = (uint32_t)t1 & MASK28; t2 += (t1 >> 28);
    r.v[2] = (uint32_t)t2 & MASK28; t3 += (t2 >> 28);
    r.v[3] = (uint32_t)t3 & MASK28;
    r.v[4] = (uint32_t)(t3 >> 28);
    return sub_if_ge_p(r);
}

static inline u140m mont_inv28_divsteps(u140m a_m) {
    const u140m r3_m = {{R3_0, R3_1, R3_2, R3_3, R3_4}};
    u140m d = divsteps30_eccp131(sub_if_ge_p(sub_if_ge_p2(a_m)));
    return mont_mul28(d, r3_m);
}

static inline uint64_t u140_lo64(u140m x) {
    return (uint64_t)x.v[0] | ((uint64_t)x.v[1] << 28) | ((uint64_t)x.v[2] << 56);
}

static inline uint64_t snap_tag28(u140m x, uint32_t j) {
    return (u140_lo64(x) << 8) | (uint64_t)(j & TABLE_MASK);
}

static inline uint32_t branch_index28(u140m x_m, uint32_t w) {
    if (w == 28u) return x_m.v[1] & TABLE_MASK;
    if (w == 30u) return (x_m.v[1] >> 2) & TABLE_MASK;
    if (w == 32u) return (x_m.v[1] >> 4) & TABLE_MASK;
    uint64_t lo = u140_lo64(x_m);
    uint64_t hi = (uint64_t)(x_m.v[2] >> 8) | ((uint64_t)x_m.v[3] << 20) | ((uint64_t)x_m.v[4] << 48);
    uint64_t shifted = (lo >> w) | (hi << (64u - w));
    return (uint32_t)shifted & TABLE_MASK;
}

static int step_one(
    const CpuReplayTableEntry *table, uint32_t w,
    u140m *x_m, u140m *y_m, u192 *a_s, u192 *b_s, uint32_t *j_io
) {
    uint32_t j = *j_io;
    u140m rx_m, ry_m;
    memcpy(rx_m.v, table[j].rx_m, sizeof(rx_m.v));
    memcpy(ry_m.v, table[j].ry_m, sizeof(ry_m.v));
    if (u140_eq(rx_m, *x_m)) return -1;

    u140m dx_m = sub_p2_28(rx_m, *x_m);
    u140m inv_dx = mont_inv28_divsteps(dx_m);
    u140m dy_m = sub_p2_28(ry_m, *y_m);
    u140m lam_m = mont_mul28(dy_m, inv_dx);
    u140m lam2_m = mont_sqr28(lam_m);

    u140m x3_m = sub_if_ge_p(sub_if_ge_p2(sub2_p2_28(lam2_m, *x_m, rx_m)));
    u140m t_y = mont_mul28(lam_m, sub_p2_28(*x_m, x3_m));
    u140m y3_m = sub_if_ge_p(sub_if_ge_p2(sub_p2_28(t_y, *y_m)));

    u192 cj, dj;
    memcpy(cj.v, table[j].cj, sizeof(cj.v));
    memcpy(dj.v, table[j].dj, sizeof(dj.v));
    u192 a_nxt = scalar_add_n(*a_s, cj);
    u192 b_nxt = scalar_add_n(*b_s, dj);

    bool negated = (y3_m.v[0] & 1u) != 0u;
    if (negated) {
        y3_m = mod_neg28(y3_m);
        a_nxt = scalar_neg_n(a_nxt);
        b_nxt = scalar_neg_n(b_nxt);
    }

    uint32_t j_new = branch_index28(x3_m, w);
    if (negated && j_new == j) {
        if (u140_lt(x3_m, *x_m)) {
            *x_m = x3_m;
            *y_m = y3_m;
            *a_s = a_nxt;
            *b_s = b_nxt;
        }
        *j_io = (j + 1u) & TABLE_MASK;
    } else {
        *x_m = x3_m;
        *y_m = y3_m;
        *a_s = a_nxt;
        *b_s = b_nxt;
        *j_io = j_new;
    }
    return 0;
}

static int canonical_cycle_escape_cpu(
    const CpuReplayTableEntry *table, uint32_t w, uint32_t cycle_len,
    u140m *x_m, u140m *y_m, u192 *a_s, u192 *b_s, uint32_t *j_io, uint64_t *snap_io
) {
    u140m best_x = *x_m, best_y = *y_m;
    u192 best_a = *a_s, best_b = *b_s;
    u140m cur_x = *x_m, cur_y = *y_m;
    u192 cur_a = *a_s, cur_b = *b_s;
    uint32_t cur_j = *j_io;

    for (uint32_t k = 0u; k < cycle_len; k++) {
        if (step_one(table, w, &cur_x, &cur_y, &cur_a, &cur_b, &cur_j) != 0) {
            return -1;
        }
        if (u140_lt(cur_x, best_x)) {
            best_x = cur_x; best_y = cur_y;
            best_a = cur_a; best_b = cur_b;
        }
    }

    u140m den_m = add_mod_p_28(best_y, best_y);
    if ((den_m.v[0] | den_m.v[1] | den_m.v[2] | den_m.v[3] | den_m.v[4]) == 0u) {
        return -1;
    }
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    u140m x2_m = sub_if_ge_p(mont_sqr28(best_x));
    u140m x2_2 = add_mod_p_28(x2_m, x2_m);
    u140m x2_3 = add_mod_p_28(x2_2, x2_m);
    u140m num_m = add_mod_p_28(x2_3, a_m);
    u140m lam_m = mont_mul28(num_m, mont_inv28_divsteps(den_m));
    u140m lam2_m = mont_sqr28(lam_m);

    u140m esc_x = sub_if_ge_p(sub_if_ge_p2(sub2_p2_28(lam2_m, best_x, best_x)));
    u140m t_y = mont_mul28(lam_m, sub_p2_28(best_x, esc_x));
    u140m esc_y = sub_if_ge_p(sub_if_ge_p2(sub_p2_28(t_y, best_y)));

    u192 esc_a = scalar_add_n(best_a, best_a);
    u192 esc_b = scalar_add_n(best_b, best_b);
    if (esc_y.v[0] & 1u) {
        esc_y = mod_neg28(esc_y);
        esc_a = scalar_neg_n(esc_a);
        esc_b = scalar_neg_n(esc_b);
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

static inline bool u140_canonical_lt_p(const uint32_t v[5]) {
    if ((v[0] | v[1] | v[2] | v[3] | v[4]) & ~MASK28) return false;
    if (v[4] != P4) return v[4] < P4;
    if (v[3] != P3) return v[3] < P3;
    if (v[2] != P2) return v[2] < P2;
    if (v[1] != P1) return v[1] < P1;
    return v[0] < P0;
}

static inline bool u192_canonical_lt_n(const uint64_t v[3]) {
    if (v[2] != N64_2) return v[2] < N64_2;
    if (v[1] != N64_1) return v[1] < N64_1;
    return v[0] < N64_0;
}

ECCP131_API uint32_t eccp131_cpu_replay_abi_version(void) {
    return ECCP131_CPU_REPLAY_ABI_VERSION;
}

ECCP131_API uint64_t eccp131_cpu_replay_walk_config(void) {
    return ((uint64_t)(TABLE_MASK + 1u) << 32) | ((uint64_t)SNAP_MASK << 8) | (uint64_t)SNAP_WINDOW;
}

ECCP131_API int eccp131_cpu_replay_walk(
    const CpuReplayTableEntry *table,
    uint32_t w,
    uint64_t target_steps,
    const uint32_t init_x_m[5],
    const uint32_t init_y_m[5],
    const uint64_t init_a[3],
    const uint64_t init_b[3],
    uint32_t out_x_norm[5],
    uint32_t out_y_norm[5],
    uint64_t out_a[3],
    uint64_t out_b[3],
    uint32_t *out_branch_j,
    uint64_t *out_snap_x
) {
    if (!table || !init_x_m || !init_y_m || !init_a || !init_b ||
        !out_x_norm || !out_y_norm || !out_a || !out_b ||
        !out_branch_j || !out_snap_x) {
        return -1;
    }
    if (w < 1u || w > 63u) return -1;
    if (!u140_canonical_lt_p(init_x_m) || !u140_canonical_lt_p(init_y_m) ||
        !u192_canonical_lt_n(init_a) || !u192_canonical_lt_n(init_b)) {
        return -1;
    }
    for (uint32_t i = 0u; i <= TABLE_MASK; i++) {
        if (!u140_canonical_lt_p(table[i].rx_m) || !u140_canonical_lt_p(table[i].ry_m) ||
            !u192_canonical_lt_n(table[i].cj) || !u192_canonical_lt_n(table[i].dj)) {
            return -1;
        }
    }

    u140m x_m, y_m;
    u192 a_s, b_s;
    memcpy(x_m.v, init_x_m, sizeof(x_m.v));
    memcpy(y_m.v, init_y_m, sizeof(y_m.v));
    memcpy(a_s.v, init_a, sizeof(a_s.v));
    memcpy(b_s.v, init_b, sizeof(b_s.v));

    uint32_t j = branch_index28(x_m, w);
    uint64_t snap_x = snap_tag28(x_m, j);
    uint64_t dp_mask = (1ULL << w) - 1ULL;

    for (uint64_t iter = 0ULL; iter < target_steps; iter++) {
        uint64_t step = iter + 1ULL;
        if (step_one(table, w, &x_m, &y_m, &a_s, &b_s, &j) != 0) {
            return -1;
        }
        uint32_t m = (uint32_t)(step & SNAP_MASK);
        uint64_t x64 = u140_lo64(x_m);
        uint64_t stag = (x64 << 8) | (uint64_t)(j & TABLE_MASK);
        if (m == 0u) {
            snap_x = stag;
        } else if (m <= SNAP_WINDOW && stag == snap_x) {
            /* Match GPU terminal priority: if the target step is already a DP,
             * terminate on the pre-escape DP rather than escaping the cycle. */
            if (!(step == target_steps && (x64 & dp_mask) == 0ULL)) {
                if (canonical_cycle_escape_cpu(table, w, m, &x_m, &y_m, &a_s, &b_s, &j, &snap_x) != 0) {
                    return -1;
                }
            }
        }
    }

    u140m x_out = u140_to_u160_packed(mont_reduce28(x_m));
    u140m y_out = u140_to_u160_packed(mont_reduce28(y_m));
    memcpy(out_x_norm, x_out.v, sizeof(x_out.v));
    memcpy(out_y_norm, y_out.v, sizeof(y_out.v));
    memcpy(out_a, a_s.v, sizeof(a_s.v));
    memcpy(out_b, b_s.v, sizeof(b_s.v));
    *out_branch_j = j;
    *out_snap_x = snap_x;
    return 0;
}

/*
 * Incremental C11 slot stepper matching GPU kernel terminal priority (DP > cycle escape > max_len).
 * Advances (io_x_m, io_y_m, io_steps, io_snap_x, io_branch_j) by up to num_steps steps.
 * Returns:
 *   0  if slot remains active after num_steps
 *   1  if slot hit a distinguished point (EVENT_DP; out_x_norm/out_y_norm populated)
 *   2  if slot was abandoned (degeneracy or steps >= max_len)
 *  -1  on invalid arguments
 */
ECCP131_API int eccp131_cpu_step_slot(
    const CpuReplayTableEntry *table,
    uint32_t w,
    uint64_t max_len,
    uint32_t num_steps,
    uint32_t *io_x_m,
    uint32_t *io_y_m,
    uint64_t *io_steps,
    uint64_t *io_snap_x,
    uint32_t *io_branch_j,
    uint64_t *out_steps_taken,
    uint32_t *out_x_norm,
    uint32_t *out_y_norm
) {
    if (out_steps_taken) *out_steps_taken = 0ULL;
    if (!table || !io_x_m || !io_y_m || !io_steps || !io_snap_x || !io_branch_j ||
        !out_steps_taken || !out_x_norm || !out_y_norm) {
        return -1;
    }
    if (w < 1u || w > 63u || max_len == 0ULL || *io_branch_j > TABLE_MASK) return -1;
    if (!u140_canonical_lt_p(io_x_m) || !u140_canonical_lt_p(io_y_m)) return -1;
    for (uint32_t i = 0u; i <= TABLE_MASK; i++) {
        if (!u140_canonical_lt_p(table[i].rx_m) || !u140_canonical_lt_p(table[i].ry_m)) {
            return -1;
        }
    }
    if (*io_steps >= max_len) return 2;
    if (num_steps == 0u) return 0;

    u140m x_m, y_m;
    u192 a_dummy = {{0ULL, 0ULL, 0ULL}};
    u192 b_dummy = {{0ULL, 0ULL, 0ULL}};
    memcpy(x_m.v, io_x_m, sizeof(x_m.v));
    memcpy(y_m.v, io_y_m, sizeof(y_m.v));
    uint64_t steps = *io_steps;
    uint64_t snap_x = *io_snap_x;
    uint32_t j = *io_branch_j;
    uint64_t dp_mask = (1ULL << w) - 1ULL;
    uint64_t taken = 0ULL;
    int status = 0;

    for (uint32_t s = 0u; s < num_steps; s++) {
        if (step_one(table, w, &x_m, &y_m, &a_dummy, &b_dummy, &j) != 0) {
            status = 2;
            break;
        }
        steps += 1ULL;
        taken += 1ULL;
        uint32_t m = (uint32_t)(steps & SNAP_MASK);
        uint64_t x64 = u140_lo64(x_m);
        uint64_t stag = (x64 << 8) | (uint64_t)(j & TABLE_MASK);
        bool hit_dp = (x64 & dp_mask) == 0ULL;
        bool hit_cycle = false;
        if (m == 0u) {
            snap_x = stag;
        } else if (m <= SNAP_WINDOW && stag == snap_x) {
            hit_cycle = true;
        }
        if (hit_dp) {
            status = 1;
            break;
        }
        if (hit_cycle) {
            if (canonical_cycle_escape_cpu(table, w, m, &x_m, &y_m, &a_dummy, &b_dummy, &j, &snap_x) != 0) {
                status = 2;
                break;
            }
            if ((u140_lo64(x_m) & dp_mask) == 0ULL) {
                status = 1;
                break;
            }
            if (steps >= max_len) {
                status = 2;
            }
            /* Match GPU end-of-launch cycle escape boundary: pause remaining steps in this launch */
            break;
        }
        if (steps >= max_len) {
            status = 2;
            break;
        }
    }

    memcpy(io_x_m, x_m.v, sizeof(x_m.v));
    memcpy(io_y_m, y_m.v, sizeof(y_m.v));
    *io_steps = steps;
    *io_snap_x = snap_x;
    *io_branch_j = j;
    *out_steps_taken = taken;
    if (status == 1) {
        u140m x_out = u140_to_u160_packed(mont_reduce28(x_m));
        u140m y_out = u140_to_u160_packed(mont_reduce28(y_m));
        memcpy(out_x_norm, x_out.v, sizeof(x_out.v));
        memcpy(out_y_norm, y_out.v, sizeof(y_out.v));
    }
    return status;
}

/*
 * Cancelable C11 DP walk verifier / replayer for background coordinator spot-audits and
 * lock-free collision resolution.
 * - Polls *cancel_flag every 4,096 steps (returning -2 immediately on shutdown/cancel).
 * - When require_first_dp != 0, returns -3 if any earlier step 1 <= step < target_steps
 *   already satisfied the w-bit distinguished-point condition (catching multi-DP-per-seed abuse).
 * - Returns 0 on valid completion, -1 on degeneracy or invalid arguments.
 */
ECCP131_API int eccp131_cpu_audit_dp_walk(
    const CpuReplayTableEntry *table,
    uint32_t w,
    uint64_t target_steps,
    const uint32_t *init_x_m,
    const uint32_t *init_y_m,
    const uint64_t *init_a,
    const uint64_t *init_b,
    int require_first_dp,
    const volatile int *cancel_flag,
    uint32_t *out_x_norm,
    uint32_t *out_y_norm,
    uint64_t *out_a,
    uint64_t *out_b
) {
    if (!table || !init_x_m || !init_y_m || !init_a || !init_b ||
        !out_x_norm || !out_y_norm || !out_a || !out_b) {
        return -1;
    }
    if (w < 1u || w > 63u) return -1;
    if (!u140_canonical_lt_p(init_x_m) || !u140_canonical_lt_p(init_y_m) ||
        !u192_canonical_lt_n(init_a) || !u192_canonical_lt_n(init_b)) {
        return -1;
    }
    for (uint32_t i = 0u; i <= TABLE_MASK; i++) {
        if (!u140_canonical_lt_p(table[i].rx_m) || !u140_canonical_lt_p(table[i].ry_m) ||
            !u192_canonical_lt_n(table[i].cj) || !u192_canonical_lt_n(table[i].dj)) {
            return -1;
        }
    }

    u140m x_m, y_m;
    u192 a_s, b_s;
    memcpy(x_m.v, init_x_m, sizeof(x_m.v));
    memcpy(y_m.v, init_y_m, sizeof(y_m.v));
    memcpy(a_s.v, init_a, sizeof(a_s.v));
    memcpy(b_s.v, init_b, sizeof(b_s.v));

    uint32_t j = branch_index28(x_m, w);
    uint64_t snap_x = snap_tag28(x_m, j);
    uint64_t dp_mask = (1ULL << w) - 1ULL;

    for (uint64_t iter = 0ULL; iter < target_steps; iter++) {
        if (cancel_flag && ((iter & 0xfffULL) == 0ULL) && *cancel_flag != 0) {
            return -2;
        }
        uint64_t step = iter + 1ULL;
        if (step_one(table, w, &x_m, &y_m, &a_s, &b_s, &j) != 0) {
            return -1;
        }
        uint32_t m = (uint32_t)(step & SNAP_MASK);
        uint64_t x64 = u140_lo64(x_m);
        uint64_t stag = (x64 << 8) | (uint64_t)(j & TABLE_MASK);
        bool hit_dp = (x64 & dp_mask) == 0ULL;
        if (require_first_dp != 0 && step < target_steps && hit_dp) {
            return -3;
        }
        if (m == 0u) {
            snap_x = stag;
        } else if (m <= SNAP_WINDOW && stag == snap_x) {
            if (!(step == target_steps && hit_dp)) {
                if (canonical_cycle_escape_cpu(table, w, m, &x_m, &y_m, &a_s, &b_s, &j, &snap_x) != 0) {
                    return -1;
                }
                if (require_first_dp != 0 && step < target_steps && (u140_lo64(x_m) & dp_mask) == 0ULL) {
                    return -3;
                }
            }
        }
    }

    u140m x_out = u140_to_u160_packed(mont_reduce28(x_m));
    u140m y_out = u140_to_u160_packed(mont_reduce28(y_m));
    memcpy(out_x_norm, x_out.v, sizeof(x_out.v));
    memcpy(out_y_norm, y_out.v, sizeof(y_out.v));
    memcpy(out_a, a_s.v, sizeof(a_s.v));
    memcpy(out_b, b_s.v, sizeof(b_s.v));
    return 0;
}
