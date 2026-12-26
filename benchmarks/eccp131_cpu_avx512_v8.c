/*
 * EPYC Turin (Zen 5) AVX-512IFMA v8 kernel for ECCp-131 Pollard's rho.
 *
 * Builds on v7's breakthroughs (peeled Pass1 b=0 + USE_LOAD_VEC=1 + ILP2_MODE=0/2 = 8.66 B/s raw!):
 *   1. Peels b=0 out of Pass 2 as well (ZERO loop-carried branch in BOTH Pass 1 and Pass 2!)
 *   2. Tighter Pass 2 live ranges: defers load(y) until after inv_dx/inv_acc finishes (cuts ZMM spills!)
 *   3. ILP2_MODE=2 uses AVX-512 EVEX {1to8} memory broadcasts for p0/p1/p2/n0/mk inside v_mont_mul52_x2
 *      (frees 5 ZMM regs!) + lockstep 2-stream v_mont_sqr52_x2
 *   4. Tests ILP2_MODE=0, 1, 2 ALL with USE_LOAD_VEC=1 (note: v7 never tested ILP2_MODE=0 + USE_LOAD_VEC=1!)
 *
 * Build (winning EPYC 9655 Turin config, 8.968 B/s raw / 12.682 B/s plain-eq @ 96t):
 *   gcc -O3 -std=c11 -march=znver5 -fno-unroll-loops -falign-loops=64 \
 *       -DB_SUB=768 -DILP2_MODE=0 -DUSE_LOAD_VEC=1 -DTIGHT_LIVE=0 \
 *       -DUSE_SQR_X2=0 -DCOMPACT_V2=1 -pthread \
 *       -o eccp131_cpu_avx512_v8 benchmarks/eccp131_cpu_avx512_v8.c
 *
 * Run:
 *   ./eccp131_cpu_avx512_v8 <points.bin> <num_threads> <iters>
 *   where <points.bin> contains (256 + 1024) affine ECCp-131 points in standard
 *   little-endian 192-bit (x[3], y[3]) uint64_t format (61,440 bytes total):
 *   the first 256 are the r-adding walk table and the next 1024 are starting points.
 *   Runs a bit-exact 200-iteration parity self-test before timing.
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#ifndef B_SUB
#define B_SUB 1024
#endif
#ifndef COMPACT_V2
#define COMPACT_V2 1
#endif
#ifndef ILP2_MODE
#define ILP2_MODE 0
#endif
#ifndef USE_LOAD_VEC
#define USE_LOAD_VEC 1
#endif
#ifndef TIGHT_LIVE
#define TIGHT_LIVE 1
#endif
#ifndef USE_SQR_X2
#define USE_SQR_X2 1
#endif
#ifndef USE_HUGEPAGES
#define USE_HUGEPAGES 1
#endif

#define MASK52     0x000fffffffffffffULL
#define TABLE_LEN  256
#define TABLE_MASK 255u
#define DP_W       28u
#define DP_MASK    ((1ULL << DP_W) - 1ULL)
#define SNAP_MASK  1023ULL

static const uint64_t P52[3]   = {0xc43186b3abc0bULL, 0xf293469e33194ULL, 0x48e1d43ULL};
static const uint64_t P2_52[3] = {0x88630d6757816ULL, 0xe5268d3c66329ULL, 0x91c3a87ULL};
static const uint64_t N0INV52  = 0x87d72985b105dULL;
static const uint64_t MASK52_C = 0x000fffffffffffffULL;
static const uint64_t R2_52[3] = {0xd2dfba8545fb3ULL, 0x4a029b17b655cULL, 0x420303fULL};
static const uint64_t R3_52[3] = {0x475cfe37de212ULL, 0x3a693c4f41866ULL, 0x119335eULL};

typedef struct { uint64_t v[3]; } f52;
typedef struct { uint64_t lo, hi, top; } u132;
static const u132 P132 = {0xc43186b3abc0bULL | (0xf293469e33194ULL << 52),
                          (0xf293469e33194ULL >> 12) | (0x48e1d43ULL << 40),
                          0x48e1d43ULL >> 24};

static inline void u192_to_f52(const uint64_t in[3], uint64_t out[3]) {
    out[0] = in[0] & MASK52;
    out[1] = ((in[0] >> 52) | (in[1] << 12)) & MASK52;
    out[2] = ((in[1] >> 40) | (in[2] << 24)) & MASK52;
}
static inline bool f52_is_zero(f52 a) { return (a.v[0]|a.v[1]|a.v[2]) == 0ULL; }
static inline bool f52_ge_p(f52 a) {
    if (a.v[2] != P52[2]) return a.v[2] > P52[2];
    if (a.v[1] != P52[1]) return a.v[1] > P52[1];
    return a.v[0] >= P52[0];
}
static inline bool f52_lt(f52 a, f52 b) {
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[0] < b.v[0];
}
static inline f52 f52_sub_p(f52 a) {
    uint64_t d0 = a.v[0] - P52[0];
    uint64_t d1 = a.v[1] - P52[1] - ((d0 >> 63) & 1ULL);
    return (f52){{d0 & MASK52, d1 & MASK52, a.v[2] - P52[2] - ((d1 >> 63) & 1ULL)}};
}
static inline f52 f52_reduce(f52 a) { while (f52_ge_p(a)) a = f52_sub_p(a); return a; }
static inline f52 f52_sub_mod(f52 a, f52 b) {
    int64_t d0 = (int64_t)a.v[0] + (int64_t)P52[0] - (int64_t)b.v[0];
    int64_t d1 = (int64_t)a.v[1] + (int64_t)P52[1] - (int64_t)b.v[1] + (d0 >> 52);
    int64_t d2 = (int64_t)a.v[2] + (int64_t)P52[2] - (int64_t)b.v[2] + (d1 >> 52);
    f52 r = {{(uint64_t)d0 & MASK52, (uint64_t)d1 & MASK52, (uint64_t)d2}};
    if (f52_ge_p(r)) r = f52_sub_p(r);
    return r;
}
static inline f52 f52_add_mod(f52 a, f52 b) {
    uint64_t s0 = a.v[0] + b.v[0];
    uint64_t s1 = a.v[1] + b.v[1] + (s0 >> 52);
    return f52_reduce((f52){{s0 & MASK52, s1 & MASK52, a.v[2] + b.v[2] + (s1 >> 52)}});
}
static inline f52 f52_neg_mod(f52 a) {
    if (f52_is_zero(a)) return a;
    uint64_t d0 = P52[0] - a.v[0];
    uint64_t d1 = P52[1] - a.v[1] - ((d0 >> 63) & 1ULL);
    return (f52){{d0 & MASK52, d1 & MASK52, P52[2] - a.v[2] - ((d1 >> 63) & 1ULL)}};
}
static inline f52 mont_mul52_ref(f52 a, f52 b) {
    uint64_t t0=0, t1=0, t2=0, t3=0;
    for (int i=0; i<3; i++) {
        uint64_t bi = b.v[i];
        __uint128_t p0=(__uint128_t)a.v[0]*bi, p1=(__uint128_t)a.v[1]*bi, p2=(__uint128_t)a.v[2]*bi;
        t0 += (uint64_t)(p0 & MASK52);
        t1 += (uint64_t)(p0>>52) + (uint64_t)(p1 & MASK52);
        t2 += (uint64_t)(p1>>52) + (uint64_t)(p2 & MASK52);
        t3 += (uint64_t)(p2>>52);
        uint64_t m = ((t0 & MASK52) * N0INV52) & MASK52;
        __uint128_t q0=(__uint128_t)P52[0]*m, q1=(__uint128_t)P52[1]*m, q2=(__uint128_t)P52[2]*m;
        t0 += (uint64_t)(q0 & MASK52);
        t1 += (uint64_t)(q0>>52) + (uint64_t)(q1 & MASK52);
        t2 += (uint64_t)(q1>>52) + (uint64_t)(q2 & MASK52);
        t3 += (uint64_t)(q2>>52);
        t1 += (t0>>52); t0=t1; t1=t2; t2=t3; t3=0;
    }
    t1 += (t0>>52); t0 &= MASK52; t2 += (t1>>52); t1 &= MASK52;
    return f52_reduce((f52){{t0, t1, t2}});
}
static inline bool u132_ge(u132 a, u132 b) { return a.top!=b.top ? a.top>b.top : (a.hi!=b.hi ? a.hi>b.hi : a.lo>=b.lo); }
static inline u132 u132_sub(u132 a, u132 b) {
    uint64_t lo=a.lo-b.lo, c0=(a.lo<b.lo), t=a.hi-c0, c1a=(a.hi<c0), hi=t-b.hi;
    return (u132){lo, hi, a.top-b.top-(c1a+(t<b.hi))};
}
static inline u132 u132_add(u132 a, u132 b) {
    uint64_t lo=a.lo+b.lo, c0=(lo<a.lo), t=a.hi+b.hi, c1a=(t<a.hi), hi=t+c0;
    return (u132){lo, hi, a.top+b.top+(c1a+(hi<t))};
}
static inline u132 u132_shr_k(u132 a, int k) {
    return (u132){(a.lo>>k)|(a.hi<<(64-k)), (a.hi>>k)|(a.top<<(64-k)), a.top>>k};
}
static inline int u132_ctz(u132 a) {
    if (a.lo) return __builtin_ctzll(a.lo);
    if (a.hi) return 64 + __builtin_ctzll(a.hi);
    return 128 + __builtin_ctzll(a.top);
}
static inline u132 u132_div2s_modp(u132 x, int s) {
    uint64_t q = (x.lo * N0INV52) & ((1ULL << s) - 1ULL);
    __uint128_t t0 = (__uint128_t)q * P132.lo + x.lo;
    __uint128_t t1 = (__uint128_t)q * P132.hi + x.hi + (t0 >> 64);
    __uint128_t t2 = (__uint128_t)q * P132.top + x.top + (t1 >> 64);
    uint64_t r0=(uint64_t)t0, r1=(uint64_t)t1, r2=(uint64_t)t2;
    return (u132){(r0>>s)|(r1<<(64-s)), (r1>>s)|(r2<<(64-s)), r2>>s};
}
static inline f52 mont_inv52_scalar(f52 a_in) {
    a_in = f52_reduce(a_in);
    if (__builtin_expect(f52_is_zero(a_in), 0)) return (f52){{0,0,0}};
    u132 u = {a_in.v[0]|(a_in.v[1]<<52), (a_in.v[1]>>12)|(a_in.v[2]<<40), a_in.v[2]>>24};
    u132 v = P132, x1 = {1,0,0}, x2 = {0,0,0};
    while ((u.lo|u.hi|u.top) != 1ULL || u.hi || u.top) {
        if ((v.lo|v.hi|v.top) == 1ULL && !v.hi && !v.top) { x1 = x2; break; }
        while ((u.lo & 1ULL) == 0ULL) { int z=u132_ctz(u); if(z>52) z=52; u=u132_shr_k(u,z); x1=u132_div2s_modp(x1,z); }
        while ((v.lo & 1ULL) == 0ULL) { int z=u132_ctz(v); if(z>52) z=52; v=u132_shr_k(v,z); x2=u132_div2s_modp(x2,z); }
        if (u132_ge(u, v)) { u=u132_sub(u,v); x1=u132_ge(x1,x2)?u132_sub(x1,x2):u132_sub(u132_add(x1,P132),x2); }
        else               { v=u132_sub(v,u); x2=u132_ge(x2,x1)?u132_sub(x2,x1):u132_sub(u132_add(x2,P132),x1); }
        if (u.lo == 1ULL && !u.hi && !u.top) break;
    }
    f52 inv = {{x1.lo&MASK52, ((x1.lo>>52)|(x1.hi<<12))&MASK52, ((x1.hi>>40)|(x1.top<<24))&MASK52}};
    return mont_mul52_ref(inv, (f52){{R3_52[0],R3_52[1],R3_52[2]}});
}
static inline f52 to_mont52(const uint64_t std64[3]) {
    uint64_t l[3]; u192_to_f52(std64, l);
    return mont_mul52_ref((f52){{l[0],l[1],l[2]}}, (f52){{R2_52[0],R2_52[1],R2_52[2]}});
}

typedef struct { __attribute__((aligned(64))) uint64_t v[8]; } TableEntryAoS;
typedef struct { TableEntryAoS aos[TABLE_LEN]; } TableAoS;
static inline uint32_t branch_idx(f52 x) { return (uint32_t)(x.v[0] >> DP_W) & TABLE_MASK; }
static inline uint64_t snap_tag(f52 x, uint32_t j) { return (x.v[0] << 8) | (uint64_t)(j & TABLE_MASK); }
typedef struct { __m512i v0, v1, v2; } vf52;

static inline vf52 load_rx(const TableAoS *tbl, const uint8_t *jp) {
#if USE_LOAD_VEC
    __m512i r0=_mm512_load_si512(&tbl->aos[jp[0]]), r1=_mm512_load_si512(&tbl->aos[jp[1]]);
    __m512i r2=_mm512_load_si512(&tbl->aos[jp[2]]), r3=_mm512_load_si512(&tbl->aos[jp[3]]);
    __m512i r4=_mm512_load_si512(&tbl->aos[jp[4]]), r5=_mm512_load_si512(&tbl->aos[jp[5]]);
    __m512i r6=_mm512_load_si512(&tbl->aos[jp[6]]), r7=_mm512_load_si512(&tbl->aos[jp[7]]);
    __m512i t0=_mm512_unpacklo_epi64(r0,r1), t1=_mm512_unpackhi_epi64(r0,r1);
    __m512i t2=_mm512_unpacklo_epi64(r2,r3), t3=_mm512_unpackhi_epi64(r2,r3);
    __m512i t4=_mm512_unpacklo_epi64(r4,r5), t5=_mm512_unpackhi_epi64(r4,r5);
    __m512i t6=_mm512_unpacklo_epi64(r6,r7), t7=_mm512_unpackhi_epi64(r6,r7);
    __m512i q0=_mm512_shuffle_i64x2(t0,t2,0x44), q1=_mm512_shuffle_i64x2(t1,t3,0x44);
    __m512i q4=_mm512_shuffle_i64x2(t4,t6,0x44), q5=_mm512_shuffle_i64x2(t5,t7,0x44);
    return (vf52){_mm512_shuffle_i64x2(q0,q4,0x88), _mm512_shuffle_i64x2(q1,q5,0x88), _mm512_shuffle_i64x2(q0,q4,0xdd)};
#else
    const TableEntryAoS *e0=&tbl->aos[jp[0]], *e1=&tbl->aos[jp[1]], *e2=&tbl->aos[jp[2]], *e3=&tbl->aos[jp[3]];
    const TableEntryAoS *e4=&tbl->aos[jp[4]], *e5=&tbl->aos[jp[5]], *e6=&tbl->aos[jp[6]], *e7=&tbl->aos[jp[7]];
    return (vf52){
        _mm512_set_epi64(e7->v[0],e6->v[0],e5->v[0],e4->v[0],e3->v[0],e2->v[0],e1->v[0],e0->v[0]),
        _mm512_set_epi64(e7->v[1],e6->v[1],e5->v[1],e4->v[1],e3->v[1],e2->v[1],e1->v[1],e0->v[1]),
        _mm512_set_epi64(e7->v[2],e6->v[2],e5->v[2],e4->v[2],e3->v[2],e2->v[2],e1->v[2],e0->v[2])
    };
#endif
}
static inline void load_rxry(const TableAoS *tbl, const uint8_t *jp, vf52 *rx, vf52 *ry) {
#if USE_LOAD_VEC
    __m512i r0=_mm512_load_si512(&tbl->aos[jp[0]]), r1=_mm512_load_si512(&tbl->aos[jp[1]]);
    __m512i r2=_mm512_load_si512(&tbl->aos[jp[2]]), r3=_mm512_load_si512(&tbl->aos[jp[3]]);
    __m512i r4=_mm512_load_si512(&tbl->aos[jp[4]]), r5=_mm512_load_si512(&tbl->aos[jp[5]]);
    __m512i r6=_mm512_load_si512(&tbl->aos[jp[6]]), r7=_mm512_load_si512(&tbl->aos[jp[7]]);
    __m512i t0=_mm512_unpacklo_epi64(r0,r1), t1=_mm512_unpackhi_epi64(r0,r1);
    __m512i t2=_mm512_unpacklo_epi64(r2,r3), t3=_mm512_unpackhi_epi64(r2,r3);
    __m512i t4=_mm512_unpacklo_epi64(r4,r5), t5=_mm512_unpackhi_epi64(r4,r5);
    __m512i t6=_mm512_unpacklo_epi64(r6,r7), t7=_mm512_unpackhi_epi64(r6,r7);
    __m512i a0=_mm512_shuffle_i64x2(t0,t2,0x44), a1=_mm512_shuffle_i64x2(t1,t3,0x44);
    __m512i a2=_mm512_shuffle_i64x2(t0,t2,0xee), a3=_mm512_shuffle_i64x2(t1,t3,0xee);
    __m512i b0=_mm512_shuffle_i64x2(t4,t6,0x44), b1=_mm512_shuffle_i64x2(t5,t7,0x44);
    __m512i b2=_mm512_shuffle_i64x2(t4,t6,0xee), b3=_mm512_shuffle_i64x2(t5,t7,0xee);
    rx->v0=_mm512_shuffle_i64x2(a0,b0,0x88); rx->v1=_mm512_shuffle_i64x2(a1,b1,0x88); rx->v2=_mm512_shuffle_i64x2(a0,b0,0xdd);
    ry->v0=_mm512_shuffle_i64x2(a1,b1,0xdd); ry->v1=_mm512_shuffle_i64x2(a2,b2,0x88); ry->v2=_mm512_shuffle_i64x2(a3,b3,0x88);
#else
    const TableEntryAoS *e0=&tbl->aos[jp[0]], *e1=&tbl->aos[jp[1]], *e2=&tbl->aos[jp[2]], *e3=&tbl->aos[jp[3]];
    const TableEntryAoS *e4=&tbl->aos[jp[4]], *e5=&tbl->aos[jp[5]], *e6=&tbl->aos[jp[6]], *e7=&tbl->aos[jp[7]];
    *rx = (vf52){
        _mm512_set_epi64(e7->v[0],e6->v[0],e5->v[0],e4->v[0],e3->v[0],e2->v[0],e1->v[0],e0->v[0]),
        _mm512_set_epi64(e7->v[1],e6->v[1],e5->v[1],e4->v[1],e3->v[1],e2->v[1],e1->v[1],e0->v[1]),
        _mm512_set_epi64(e7->v[2],e6->v[2],e5->v[2],e4->v[2],e3->v[2],e2->v[2],e1->v[2],e0->v[2])
    };
    *ry = (vf52){
        _mm512_set_epi64(e7->v[3],e6->v[3],e5->v[3],e4->v[3],e3->v[3],e2->v[3],e1->v[3],e0->v[3]),
        _mm512_set_epi64(e7->v[4],e6->v[4],e5->v[4],e4->v[4],e3->v[4],e2->v[4],e1->v[4],e0->v[4]),
        _mm512_set_epi64(e7->v[5],e6->v[5],e5->v[5],e4->v[5],e3->v[5],e2->v[5],e1->v[5],e0->v[5])
    };
#endif
}

static inline vf52 v_mont_mul52_lazy(vf52 a, vf52 b, __m512i vp0, __m512i vp1, __m512i vp2,
                                     __m512i vn0inv, __m512i vmask, __m512i vzero) {
    __m512i t0=vzero, t1=vzero, t2=vzero, t3=vzero, bi, m;
    bi=b.v0;
    t0=_mm512_madd52lo_epu64(t0,a.v0,bi); t1=_mm512_madd52hi_epu64(t1,a.v0,bi);
    t1=_mm512_madd52lo_epu64(t1,a.v1,bi); t2=_mm512_madd52hi_epu64(t2,a.v1,bi);
    t2=_mm512_madd52lo_epu64(t2,a.v2,bi); t3=_mm512_madd52hi_epu64(t3,a.v2,bi);
    m=_mm512_madd52lo_epu64(vzero,t0,vn0inv);
    t0=_mm512_madd52lo_epu64(t0,vp0,m); t1=_mm512_madd52hi_epu64(t1,vp0,m);
    t1=_mm512_madd52lo_epu64(t1,vp1,m); t2=_mm512_madd52hi_epu64(t2,vp1,m);
    t2=_mm512_madd52lo_epu64(t2,vp2,m); t3=_mm512_madd52hi_epu64(t3,vp2,m);
    t0=_mm512_add_epi64(t1,_mm512_srli_epi64(t0,52)); t1=t2; t2=t3; t3=vzero;
    bi=b.v1;
    t0=_mm512_madd52lo_epu64(t0,a.v0,bi); t1=_mm512_madd52hi_epu64(t1,a.v0,bi);
    t1=_mm512_madd52lo_epu64(t1,a.v1,bi); t2=_mm512_madd52hi_epu64(t2,a.v1,bi);
    t2=_mm512_madd52lo_epu64(t2,a.v2,bi); t3=_mm512_madd52hi_epu64(t3,a.v2,bi);
    m=_mm512_madd52lo_epu64(vzero,t0,vn0inv);
    t0=_mm512_madd52lo_epu64(t0,vp0,m); t1=_mm512_madd52hi_epu64(t1,vp0,m);
    t1=_mm512_madd52lo_epu64(t1,vp1,m); t2=_mm512_madd52hi_epu64(t2,vp1,m);
    t2=_mm512_madd52lo_epu64(t2,vp2,m); t3=_mm512_madd52hi_epu64(t3,vp2,m);
    t0=_mm512_add_epi64(t1,_mm512_srli_epi64(t0,52)); t1=t2; t2=t3; t3=vzero;
    bi=b.v2;
    t0=_mm512_madd52lo_epu64(t0,a.v0,bi); t1=_mm512_madd52hi_epu64(t1,a.v0,bi);
    t1=_mm512_madd52lo_epu64(t1,a.v1,bi); t2=_mm512_madd52hi_epu64(t2,a.v1,bi);
    t2=_mm512_madd52lo_epu64(t2,a.v2,bi); t3=_mm512_madd52hi_epu64(t3,a.v2,bi);
    m=_mm512_madd52lo_epu64(vzero,t0,vn0inv);
    t0=_mm512_madd52lo_epu64(t0,vp0,m); t1=_mm512_madd52hi_epu64(t1,vp0,m);
    t1=_mm512_madd52lo_epu64(t1,vp1,m); t2=_mm512_madd52hi_epu64(t2,vp1,m);
    t2=_mm512_madd52lo_epu64(t2,vp2,m); t3=_mm512_madd52hi_epu64(t3,vp2,m);
    t0=_mm512_add_epi64(t1,_mm512_srli_epi64(t0,52)); t1=t2; t2=t3;
    t1=_mm512_add_epi64(t1,_mm512_srli_epi64(t0,52)); t0=_mm512_and_si512(t0,vmask);
    t2=_mm512_add_epi64(t2,_mm512_srli_epi64(t1,52)); t1=_mm512_and_si512(t1,vmask);
    return (vf52){t0,t1,t2};
}

static inline vf52 v_mont_sqr52_lazy(vf52 a, __m512i vp0, __m512i vp1, __m512i vp2,
                                     __m512i vn0inv, __m512i vmask, __m512i vzero) {
    __m512i t0=_mm512_madd52lo_epu64(vzero,a.v0,a.v0), t1=_mm512_madd52hi_epu64(vzero,a.v0,a.v0);
    __m512i p01_l=_mm512_madd52lo_epu64(vzero,a.v0,a.v1), p01_h=_mm512_madd52hi_epu64(vzero,a.v0,a.v1);
    __m512i p02_l=_mm512_madd52lo_epu64(vzero,a.v0,a.v2), p02_h=_mm512_madd52hi_epu64(vzero,a.v0,a.v2);
    __m512i p12_l=_mm512_madd52lo_epu64(vzero,a.v1,a.v2), p12_h=_mm512_madd52hi_epu64(vzero,a.v1,a.v2);
    __m512i t2=_mm512_madd52lo_epu64(_mm512_add_epi64(p01_h,p01_h),a.v1,a.v1);
    __m512i t3=_mm512_madd52hi_epu64(vzero,a.v1,a.v1);
    __m512i t4=_mm512_madd52lo_epu64(_mm512_add_epi64(p12_h,p12_h),a.v2,a.v2);
    __m512i t5=_mm512_madd52hi_epu64(vzero,a.v2,a.v2);
    t1=_mm512_add_epi64(t1,_mm512_add_epi64(p01_l,p01_l));
    t2=_mm512_add_epi64(t2,_mm512_add_epi64(p02_l,p02_l));
    t3=_mm512_add_epi64(t3,_mm512_add_epi64(p02_h,p02_h));
    t3=_mm512_add_epi64(t3,_mm512_add_epi64(p12_l,p12_l));
    __m512i m;
    m=_mm512_madd52lo_epu64(vzero,t0,vn0inv);
    t0=_mm512_madd52lo_epu64(t0,vp0,m); t1=_mm512_madd52hi_epu64(t1,vp0,m);
    t1=_mm512_madd52lo_epu64(t1,vp1,m); t2=_mm512_madd52hi_epu64(t2,vp1,m);
    t2=_mm512_madd52lo_epu64(t2,vp2,m); t3=_mm512_madd52hi_epu64(t3,vp2,m);
    t1=_mm512_add_epi64(t1,_mm512_srli_epi64(t0,52));
    m=_mm512_madd52lo_epu64(vzero,t1,vn0inv);
    t1=_mm512_madd52lo_epu64(t1,vp0,m); t2=_mm512_madd52hi_epu64(t2,vp0,m);
    t2=_mm512_madd52lo_epu64(t2,vp1,m); t3=_mm512_madd52hi_epu64(t3,vp1,m);
    t3=_mm512_madd52lo_epu64(t3,vp2,m); t4=_mm512_madd52hi_epu64(t4,vp2,m);
    t2=_mm512_add_epi64(t2,_mm512_srli_epi64(t1,52));
    m=_mm512_madd52lo_epu64(vzero,t2,vn0inv);
    t2=_mm512_madd52lo_epu64(t2,vp0,m); t3=_mm512_madd52hi_epu64(t3,vp0,m);
    t3=_mm512_madd52lo_epu64(t3,vp1,m); t4=_mm512_madd52hi_epu64(t4,vp1,m);
    t4=_mm512_madd52lo_epu64(t4,vp2,m); t5=_mm512_madd52hi_epu64(t5,vp2,m);
    t3=_mm512_add_epi64(t3,_mm512_srli_epi64(t2,52));
    t4=_mm512_add_epi64(t4,_mm512_srli_epi64(t3,52)); t3=_mm512_and_si512(t3,vmask);
    t5=_mm512_add_epi64(t5,_mm512_srli_epi64(t4,52)); t4=_mm512_and_si512(t4,vmask);
    return (vf52){t3,t4,t5};
}

static inline void v_mont_mul52_x2(vf52 a0, vf52 b0, vf52 *r0,
                                   vf52 a1, vf52 b1, vf52 *r1,
                                   __m512i vp0, __m512i vp1, __m512i vp2,
                                   __m512i vn0inv, __m512i vmask, __m512i vzero) {
#if ILP2_MODE == 2
    /* Uses EVEX {1to8} memory broadcasts for P52/N0INV52/MASK52 -> frees 5 ZMM registers! */
    __m512i u0, u1, u2, u3, w0, w1, w2, w3, ma, mb;
    __asm__(
        "vpxorq %[u0], %[u0], %[u0]\n\t" "vpxorq %[w0], %[w0], %[w0]\n\t"
        "vpxorq %[u1], %[u1], %[u1]\n\t" "vpxorq %[w1], %[w1], %[w1]\n\t"
        "vpxorq %[u2], %[u2], %[u2]\n\t" "vpxorq %[w2], %[w2], %[w2]\n\t"
        "vpxorq %[u3], %[u3], %[u3]\n\t" "vpxorq %[w3], %[w3], %[w3]\n\t"
        /* i=0 */
        "vpmadd52luq %[a00], %[b00], %[u0]\n\t"       "vpmadd52luq %[a10], %[b10], %[w0]\n\t"
        "vpmadd52huq %[a00], %[b00], %[u1]\n\t"       "vpmadd52huq %[a10], %[b10], %[w1]\n\t"
        "vpmadd52luq %[a01], %[b00], %[u1]\n\t"       "vpmadd52luq %[a11], %[b10], %[w1]\n\t"
        "vpmadd52huq %[a01], %[b00], %[u2]\n\t"       "vpmadd52huq %[a11], %[b10], %[w2]\n\t"
        "vpmadd52luq %[a02], %[b00], %[u2]\n\t"       "vpmadd52luq %[a12], %[b10], %[w2]\n\t"
        "vpmadd52huq %[a02], %[b00], %[u3]\n\t"       "vpmadd52huq %[a12], %[b10], %[w3]\n\t"
        "vpxorq %[ma], %[ma], %[ma]\n\t"              "vpxorq %[mb], %[mb], %[mb]\n\t"
        "vpmadd52luq %[n0]%{1to8%}, %[u0], %[ma]\n\t" "vpmadd52luq %[n0]%{1to8%}, %[w0], %[mb]\n\t"
        "vpmadd52luq %[p0]%{1to8%}, %[ma], %[u0]\n\t" "vpmadd52luq %[p0]%{1to8%}, %[mb], %[w0]\n\t"
        "vpmadd52huq %[p0]%{1to8%}, %[ma], %[u1]\n\t" "vpmadd52huq %[p0]%{1to8%}, %[mb], %[w1]\n\t"
        "vpmadd52luq %[p1]%{1to8%}, %[ma], %[u1]\n\t" "vpmadd52luq %[p1]%{1to8%}, %[mb], %[w1]\n\t"
        "vpmadd52huq %[p1]%{1to8%}, %[ma], %[u2]\n\t" "vpmadd52huq %[p1]%{1to8%}, %[mb], %[w2]\n\t"
        "vpmadd52luq %[p2]%{1to8%}, %[ma], %[u2]\n\t" "vpmadd52luq %[p2]%{1to8%}, %[mb], %[w2]\n\t"
        "vpmadd52huq %[p2]%{1to8%}, %[ma], %[u3]\n\t" "vpmadd52huq %[p2]%{1to8%}, %[mb], %[w3]\n\t"
        "vpsrlq $52, %[u0], %[u0]\n\t"                "vpsrlq $52, %[w0], %[w0]\n\t"
        "vpaddq %[u1], %[u0], %[u1]\n\t"              "vpaddq %[w1], %[w0], %[w1]\n\t"
        /* i=1 */
        "vpxorq %[u0], %[u0], %[u0]\n\t"              "vpxorq %[w0], %[w0], %[w0]\n\t"
        "vpmadd52luq %[a00], %[b01], %[u1]\n\t"       "vpmadd52luq %[a10], %[b11], %[w1]\n\t"
        "vpmadd52huq %[a00], %[b01], %[u2]\n\t"       "vpmadd52huq %[a10], %[b11], %[w2]\n\t"
        "vpmadd52luq %[a01], %[b01], %[u2]\n\t"       "vpmadd52luq %[a11], %[b11], %[w2]\n\t"
        "vpmadd52huq %[a01], %[b01], %[u3]\n\t"       "vpmadd52huq %[a11], %[b11], %[w3]\n\t"
        "vpmadd52luq %[a02], %[b01], %[u3]\n\t"       "vpmadd52luq %[a12], %[b11], %[w3]\n\t"
        "vpmadd52huq %[a02], %[b01], %[u0]\n\t"       "vpmadd52huq %[a12], %[b11], %[w0]\n\t"
        "vpxorq %[ma], %[ma], %[ma]\n\t"              "vpxorq %[mb], %[mb], %[mb]\n\t"
        "vpmadd52luq %[n0]%{1to8%}, %[u1], %[ma]\n\t" "vpmadd52luq %[n0]%{1to8%}, %[w1], %[mb]\n\t"
        "vpmadd52luq %[p0]%{1to8%}, %[ma], %[u1]\n\t" "vpmadd52luq %[p0]%{1to8%}, %[mb], %[w1]\n\t"
        "vpmadd52huq %[p0]%{1to8%}, %[ma], %[u2]\n\t" "vpmadd52huq %[p0]%{1to8%}, %[mb], %[w2]\n\t"
        "vpmadd52luq %[p1]%{1to8%}, %[ma], %[u2]\n\t" "vpmadd52luq %[p1]%{1to8%}, %[mb], %[w2]\n\t"
        "vpmadd52huq %[p1]%{1to8%}, %[ma], %[u3]\n\t" "vpmadd52huq %[p1]%{1to8%}, %[mb], %[w3]\n\t"
        "vpmadd52luq %[p2]%{1to8%}, %[ma], %[u3]\n\t" "vpmadd52luq %[p2]%{1to8%}, %[mb], %[w3]\n\t"
        "vpmadd52huq %[p2]%{1to8%}, %[ma], %[u0]\n\t" "vpmadd52huq %[p2]%{1to8%}, %[mb], %[w0]\n\t"
        "vpsrlq $52, %[u1], %[u1]\n\t"                "vpsrlq $52, %[w1], %[w1]\n\t"
        "vpaddq %[u2], %[u1], %[u2]\n\t"              "vpaddq %[w2], %[w1], %[w2]\n\t"
        /* i=2 */
        "vpxorq %[u1], %[u1], %[u1]\n\t"              "vpxorq %[w1], %[w1], %[w1]\n\t"
        "vpmadd52luq %[a00], %[b02], %[u2]\n\t"       "vpmadd52luq %[a10], %[b12], %[w2]\n\t"
        "vpmadd52huq %[a00], %[b02], %[u3]\n\t"       "vpmadd52huq %[a10], %[b12], %[w3]\n\t"
        "vpmadd52luq %[a01], %[b02], %[u3]\n\t"       "vpmadd52luq %[a11], %[b12], %[w3]\n\t"
        "vpmadd52huq %[a01], %[b02], %[u0]\n\t"       "vpmadd52huq %[a11], %[b12], %[w0]\n\t"
        "vpmadd52luq %[a02], %[b02], %[u0]\n\t"       "vpmadd52luq %[a12], %[b12], %[w0]\n\t"
        "vpmadd52huq %[a02], %[b02], %[u1]\n\t"       "vpmadd52huq %[a12], %[b12], %[w1]\n\t"
        "vpxorq %[ma], %[ma], %[ma]\n\t"              "vpxorq %[mb], %[mb], %[mb]\n\t"
        "vpmadd52luq %[n0]%{1to8%}, %[u2], %[ma]\n\t" "vpmadd52luq %[n0]%{1to8%}, %[w2], %[mb]\n\t"
        "vpmadd52luq %[p0]%{1to8%}, %[ma], %[u2]\n\t" "vpmadd52luq %[p0]%{1to8%}, %[mb], %[w2]\n\t"
        "vpmadd52huq %[p0]%{1to8%}, %[ma], %[u3]\n\t" "vpmadd52huq %[p0]%{1to8%}, %[mb], %[w3]\n\t"
        "vpmadd52luq %[p1]%{1to8%}, %[ma], %[u3]\n\t" "vpmadd52luq %[p1]%{1to8%}, %[mb], %[w3]\n\t"
        "vpmadd52huq %[p1]%{1to8%}, %[ma], %[u0]\n\t" "vpmadd52huq %[p1]%{1to8%}, %[mb], %[w0]\n\t"
        "vpmadd52luq %[p2]%{1to8%}, %[ma], %[u0]\n\t" "vpmadd52luq %[p2]%{1to8%}, %[mb], %[w0]\n\t"
        "vpmadd52huq %[p2]%{1to8%}, %[ma], %[u1]\n\t" "vpmadd52huq %[p2]%{1to8%}, %[mb], %[w1]\n\t"
        "vpsrlq $52, %[u2], %[u2]\n\t"                "vpsrlq $52, %[w2], %[w2]\n\t"
        "vpaddq %[u3], %[u2], %[u3]\n\t"              "vpaddq %[w3], %[w2], %[w3]\n\t"
        "vpsrlq $52, %[u3], %[ma]\n\t"                "vpsrlq $52, %[w3], %[mb]\n\t"
        "vpandq %[mk]%{1to8%}, %[u3], %[u3]\n\t"      "vpandq %[mk]%{1to8%}, %[w3], %[w3]\n\t"
        "vpaddq %[u0], %[ma], %[u0]\n\t"              "vpaddq %[w0], %[mb], %[w0]\n\t"
        "vpsrlq $52, %[u0], %[ma]\n\t"                "vpsrlq $52, %[w0], %[mb]\n\t"
        "vpandq %[mk]%{1to8%}, %[u0], %[u0]\n\t"      "vpandq %[mk]%{1to8%}, %[w0], %[w0]\n\t"
        "vpaddq %[u1], %[ma], %[u1]\n\t"              "vpaddq %[w1], %[mb], %[w1]\n\t"
        : [u0]"=&v"(u0), [u1]"=&v"(u1), [u2]"=&v"(u2), [u3]"=&v"(u3),
          [w0]"=&v"(w0), [w1]"=&v"(w1), [w2]"=&v"(w2), [w3]"=&v"(w3),
          [ma]"=&v"(ma), [mb]"=&v"(mb)
        : [a00]"v"(a0.v0), [a01]"v"(a0.v1), [a02]"v"(a0.v2),
          [b00]"v"(b0.v0), [b01]"v"(b0.v1), [b02]"v"(b0.v2),
          [a10]"v"(a1.v0), [a11]"v"(a1.v1), [a12]"v"(a1.v2),
          [b10]"v"(b1.v0), [b11]"v"(b1.v1), [b12]"v"(b1.v2),
          [p0]"m"(P52[0]), [p1]"m"(P52[1]), [p2]"m"(P52[2]),
          [n0]"m"(N0INV52), [mk]"m"(MASK52_C)
    );
    (void)vp0; (void)vp1; (void)vp2; (void)vn0inv; (void)vmask; (void)vzero;
    *r0 = (vf52){u3, u0, u1}; *r1 = (vf52){w3, w0, w1};
#elif ILP2_MODE == 1
    __m512i u0=vzero, u1=vzero, u2=vzero, u3=vzero, w0=vzero, w1=vzero, w2=vzero, w3=vzero, ma, mb;
    #define STEP2(bi0, bi1) do { \
        u0=_mm512_madd52lo_epu64(u0,a0.v0,bi0); w0=_mm512_madd52lo_epu64(w0,a1.v0,bi1); \
        u1=_mm512_madd52hi_epu64(u1,a0.v0,bi0); w1=_mm512_madd52hi_epu64(w1,a1.v0,bi1); \
        u1=_mm512_madd52lo_epu64(u1,a0.v1,bi0); w1=_mm512_madd52lo_epu64(w1,a1.v1,bi1); \
        u2=_mm512_madd52hi_epu64(u2,a0.v1,bi0); w2=_mm512_madd52hi_epu64(w2,a1.v1,bi1); \
        u2=_mm512_madd52lo_epu64(u2,a0.v2,bi0); w2=_mm512_madd52lo_epu64(w2,a1.v2,bi1); \
        u3=_mm512_madd52hi_epu64(u3,a0.v2,bi0); w3=_mm512_madd52hi_epu64(w3,a1.v2,bi1); \
        ma=_mm512_madd52lo_epu64(vzero,u0,vn0inv); mb=_mm512_madd52lo_epu64(vzero,w0,vn0inv); \
        u0=_mm512_madd52lo_epu64(u0,vp0,ma); w0=_mm512_madd52lo_epu64(w0,vp0,mb); \
        u1=_mm512_madd52hi_epu64(u1,vp0,ma); w1=_mm512_madd52hi_epu64(w1,vp0,mb); \
        u1=_mm512_madd52lo_epu64(u1,vp1,ma); w1=_mm512_madd52lo_epu64(w1,vp1,mb); \
        u2=_mm512_madd52hi_epu64(u2,vp1,ma); w2=_mm512_madd52hi_epu64(w2,vp1,mb); \
        u2=_mm512_madd52lo_epu64(u2,vp2,ma); w2=_mm512_madd52lo_epu64(w2,vp2,mb); \
        u3=_mm512_madd52hi_epu64(u3,vp2,ma); w3=_mm512_madd52hi_epu64(w3,vp2,mb); \
        u0=_mm512_add_epi64(u1,_mm512_srli_epi64(u0,52)); w0=_mm512_add_epi64(w1,_mm512_srli_epi64(w0,52)); \
        u1=u2; w1=w2; u2=u3; w2=w3; u3=vzero; w3=vzero; \
    } while(0)
    STEP2(b0.v0, b1.v0); STEP2(b0.v1, b1.v1); STEP2(b0.v2, b1.v2);
    #undef STEP2
    u1=_mm512_add_epi64(u1,_mm512_srli_epi64(u0,52)); w1=_mm512_add_epi64(w1,_mm512_srli_epi64(w0,52));
    u0=_mm512_and_si512(u0,vmask); w0=_mm512_and_si512(w0,vmask);
    u2=_mm512_add_epi64(u2,_mm512_srli_epi64(u1,52)); w2=_mm512_add_epi64(w2,_mm512_srli_epi64(w1,52));
    u1=_mm512_and_si512(u1,vmask); w1=_mm512_and_si512(w1,vmask);
    *r0=(vf52){u0,u1,u2}; *r1=(vf52){w0,w1,w2};
#else
    *r0 = v_mont_mul52_lazy(a0, b0, vp0, vp1, vp2, vn0inv, vmask, vzero);
    *r1 = v_mont_mul52_lazy(a1, b1, vp0, vp1, vp2, vn0inv, vmask, vzero);
#endif
}

static inline void v_mont_sqr52_x2(vf52 a0, vf52 *r0, vf52 a1, vf52 *r1,
                                   __m512i vp0, __m512i vp1, __m512i vp2,
                                   __m512i vn0inv, __m512i vmask, __m512i vzero) {
#if USE_SQR_X2 && ILP2_MODE == 2
    __m512i u0,u1,u2,u3,u4,u5, w0,w1,w2,w3,w4,w5, ma,mb;
    __asm__(
        "vpxorq %[u0],%[u0],%[u0]\n\t" "vpxorq %[w0],%[w0],%[w0]\n\t"
        "vpxorq %[u1],%[u1],%[u1]\n\t" "vpxorq %[w1],%[w1],%[w1]\n\t"
        "vpxorq %[u2],%[u2],%[u2]\n\t" "vpxorq %[w2],%[w2],%[w2]\n\t"
        "vpxorq %[u3],%[u3],%[u3]\n\t" "vpxorq %[w3],%[w3],%[w3]\n\t"
        "vpxorq %[u4],%[u4],%[u4]\n\t" "vpxorq %[w4],%[w4],%[w4]\n\t"
        "vpxorq %[u5],%[u5],%[u5]\n\t" "vpxorq %[w5],%[w5],%[w5]\n\t"
        "vpmadd52luq %[a00],%[a01],%[u1]\n\t" "vpmadd52luq %[a10],%[a11],%[w1]\n\t"
        "vpmadd52huq %[a00],%[a01],%[u2]\n\t" "vpmadd52huq %[a10],%[a11],%[w2]\n\t"
        "vpmadd52luq %[a00],%[a02],%[u2]\n\t" "vpmadd52luq %[a10],%[a12],%[w2]\n\t"
        "vpmadd52huq %[a00],%[a02],%[u3]\n\t" "vpmadd52huq %[a10],%[a12],%[w3]\n\t"
        "vpmadd52luq %[a01],%[a02],%[u3]\n\t" "vpmadd52luq %[a11],%[a12],%[w3]\n\t"
        "vpmadd52huq %[a01],%[a02],%[u4]\n\t" "vpmadd52huq %[a11],%[a12],%[w4]\n\t"
        "vpaddq %[u1],%[u1],%[u1]\n\t" "vpaddq %[w1],%[w1],%[w1]\n\t"
        "vpaddq %[u2],%[u2],%[u2]\n\t" "vpaddq %[w2],%[w2],%[w2]\n\t"
        "vpaddq %[u3],%[u3],%[u3]\n\t" "vpaddq %[w3],%[w3],%[w3]\n\t"
        "vpaddq %[u4],%[u4],%[u4]\n\t" "vpaddq %[w4],%[w4],%[w4]\n\t"
        "vpmadd52luq %[a00],%[a00],%[u0]\n\t" "vpmadd52luq %[a10],%[a10],%[w0]\n\t"
        "vpmadd52huq %[a00],%[a00],%[u1]\n\t" "vpmadd52huq %[a10],%[a10],%[w1]\n\t"
        "vpmadd52luq %[a01],%[a01],%[u2]\n\t" "vpmadd52luq %[a11],%[a11],%[w2]\n\t"
        "vpmadd52huq %[a01],%[a01],%[u3]\n\t" "vpmadd52huq %[a11],%[a11],%[w3]\n\t"
        "vpmadd52luq %[a02],%[a02],%[u4]\n\t" "vpmadd52luq %[a12],%[a12],%[w4]\n\t"
        "vpmadd52huq %[a02],%[a02],%[u5]\n\t" "vpmadd52huq %[a12],%[a12],%[w5]\n\t"
        "vpxorq %[ma],%[ma],%[ma]\n\t" "vpxorq %[mb],%[mb],%[mb]\n\t"
        "vpmadd52luq %[n0]%{1to8%},%[u0],%[ma]\n\t" "vpmadd52luq %[n0]%{1to8%},%[w0],%[mb]\n\t"
        "vpmadd52luq %[p0]%{1to8%},%[ma],%[u0]\n\t" "vpmadd52luq %[p0]%{1to8%},%[mb],%[w0]\n\t"
        "vpmadd52huq %[p0]%{1to8%},%[ma],%[u1]\n\t" "vpmadd52huq %[p0]%{1to8%},%[mb],%[w1]\n\t"
        "vpmadd52luq %[p1]%{1to8%},%[ma],%[u1]\n\t" "vpmadd52luq %[p1]%{1to8%},%[mb],%[w1]\n\t"
        "vpmadd52huq %[p1]%{1to8%},%[ma],%[u2]\n\t" "vpmadd52huq %[p1]%{1to8%},%[mb],%[w2]\n\t"
        "vpmadd52luq %[p2]%{1to8%},%[ma],%[u2]\n\t" "vpmadd52luq %[p2]%{1to8%},%[mb],%[w2]\n\t"
        "vpmadd52huq %[p2]%{1to8%},%[ma],%[u3]\n\t" "vpmadd52huq %[p2]%{1to8%},%[mb],%[w3]\n\t"
        "vpsrlq $52,%[u0],%[u0]\n\t" "vpsrlq $52,%[w0],%[w0]\n\t"
        "vpaddq %[u1],%[u0],%[u1]\n\t" "vpaddq %[w1],%[w0],%[w1]\n\t"
        "vpxorq %[ma],%[ma],%[ma]\n\t" "vpxorq %[mb],%[mb],%[mb]\n\t"
        "vpmadd52luq %[n0]%{1to8%},%[u1],%[ma]\n\t" "vpmadd52luq %[n0]%{1to8%},%[w1],%[mb]\n\t"
        "vpmadd52luq %[p0]%{1to8%},%[ma],%[u1]\n\t" "vpmadd52luq %[p0]%{1to8%},%[mb],%[w1]\n\t"
        "vpmadd52huq %[p0]%{1to8%},%[ma],%[u2]\n\t" "vpmadd52huq %[p0]%{1to8%},%[mb],%[w2]\n\t"
        "vpmadd52luq %[p1]%{1to8%},%[ma],%[u2]\n\t" "vpmadd52luq %[p1]%{1to8%},%[mb],%[w2]\n\t"
        "vpmadd52huq %[p1]%{1to8%},%[ma],%[u3]\n\t" "vpmadd52huq %[p1]%{1to8%},%[mb],%[w3]\n\t"
        "vpmadd52luq %[p2]%{1to8%},%[ma],%[u3]\n\t" "vpmadd52luq %[p2]%{1to8%},%[mb],%[w3]\n\t"
        "vpmadd52huq %[p2]%{1to8%},%[ma],%[u4]\n\t" "vpmadd52huq %[p2]%{1to8%},%[mb],%[w4]\n\t"
        "vpsrlq $52,%[u1],%[u1]\n\t" "vpsrlq $52,%[w1],%[w1]\n\t"
        "vpaddq %[u2],%[u1],%[u2]\n\t" "vpaddq %[w2],%[w1],%[w2]\n\t"
        "vpxorq %[ma],%[ma],%[ma]\n\t" "vpxorq %[mb],%[mb],%[mb]\n\t"
        "vpmadd52luq %[n0]%{1to8%},%[u2],%[ma]\n\t" "vpmadd52luq %[n0]%{1to8%},%[w2],%[mb]\n\t"
        "vpmadd52luq %[p0]%{1to8%},%[ma],%[u2]\n\t" "vpmadd52luq %[p0]%{1to8%},%[mb],%[w2]\n\t"
        "vpmadd52huq %[p0]%{1to8%},%[ma],%[u3]\n\t" "vpmadd52huq %[p0]%{1to8%},%[mb],%[w3]\n\t"
        "vpmadd52luq %[p1]%{1to8%},%[ma],%[u3]\n\t" "vpmadd52luq %[p1]%{1to8%},%[mb],%[w3]\n\t"
        "vpmadd52huq %[p1]%{1to8%},%[ma],%[u4]\n\t" "vpmadd52huq %[p1]%{1to8%},%[mb],%[w4]\n\t"
        "vpmadd52luq %[p2]%{1to8%},%[ma],%[u4]\n\t" "vpmadd52luq %[p2]%{1to8%},%[mb],%[w4]\n\t"
        "vpmadd52huq %[p2]%{1to8%},%[ma],%[u5]\n\t" "vpmadd52huq %[p2]%{1to8%},%[mb],%[w5]\n\t"
        "vpsrlq $52,%[u2],%[u2]\n\t" "vpsrlq $52,%[w2],%[w2]\n\t"
        "vpaddq %[u3],%[u2],%[u3]\n\t" "vpaddq %[w3],%[w2],%[w3]\n\t"
        "vpsrlq $52,%[u3],%[ma]\n\t" "vpsrlq $52,%[w3],%[mb]\n\t"
        "vpandq %[mk]%{1to8%},%[u3],%[u3]\n\t" "vpandq %[mk]%{1to8%},%[w3],%[w3]\n\t"
        "vpaddq %[u4],%[ma],%[u4]\n\t" "vpaddq %[w4],%[mb],%[w4]\n\t"
        "vpsrlq $52,%[u4],%[ma]\n\t" "vpsrlq $52,%[w4],%[mb]\n\t"
        "vpandq %[mk]%{1to8%},%[u4],%[u4]\n\t" "vpandq %[mk]%{1to8%},%[w4],%[w4]\n\t"
        "vpaddq %[u5],%[ma],%[u5]\n\t" "vpaddq %[w5],%[mb],%[w5]\n\t"
        : [u0]"=&v"(u0),[u1]"=&v"(u1),[u2]"=&v"(u2),[u3]"=&v"(u3),[u4]"=&v"(u4),[u5]"=&v"(u5),
          [w0]"=&v"(w0),[w1]"=&v"(w1),[w2]"=&v"(w2),[w3]"=&v"(w3),[w4]"=&v"(w4),[w5]"=&v"(w5),
          [ma]"=&v"(ma),[mb]"=&v"(mb)
        : [a00]"v"(a0.v0),[a01]"v"(a0.v1),[a02]"v"(a0.v2),
          [a10]"v"(a1.v0),[a11]"v"(a1.v1),[a12]"v"(a1.v2),
          [p0]"m"(P52[0]),[p1]"m"(P52[1]),[p2]"m"(P52[2]),[n0]"m"(N0INV52),[mk]"m"(MASK52_C)
    );
    (void)vp0; (void)vp1; (void)vp2; (void)vn0inv; (void)vmask; (void)vzero;
    *r0 = (vf52){u3,u4,u5}; *r1 = (vf52){w3,w4,w5};
#else
    *r0 = v_mont_sqr52_lazy(a0, vp0, vp1, vp2, vn0inv, vmask, vzero);
    *r1 = v_mont_sqr52_lazy(a1, vp0, vp1, vp2, vn0inv, vmask, vzero);
#endif
}

static inline vf52 v_sub_p_lazy(vf52 a, vf52 b, __m512i vp0, __m512i vp1, __m512i vp2, __m512i vmask) {
    __m512i d0=_mm512_sub_epi64(_mm512_add_epi64(a.v0,vp0),b.v0);
    __m512i d1=_mm512_add_epi64(_mm512_sub_epi64(_mm512_add_epi64(a.v1,vp1),b.v1),_mm512_srai_epi64(d0,52));
    __m512i d2=_mm512_add_epi64(_mm512_sub_epi64(_mm512_add_epi64(a.v2,vp2),b.v2),_mm512_srai_epi64(d1,52));
    return (vf52){_mm512_and_si512(d0,vmask),_mm512_and_si512(d1,vmask),d2};
}
static inline vf52 v_reduce_p1(vf52 a, __m512i vp0, __m512i vp1, __m512i vp2, __m512i vmask, __m512i vone) {
    __m512i d0=_mm512_sub_epi64(a.v0,vp0);
    __m512i d1=_mm512_sub_epi64(_mm512_sub_epi64(a.v1,vp1),_mm512_srli_epi64(d0,63));
    __m512i d2=_mm512_sub_epi64(_mm512_sub_epi64(a.v2,vp2),_mm512_srli_epi64(d1,63));
    __mmask8 keep=_mm512_testn_epi64_mask(_mm512_srli_epi64(d2,63),vone);
    return (vf52){_mm512_mask_mov_epi64(a.v0,keep,_mm512_and_si512(d0,vmask)),
                  _mm512_mask_mov_epi64(a.v1,keep,_mm512_and_si512(d1,vmask)),
                  _mm512_mask_mov_epi64(a.v2,keep,d2)};
}
static inline vf52 v_reduce_4p(vf52 a, __m512i vp0, __m512i vp1, __m512i vp2,
                               __m512i vp2_0, __m512i vp2_1, __m512i vp2_2, __m512i vmask, __m512i vone) {
    return v_reduce_p1(v_reduce_p1(a,vp2_0,vp2_1,vp2_2,vmask,vone),vp0,vp1,vp2,vmask,vone);
}
static inline vf52 v_sub_p3_exact_x3(vf52 lam2, vf52 x, vf52 rx,
                                     __m512i vp0, __m512i vp1, __m512i vp2,
                                     __m512i vp2_0, __m512i vp2_1, __m512i vp2_2, __m512i vmask, __m512i vone) {
    __m512i d0=_mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(lam2.v0,vp2_0),x.v0),rx.v0);
    __m512i d1=_mm512_add_epi64(_mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(lam2.v1,vp2_1),x.v1),rx.v1),_mm512_srai_epi64(d0,52));
    __m512i d2=_mm512_add_epi64(_mm512_sub_epi64(_mm512_sub_epi64(_mm512_add_epi64(lam2.v2,vp2_2),x.v2),rx.v2),_mm512_srai_epi64(d1,52));
    return v_reduce_4p((vf52){_mm512_and_si512(d0,vmask),_mm512_and_si512(d1,vmask),d2},
                       vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
}
static inline __mmask8 v_lt(vf52 a, vf52 b) {
    __mmask8 eq2=_mm512_cmpeq_epu64_mask(a.v2,b.v2), lt2=_mm512_cmplt_epu64_mask(a.v2,b.v2);
    __mmask8 eq1=_mm512_cmpeq_epu64_mask(a.v1,b.v1), lt1=_mm512_cmplt_epu64_mask(a.v1,b.v1);
    return lt2 | (eq2 & (lt1 | (eq1 & _mm512_cmplt_epu64_mask(a.v0,b.v0))));
}

typedef struct { uint8_t sqr, idx; } FermatStep;
static const FermatStep FERMAT_STEPS[24] = {
    {6,3},{7,3},{4,2},{8,7},{2,1},{5,2},{6,4},{3,2},
    {7,6},{6,7},{5,1},{4,1},{5,1},{5,2},{4,1},{4,0},
    {6,1},{5,1},{8,6},{3,1},{5,3},{4,2},{5,7},{10,4}
};

__attribute__((noinline))
void v_mont_inv52_fermat_k(const vf52 in[2], vf52 out[2],
                           __m512i vp0, __m512i vp1, __m512i vp2,
                           __m512i vp2_0, __m512i vp2_1, __m512i vp2_2,
                           __m512i vn0inv, __m512i vmask, __m512i vzero, __m512i vone) {
    vf52 odd[8][2], a2[2], acc[2];
    odd[0][0] = in[0]; odd[0][1] = in[1];
    v_mont_sqr52_x2(in[0], &a2[0], in[1], &a2[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
    for (int i=1; i<8; i++)
        v_mont_mul52_x2(odd[i-1][0],a2[0],&odd[i][0], odd[i-1][1],a2[1],&odd[i][1], vp0,vp1,vp2,vn0inv,vmask,vzero);
    acc[0] = odd[4][0]; acc[1] = odd[4][1];
    for (int st=0; st<24; st++) {
        int ns = FERMAT_STEPS[st].sqr, ix = FERMAT_STEPS[st].idx;
        for (int s=0; s<ns; s++)
            v_mont_sqr52_x2(acc[0], &acc[0], acc[1], &acc[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
        v_mont_mul52_x2(acc[0],odd[ix][0],&acc[0], acc[1],odd[ix][1],&acc[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
    }
    for (int k=0; k<2; k++) {
        vf52 res = v_reduce_4p(acc[k], vp0, vp1, vp2, vp2_0, vp2_1, vp2_2, vmask, vone);
        vf52 ar = v_reduce_4p(in[k], vp0, vp1, vp2, vp2_0, vp2_1, vp2_2, vmask, vone);
        __mmask8 nz = _mm512_cmpneq_epu64_mask(_mm512_or_si512(_mm512_or_si512(ar.v0,ar.v1),ar.v2), vzero);
        out[k] = (vf52){_mm512_maskz_mov_epi64(nz,res.v0), _mm512_maskz_mov_epi64(nz,res.v1), _mm512_maskz_mov_epi64(nz,res.v2)};
    }
}

#if COMPACT_V2
typedef uint32_t v2_t;
static inline __m512i load_v2(const v2_t *p) { return _mm512_cvtepu32_epi64(_mm256_load_si256((const __m256i *)p)); }
static inline void store_v2(v2_t *p, __m512i v) { _mm256_store_si256((__m256i *)p, _mm512_cvtepi64_epi32(v)); }
#else
typedef uint64_t v2_t;
static inline __m512i load_v2(const v2_t *p) { return _mm512_load_si512(p); }
static inline void store_v2(v2_t *p, __m512i v) { _mm512_store_si512(p, v); }
#endif

typedef struct {
    __attribute__((aligned(64))) uint64_t x0[2][8], x1[2][8], p0[2][8], p1[2][8];
    __attribute__((aligned(64))) v2_t x2[2][8], p2[2][8];
} Pass1Group;
typedef struct {
    __attribute__((aligned(64))) uint64_t y0[2][8], y1[2][8];
    __attribute__((aligned(64))) v2_t y2[2][8];
} YGroup;
typedef struct {
    Pass1Group p1[B_SUB];
    YGroup y[B_SUB];
    __attribute__((aligned(64))) uint8_t j[B_SUB][2][8];
    uint64_t dps, jnj, esc_hits;
} ThreadState;
typedef struct { __attribute__((aligned(64))) uint64_t snap[2][B_SUB][8]; } ColdSnap;

static inline void pass2_finish_b(const TableAoS *tbl, ThreadState *st, int b,
                                  vf52 inv_dx0, vf52 inv_dx1,
                                  __m512i vp0, __m512i vp1, __m512i vp2,
                                  __m512i vp2_0, __m512i vp2_1, __m512i vp2_2,
                                  __m512i vn0inv, __m512i vmask, __m512i vzero, __m512i vone,
                                  __m512i vtmask, __m512i vdpmask,
                                  uint64_t *dps, uint64_t *jnj) {
    Pass1Group *pg = &st->p1[b];
    YGroup *yg = &st->y[b];
    vf52 x[2], y[2], rx[2], ry[2], lam[2], lam2[2], x3[2], y3[2];
    load_rxry(tbl, st->j[b][0], &rx[0], &ry[0]);
    load_rxry(tbl, st->j[b][1], &rx[1], &ry[1]);
    y[0] = (vf52){_mm512_load_si512(yg->y0[0]), _mm512_load_si512(yg->y1[0]), load_v2(yg->y2[0])};
    y[1] = (vf52){_mm512_load_si512(yg->y0[1]), _mm512_load_si512(yg->y1[1]), load_v2(yg->y2[1])};
    vf52 dy0 = v_sub_p_lazy(ry[0], y[0], vp0, vp1, vp2, vmask);
    vf52 dy1 = v_sub_p_lazy(ry[1], y[1], vp0, vp1, vp2, vmask);
    v_mont_mul52_x2(dy0, inv_dx0, &lam[0], dy1, inv_dx1, &lam[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
    v_mont_sqr52_x2(lam[0], &lam2[0], lam[1], &lam2[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
    x[0] = (vf52){_mm512_load_si512(pg->x0[0]), _mm512_load_si512(pg->x1[0]), load_v2(pg->x2[0])};
    x[1] = (vf52){_mm512_load_si512(pg->x0[1]), _mm512_load_si512(pg->x1[1]), load_v2(pg->x2[1])};
    x3[0] = v_sub_p3_exact_x3(lam2[0], x[0], rx[0], vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
    x3[1] = v_sub_p3_exact_x3(lam2[1], x[1], rx[1], vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
    vf52 xd0 = v_sub_p_lazy(x[0], x3[0], vp0, vp1, vp2, vmask);
    vf52 xd1 = v_sub_p_lazy(x[1], x3[1], vp0, vp1, vp2, vmask);
    vf52 ty0, ty1;
    v_mont_mul52_x2(lam[0], xd0, &ty0, lam[1], xd1, &ty1, vp0,vp1,vp2,vn0inv,vmask,vzero);
    y3[0] = v_reduce_4p(v_sub_p_lazy(ty0,y[0],vp2_0,vp2_1,vp2_2,vmask), vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
    y3[1] = v_reduce_4p(v_sub_p_lazy(ty1,y[1],vp2_0,vp2_1,vp2_2,vmask), vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
    for (int k=0; k<2; k++) {
        __m512i vj = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)st->j[b][k]));
        __mmask8 neg = _mm512_test_epi64_mask(y3[k].v0, vone);
        __m512i ny0 = _mm512_sub_epi64(vp0, y3[k].v0);
        __m512i ny1 = _mm512_sub_epi64(_mm512_sub_epi64(vp1, y3[k].v1), _mm512_srli_epi64(ny0, 63));
        __m512i ny2 = _mm512_sub_epi64(_mm512_sub_epi64(vp2, y3[k].v2), _mm512_srli_epi64(ny1, 63));
        y3[k].v0 = _mm512_mask_mov_epi64(y3[k].v0, neg, _mm512_and_si512(ny0, vmask));
        y3[k].v1 = _mm512_mask_mov_epi64(y3[k].v1, neg, _mm512_and_si512(ny1, vmask));
        y3[k].v2 = _mm512_mask_mov_epi64(y3[k].v2, neg, ny2);
        __m512i jn = _mm512_and_si512(_mm512_srli_epi64(x3[k].v0, DP_W), vtmask);
        __mmask8 jnj_m = neg & _mm512_cmpeq_epu64_mask(jn, vj);
        vf52 ox=x3[k], oy=y3[k]; __m512i oj=jn;
        if (__builtin_expect(jnj_m != 0, 0)) {
            (*jnj) += (uint64_t)__builtin_popcount(jnj_m);
            __mmask8 keep = jnj_m & ~v_lt(x3[k], x[k]);
            ox.v0=_mm512_mask_mov_epi64(x3[k].v0,keep,x[k].v0); ox.v1=_mm512_mask_mov_epi64(x3[k].v1,keep,x[k].v1); ox.v2=_mm512_mask_mov_epi64(x3[k].v2,keep,x[k].v2);
            oy.v0=_mm512_mask_mov_epi64(y3[k].v0,keep,y[k].v0); oy.v1=_mm512_mask_mov_epi64(y3[k].v1,keep,y[k].v1); oy.v2=_mm512_mask_mov_epi64(y3[k].v2,keep,y[k].v2);
            oj=_mm512_mask_mov_epi64(jn,jnj_m,_mm512_and_si512(_mm512_add_epi64(vj,vone),vtmask));
        }
        __mmask8 dp_m = _mm512_testn_epi64_mask(ox.v0, vdpmask);
        if (__builtin_expect(dp_m != 0, 0)) (*dps) += (uint64_t)__builtin_popcount(dp_m);
        _mm512_store_si512(pg->x0[k], ox.v0); _mm512_store_si512(pg->x1[k], ox.v1); store_v2(pg->x2[k], ox.v2);
        _mm512_store_si512(yg->y0[k], oy.v0); _mm512_store_si512(yg->y1[k], oy.v1); store_v2(yg->y2[k], oy.v2);
        _mm_storel_epi64((__m128i *)st->j[b][k], _mm512_cvtepi64_epi8(oj));
    }
}

__attribute__((noinline))
static void run_steps_v8(const TableAoS *tbl, ThreadState *st, ColdSnap *csnap, uint64_t num_iters) {
    const __m512i vp0=_mm512_set1_epi64((long long)P52[0]), vp1=_mm512_set1_epi64((long long)P52[1]), vp2=_mm512_set1_epi64((long long)P52[2]);
    const __m512i vp2_0=_mm512_set1_epi64((long long)P2_52[0]), vp2_1=_mm512_set1_epi64((long long)P2_52[1]), vp2_2=_mm512_set1_epi64((long long)P2_52[2]);
    const __m512i vn0inv=_mm512_set1_epi64((long long)N0INV52), vmask=_mm512_set1_epi64((long long)MASK52);
    const __m512i vzero=_mm512_setzero_si512(), vone=_mm512_set1_epi64(1);
    const __m512i vtmask=_mm512_set1_epi64((long long)TABLE_MASK), vdpmask=_mm512_set1_epi64((long long)DP_MASK);

    uint64_t dps=st->dps, jnj=st->jnj, esc_hits=st->esc_hits;
    for (uint64_t it=0; it<num_iters; it++) {
        bool do_snap = ((it & SNAP_MASK) == 0ULL && it > 0ULL);
        vf52 acc0, acc1;

        /* Pass 1 peeled b=0 */
        {
            Pass1Group *pg = &st->p1[0];
            vf52 x0={_mm512_load_si512(pg->x0[0]),_mm512_load_si512(pg->x1[0]),load_v2(pg->x2[0])};
            vf52 x1={_mm512_load_si512(pg->x0[1]),_mm512_load_si512(pg->x1[1]),load_v2(pg->x2[1])};
            _mm512_store_si512(pg->p0[0], vone); _mm512_store_si512(pg->p1[0], vzero); store_v2(pg->p2[0], vzero);
            _mm512_store_si512(pg->p0[1], vone); _mm512_store_si512(pg->p1[1], vzero); store_v2(pg->p2[1], vzero);
            acc0 = v_sub_p_lazy(load_rx(tbl, st->j[0][0]), x0, vp0, vp1, vp2, vmask);
            acc1 = v_sub_p_lazy(load_rx(tbl, st->j[0][1]), x1, vp0, vp1, vp2, vmask);
        }
        for (int b=1; b<B_SUB; b++) {
            Pass1Group *pg = &st->p1[b];
            vf52 x0={_mm512_load_si512(pg->x0[0]),_mm512_load_si512(pg->x1[0]),load_v2(pg->x2[0])};
            vf52 x1={_mm512_load_si512(pg->x0[1]),_mm512_load_si512(pg->x1[1]),load_v2(pg->x2[1])};
            vf52 dx0 = v_sub_p_lazy(load_rx(tbl, st->j[b][0]), x0, vp0, vp1, vp2, vmask);
            vf52 dx1 = v_sub_p_lazy(load_rx(tbl, st->j[b][1]), x1, vp0, vp1, vp2, vmask);
            _mm512_store_si512(pg->p0[0], acc0.v0); _mm512_store_si512(pg->p1[0], acc0.v1); store_v2(pg->p2[0], acc0.v2);
            _mm512_store_si512(pg->p0[1], acc1.v0); _mm512_store_si512(pg->p1[1], acc1.v1); store_v2(pg->p2[1], acc1.v2);
            v_mont_mul52_x2(acc0, dx0, &acc0, acc1, dx1, &acc1, vp0, vp1, vp2, vn0inv, vmask, vzero);
        }

        vf52 inv_in[2] = {acc0, acc1}, inv_out[2];
        v_mont_inv52_fermat_k(inv_in, inv_out, vp0, vp1, vp2, vp2_0, vp2_1, vp2_2, vn0inv, vmask, vzero, vone);
        vf52 inv_acc0 = inv_out[0], inv_acc1 = inv_out[1];

        /* Pass 2: ZERO branch inside loop (b=0 peeled after loop!) */
        for (int b=B_SUB-1; b>=1; b--) {
            Pass1Group *pg = &st->p1[b];
#if TIGHT_LIVE
            /* Compute inv_dx & inv_acc FIRST without holding y/ry live across the two multiplies! */
            vf52 x0={_mm512_load_si512(pg->x0[0]),_mm512_load_si512(pg->x1[0]),load_v2(pg->x2[0])};
            vf52 x1={_mm512_load_si512(pg->x0[1]),_mm512_load_si512(pg->x1[1]),load_v2(pg->x2[1])};
            vf52 dx0=v_sub_p_lazy(load_rx(tbl, st->j[b][0]), x0, vp0, vp1, vp2, vmask);
            vf52 dx1=v_sub_p_lazy(load_rx(tbl, st->j[b][1]), x1, vp0, vp1, vp2, vmask);
            vf52 pr0={_mm512_load_si512(pg->p0[0]),_mm512_load_si512(pg->p1[0]),load_v2(pg->p2[0])};
            vf52 pr1={_mm512_load_si512(pg->p0[1]),_mm512_load_si512(pg->p1[1]),load_v2(pg->p2[1])};
            vf52 inv_dx0, inv_dx1;
            v_mont_mul52_x2(inv_acc0, pr0, &inv_dx0, inv_acc1, pr1, &inv_dx1, vp0,vp1,vp2,vn0inv,vmask,vzero);
            v_mont_mul52_x2(inv_acc0, dx0, &inv_acc0, inv_acc1, dx1, &inv_acc1, vp0,vp1,vp2,vn0inv,vmask,vzero);
            pass2_finish_b(tbl, st, b, inv_dx0, inv_dx1, vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vn0inv,vmask,vzero,vone,vtmask,vdpmask,&dps,&jnj);
#else
            YGroup *yg = &st->y[b];
            vf52 x[2], y[2], rx[2], ry[2], inv_dx[2], lam[2], lam2[2], x3[2], y3[2];
            __m512i vj[2];
            for (int k=0; k<2; k++) {
                vj[k] = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)st->j[b][k]));
                x[k] = (vf52){_mm512_load_si512(pg->x0[k]), _mm512_load_si512(pg->x1[k]), load_v2(pg->x2[k])};
                y[k] = (vf52){_mm512_load_si512(yg->y0[k]), _mm512_load_si512(yg->y1[k]), load_v2(yg->y2[k])};
                load_rxry(tbl, st->j[b][k], &rx[k], &ry[k]);
            }
            vf52 pr0={_mm512_load_si512(pg->p0[0]),_mm512_load_si512(pg->p1[0]),load_v2(pg->p2[0])};
            vf52 pr1={_mm512_load_si512(pg->p0[1]),_mm512_load_si512(pg->p1[1]),load_v2(pg->p2[1])};
            vf52 dx0=v_sub_p_lazy(rx[0],x[0],vp0,vp1,vp2,vmask), dx1=v_sub_p_lazy(rx[1],x[1],vp0,vp1,vp2,vmask);
            v_mont_mul52_x2(inv_acc0,pr0,&inv_dx[0], inv_acc1,pr1,&inv_dx[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
            v_mont_mul52_x2(inv_acc0,dx0,&inv_acc0,  inv_acc1,dx1,&inv_acc1,  vp0,vp1,vp2,vn0inv,vmask,vzero);
            vf52 dy0=v_sub_p_lazy(ry[0],y[0],vp0,vp1,vp2,vmask), dy1=v_sub_p_lazy(ry[1],y[1],vp0,vp1,vp2,vmask);
            v_mont_mul52_x2(dy0,inv_dx[0],&lam[0], dy1,inv_dx[1],&lam[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
            v_mont_sqr52_x2(lam[0],&lam2[0], lam[1],&lam2[1], vp0,vp1,vp2,vn0inv,vmask,vzero);
            x3[0]=v_sub_p3_exact_x3(lam2[0],x[0],rx[0],vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
            x3[1]=v_sub_p3_exact_x3(lam2[1],x[1],rx[1],vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
            vf52 xd0=v_sub_p_lazy(x[0],x3[0],vp0,vp1,vp2,vmask), xd1=v_sub_p_lazy(x[1],x3[1],vp0,vp1,vp2,vmask);
            vf52 ty0, ty1;
            v_mont_mul52_x2(lam[0],xd0,&ty0, lam[1],xd1,&ty1, vp0,vp1,vp2,vn0inv,vmask,vzero);
            y3[0]=v_reduce_4p(v_sub_p_lazy(ty0,y[0],vp2_0,vp2_1,vp2_2,vmask),vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
            y3[1]=v_reduce_4p(v_sub_p_lazy(ty1,y[1],vp2_0,vp2_1,vp2_2,vmask),vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vmask,vone);
            for (int k=0; k<2; k++) {
                __mmask8 neg=_mm512_test_epi64_mask(y3[k].v0,vone);
                __m512i ny0=_mm512_sub_epi64(vp0,y3[k].v0);
                __m512i ny1=_mm512_sub_epi64(_mm512_sub_epi64(vp1,y3[k].v1),_mm512_srli_epi64(ny0,63));
                __m512i ny2=_mm512_sub_epi64(_mm512_sub_epi64(vp2,y3[k].v2),_mm512_srli_epi64(ny1,63));
                y3[k].v0=_mm512_mask_mov_epi64(y3[k].v0,neg,_mm512_and_si512(ny0,vmask));
                y3[k].v1=_mm512_mask_mov_epi64(y3[k].v1,neg,_mm512_and_si512(ny1,vmask));
                y3[k].v2=_mm512_mask_mov_epi64(y3[k].v2,neg,ny2);
                __m512i jn=_mm512_and_si512(_mm512_srli_epi64(x3[k].v0,DP_W),vtmask);
                __mmask8 jnj_m=neg&_mm512_cmpeq_epu64_mask(jn,vj[k]);
                vf52 ox=x3[k], oy=y3[k]; __m512i oj=jn;
                if (__builtin_expect(jnj_m!=0,0)) {
                    jnj+=(uint64_t)__builtin_popcount(jnj_m);
                    __mmask8 keep=jnj_m&~v_lt(x3[k],x[k]);
                    ox.v0=_mm512_mask_mov_epi64(x3[k].v0,keep,x[k].v0); ox.v1=_mm512_mask_mov_epi64(x3[k].v1,keep,x[k].v1); ox.v2=_mm512_mask_mov_epi64(x3[k].v2,keep,x[k].v2);
                    oy.v0=_mm512_mask_mov_epi64(y3[k].v0,keep,y[k].v0); oy.v1=_mm512_mask_mov_epi64(y3[k].v1,keep,y[k].v1); oy.v2=_mm512_mask_mov_epi64(y3[k].v2,keep,y[k].v2);
                    oj=_mm512_mask_mov_epi64(jn,jnj_m,_mm512_and_si512(_mm512_add_epi64(vj[k],vone),vtmask));
                }
                __mmask8 dp_m=_mm512_testn_epi64_mask(ox.v0,vdpmask);
                if (__builtin_expect(dp_m!=0,0)) dps+=(uint64_t)__builtin_popcount(dp_m);
                _mm512_store_si512(pg->x0[k],ox.v0); _mm512_store_si512(pg->x1[k],ox.v1); store_v2(pg->x2[k],ox.v2);
                _mm512_store_si512(yg->y0[k],oy.v0); _mm512_store_si512(yg->y1[k],oy.v1); store_v2(yg->y2[k],oy.v2);
                _mm_storel_epi64((__m128i *)st->j[b][k],_mm512_cvtepi64_epi8(oj));
            }
#endif
        }
        /* Peeled Pass 2 b=0 */
        pass2_finish_b(tbl, st, 0, inv_acc0, inv_acc1, vp0,vp1,vp2,vp2_0,vp2_1,vp2_2,vn0inv,vmask,vzero,vone,vtmask,vdpmask,&dps,&jnj);

        if (__builtin_expect(do_snap, 0)) {
            for (int b=0; b<B_SUB; b++) for (int k=0; k<2; k++) {
                __m512i ox0=_mm512_load_si512(st->p1[b].x0[k]);
                __m512i oj=_mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)st->j[b][k]));
                __m512i cur_tag=_mm512_or_si512(_mm512_slli_epi64(ox0,8), oj);
                uint64_t *sp=csnap->snap[k][b];
                __mmask8 hit=_mm512_cmpeq_epu64_mask(cur_tag, _mm512_load_si512(sp));
                if (__builtin_expect(hit!=0,0)) esc_hits+=(uint64_t)__builtin_popcount(hit);
                _mm512_store_si512(sp, cur_tag);
            }
        }
    }
    st->dps=dps; st->jnj=jnj; st->esc_hits=esc_hits;
}

static void step_ref(const TableAoS *tbl, f52 *x, f52 *y, uint32_t *j, uint64_t *dps, uint64_t *jnj) {
    uint32_t idx = *j;
    f52 rx = {{tbl->aos[idx].v[0], tbl->aos[idx].v[1], tbl->aos[idx].v[2]}};
    f52 ry = {{tbl->aos[idx].v[3], tbl->aos[idx].v[4], tbl->aos[idx].v[5]}};
    f52 lam = mont_mul52_ref(f52_sub_mod(ry, *y), mont_inv52_scalar(f52_sub_mod(rx, *x)));
    f52 x3 = f52_sub_mod(mont_mul52_ref(lam, lam), f52_add_mod(*x, rx));
    f52 y3 = f52_sub_mod(mont_mul52_ref(lam, f52_sub_mod(*x, x3)), *y);
    bool neg = (y3.v[0] & 1ULL) != 0ULL;
    if (neg) y3 = f52_neg_mod(y3);
    uint32_t jn = branch_idx(x3);
    if (neg && jn == idx) {
        if (f52_lt(x3, *x)) { *x = x3; *y = y3; }
        *j = (idx + 1u) & TABLE_MASK; (*jnj)++;
    } else { *x = x3; *y = y3; *j = jn; }
    if ((x->v[0] & DP_MASK) == 0ULL) (*dps)++;
}

typedef struct { ThreadState *st; ColdSnap *csnap; const TableAoS *tbl; uint64_t iters; double elapsed_s; int tid, pin; pthread_barrier_t *bar; } WorkerArg;
static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec*1e-9; }
static void *worker_fn(void *argp) {
    WorkerArg *wa = (WorkerArg *)argp;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(wa->pin, &set); pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    TableAoS local_tbl; memcpy(&local_tbl, wa->tbl, sizeof(TableAoS));
    run_steps_v8(&local_tbl, wa->st, wa->csnap, 16);
    pthread_barrier_wait(wa->bar);
    double t0 = now_s();
    run_steps_v8(&local_tbl, wa->st, wa->csnap, wa->iters);
    wa->elapsed_s = now_s() - t0;
    return NULL;
}
static void *alloc_buf(size_t n) {
    size_t sz = (n + 4095u) & ~4095u; void *p = NULL;
    if (posix_memalign(&p, USE_HUGEPAGES ? (2u<<20) : 64u, sz) != 0 || !p) exit(6);
#if USE_HUGEPAGES
    madvise(p, sz, MADV_HUGEPAGE);
#endif
    memset(p, 0, sz); return p;
}
static void load_points(const char *path, TableAoS *tbl, f52 *init_x, f52 *init_y, int n_init) {
    FILE *fp = fopen(path, "rb"); if (!fp) exit(2);
    for (int i=0; i<TABLE_LEN; i++) {
        uint64_t raw[6]; if (fread(raw,sizeof(raw),1,fp)!=1) exit(2);
        f52 xm=to_mont52(&raw[0]), ym=to_mont52(&raw[3]);
        tbl->aos[i].v[0]=xm.v[0]; tbl->aos[i].v[1]=xm.v[1]; tbl->aos[i].v[2]=xm.v[2];
        tbl->aos[i].v[3]=ym.v[0]; tbl->aos[i].v[4]=ym.v[1]; tbl->aos[i].v[5]=ym.v[2];
        tbl->aos[i].v[6]=0; tbl->aos[i].v[7]=0;
    }
    for (int i=0; i<n_init; i++) {
        uint64_t raw[6]; if (fread(raw,sizeof(raw),1,fp)!=1) exit(2);
        init_x[i]=to_mont52(&raw[0]); init_y[i]=to_mont52(&raw[3]);
    }
    fclose(fp);
}
static void init_state(ThreadState *st, ColdSnap *cs, const f52 *px, const f52 *py, int np, uint64_t seed) {
    for (int b=0; b<B_SUB; b++) for (int k=0; k<2; k++) for (int l=0; l<8; l++) {
        uint64_t idx = (seed*1315423911ULL + (uint64_t)k*257ULL + (uint64_t)b*17ULL + (uint64_t)l) % (uint64_t)np;
        f52 x=px[idx], y=py[idx]; if (y.v[0]&1ULL) y=f52_neg_mod(y);
        st->p1[b].x0[k][l]=x.v[0]; st->p1[b].x1[k][l]=x.v[1]; st->p1[b].x2[k][l]=(v2_t)x.v[2];
        st->y[b].y0[k][l]=y.v[0]; st->y[b].y1[k][l]=y.v[1]; st->y[b].y2[k][l]=(v2_t)y.v[2];
        uint32_t j=branch_idx(x); st->j[b][k][l]=(uint8_t)j; cs->snap[k][b][l]=snap_tag(x,j);
    }
}
static void self_test(const TableAoS *tbl, const f52 *px, const f52 *py, int np) {
    ThreadState *st=alloc_buf(sizeof(ThreadState)), *ref=alloc_buf(sizeof(ThreadState)); ColdSnap *cs=alloc_buf(sizeof(ColdSnap));
    init_state(st, cs, px, py, np, 777); memcpy(ref, st, sizeof(ThreadState));
    run_steps_v8(tbl, st, cs, 200);
    uint64_t rd=0, rj=0;
    for (int b=0; b<B_SUB; b++) for (int k=0; k<2; k++) for (int l=0; l<8; l++) {
        f52 x={{ref->p1[b].x0[k][l],ref->p1[b].x1[k][l],(uint64_t)ref->p1[b].x2[k][l]}};
        f52 y={{ref->y[b].y0[k][l],ref->y[b].y1[k][l],(uint64_t)ref->y[b].y2[k][l]}};
        uint32_t j=(uint32_t)ref->j[b][k][l];
        for (int it=0; it<200; it++) step_ref(tbl,&x,&y,&j,&rd,&rj);
        if (x.v[0]!=st->p1[b].x0[k][l]||x.v[1]!=st->p1[b].x1[k][l]||x.v[2]!=(uint64_t)st->p1[b].x2[k][l]||
            y.v[0]!=st->y[b].y0[k][l]||y.v[1]!=st->y[b].y1[k][l]||y.v[2]!=(uint64_t)st->y[b].y2[k][l]||
            j!=(uint32_t)st->j[b][k][l]) { fprintf(stderr,"FAIL parity b=%d k=%d l=%d\n",b,k,l); exit(4); }
    }
    if (st->dps!=rd || st->jnj!=rj) { fprintf(stderr,"FAIL stats\n"); exit(5); }
    fprintf(stderr,"PASS v8 B=%d ilp2=%d vec=%d tight=%d sqrx2=%d cv2=%d st=%.1fKB\n",
            B_SUB,ILP2_MODE,USE_LOAD_VEC,TIGHT_LIVE,USE_SQR_X2,COMPACT_V2,(double)sizeof(ThreadState)/1024.0);
    free(st); free(ref); free(cs);
}
int main(int argc, char **argv) {
    if (argc < 4) return 1;
    int nt = atoi(argv[2]); uint64_t iters = strtoull(argv[3], NULL, 10);
    TableAoS *tbl = alloc_buf(sizeof(TableAoS)); f52 *px=malloc(1024*sizeof(f52)), *py=malloc(1024*sizeof(f52));
    load_points(argv[1], tbl, px, py, 1024); self_test(tbl, px, py, 1024);
    WorkerArg *wa=calloc((size_t)nt,sizeof(WorkerArg)); pthread_t *thrs=calloc((size_t)nt,sizeof(pthread_t));
    pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, (unsigned)nt);
    for (int t=0; t<nt; t++) {
        wa[t].st=alloc_buf(sizeof(ThreadState)); wa[t].csnap=alloc_buf(sizeof(ColdSnap));
        init_state(wa[t].st, wa[t].csnap, px, py, 1024, (uint64_t)t*10007ULL+12345ULL);
        wa[t].tbl=tbl; wa[t].iters=iters; wa[t].tid=t; wa[t].pin=t; wa[t].bar=&bar;
    }
    for (int t=0; t<nt; t++) pthread_create(&thrs[t], NULL, worker_fn, &wa[t]);
    double max_s=0, min_s=1e9, sum_s=0;
    for (int t=0; t<nt; t++) {
        pthread_join(thrs[t], NULL);
        if (wa[t].elapsed_s > max_s) max_s = wa[t].elapsed_s;
        if (wa[t].elapsed_s < min_s) min_s = wa[t].elapsed_s;
        sum_s += wa[t].elapsed_s;
    }
    double total = (double)nt * 2.0 * (double)B_SUB * 8.0 * (double)iters;
    printf("{\"nt\": %d, \"b\": %d, \"ilp2\": %d, \"vec\": %d, \"tight\": %d, \"sqrx2\": %d, \"cv2\": %d, "
           "\"st_kb\": %.1f, \"min_s\": %.4f, \"avg_s\": %.4f, \"max_s\": %.4f, "
           "\"raw_bps\": %.1f, \"plain_eq_bps\": %.1f}\n",
           nt, B_SUB, ILP2_MODE, USE_LOAD_VEC, TIGHT_LIVE, USE_SQR_X2, COMPACT_V2,
           (double)sizeof(ThreadState)/1024.0, min_s, sum_s/nt, max_s,
           total/max_s, (total/max_s)*1.4142135623730951);
    for (int t=0; t<nt; t++) { free(wa[t].st); free(wa[t].csnap); }
    pthread_barrier_destroy(&bar); free(wa); free(thrs); free(px); free(py); free(tbl);
    return 0;
}
