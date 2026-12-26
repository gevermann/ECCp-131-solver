/*
 * Ultra-optimized NVIDIA CUDA GPU solver for Certicom ECCp-131 (challenge-2009.pdf, p. 48).
 *
 * Prime field:
 *   p = 0x04_8E1D43F2_93469E33_194C4318_6B3ABC0B  (131 bits, R = 2^140 in 5x28-bit)
 *
 * Architecture (ABI v11; phase-locked split Fast/Snap WarpSpec + compact 1-loop predicated PTX
 * Pornin 2020 binary XGCD + single-copy unrolled ping-pong hot loop + borrow-free P2_R redundant
 * subtractions + L1::no_allocate + L2::evict_last streaming loads & stores + unpacked 5-reg
 * FastPrefHiRegs + PTX sub.cc/subc.cc reductions — ~34.45 B raw / ~48.72 B equiv @ 600 W, B=12,
 * CUDA 13.3 on RTX 5090):
 *   1. PTX mad.wide.u32 + funnelshift shr28_u32 + add.cc/addc 5x28-bit Montgomery arithmetic
 *      (R = 2^140, literal immediates for p/2p/3p, unmasked row-0 m0 reduction, decoupled CIOS
 *      accumulators, borrow-free P2_R redundant sub_red_28/sub_p_28_red, fused mont_sqr_sub2_p3_28
 *      + mont_mul_sub_p_28 via excess-borrow decomposition into free high columns, branchless
 *      mod_neg28_nz, compile-time W_MODE in {28, 30, 32} specialization, ZERO mont_reduce in hot loop).
 *   2. Branchless Pornin 2020 5x30-bit binary XGCD modular inversion (mont_inv28_divsteps_ee)
 *      with funnel-shift top-bit extraction (extract_pornin62), fully unrolled 30-step
 *      branchless predicated PTX 64-bit inner step (setp.lt.and.u64 / selp.u64 / @p_odd sub.u64,
 *      packed 2x32-bit transition matrix), interleaved dual (u, v) update (pornin_update_uv_pair),
 *      u = R^2 mod p initialization (zero trailing Montgomery multiply), warp-synchronous exact
 *      60-bit tail + xa==0 early exit (~7 rounds = 210 steps avg), and register-unrolled 5-way
 *      inverter tree (0 spills).
 *   3. Double-Buffered Warp-Specialized Producer-Consumer Kernel (15+1 M=3, 16 warps/CTA):
 *        - 15 walker warps + 1 dedicated inverter warp balanced across all 4 SM subcores
 *          (SC0..SC2 = 4 walkers each, SC3 = 3 walkers + 1 inverter).
 *        - Ping-Pong Fused Single-Pass (dir = step & 1) with single-copy compile-time unrolling
 *          of the pure-fast hot k-loop, direct SMEM prefix pointer stepping, LSU scoreboard
 *          decoupling, and hoisted L2::evict_last cache-hint policy on BOTH ld.global.L1::no_allocate
 *          streaming loads AND st.global.L1::no_allocate streaming stores.
 *        - 3-warp symmetric parallel pre-merge via non-aligned named barrier.sync with pair
 *          products cached in registers (pp0, pp1) and 10-slot vectorized uint4 sh_comm.
 *        - Unpacked 40 B/walk state (uint4 x_lo + uint4 y_lo + uint2 xy4 embedding 8-bit
 *          branch_j and 1-bit active flag -> 0 branch/active buffers).
 *        - 256-entry pre-added walk table in SMEM (10 KB; rx+p and excess-borrow ry+2p in WarpSpec
 *          for borrow-free sub_red_28, rx+p and ry+p in general fallback) + 5 vectorized uint4
 *          SMEM prefix slots/bank (WS_SH_PREF = 5, 97.5 KB <= 99 KB SMEM), eliminating 100%
 *          of global prefix L2 traffic at B = 12 (39.2 MB L2-resident working set on RTX 5090).
 *   4. General fallback kernel for arbitrary small/custom grids or GPUs with < 99 KB SMEM,
 *      sharing the exact same device state layout and 100% bit-identical walk semantics.
 *   5. On-GPU canonical-vertex doubling escape kernels (eccp131_escape_cycles_kernel and
 *      phase-locked eccp131_escape_cycles_catchup_kernel) for short cycles (zero host stalls,
 *      preserving walk coalescence across walk ages).
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#ifdef _WIN32
#define ECCP131_API __declspec(dllexport)
#else
#define ECCP131_API
#endif

#if defined(__CUDA_ARCH__) || defined(__GNUC__) || defined(__clang__)
#define ECCP131_EXPECT(expr, val) __builtin_expect((expr), (val))
#else
#define ECCP131_EXPECT(expr, val) (expr)
#endif

#define ECCP131_CUDA_ABI_VERSION 11u

static constexpr uint32_t EVENT_DP          = 2u;
static constexpr uint32_t EVENT_ABANDONED   = 3u;
static constexpr uint32_t MASK28            = 0x0fffffffu;
static constexpr uint32_t MASK30            = 0x3fffffffu;
static constexpr uint32_t TABLE_LEN         = 256u;
static constexpr uint32_t TABLE_MASK        = 255u;
static constexpr uint64_t SNAP_MASK         = 4095ULL;
static constexpr uint32_t SNAP_WINDOW       = 16u;
static constexpr size_t   PATCH_CHUNK_MAX   = 65536u;
static constexpr uint32_t WALK_BLOCK_SIZE   = 128u;
static constexpr size_t   SHMEM_GEN_CAP     = 30720u;

/* WarpSpec 15+1 M=3 geometry constants */
static constexpr uint32_t WS_W_WALK         = 15u;
static constexpr uint32_t WS_W_INV          = 1u;
static constexpr uint32_t WS_CTA_THREADS    = (WS_W_WALK + WS_W_INV) * 32u; /* 512 */
static constexpr uint32_t WS_WALKER_THREADS = WS_W_WALK * 32u;              /* 480 */
static constexpr uint32_t WS_SH_PREF        = 5u;

/* Certicom ECCp-131 prime p in 5x28-bit little-endian limbs (R = 2^140) */
static constexpr uint32_t P0  = 0x0b3abc0bu;
static constexpr uint32_t P1  = 0x04c43186u;
static constexpr uint32_t P2  = 0x069e3319u;
static constexpr uint32_t P3  = 0x043f2934u;
static constexpr uint32_t P4  = 0x00048e1du;

/* 2*p in 5x28-bit little-endian limbs */
static constexpr uint32_t P2_0 = 0x06757816u;
static constexpr uint32_t P2_1 = 0x0988630du;
static constexpr uint32_t P2_2 = 0x0d3c6632u;
static constexpr uint32_t P2_3 = 0x087e5268u;
static constexpr uint32_t P2_4 = 0x00091c3au;

/* 3*p in 5x28-bit little-endian limbs (for mont_sqr_sub2_p3_28(lam, x1, rx+p) == lam^2*R^{-1}+2p-x1-rx) */
static constexpr uint32_t P3_0 = 0x01b03421u;
static constexpr uint32_t P3_1 = 0x0e4c9494u;
static constexpr uint32_t P3_2 = 0x03da994bu;
static constexpr uint32_t P3_3 = 0x0cbd7b9du;
static constexpr uint32_t P3_4 = 0x000daa57u;

/* Montgomery constants for R = 2^140 mod p */
static constexpr uint32_t N0INV28 = 0x085b105du;
static constexpr uint32_t N0INV32 = 0x985b105du;
static constexpr uint32_t PINV30  = (0u - N0INV32) & MASK30;

static constexpr uint32_t ONE0 = 0x00bda55fu;
static constexpr uint32_t ONE1 = 0x030613f7u;
static constexpr uint32_t ONE2 = 0x02728e29u;
static constexpr uint32_t ONE3 = 0x06324cf0u;
static constexpr uint32_t ONE4 = 0x0000ef3au;

/* R^2 mod p = (2^140)^2 mod p in 5x30-bit little-endian limbs (for Pornin u = R^2 init) */
static constexpr int32_t R2_30_0 = 0x289f60e3;
static constexpr int32_t R2_30_1 = 0x3b1b057a;
static constexpr int32_t R2_30_2 = 0x0b84fd30;
static constexpr int32_t R2_30_3 = 0x39084f6e;
static constexpr int32_t R2_30_4 = 0x0000034b;

/* Certicom ECCp-131 curve parameters a, b in Montgomery form ((a, b) * 2^140 mod p) */
static constexpr uint32_t A_M0 = 0x099c805fu;
static constexpr uint32_t A_M1 = 0x0e2a2234u;
static constexpr uint32_t A_M2 = 0x01010b35u;
static constexpr uint32_t A_M3 = 0x0a92e521u;
static constexpr uint32_t A_M4 = 0x00026dc2u;

static constexpr uint32_t B_M0 = 0x040d5d13u;
static constexpr uint32_t B_M1 = 0x09ba4a39u;
static constexpr uint32_t B_M2 = 0x0954e793u;
static constexpr uint32_t B_M3 = 0x0359389fu;
static constexpr uint32_t B_M4 = 0x0000fdc7u;

/* p in 5x30-bit little-endian limbs for Pornin 2020 binary XGCD */
static constexpr uint32_t P30_0 = (P0 | (P1 << 28)) & MASK30;
static constexpr uint32_t P30_1 = ((P1 >> 2) | (P2 << 26)) & MASK30;
static constexpr uint32_t P30_2 = ((P2 >> 4) | (P3 << 24)) & MASK30;
static constexpr uint32_t P30_3 = ((P3 >> 6) | (P4 << 22)) & MASK30;
static constexpr uint32_t P30_4 = (P4 >> 8);
/* Compile-time top 32 bits of 131-bit p (P30_4 = 0x48e => clz = 21, sh = 9) + bottom 30 bits */
static constexpr uint32_t P30_TOP32 = (P30_4 << 21) | (P30_3 >> 9);
static constexpr uint64_t P30_X62   = ((uint64_t)P30_TOP32 << 30) | (uint64_t)P30_0;
static_assert(P30_TOP32 == 0x91c3a87eu, "P30_TOP32 must match top 32 bits of 131-bit p");

typedef struct {
    uint32_t v[5];
} u140m;

/* Public C ABI table entry passed by host (canonical Montgomery rx_m, ry_m in [0, p)) */
typedef struct {
    u140m rx_m;
    u140m ry_m;
} TableEntry131;

/* Internal device table with pre-added rx_p = rx_m + p and ry_p = ry_m + p */
typedef struct {
    uint4 rxp_lo[TABLE_LEN];
    uint4 ryp_lo[TABLE_LEN];
    uint2 rxy_hi[TABLE_LEN];
} DeviceTable131;

typedef struct {
    uint32_t w;
    uint32_t _pad0;
    uint64_t dp_mask;
    uint64_t max_len;
    uint32_t num_threads;
    uint32_t batch_per_thread;
    uint32_t num_steps;
    uint32_t max_events;
} EccP131Params;

typedef struct {
    uint32_t walk_idx;
    uint32_t kind;
    uint64_t t;
    uint64_t steps;
    uint32_t cycle_len;
    uint32_t _pad;
    u140m x;  /* 5x32-bit packed canonical x_norm */
    u140m y;  /* 5x32-bit packed canonical y_norm */
} EccP131Event;

typedef struct {
    unsigned long long ev_count;
    unsigned long long steps_total;
    unsigned long long cycle_count;
    unsigned long long escaped_count;
    uint32_t overflow;
    uint32_t _pad;
} RunCounters;

typedef struct {
    uint32_t walk_idx;
    uint32_t cycle_len;
} CycleItem131;

typedef struct {
    uint32_t idx;
    uint8_t active;
    uint8_t branch_j;
    uint16_t _pad;
    uint64_t snap_x;
    uint64_t t;
    uint64_t steps;
    u140m x_m;
    u140m y_m;
} SlotPatch131;

typedef struct {
    uint32_t idx;
    uint32_t _pad;
    uint64_t t;
    uint64_t a_lo;
    uint64_t a_hi;
    uint64_t b_lo;
    uint64_t b_hi;
} SlotInitReq131;

static_assert(sizeof(SlotInitReq131) <= sizeof(SlotPatch131),
              "SlotInitReq131 must fit in d_patches staging buffer");

/* ==========================================================================
 * PTX PRIMITIVES & 5x28-BIT MONTGOMERY ARITHMETIC (R = 2^140)
 * ========================================================================== */

__device__ __forceinline__ void bar_sync_named(uint32_t bar_id, uint32_t nthreads) {
    /* Non-aligned named barrier (SM 7.0+): legal under divergent CTA control flow
     * when independent walker groups synchronize on distinct barrier IDs 1..5. */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("barrier.sync %0, %1;" :: "r"(bar_id), "r"(nthreads) : "memory");
#else
    asm volatile("bar.sync %0, %1;" :: "r"(bar_id), "r"(nthreads) : "memory");
#endif
}
__device__ __forceinline__ uint64_t mad_wide_u32(uint32_t a, uint32_t b, uint64_t c) {
    uint64_t r;
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return r;
}
__device__ __forceinline__ uint64_t mul_wide_u32(uint32_t a, uint32_t b) {
    uint64_t r;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ int64_t mad_wide_s32(int32_t a, int32_t b, int64_t c) {
    int64_t r;
    asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(r) : "r"(a), "r"(b), "l"(c));
    return r;
}
__device__ __forceinline__ int64_t mul_wide_s32(int32_t a, int32_t b) {
    int64_t r;
    asm("mul.wide.s32 %0, %1, %2;" : "=l"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t shr28_u32(uint64_t t) {
    return __funnelshift_r((uint32_t)t, (uint32_t)(t >> 32), 28);
}
__device__ __forceinline__ uint64_t add_u64_u32(uint64_t a, uint32_t b) {
    uint32_t lo = (uint32_t)a, hi = (uint32_t)(a >> 32);
    asm("add.cc.u32 %0, %0, %2; addc.u32 %1, %1, 0;" : "+r"(lo), "+r"(hi) : "r"(b));
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

__device__ __forceinline__ u140m u140_to_u150(u140m a) {
    u140m r = {{
        (a.v[0] | (a.v[1] << 28)) & MASK30,
        ((a.v[1] >> 2) | (a.v[2] << 26)) & MASK30,
        ((a.v[2] >> 4) | (a.v[3] << 24)) & MASK30,
        ((a.v[3] >> 6) | (a.v[4] << 22)) & MASK30,
        a.v[4] >> 8
    }};
    return r;
}

__device__ __forceinline__ u140m u150_to_u140(u140m a) {
    u140m r = {{
        a.v[0] & MASK28,
        ((a.v[0] >> 28) | (a.v[1] << 2)) & MASK28,
        ((a.v[1] >> 26) | (a.v[2] << 4)) & MASK28,
        ((a.v[2] >> 24) | (a.v[3] << 6)) & MASK28,
        ((a.v[3] >> 22) | (a.v[4] << 8)) & MASK28
    }};
    return r;
}

__device__ __forceinline__ u140m u140_to_u160_packed(u140m a) {
    u140m r = {{
        a.v[0] | (a.v[1] << 28),
        (a.v[1] >> 4) | (a.v[2] << 24),
        (a.v[2] >> 8) | (a.v[3] << 20),
        (a.v[3] >> 12) | (a.v[4] << 16),
        a.v[4] >> 16
    }};
    return r;
}

__device__ __forceinline__ bool u140_eq_p(u140m a) {
    return a.v[0] == P0 && a.v[1] == P1 && a.v[2] == P2 && a.v[3] == P3 && a.v[4] == P4;
}

__device__ __forceinline__ bool u140_lt(u140m a, u140m b) {
    if (a.v[4] != b.v[4]) return a.v[4] < b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] < b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[0] < b.v[0];
}

__device__ __forceinline__ bool u140_ge(u140m a, u140m b) {
    return !u140_lt(a, b);
}

__device__ __forceinline__ u140m u150_sub(u140m a, u140m b) {
    u140m r;
    uint32_t bw = 0u;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint32_t d = a.v[i] - b.v[i] - bw;
        r.v[i] = d & MASK30;
        bw = (d >> 31);
    }
    return r;
}

/* Compile-time tuning knobs (all defaults tuned for RTX 5090 sm_120) */
#ifndef ECCP131_WS_SPLIT_FAST
#define ECCP131_WS_SPLIT_FAST 1
#endif
#ifndef ECCP131_WS_UNPACKED_PREF
#define ECCP131_WS_UNPACKED_PREF 1
#endif
#ifndef ECCP131_PTX_SUB_OPT
#define ECCP131_PTX_SUB_OPT 1
#endif

__device__ __forceinline__ u140m sub_pre_28(u140m ap, u140m b) {
#if ECCP131_PTX_SUB_OPT && defined(__CUDA_ARCH__)
    uint32_t d0, d1, d2, d3, d4;
    asm(
        "sub.cc.u32  %0, %5, %10;\n\t"
        "subc.cc.u32 %1, %6, %11;\n\t"
        "subc.cc.u32 %2, %7, %12;\n\t"
        "subc.cc.u32 %3, %8, %13;\n\t"
        "subc.u32    %4, %9, %14;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(d4)
        : "r"(ap.v[0]), "r"(ap.v[1]), "r"(ap.v[2]), "r"(ap.v[3]), "r"(ap.v[4]),
          "r"(b.v[0]),  "r"(b.v[1]),  "r"(b.v[2]),  "r"(b.v[3]),  "r"(b.v[4])
    );
    return {{d0 & MASK28, d1 & MASK28, d2 & MASK28, d3 & MASK28, d4}};
#else
    u140m r;
    uint32_t bw = 0u, t;
    t = ap.v[0] - b.v[0];      r.v[0] = t & MASK28; bw = t >> 31;
    t = ap.v[1] - b.v[1] - bw; r.v[1] = t & MASK28; bw = t >> 31;
    t = ap.v[2] - b.v[2] - bw; r.v[2] = t & MASK28; bw = t >> 31;
    t = ap.v[3] - b.v[3] - bw; r.v[3] = t & MASK28; bw = t >> 31;
    r.v[4] = ap.v[4] - b.v[4] - bw;
    return r;
#endif
}

static constexpr uint32_t P_B0 = P0 + 0xf0000000u;
static constexpr uint32_t P_B1 = P1 + 0xf0000000u;
static constexpr uint32_t P_B2 = P2 + 0xf0000000u;
static constexpr uint32_t P_B3 = P3 + 0xf0000000u;

/* Excess-borrow decomposition of 2*p for borrow-free redundant subtraction:
 *   P2_R0 + (P2_R1 << 28) + (P2_R2 << 56) + (P2_R3 << 84) + (P2_R4 << 112) == 2*p,
 * with every low limb P2_Ri > 2^28 so P2_Ri + a_i - b_i is strictly positive and < 3 * 2^28
 * (in [0x06757817, 0x2d3c6630] for canonical a, b < p) without carry/borrow chains when fed
 * as the second operand of mont_mul_sub_p_28 (with masked row-0 m0: max accumulator <= 0.753 * 2^60). */
static constexpr uint32_t P2_R0 = P2_0 + (1u << 28);
static constexpr uint32_t P2_R1 = P2_1 - 1u + (1u << 28);
static constexpr uint32_t P2_R2 = P2_2 - 1u + (1u << 28);
static constexpr uint32_t P2_R3 = P2_3 - 1u + (1u << 28);
static constexpr uint32_t P2_R4 = P2_4 - 1u;
static_assert(((uint64_t)P2_R0 + ((uint64_t)P2_R1 << 28)) ==
              ((uint64_t)P2_0 + ((uint64_t)P2_1 << 28) + (1ULL << 56)), "P2_R low");
static_assert(((uint64_t)P2_R2 + 1ULL + ((uint64_t)P2_R3 << 28)) ==
              ((uint64_t)P2_2 + ((uint64_t)P2_3 << 28) + (1ULL << 56)), "P2_R mid");
static_assert((uint64_t)P2_R4 + 1ULL == (uint64_t)P2_4, "P2_R hi");

__device__ __forceinline__ u140m sub_p_28_red(u140m a, u140m b) {
    return {{P2_R0 + a.v[0] - b.v[0],
             P2_R1 + a.v[1] - b.v[1],
             P2_R2 + a.v[2] - b.v[2],
             P2_R3 + a.v[3] - b.v[3],
             P2_R4 + a.v[4] - b.v[4]}};
}

__device__ __forceinline__ u140m sub_red_28(u140m ap_r, u140m b) {
    return {{ap_r.v[0] - b.v[0],
             ap_r.v[1] - b.v[1],
             ap_r.v[2] - b.v[2],
             ap_r.v[3] - b.v[3],
             ap_r.v[4] - b.v[4]}};
}

__device__ __forceinline__ u140m sub_p_28(u140m a, u140m b) {
#if ECCP131_PTX_SUB_OPT && defined(__CUDA_ARCH__)
    uint32_t d0, d1, d2, d3, d4;
    asm(
        "sub.cc.u32  %0, %5, %10;\n\t"
        "subc.cc.u32 %1, %6, %11;\n\t"
        "subc.cc.u32 %2, %7, %12;\n\t"
        "subc.cc.u32 %3, %8, %13;\n\t"
        "subc.u32    %4, %9, %14;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(d4)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4])
    );
    d0 &= MASK28; d1 &= MASK28; d2 &= MASK28; d3 &= MASK28;
    uint32_t r0, r1, r2, r3, r4;
    asm(
        "add.cc.u32  %0, %5, %10;\n\t"
        "addc.cc.u32 %1, %6, %11;\n\t"
        "addc.cc.u32 %2, %7, %12;\n\t"
        "addc.cc.u32 %3, %8, %13;\n\t"
        "addc.u32    %4, %9, %14;\n\t"
        : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=r"(r4)
        : "r"(d0), "r"(d1), "r"(d2), "r"(d3), "r"(d4),
          "r"(P_B0), "r"(P_B1), "r"(P_B2), "r"(P_B3), "r"(P4)
    );
    return {{r0 & MASK28, r1 & MASK28, r2 & MASK28, r3 & MASK28, r4}};
#else
    u140m r;
    int32_t c = 0, t;
    t = (int32_t)a.v[0] + (int32_t)P0 - (int32_t)b.v[0];     r.v[0] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[1] + (int32_t)P1 - (int32_t)b.v[1] + c; r.v[1] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[2] + (int32_t)P2 - (int32_t)b.v[2] + c; r.v[2] = (uint32_t)t & MASK28; c = t >> 28;
    t = (int32_t)a.v[3] + (int32_t)P3 - (int32_t)b.v[3] + c; r.v[3] = (uint32_t)t & MASK28; c = t >> 28;
    r.v[4] = (uint32_t)((int32_t)a.v[4] + (int32_t)P4 - (int32_t)b.v[4] + c);
    return r;
#endif
}

__device__ __forceinline__ u140m sub2_p2_28(u140m a, u140m b, u140m c_in) {
    u140m r;
    int32_t carry = 0, t;
    t = (int32_t)a.v[0] + (int32_t)P2_0 - (int32_t)b.v[0] - (int32_t)c_in.v[0];         r.v[0] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[1] + (int32_t)P2_1 - (int32_t)b.v[1] - (int32_t)c_in.v[1] + carry; r.v[1] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[2] + (int32_t)P2_2 - (int32_t)b.v[2] - (int32_t)c_in.v[2] + carry; r.v[2] = (uint32_t)t & MASK28; carry = t >> 28;
    t = (int32_t)a.v[3] + (int32_t)P2_3 - (int32_t)b.v[3] - (int32_t)c_in.v[3] + carry; r.v[3] = (uint32_t)t & MASK28; carry = t >> 28;
    r.v[4] = (uint32_t)((int32_t)a.v[4] + (int32_t)P2_4 - (int32_t)b.v[4] - (int32_t)c_in.v[4] + carry);
    return r;
}

__device__ __forceinline__ u140m sub_if_ge_p2(u140m a) {
#if ECCP131_PTX_SUB_OPT && defined(__CUDA_ARCH__)
    uint32_t d0, d1, d2, d3, d4, bw;
    asm(
        "sub.cc.u32  %0, %6,  %11;\n\t"
        "subc.cc.u32 %1, %7,  %12;\n\t"
        "subc.cc.u32 %2, %8,  %13;\n\t"
        "subc.cc.u32 %3, %9,  %14;\n\t"
        "subc.cc.u32 %4, %10, %15;\n\t"
        "subc.u32    %5, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=r"(bw)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
          "r"(P2_0),   "r"(P2_1),   "r"(P2_2),   "r"(P2_3),   "r"(P2_4)
    );
    d0 &= MASK28; d1 &= MASK28; d2 &= MASK28; d3 &= MASK28;
    return {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
#else
    uint32_t d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P2_0;      d0 = t & MASK28; bw = t >> 31;
    t = a.v[1] - P2_1 - bw; d1 = t & MASK28; bw = t >> 31;
    t = a.v[2] - P2_2 - bw; d2 = t & MASK28; bw = t >> 31;
    t = a.v[3] - P2_3 - bw; d3 = t & MASK28; bw = t >> 31;
    t = a.v[4] - P2_4 - bw; d4 = t;          bw = t >> 31;
    u140m r = {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
    return r;
#endif
}

__device__ __forceinline__ u140m sub_if_ge_p(u140m a) {
#if ECCP131_PTX_SUB_OPT && defined(__CUDA_ARCH__)
    uint32_t d0, d1, d2, d3, d4, bw;
    asm(
        "sub.cc.u32  %0, %6,  %11;\n\t"
        "subc.cc.u32 %1, %7,  %12;\n\t"
        "subc.cc.u32 %2, %8,  %13;\n\t"
        "subc.cc.u32 %3, %9,  %14;\n\t"
        "subc.cc.u32 %4, %10, %15;\n\t"
        "subc.u32    %5, 0,   0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=r"(bw)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
          "r"(P0),     "r"(P1),     "r"(P2),     "r"(P3),     "r"(P4)
    );
    d0 &= MASK28; d1 &= MASK28; d2 &= MASK28; d3 &= MASK28;
    return {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
#else
    uint32_t d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P0;      d0 = t & MASK28; bw = t >> 31;
    t = a.v[1] - P1 - bw; d1 = t & MASK28; bw = t >> 31;
    t = a.v[2] - P2 - bw; d2 = t & MASK28; bw = t >> 31;
    t = a.v[3] - P3 - bw; d3 = t & MASK28; bw = t >> 31;
    t = a.v[4] - P4 - bw; d4 = t;          bw = t >> 31;
    u140m r = {{bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4}};
    return r;
#endif
}

__device__ __forceinline__ u140m add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u, t;
    t = a.v[0] + b.v[0];     r.v[0] = t & MASK28; c = t >> 28;
    t = a.v[1] + b.v[1] + c; r.v[1] = t & MASK28; c = t >> 28;
    t = a.v[2] + b.v[2] + c; r.v[2] = t & MASK28; c = t >> 28;
    t = a.v[3] + b.v[3] + c; r.v[3] = t & MASK28; c = t >> 28;
    r.v[4] = a.v[4] + b.v[4] + c;
    return sub_if_ge_p(r);
}

/* Compute p - a for canonical a in [0, p) (returns p for a == 0, safe for
 * speculative branchless negation where only odd nonzero y3 selects the result). */
__device__ __forceinline__ u140m mod_neg28_nz(u140m a) {
#if ECCP131_PTX_SUB_OPT && defined(__CUDA_ARCH__)
    uint32_t d0, d1, d2, d3, d4;
    asm(
        "sub.cc.u32  %0, %5, %10;\n\t"
        "subc.cc.u32 %1, %6, %11;\n\t"
        "subc.cc.u32 %2, %7, %12;\n\t"
        "subc.cc.u32 %3, %8, %13;\n\t"
        "subc.u32    %4, %9, %14;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(d4)
        : "r"(P0),     "r"(P1),     "r"(P2),     "r"(P3),     "r"(P4),
          "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4])
    );
    return {{d0 & MASK28, d1 & MASK28, d2 & MASK28, d3 & MASK28, d4}};
#else
    u140m r;
    uint32_t bw = 0u, t;
    t = P0 - a.v[0];      r.v[0] = t & MASK28; bw = t >> 31;
    t = P1 - a.v[1] - bw; r.v[1] = t & MASK28; bw = t >> 31;
    t = P2 - a.v[2] - bw; r.v[2] = t & MASK28; bw = t >> 31;
    t = P3 - a.v[3] - bw; r.v[3] = t & MASK28; bw = t >> 31;
    r.v[4] = P4 - a.v[4] - bw;
    return r;
#endif
}

__device__ __forceinline__ u140m mont_mul28(u140m a, u140m b) {
    uint64_t t0, t1, t2, t3, t4;
    {
        uint32_t a0 = a.v[0];
        t0 = mul_wide_u32(a0, b.v[0]); t1 = mul_wide_u32(a0, b.v[1]);
        t2 = mul_wide_u32(a0, b.v[2]); t3 = mul_wide_u32(a0, b.v[3]);
        t4 = mul_wide_u32(a0, b.v[4]);
        uint32_t m = (uint32_t)t0 * N0INV28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = add_u64_u32(t1, shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    #pragma unroll
    for (int i = 1; i < 5; i++) {
        uint32_t ai = a.v[i];
        t0 = mad_wide_u32(ai, b.v[0], t0); t1 = mad_wide_u32(ai, b.v[1], t1);
        t2 = mad_wide_u32(ai, b.v[2], t2); t3 = mad_wide_u32(ai, b.v[3], t3);
        t4 = mul_wide_u32(ai, b.v[4]);
        uint32_t m = ((uint32_t)t0 * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = add_u64_u32(t1, shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & MASK28; t1 = add_u64_u32(t1, shr28_u32(t0));
    r.v[1] = (uint32_t)t1 & MASK28; t2 = add_u64_u32(t2, shr28_u32(t1));
    r.v[2] = (uint32_t)t2 & MASK28; t3 = add_u64_u32(t3, shr28_u32(t2));
    r.v[3] = (uint32_t)t3 & MASK28;
    r.v[4] = shr28_u32(t3);
    return r;
}

__device__ __forceinline__ u140m mont_sqr28(u140m a) {
    uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint32_t a0x2 = a0 << 1, a1x2 = a1 << 1, a2x2 = a2 << 1, a3x2 = a3 << 1;
    uint64_t t0 = mul_wide_u32(a0, a0);
    uint64_t t1 = mul_wide_u32(a0x2, a1);
    uint64_t t2 = mad_wide_u32(a1, a1, mul_wide_u32(a0x2, a2));
    uint64_t t3 = mad_wide_u32(a1x2, a2, mul_wide_u32(a0x2, a3));
    uint64_t t4 = mad_wide_u32(a2, a2, mad_wide_u32(a1x2, a3, mul_wide_u32(a0x2, a4)));
    uint64_t t5 = mad_wide_u32(a2x2, a3, mul_wide_u32(a1x2, a4));
    uint64_t t6 = mad_wide_u32(a3, a3, mul_wide_u32(a2x2, a4));
    uint64_t t7 = mul_wide_u32(a3x2, a4);
    uint64_t t8 = mul_wide_u32(a4, a4);
    auto red_nomask = [](uint64_t &c0, uint64_t &c1, uint64_t &c2, uint64_t &c3, uint64_t &c4) {
        uint32_t m = (uint32_t)c0 * N0INV28;
        c0 = mad_wide_u32(m, P0, c0);
        c1 = mad_wide_u32(m, P1, add_u64_u32(c1, shr28_u32(c0)));
        c2 = mad_wide_u32(m, P2, c2);
        c3 = mad_wide_u32(m, P3, c3);
        c4 = mad_wide_u32(m, P4, c4);
    };
    auto red_mask = [](uint64_t &c0, uint64_t &c1, uint64_t &c2, uint64_t &c3, uint64_t &c4) {
        uint32_t m = ((uint32_t)c0 * N0INV28) & MASK28;
        c0 = mad_wide_u32(m, P0, c0);
        c1 = mad_wide_u32(m, P1, add_u64_u32(c1, shr28_u32(c0)));
        c2 = mad_wide_u32(m, P2, c2);
        c3 = mad_wide_u32(m, P3, c3);
        c4 = mad_wide_u32(m, P4, c4);
    };
    red_nomask(t0, t1, t2, t3, t4);
    red_mask(t1, t2, t3, t4, t5);
    red_mask(t2, t3, t4, t5, t6);
    red_mask(t3, t4, t5, t6, t7);
    red_mask(t4, t5, t6, t7, t8);
    u140m r;
    r.v[0] = (uint32_t)t5 & MASK28; t6 = add_u64_u32(t6, shr28_u32(t5));
    r.v[1] = (uint32_t)t6 & MASK28; t7 = add_u64_u32(t7, shr28_u32(t6));
    r.v[2] = (uint32_t)t7 & MASK28; t8 = add_u64_u32(t8, shr28_u32(t7));
    r.v[3] = (uint32_t)t8 & MASK28;
    r.v[4] = shr28_u32(t8);
    return r;
}

/* Fused Montgomery squaring + shifted subtraction:
 * Computes (a^2 * R^{-1}) + 3p - x1 - (rx + p) == lam^2 * R^{-1} + 2p - x1 - rx in 5x28-bit limbs
 * by folding R * (3p - x1 - rxp) directly into mont_sqr28's four free high-column accumulators (t5..t8).
 *
 * Excess-borrow decomposition of 3p:
 *   P3_EX0 + (P3_EX1 << 28) + (P3_EX2 << 56) + (P3_EX34 << 84) == 3 * p,
 * with P3_EX0, P3_EX1, P3_EX2 > 2 * (2^28 - 1) so each low limb bias b_i = P3_EXi - x1_i - rxp_i > 0
 * is strictly positive in 32-bit unsigned arithmetic with no inter-limb borrow chain across b0..b2.
 * Note: at the max canonical top-limb ceiling (x1 >> 84) + (rxp >> 84) == P3_EX34 + 1 (x1 < p, rxp < 2p),
 * b34 wraps to UINT64_MAX (-1 mod 2^64) and cancels bit-exactly mod 2^64 against shr28_u32(t7) >= 1
 * in t8 = add_u64_u32(t8, shr28_u32(t7)) before the final 60-bit extraction (t8 & MASK28, shr28_u32(t8)). */
static constexpr uint32_t P3_EX0  = P3_0 + (2u << 28);
static constexpr uint32_t P3_EX1  = P3_1 - 2u + (2u << 28);
static constexpr uint32_t P3_EX2  = P3_2 - 2u + (2u << 28);
static constexpr uint64_t P3_EX34 = (uint64_t)(P3_3 - 2u) | ((uint64_t)P3_4 << 28);
static_assert(((uint64_t)P3_EX0 + ((uint64_t)P3_EX1 << 28)) ==
              ((uint64_t)P3_0 + ((uint64_t)P3_1 << 28) + (2ULL << 56)),
              "P3 excess low limbs mismatch");
static_assert(((uint64_t)P3_EX2 + ((P3_EX34 & (uint64_t)MASK28) << 28) + 2ULL) ==
              ((uint64_t)P3_2 + ((uint64_t)P3_3 << 28)) &&
              (P3_EX34 >> 28) == (uint64_t)P3_4,
              "P3 excess high limbs mismatch");

__device__ __forceinline__ u140m mont_sqr_sub2_p3_28(u140m a, u140m x1, u140m rxp) {
    uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint32_t a0x2, a1x2, a2x2, a3x2;
    asm("add.u32 %0, %1, %1;" : "=r"(a0x2) : "r"(a0));
    asm("add.u32 %0, %1, %1;" : "=r"(a1x2) : "r"(a1));
    asm("add.u32 %0, %1, %1;" : "=r"(a2x2) : "r"(a2));
    asm("add.u32 %0, %1, %1;" : "=r"(a3x2) : "r"(a3));
    uint64_t b0  = (uint64_t)(P3_EX0 - x1.v[0] - rxp.v[0]);
    uint64_t b1  = (uint64_t)(P3_EX1 - x1.v[1] - rxp.v[1]);
    uint64_t b2  = (uint64_t)(P3_EX2 - x1.v[2] - rxp.v[2]);
    uint64_t s34 = (uint64_t)(x1.v[3] + rxp.v[3]) + ((uint64_t)(x1.v[4] + rxp.v[4]) << 28);
    uint64_t b34 = P3_EX34 - s34;

    uint64_t t0 = mul_wide_u32(a0, a0);
    uint64_t t1 = mul_wide_u32(a0x2, a1);
    uint64_t t2 = mad_wide_u32(a1, a1, mul_wide_u32(a0x2, a2));
    uint64_t t3 = mad_wide_u32(a1x2, a2, mul_wide_u32(a0x2, a3));
    uint64_t t4 = mad_wide_u32(a2, a2, mad_wide_u32(a1x2, a3, mul_wide_u32(a0x2, a4)));
    uint64_t t5 = mad_wide_u32(a2x2, a3, mad_wide_u32(a1x2, a4, b0));
    uint64_t t6 = mad_wide_u32(a3, a3, mad_wide_u32(a2x2, a4, b1));
    uint64_t t7 = mad_wide_u32(a3x2, a4, b2);
    uint64_t t8 = mad_wide_u32(a4, a4, b34);
    auto red_nomask = [](uint64_t &c0, uint64_t &c1, uint64_t &c2, uint64_t &c3, uint64_t &c4) {
        uint32_t m = (uint32_t)c0 * N0INV28;
        c0 = mad_wide_u32(m, P0, c0);
        c1 = mad_wide_u32(m, P1, c1);
        c2 = mad_wide_u32(m, P2, c2);
        c3 = mad_wide_u32(m, P3, c3);
        c4 = mad_wide_u32(m, P4, c4);
        c1 = add_u64_u32(c1, shr28_u32(c0));
    };
    auto red_mask = [](uint64_t &c0, uint64_t &c1, uint64_t &c2, uint64_t &c3, uint64_t &c4) {
        uint32_t m = ((uint32_t)c0 * N0INV28) & MASK28;
        c0 = mad_wide_u32(m, P0, c0);
        c1 = mad_wide_u32(m, P1, c1);
        c2 = mad_wide_u32(m, P2, c2);
        c3 = mad_wide_u32(m, P3, c3);
        c4 = mad_wide_u32(m, P4, c4);
        c1 = add_u64_u32(c1, shr28_u32(c0));
    };
    red_nomask(t0, t1, t2, t3, t4);
    red_mask(t1, t2, t3, t4, t5);
    red_mask(t2, t3, t4, t5, t6);
    red_mask(t3, t4, t5, t6, t7);
    red_mask(t4, t5, t6, t7, t8);
    u140m r;
    r.v[0] = (uint32_t)t5 & MASK28; t6 = add_u64_u32(t6, shr28_u32(t5));
    r.v[1] = (uint32_t)t6 & MASK28; t7 = add_u64_u32(t7, shr28_u32(t6));
    r.v[2] = (uint32_t)t7 & MASK28; t8 = add_u64_u32(t8, shr28_u32(t7));
    r.v[3] = (uint32_t)t8 & MASK28;
    r.v[4] = shr28_u32(t8);
    return r;
}

/* Fused Montgomery multiplication + shifted subtraction:
 * Computes (a * b * R^{-1}) + p - y1 (congruent mod p, < 3*p) in 5x28-bit limbs for all
 * 0 <= a < 2p, canonical 0 <= y1 < p, and redundant 0 <= b < 3*p with b.v[0..3] < 3 * 2^28
 * and b.v[4] <= P3_4 (including sub_p_28_red(x1, x3)), by folding R * (p - y1) via
 * excess-borrow decomposition directly into mont_mul28's four free t4 high-column addends
 * on rows i = 1..4 (0 extra IMAD.WIDE).
 * Note: row 0 MUST mask m with MASK28 so row-3 t0 stays <= 0.753 * 2^60 for sub_p_28_red
 * (<= 0.855 * 2^60 for arbitrary b.v[0..3] < 3 * 2^28), strictly below 2^60 (shr28_u32). */
static constexpr uint32_t P1_EX0  = P0 + (1u << 28);
static constexpr uint32_t P1_EX1  = P1 - 1u + (1u << 28);
static constexpr uint32_t P1_EX2  = P2 - 1u + (1u << 28);
static constexpr uint64_t P1_EX34 = (uint64_t)(P3 - 1u) | ((uint64_t)P4 << 28);
static_assert(P1_EX0 > MASK28 && P1_EX1 > MASK28 && P1_EX2 > MASK28,
              "P1 excess low limbs must stay strictly positive for canonical y1");
static_assert(((uint64_t)P1_EX0 + ((uint64_t)P1_EX1 << 28)) ==
              ((uint64_t)P0 + ((uint64_t)P1 << 28) + (1ULL << 56)),
              "P1 excess low limbs mismatch");
static_assert(((uint64_t)P1_EX2 + 1ULL + ((P1_EX34 & (uint64_t)MASK28) << 28)) ==
              ((uint64_t)P2 + ((uint64_t)P3 << 28)) &&
              (P1_EX34 >> 28) == (uint64_t)P4,
              "P1 excess high limbs mismatch");

__device__ __forceinline__ u140m mont_mul_sub_p_28(u140m a, u140m b, u140m y1) {
    uint64_t t0, t1, t2, t3, t4;
    {
        uint32_t a0 = a.v[0];
        t0 = mul_wide_u32(a0, b.v[0]); t1 = mul_wide_u32(a0, b.v[1]);
        t2 = mul_wide_u32(a0, b.v[2]); t3 = mul_wide_u32(a0, b.v[3]);
        t4 = mul_wide_u32(a0, b.v[4]);
        uint32_t m = ((uint32_t)t0 * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = add_u64_u32(t1, shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    #pragma unroll
    for (int i = 1; i < 5; i++) {
        uint32_t ai = a.v[i];
        uint64_t bi = (i == 1) ? (uint64_t)(P1_EX0 - y1.v[0])
                    : (i == 2) ? (uint64_t)(P1_EX1 - y1.v[1])
                    : (i == 3) ? (uint64_t)(P1_EX2 - y1.v[2])
                               : (P1_EX34 - ((uint64_t)y1.v[3] | ((uint64_t)y1.v[4] << 28)));
        t0 = mad_wide_u32(ai, b.v[0], t0); t1 = mad_wide_u32(ai, b.v[1], t1);
        t2 = mad_wide_u32(ai, b.v[2], t2); t3 = mad_wide_u32(ai, b.v[3], t3);
        t4 = mad_wide_u32(ai, b.v[4], bi);
        uint32_t m = ((uint32_t)t0 * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = add_u64_u32(t1, shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & MASK28; t1 = add_u64_u32(t1, shr28_u32(t0));
    r.v[1] = (uint32_t)t1 & MASK28; t2 = add_u64_u32(t2, shr28_u32(t1));
    r.v[2] = (uint32_t)t2 & MASK28; t3 = add_u64_u32(t3, shr28_u32(t2));
    r.v[3] = (uint32_t)t3 & MASK28;
    r.v[4] = shr28_u32(t3);
    return r;
}

/* Coherent L1D no-allocate + L2 evict_last streaming loads (sm_80+).
 * At B = 12, each WarpSpec CTA streams 225.0 KiB (230.4 KB) of point state (7.4x the 30.5 KiB
 * remaining L1D capacity at 97.5 KiB SMEM; 187.5-337.5 KiB across B = 10..18) while the
 * 37.4-55.4 MiB (39.2-58.1 MB across B = 12..16 on 81,600 threads) hot working set fits inside
 * L2 (96 MiB on RTX 5090). Bypassing L1D allocation while prioritizing L2 residency via the
 * L2::evict_last eviction-priority hint avoids both L1D tag/fill power and L1::no_allocate's default
 * 1-way L2 eviction-first demotion, boosting SM clocks under board power caps. */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint64_t ws_l2_evict_last_policy(void) {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
#endif

/* Pure-fast hot-loop streaming load/store helpers taking an epoch-stamped policy handle.
 * Caller MUST refresh `pol` once per s-iteration via `asm volatile("" : "+l"(pol) :: "memory")`
 * and guarantee all k = 0..B_BANK-1 addresses `idx` within an s-iteration are strictly disjoint;
 * this prevents cross-iteration CSE/hoisting while allowing intra-s k-loop load/store overlap.
 * Because ws_stg_stream_*_pol omits `: "memory"`, any same-s normal C++ load of written addresses
 * before the next barrier MUST be preceded by `asm volatile("" ::: "memory")`. */
__device__ __forceinline__ uint4 ws_ldg_stream_v4_pol(const uint4 *p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm(
        "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(gp), "l"(pol)
    );
    return r;
#else
    (void)pol;
    return *p;
#endif
}

__device__ __forceinline__ uint2 ws_ldg_stream_v2_pol(const uint2 *p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm(
        "ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(gp), "l"(pol)
    );
    return r;
#else
    (void)pol;
    return *p;
#endif
}

__device__ __forceinline__ uint4 ws_ldg_stream_v4(const uint4 *p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    uint64_t pol = ws_l2_evict_last_policy();
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(gp), "l"(pol)
        : "memory"
    );
    return r;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint2 ws_ldg_stream_v2(const uint2 *p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    uint64_t pol = ws_l2_evict_last_policy();
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(gp), "l"(pol)
        : "memory"
    );
    return r;
#else
    return *p;
#endif
}

__device__ __forceinline__ void ws_stg_stream_v4_pol(uint4 *p, uint4 val, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
        :: "l"(gp), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(pol)
    );
#else
    (void)pol;
    *p = val;
#endif
}

__device__ __forceinline__ void ws_stg_stream_v2_pol(uint2 *p, uint2 val, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm volatile(
        "st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
        :: "l"(gp), "r"(val.x), "r"(val.y), "l"(pol)
    );
#else
    (void)pol;
    *p = val;
#endif
}

__device__ __forceinline__ void ws_stg_stream_v4(uint4 *p, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm volatile(
        "st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(gp), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
        : "memory"
    );
#else
    *p = val;
#endif
}

__device__ __forceinline__ void ws_stg_stream_v2(uint2 *p, uint2 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    asm volatile(
        "st.global.L1::no_allocate.v2.u32 [%0], {%1,%2};"
        :: "l"(gp), "r"(val.x), "r"(val.y)
        : "memory"
    );
#else
    *p = val;
#endif
}

__device__ __forceinline__ uint32_t ws_ldg_stream_u32(const uint32_t *p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    uint64_t gp = static_cast<uint64_t>(__cvta_generic_to_global(p));
    uint64_t pol = ws_l2_evict_last_policy();
    asm volatile(
        "ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r)
        : "l"(gp), "l"(pol)
        : "memory"
    );
    return r;
#else
    return *p;
#endif
}

__device__ __forceinline__ u140m mont_reduce28(u140m a) {
    uint64_t t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = a.v[4];
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint32_t m = ((uint32_t)t0 * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = add_u64_u32(t1, shr28_u32(t0));
        t0 = mad_wide_u32(m, P1, t1);
        t1 = mad_wide_u32(m, P2, t2);
        t2 = mad_wide_u32(m, P3, t3);
        t3 = mad_wide_u32(m, P4, t4);
        t4 = 0ULL;
    }
    u140m r;
    r.v[0] = (uint32_t)t0 & MASK28; t1 = add_u64_u32(t1, shr28_u32(t0));
    r.v[1] = (uint32_t)t1 & MASK28; t2 = add_u64_u32(t2, shr28_u32(t1));
    r.v[2] = (uint32_t)t2 & MASK28; t3 = add_u64_u32(t3, shr28_u32(t2));
    r.v[3] = (uint32_t)t3 & MASK28;
    r.v[4] = shr28_u32(t3);
    return sub_if_ge_p(r);
}

/* ==========================================================================
 * UNIFIED 1-LOOP PORNIN 2020 5x30-BIT BINARY XGCD MODULAR INVERSION
 * Precondition: a_in in [0, 4*p) with canonical 28-bit low limbs v[0..3] < 2^28.
 * Returns (a_m)^{-1} * R^2 mod p in [0, p) (Montgomery inverse of a_m = a*R mod p),
 * or 0 for a_in === 0 (mod p). Provably terminates in <= 9 rounds (round < 18 gives
 * 2x margin); safe under arbitrary active warp masks via __activemask() and compact
 * (~14 KiB SASS) to avoid L1 I-cache contention with the 15 walker warps.
 * ========================================================================== */

typedef struct {
    int32_t v[5];
} s150;

__device__ __forceinline__ void neg_s150(s150 &x) {
    int64_t c = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int64_t val = -(int64_t)x.v[i] + c;
        x.v[i] = (i < 4) ? ((int32_t)val & (int32_t)MASK30) : (int32_t)val;
        c = val >> 30;
    }
}

__device__ __forceinline__ void extract_pornin62(const s150 &a, const s150 &b,
                                                 uint64_t &xa, uint64_t &xb) {
    uint32_t m4 = (uint32_t)(a.v[4] | b.v[4]);
    uint32_t m3 = (uint32_t)(a.v[3] | b.v[3]);
    uint32_t m2 = (uint32_t)(a.v[2] | b.v[2]);
    bool use4  = (m4 != 0u);
    bool use3  = !use4 && (m3 != 0u);
    bool small = !use4 && !use3 && (m2 <= 1u);
    uint32_t m_top = use4 ? m4 : (use3 ? m3 : m2);
    uint32_t a2 = use4 ? (uint32_t)a.v[4] : (use3 ? (uint32_t)a.v[3] : (uint32_t)a.v[2]);
    uint32_t a1 = use4 ? (uint32_t)a.v[3] : (use3 ? (uint32_t)a.v[2] : (uint32_t)a.v[1]);
    uint32_t a0 = use4 ? (uint32_t)a.v[2] : (use3 ? (uint32_t)a.v[1] : (uint32_t)a.v[0]);
    uint32_t b2 = use4 ? (uint32_t)b.v[4] : (use3 ? (uint32_t)b.v[3] : (uint32_t)b.v[2]);
    uint32_t b1 = use4 ? (uint32_t)b.v[3] : (use3 ? (uint32_t)b.v[2] : (uint32_t)b.v[1]);
    uint32_t b0 = use4 ? (uint32_t)b.v[2] : (use3 ? (uint32_t)b.v[1] : (uint32_t)b.v[0]);
    uint32_t rsh = (uint32_t)(31 - __clz(m_top));
    uint32_t a_lo = (a2 << 31) | (a1 << 1) | (a0 >> 29);
    uint32_t a_hi = a2 >> 1;
    uint32_t b_lo = (b2 << 31) | (b1 << 1) | (b0 >> 29);
    uint32_t b_hi = b2 >> 1;
    uint32_t at = __funnelshift_r(a_lo, a_hi, rsh);
    uint32_t bt = __funnelshift_r(b_lo, b_hi, rsh);
    uint64_t xa_n = ((uint64_t)at << 30) | (uint32_t)a.v[0];
    uint64_t xb_n = ((uint64_t)bt << 30) | (uint32_t)b.v[0];
    uint64_t xa_s = ((uint64_t)(uint32_t)a.v[2] << 60) | ((uint64_t)(uint32_t)a.v[1] << 30) | (uint32_t)a.v[0];
    uint64_t xb_s = ((uint64_t)(uint32_t)b.v[2] << 60) | ((uint64_t)(uint32_t)b.v[1] << 30) | (uint32_t)b.v[0];
    xa = small ? xa_s : xa_n;
    xb = small ? xb_s : xb_n;
}

/* Linear-combination modular update: computes (f*u + g*v) * 2^{-30} mod p
 * preserving the closed invariant u, v in (-2p, +p) whenever |f| + |g| <= 2^30. */
__device__ __forceinline__ s150 pornin_update_uv_one(const s150 &u, const s150 &v,
                                                     int32_t f, int32_t g,
                                                     int32_t u_neg, int32_t v_neg) {
    s150 res;
    int32_t m = (f & u_neg) + (g & v_neg);
    int64_t c = mad_wide_s32(g, v.v[0], mul_wide_s32(f, u.v[0]));
    m -= (int32_t)(((PINV30 * (uint32_t)c) + (uint32_t)m) & MASK30);
    c = mad_wide_s32((int32_t)P30_0, m, c) >> 30;
    c = mad_wide_s32((int32_t)P30_1, m, mad_wide_s32(g, v.v[1], mad_wide_s32(f, u.v[1], c))); res.v[0] = (int32_t)c & (int32_t)MASK30; c >>= 30;
    c = mad_wide_s32((int32_t)P30_2, m, mad_wide_s32(g, v.v[2], mad_wide_s32(f, u.v[2], c))); res.v[1] = (int32_t)c & (int32_t)MASK30; c >>= 30;
    c = mad_wide_s32((int32_t)P30_3, m, mad_wide_s32(g, v.v[3], mad_wide_s32(f, u.v[3], c))); res.v[2] = (int32_t)c & (int32_t)MASK30; c >>= 30;
    c = mad_wide_s32((int32_t)P30_4, m, mad_wide_s32(g, v.v[4], mad_wide_s32(f, u.v[4], c))); res.v[3] = (int32_t)c & (int32_t)MASK30; res.v[4] = (int32_t)(c >> 30);
    return res;
}

__device__ __forceinline__ void pornin_update_uv_pair(
    const s150 &u, const s150 &v,
    int32_t f0, int32_t g0, int32_t f1, int32_t g1,
    int32_t u_neg, int32_t v_neg,
    s150 &u_n, s150 &v_n)
{
    int32_t m0 = (f0 & u_neg) + (g0 & v_neg);
    int32_t m1 = (f1 & u_neg) + (g1 & v_neg);
    int64_t c0 = mad_wide_s32(g0, v.v[0], mul_wide_s32(f0, u.v[0]));
    int64_t c1 = mad_wide_s32(g1, v.v[0], mul_wide_s32(f1, u.v[0]));
    m0 -= (int32_t)(((PINV30 * (uint32_t)c0) + (uint32_t)m0) & MASK30);
    m1 -= (int32_t)(((PINV30 * (uint32_t)c1) + (uint32_t)m1) & MASK30);
    c0 = mad_wide_s32((int32_t)P30_0, m0, c0) >> 30;
    c1 = mad_wide_s32((int32_t)P30_0, m1, c1) >> 30;
    c0 = mad_wide_s32((int32_t)P30_1, m0, mad_wide_s32(g0, v.v[1], mad_wide_s32(f0, u.v[1], c0))); u_n.v[0] = (int32_t)c0 & (int32_t)MASK30; c0 >>= 30;
    c1 = mad_wide_s32((int32_t)P30_1, m1, mad_wide_s32(g1, v.v[1], mad_wide_s32(f1, u.v[1], c1))); v_n.v[0] = (int32_t)c1 & (int32_t)MASK30; c1 >>= 30;
    c0 = mad_wide_s32((int32_t)P30_2, m0, mad_wide_s32(g0, v.v[2], mad_wide_s32(f0, u.v[2], c0))); u_n.v[1] = (int32_t)c0 & (int32_t)MASK30; c0 >>= 30;
    c1 = mad_wide_s32((int32_t)P30_2, m1, mad_wide_s32(g1, v.v[2], mad_wide_s32(f1, u.v[2], c1))); v_n.v[1] = (int32_t)c1 & (int32_t)MASK30; c1 >>= 30;
    c0 = mad_wide_s32((int32_t)P30_3, m0, mad_wide_s32(g0, v.v[3], mad_wide_s32(f0, u.v[3], c0))); u_n.v[2] = (int32_t)c0 & (int32_t)MASK30; c0 >>= 30;
    c1 = mad_wide_s32((int32_t)P30_3, m1, mad_wide_s32(g1, v.v[3], mad_wide_s32(f1, u.v[3], c1))); v_n.v[2] = (int32_t)c1 & (int32_t)MASK30; c1 >>= 30;
    c0 = mad_wide_s32((int32_t)P30_4, m0, mad_wide_s32(g0, v.v[4], mad_wide_s32(f0, u.v[4], c0))); u_n.v[3] = (int32_t)c0 & (int32_t)MASK30; u_n.v[4] = (int32_t)(c0 >> 30);
    c1 = mad_wide_s32((int32_t)P30_4, m1, mad_wide_s32(g1, v.v[4], mad_wide_s32(f1, u.v[4], c1))); v_n.v[3] = (int32_t)c1 & (int32_t)MASK30; v_n.v[4] = (int32_t)(c1 >> 30);
}

__device__ __noinline__ u140m mont_inv28_divsteps_ee(u140m a_in) {
    const uint32_t amask = __activemask();
    u140m a30 = u140_to_u150(sub_if_ge_p(sub_if_ge_p2(a_in)));
    const bool is_zero = (a30.v[0] | a30.v[1] | a30.v[2] | a30.v[3] | a30.v[4]) == 0u;
    if (ECCP131_EXPECT(is_zero, 0)) a30.v[0] = 1u;

    const u140m p30 = {{P30_0, P30_1, P30_2, P30_3, P30_4}};
    s150 a = {{(int32_t)a30.v[0], (int32_t)a30.v[1], (int32_t)a30.v[2], (int32_t)a30.v[3], (int32_t)a30.v[4]}};
    s150 b = {{(int32_t)P30_0, (int32_t)P30_1, (int32_t)P30_2, (int32_t)P30_3, (int32_t)P30_4}};
    s150 u = {{R2_30_0, R2_30_1, R2_30_2, R2_30_3, R2_30_4}};
    s150 v = {{0, 0, 0, 0, 0}};

    bool exact = false;
    uint64_t xa = 0ULL, xb = 0ULL;
    for (int round = 0; round < 18; round++) {
        if (!exact) {
            if (round == 0) {
                uint32_t at = ((uint32_t)a.v[4] << 21) | ((uint32_t)a.v[3] >> 9);
                xa = ((uint64_t)at << 30) | (uint32_t)a.v[0];
                xb = P30_X62;
            } else {
                uint32_t hi_or = (uint32_t)(a.v[2] | a.v[3] | a.v[4] | b.v[2] | b.v[3] | b.v[4]);
                if (round >= 3 && __all_sync(amask, hi_or == 0u)) {
                    exact = true;
                    xa = ((uint64_t)(uint32_t)a.v[1] << 30) | (uint32_t)a.v[0];
                    xb = ((uint64_t)(uint32_t)b.v[1] << 30) | (uint32_t)b.v[0];
                } else {
                    extract_pornin62(a, b, xa, xb);
                }
            }
        }
        uint64_t fg0 = 1ULL << 32, fg1 = 1ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        #pragma unroll
        for (int i = 0; i < 30; i++) {
            uint64_t xa_n, xb_n, a_n, b_n;
            asm("{\n\t.reg .pred p_odd, p_sw;\n\t.reg .u32 xlo;\n\t"
                "cvt.u32.u64 xlo, %4;\n\tand.b32 xlo, xlo, 1;\n\tsetp.ne.u32 p_odd, xlo, 0;\n\t"
                "setp.lt.and.u64 p_sw, %4, %5, p_odd;\n\t"
                "selp.u64 %0, %5, %4, p_sw;\n\tselp.u64 %1, %4, %5, p_sw;\n\t"
                "selp.u64 %2, %7, %6, p_sw;\n\tselp.u64 %3, %6, %7, p_sw;\n\t"
                "@p_odd sub.u64 %0, %0, %1;\n\t@p_odd sub.u64 %2, %2, %3;\n\t"
                "shr.u64 %0, %0, 1;\n\tadd.u64 %3, %3, %3;\n\t}"
                : "=&l"(xa_n), "=&l"(xb_n), "=&l"(a_n), "=&l"(b_n)
                : "l"(xa), "l"(xb), "l"(fg0), "l"(fg1));
            xa = xa_n; xb = xb_n; fg0 = a_n; fg1 = b_n;
        }
#else
        #pragma unroll 15
        for (int i = 0; i < 30; i++) {
            if ((xa & 1ULL) != 0ULL) {
                if (xa < xb) {
                    uint64_t tx = xa; xa = xb; xb = tx;
                    uint64_t tf = fg0; fg0 = fg1; fg1 = tf;
                }
                xa -= xb;
                fg0 -= fg1;
            }
            xa >>= 1;
            uint64_t fg1_dbl;
            asm("add.u64 %0, %1, %1;" : "=l"(fg1_dbl) : "l"(fg1));
            fg1 = fg1_dbl;
        }
#endif
        int32_t g0 = (int32_t)(uint32_t)fg0;
        int32_t f0 = (int32_t)((uint32_t)(fg0 >> 32) + ((uint32_t)g0 >> 31));
        int32_t g1 = (int32_t)(uint32_t)fg1;
        int32_t f1 = (int32_t)((uint32_t)(fg1 >> 32) + ((uint32_t)g1 >> 31));

        if (!exact) {
            s150 a_n, b_n;
            int64_t ca = mad_wide_s32(g0, b.v[0], mul_wide_s32(f0, a.v[0])) >> 30;
            int64_t cb = mad_wide_s32(g1, b.v[0], mul_wide_s32(f1, a.v[0])) >> 30;
            ca = mad_wide_s32(g0, b.v[1], mad_wide_s32(f0, a.v[1], ca)); a_n.v[0] = (int32_t)ca & (int32_t)MASK30; ca >>= 30;
            cb = mad_wide_s32(g1, b.v[1], mad_wide_s32(f1, a.v[1], cb)); b_n.v[0] = (int32_t)cb & (int32_t)MASK30; cb >>= 30;
            ca = mad_wide_s32(g0, b.v[2], mad_wide_s32(f0, a.v[2], ca)); a_n.v[1] = (int32_t)ca & (int32_t)MASK30; ca >>= 30;
            cb = mad_wide_s32(g1, b.v[2], mad_wide_s32(f1, a.v[2], cb)); b_n.v[1] = (int32_t)cb & (int32_t)MASK30; cb >>= 30;
            ca = mad_wide_s32(g0, b.v[3], mad_wide_s32(f0, a.v[3], ca)); a_n.v[2] = (int32_t)ca & (int32_t)MASK30; ca >>= 30;
            cb = mad_wide_s32(g1, b.v[3], mad_wide_s32(f1, a.v[3], cb)); b_n.v[2] = (int32_t)cb & (int32_t)MASK30; cb >>= 30;
            ca = mad_wide_s32(g0, b.v[4], mad_wide_s32(f0, a.v[4], ca)); a_n.v[3] = (int32_t)ca & (int32_t)MASK30; a_n.v[4] = (int32_t)(ca >> 30);
            cb = mad_wide_s32(g1, b.v[4], mad_wide_s32(f1, a.v[4], cb)); b_n.v[3] = (int32_t)cb & (int32_t)MASK30; b_n.v[4] = (int32_t)(cb >> 30);
            if (a_n.v[4] < 0) { neg_s150(a_n); f0 = -f0; g0 = -g0; }
            if (b_n.v[4] < 0) { neg_s150(b_n); f1 = -f1; g1 = -g1; }
            a = a_n; b = b_n;
        }
        int32_t u_neg = u.v[4] >> 31, v_neg = v.v[4] >> 31;
        if (exact && __all_sync(amask, xa == 0ULL)) {
            v = pornin_update_uv_one(u, v, f1, g1, u_neg, v_neg);
            break;
        }
        s150 u_n, v_n;
        pornin_update_uv_pair(u, v, f0, g0, f1, g1, u_neg, v_neg, u_n, v_n);
        u = u_n; v = v_n;
    }

    if (ECCP131_EXPECT(is_zero, 0)) return {{0u, 0u, 0u, 0u, 0u}};
    for (int pass = 0; pass < 2; pass++) {
        if (v.v[4] < 0) {
            int64_t c = 0;
            #pragma unroll
            for (int i = 0; i < 5; i++) {
                int64_t val = (int64_t)v.v[i] + (int64_t)p30.v[i] + c;
                v.v[i] = (i < 4) ? ((int32_t)val & (int32_t)MASK30) : (int32_t)val;
                c = val >> 30;
            }
        }
    }
    u140m vu = {{(uint32_t)v.v[0], (uint32_t)v.v[1], (uint32_t)v.v[2],
                 (uint32_t)v.v[3], (uint32_t)v.v[4]}};
    if (u140_ge(vu, p30)) vu = u150_sub(vu, p30);
    return u150_to_u140(vu);
}

/* ==========================================================================
 * SHARED HELPERS: BIT EXTRACTION, SMEM ACCESS, EVENT EMISSION
 * ========================================================================== */

__device__ __forceinline__ uint64_t u140_lo64(u140m x) {
    return (uint64_t)x.v[0] | ((uint64_t)x.v[1] << 28) | ((uint64_t)x.v[2] << 56);
}

__device__ __forceinline__ uint64_t snap_tag28(u140m x, uint32_t j) {
    return (u140_lo64(x) << 8) | (uint64_t)(j & TABLE_MASK);
}

template <int W_MODE>
__device__ __forceinline__ uint32_t branch_index28_t(u140m x_m, uint32_t w) {
    if constexpr (W_MODE == 28) {
        return x_m.v[1] & TABLE_MASK;
    } else if constexpr (W_MODE == 30) {
        return (x_m.v[1] >> 2) & TABLE_MASK;
    } else if constexpr (W_MODE == 32) {
        return (x_m.v[1] >> 4) & TABLE_MASK;
    } else {
        uint64_t lo = u140_lo64(x_m);
        uint64_t hi = (uint64_t)(x_m.v[2] >> 8) | ((uint64_t)x_m.v[3] << 20) | ((uint64_t)x_m.v[4] << 48);
        uint64_t shifted = (lo >> w) | (hi << (64u - w));
        return (uint32_t)shifted & TABLE_MASK;
    }
}

template <int W_MODE>
__device__ __forceinline__ bool is_dp28_t(u140m x_m, uint64_t dp_mask) {
    if constexpr (W_MODE == 28) {
        return x_m.v[0] == 0u;
    } else if constexpr (W_MODE == 30) {
        return (x_m.v[0] | (x_m.v[1] & 0x3u)) == 0u;
    } else if constexpr (W_MODE == 32) {
        return (x_m.v[0] | (x_m.v[1] & 0xfu)) == 0u;
    } else {
        return (u140_lo64(x_m) & dp_mask) == 0ULL;
    }
}

__device__ __forceinline__ uint32_t branch_index28(u140m x_m, uint32_t w) {
    if (w == 28u) return x_m.v[1] & TABLE_MASK;
    if (w == 30u) return (x_m.v[1] >> 2) & TABLE_MASK;
    if (w == 32u) return (x_m.v[1] >> 4) & TABLE_MASK;
    uint64_t lo = u140_lo64(x_m);
    uint64_t hi = (uint64_t)(x_m.v[2] >> 8) | ((uint64_t)x_m.v[3] << 20) | ((uint64_t)x_m.v[4] << 48);
    uint64_t shifted = (lo >> w) | (hi << (64u - w));
    return (uint32_t)shifted & TABLE_MASK;
}

__device__ __forceinline__ bool is_dp28(u140m x_m, uint32_t w, uint64_t dp_mask) {
    if (w == 28u) return x_m.v[0] == 0u;
    if (w == 30u) return (x_m.v[0] | (x_m.v[1] & 0x3u)) == 0u;
    if (w == 32u) return (x_m.v[0] | (x_m.v[1] & 0xfu)) == 0u;
    return (u140_lo64(x_m) & dp_mask) == 0ULL;
}

/* Fast degeneracy test: rx_m == x1 iff (rx_m + p) - x1 == p.
 * Limb 0 has no incoming borrow, so ((rxp.v[0] - x1.v[0]) & MASK28) == P0
 * rejects 99.9999996% of non-degenerate inputs in 2 instructions & 0 extra regs! */
__device__ __forceinline__ bool is_degen_rxp(u140m rxp, u140m x1) {
    if (ECCP131_EXPECT(((rxp.v[0] - x1.v[0]) & MASK28) != P0, 1)) return false;
    return u140_eq_p(sub_pre_28(rxp, x1));
}

__device__ __forceinline__ void sh_store5_vec(uint4 *lo_base, uint32_t *hi_base, uint32_t slot, uint32_t lane, u140m a) {
    uint32_t idx = (slot << 5) + lane;
    lo_base[idx] = make_uint4(a.v[0], a.v[1], a.v[2], a.v[3]);
    hi_base[idx] = a.v[4];
}

__device__ __forceinline__ u140m sh_load5_vec(const uint4 *lo_base, const uint32_t *hi_base, uint32_t slot, uint32_t lane) {
    uint32_t idx = (slot << 5) + lane;
    uint4 lo = lo_base[idx];
    return {{lo.x, lo.y, lo.z, lo.w, hi_base[idx]}};
}

__device__ __noinline__ void emit_event(
    uint32_t idx, uint32_t kind, uint64_t t_val, uint64_t steps_val,
    u140m x_m, u140m y_m, uint32_t max_events,
    EccP131Event * __restrict__ events, RunCounters * __restrict__ counters
) {
    unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
    if (slot < (unsigned long long)max_events) {
        events[slot].walk_idx  = idx;
        events[slot].kind      = kind;
        events[slot].t         = t_val;
        events[slot].steps     = steps_val;
        events[slot].cycle_len = 0u;
        events[slot]._pad      = 0u;
        events[slot].x         = u140_to_u160_packed(mont_reduce28(x_m));
        events[slot].y         = u140_to_u160_packed(mont_reduce28(y_m));
    } else {
        atomicExch(&counters->overflow, 1u);
    }
}

/* ==========================================================================
 * KERNEL 1: DOUBLE-BUFFERED WARP-SPECIALIZED (15+1 M=3) ULTRA-FAST KERNEL
 *
 * Grid: (num_threads / 480) blocks x 512 threads (15 walker warps + 1 inverter warp).
 * Batch: 2 * B_BANK walks per walker thread (Bank 0 = 0..B_BANK-1, Bank 1 = B_BANK..2*B_BANK-1).
 * 15 walker warps form 5 symmetric 3-warp groups ({0,1,2}..{12,13,14}) so the dedicated
 * inverter warp only runs a 5-element batch-inversion tree (saving 9 mont_mul28s/half-step).
 * Shared memory: 99,840 bytes (97.5 KB <= 99 KB sm_120 dynamic SMEM limit):
 *   - sh_tbl    : 256 * 40 B = 10,240 B (rxp_lo, ryp_lo, rxy_hi)
 *   - sh_comm   : 10 * (512 + 128) B = 6,400 B (2 peer slots/group; gr=0 stages in sh_grp)
 *   - sh_grp    : 2 * 5 * (512 + 128) B = 6,400 B (5 group products; merged acc/inv)
 *   - sh_pref_lo: 2 * 5 * 15 * 512 B = 76,800 B (5 vectorized LDS.128/STS.128 prefix slots/bank)
 * ========================================================================== */

static constexpr size_t WS_SMEM_BYTES =
    (size_t)TABLE_LEN * 40u +
    (size_t)(10u + 2u * 5u + 2u * WS_SH_PREF * WS_W_WALK) * 512u +
    (size_t)(10u + 2u * 5u) * 128u; /* 99,840 B <= 99 KiB (101,376 B) */

struct BankPrefHiRegs {
    uint32_t r0; /* [0..19]=slot0, [20..23]=slot2>>16, [24..27]=slot3>>16 */
    uint32_t r1; /* [0..19]=slot1, [20..23]=slot4>>16, [24..27]=slot5>>16 */
};

__device__ __forceinline__ uint4 pack_u140_lo16(u140m val) {
    uint32_t h = val.v[4];
    return make_uint4(
        val.v[0] | ((h & 0xfu) << 28),
        val.v[1] | (((h >> 4) & 0xfu) << 28),
        val.v[2] | (((h >> 8) & 0xfu) << 28),
        val.v[3] | (((h >> 12) & 0xfu) << 28)
    );
}

__device__ __forceinline__ u140m unpack_u140_lo16(uint4 lo, uint32_t top4) {
    uint32_t h = (lo.x >> 28) | ((lo.y >> 28) << 4) | ((lo.z >> 28) << 8) | ((lo.w >> 28) << 12) | (top4 << 16);
    return {{lo.x & MASK28, lo.y & MASK28, lo.z & MASK28, lo.w & MASK28, h}};
}

template <int B_BANK>
__device__ __forceinline__ u140m ws_load_pref(
    uint32_t bank, uint32_t p_off, uint32_t slot,
    uint32_t wid, uint32_t lane, uint32_t nthreads, uint32_t wtid,
    const uint4 *sh_pref_lo,
    const uint4 * __restrict__ pref_lo_buf, const uint32_t * __restrict__ pref_hi_buf,
    BankPrefHiRegs phr
) {
    (void)p_off; (void)nthreads; (void)wtid; (void)pref_lo_buf; (void)pref_hi_buf;
    if constexpr (B_BANK - 1 <= (int)WS_SH_PREF) {
        uint32_t lidx = (((bank * WS_SH_PREF + slot) * WS_W_WALK + wid) << 5) + lane;
        uint4 lo = sh_pref_lo[lidx];
        if (slot < 2u) {
            uint32_t hi = ((slot == 0u) ? phr.r0 : phr.r1) & 0xfffffu;
            return {{lo.x, lo.y, lo.z, lo.w, hi}};
        }
        uint32_t top4 = (slot == 2u) ? ((phr.r0 >> 20) & 0xfu)
                      : ((slot == 3u) ? ((phr.r0 >> 24) & 0xfu) : ((phr.r1 >> 20) & 0xfu));
        return unpack_u140_lo16(lo, top4);
    } else {
        if (slot < WS_SH_PREF) {
            uint32_t lidx = (((bank * WS_SH_PREF + slot) * WS_W_WALK + wid) << 5) + lane;
            uint4 lo = sh_pref_lo[lidx];
            if (slot < 2u) {
                uint32_t hi = ((slot == 0u) ? phr.r0 : phr.r1) & 0xfffffu;
                return {{lo.x, lo.y, lo.z, lo.w, hi}};
            }
            uint32_t top4 = (slot == 2u) ? ((phr.r0 >> 20) & 0xfu)
                          : ((slot == 3u) ? ((phr.r0 >> 24) & 0xfu) : ((phr.r1 >> 20) & 0xfu));
            return unpack_u140_lo16(lo, top4);
        }
        uint32_t pidx = p_off + (slot - WS_SH_PREF) * nthreads + wtid;
        uint4 lo = ws_ldg_stream_v4(pref_lo_buf + pidx);
        if constexpr (B_BANK == 7) {
            return unpack_u140_lo16(lo, (phr.r1 >> 24) & 0xfu);
        } else {
            if (slot == 5u) return unpack_u140_lo16(lo, (phr.r1 >> 24) & 0xfu);
            return {{lo.x, lo.y, lo.z, lo.w, ws_ldg_stream_u32(pref_hi_buf + pidx)}};
        }
    }
}

template <int B_BANK>
__device__ __forceinline__ void ws_store_pref(
    uint32_t bank, uint32_t p_off, uint32_t slot,
    uint32_t wid, uint32_t lane, uint32_t nthreads, uint32_t wtid,
    uint4 *sh_pref_lo,
    uint4 * __restrict__ pref_lo_buf, uint32_t * __restrict__ pref_hi_buf,
    BankPrefHiRegs &phr, u140m val
) {
    (void)p_off; (void)nthreads; (void)wtid; (void)pref_lo_buf; (void)pref_hi_buf;
    if constexpr (B_BANK - 1 <= (int)WS_SH_PREF) {
        uint32_t lidx = (((bank * WS_SH_PREF + slot) * WS_W_WALK + wid) << 5) + lane;
        if (slot < 2u) {
            sh_pref_lo[lidx] = make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
            if (slot == 0u) phr.r0 = (phr.r0 & 0xfff00000u) | (val.v[4] & 0xfffffu);
            else            phr.r1 = (phr.r1 & 0xfff00000u) | (val.v[4] & 0xfffffu);
            return;
        }
        sh_pref_lo[lidx] = pack_u140_lo16(val);
        uint32_t top4 = (val.v[4] >> 16) & 0xfu;
        if (slot == 2u)      phr.r0 = (phr.r0 & ~(0xfu << 20)) | (top4 << 20);
        else if (slot == 3u) phr.r0 = (phr.r0 & ~(0xfu << 24)) | (top4 << 24);
        else                 phr.r1 = (phr.r1 & ~(0xfu << 20)) | (top4 << 20);
    } else {
        if (slot < WS_SH_PREF) {
            uint32_t lidx = (((bank * WS_SH_PREF + slot) * WS_W_WALK + wid) << 5) + lane;
            if (slot < 2u) {
                sh_pref_lo[lidx] = make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
                if (slot == 0u) phr.r0 = (phr.r0 & 0xfff00000u) | (val.v[4] & 0xfffffu);
                else            phr.r1 = (phr.r1 & 0xfff00000u) | (val.v[4] & 0xfffffu);
                return;
            }
            sh_pref_lo[lidx] = pack_u140_lo16(val);
            uint32_t top4 = (val.v[4] >> 16) & 0xfu;
            if (slot == 2u)      phr.r0 = (phr.r0 & ~(0xfu << 20)) | (top4 << 20);
            else if (slot == 3u) phr.r0 = (phr.r0 & ~(0xfu << 24)) | (top4 << 24);
            else                 phr.r1 = (phr.r1 & ~(0xfu << 20)) | (top4 << 20);
            return;
        }
        uint32_t pidx = p_off + (slot - WS_SH_PREF) * nthreads + wtid;
        if constexpr (B_BANK == 7) {
            pref_lo_buf[pidx] = pack_u140_lo16(val);
            uint32_t top4 = (val.v[4] >> 16) & 0xfu;
            phr.r1 = (phr.r1 & ~(0xfu << 24)) | (top4 << 24);
        } else {
            if (slot == 5u) {
                pref_lo_buf[pidx] = pack_u140_lo16(val);
                uint32_t top4 = (val.v[4] >> 16) & 0xfu;
                phr.r1 = (phr.r1 & ~(0xfu << 24)) | (top4 << 24);
            } else {
                pref_lo_buf[pidx] = make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
                pref_hi_buf[pidx] = val.v[4];
            }
        }
    }
}

/* Unpacked 5-register prefix high-limb cache for the Pure-Fast WarpSpec kernel:
 * eliminates 100% of pack_u140_lo16 / unpack_u140_lo16 bit-packing ALU ops on
 * SMEM prefix slots 0..4 while keeping B=14's global slot 5 packed in h4[24..27]
 * (0 pref_hi_buf traffic, optimal 124/126-reg scheduling with 0 spills). */
#if ECCP131_WS_UNPACKED_PREF
struct FastPrefHiRegs {
    uint32_t h0, h1, h2, h3, h4;
};

template <int B_BANK>
__device__ __forceinline__ u140m ws_load_pref_fast(
    uint32_t bank, uint32_t p_off, uint32_t slot,
    uint32_t wid, uint32_t lane, uint32_t nthreads, uint32_t wtid,
    const uint4 *sh_pref_lo,
    const uint4 * __restrict__ pref_lo_buf, const uint32_t * __restrict__ pref_hi_buf,
    FastPrefHiRegs phr
) {
    (void)p_off; (void)nthreads; (void)wtid; (void)pref_lo_buf; (void)pref_hi_buf;
    if constexpr (B_BANK - 1 <= (int)WS_SH_PREF) {
        uint32_t base_lidx = (((bank * WS_SH_PREF) * WS_W_WALK + wid) << 5) + lane;
        uint4 lo = sh_pref_lo[base_lidx + slot * (WS_W_WALK << 5)];
        uint32_t hi;
        if constexpr (B_BANK == 5) {
            hi = (slot == 0u) ? phr.h0 : (slot == 1u) ? phr.h1 : (slot == 2u) ? phr.h2 : phr.h3;
        } else {
            hi = (slot == 0u) ? phr.h0 : (slot == 1u) ? phr.h1
               : (slot == 2u) ? phr.h2 : (slot == 3u) ? phr.h3 : phr.h4;
        }
        return {{lo.x, lo.y, lo.z, lo.w, hi}};
    } else {
        if (slot < WS_SH_PREF) {
            uint32_t base_lidx = (((bank * WS_SH_PREF) * WS_W_WALK + wid) << 5) + lane;
            uint4 lo = sh_pref_lo[base_lidx + slot * (WS_W_WALK << 5)];
            uint32_t hi = (slot == 0u) ? phr.h0 : (slot == 1u) ? phr.h1
                        : (slot == 2u) ? phr.h2 : (slot == 3u) ? phr.h3 : (phr.h4 & 0xfffffu);
            return {{lo.x, lo.y, lo.z, lo.w, hi}};
        }
        uint32_t pidx = p_off + (slot - WS_SH_PREF) * nthreads + wtid;
        uint4 lo = ws_ldg_stream_v4(pref_lo_buf + pidx);
        if constexpr (B_BANK == 7) {
            return unpack_u140_lo16(lo, (phr.h4 >> 24) & 0xfu);
        } else {
            if (slot == 5u) return unpack_u140_lo16(lo, (phr.h4 >> 24) & 0xfu);
            return {{lo.x, lo.y, lo.z, lo.w, ws_ldg_stream_u32(pref_hi_buf + pidx)}};
        }
    }
}

template <int B_BANK>
__device__ __forceinline__ void ws_store_pref_fast(
    uint32_t bank, uint32_t p_off, uint32_t slot,
    uint32_t wid, uint32_t lane, uint32_t nthreads, uint32_t wtid,
    uint4 *sh_pref_lo,
    uint4 * __restrict__ pref_lo_buf, uint32_t * __restrict__ pref_hi_buf,
    FastPrefHiRegs &phr, u140m val
) {
    (void)p_off; (void)nthreads; (void)wtid; (void)pref_lo_buf; (void)pref_hi_buf;
    if constexpr (B_BANK - 1 <= (int)WS_SH_PREF) {
        uint32_t base_lidx = (((bank * WS_SH_PREF) * WS_W_WALK + wid) << 5) + lane;
        sh_pref_lo[base_lidx + slot * (WS_W_WALK << 5)] = make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
        if constexpr (B_BANK == 5) {
            if (slot == 0u)      phr.h0 = val.v[4];
            else if (slot == 1u) phr.h1 = val.v[4];
            else if (slot == 2u) phr.h2 = val.v[4];
            else                 phr.h3 = val.v[4];
        } else {
            if (slot == 0u)      phr.h0 = val.v[4];
            else if (slot == 1u) phr.h1 = val.v[4];
            else if (slot == 2u) phr.h2 = val.v[4];
            else if (slot == 3u) phr.h3 = val.v[4];
            else                 phr.h4 = val.v[4];
        }
    } else {
        if (slot < WS_SH_PREF) {
            uint32_t base_lidx = (((bank * WS_SH_PREF) * WS_W_WALK + wid) << 5) + lane;
            sh_pref_lo[base_lidx + slot * (WS_W_WALK << 5)] = make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
            if (slot == 0u)      phr.h0 = val.v[4];
            else if (slot == 1u) phr.h1 = val.v[4];
            else if (slot == 2u) phr.h2 = val.v[4];
            else if (slot == 3u) phr.h3 = val.v[4];
            else                 phr.h4 = (phr.h4 & 0xfff00000u) | (val.v[4] & 0xfffffu);
            return;
        }
        uint32_t pidx = p_off + (slot - WS_SH_PREF) * nthreads + wtid;
        if constexpr (B_BANK == 7) {
            ws_stg_stream_v4(pref_lo_buf + pidx, pack_u140_lo16(val));
            uint32_t top4 = (val.v[4] >> 16) & 0xfu;
            phr.h4 = (phr.h4 & ~(0xfu << 24)) | (top4 << 24);
        } else {
            if (slot == 5u) {
                ws_stg_stream_v4(pref_lo_buf + pidx, pack_u140_lo16(val));
                uint32_t top4 = (val.v[4] >> 16) & 0xfu;
                phr.h4 = (phr.h4 & ~(0xfu << 24)) | (top4 << 24);
            } else {
                ws_stg_stream_v4(pref_lo_buf + pidx, make_uint4(val.v[0], val.v[1], val.v[2], val.v[3]));
                pref_hi_buf[pidx] = val.v[4];
            }
        }
    }
}
#else
using FastPrefHiRegs = BankPrefHiRegs;
template <int B_BANK>
__device__ __forceinline__ u140m ws_load_pref_fast(
    uint32_t bank, uint32_t p_off, uint32_t slot,
    uint32_t wid, uint32_t lane, uint32_t nthreads, uint32_t wtid,
    const uint4 *sh_pref_lo,
    const uint4 * __restrict__ pref_lo_buf, const uint32_t * __restrict__ pref_hi_buf,
    FastPrefHiRegs phr
) {
    return ws_load_pref<B_BANK>(bank, p_off, slot, wid, lane, nthreads, wtid,
                                sh_pref_lo, pref_lo_buf, pref_hi_buf, phr);
}
template <int B_BANK>
__device__ __forceinline__ void ws_store_pref_fast(
    uint32_t bank, uint32_t p_off, uint32_t slot,
    uint32_t wid, uint32_t lane, uint32_t nthreads, uint32_t wtid,
    uint4 *sh_pref_lo,
    uint4 * __restrict__ pref_lo_buf, uint32_t * __restrict__ pref_hi_buf,
    FastPrefHiRegs &phr, u140m val
) {
    ws_store_pref<B_BANK>(bank, p_off, slot, wid, lane, nthreads, wtid,
                          sh_pref_lo, pref_lo_buf, pref_hi_buf, phr, val);
}
#endif

template <int B_BANK>
__device__ __noinline__ uint32_t warpspec_compute_fast_rem(
    uint32_t am, uint32_t b_off, uint32_t nthreads, uint32_t wtid,
    uint32_t rem_steps, uint64_t max_len, const uint64_t * __restrict__ steps_buf
) {
    uint64_t safe = (uint64_t)rem_steps;
    #pragma unroll 1
    for (int i = 0; i < B_BANK; i++) {
        if (!((am >> i) & 1u)) continue;
        uint64_t st = steps_buf[b_off + (uint32_t)i * nthreads + wtid];
        uint64_t dist_max = (st < max_len) ? (max_len - st - 1ULL) : 0ULL;
        uint32_t m = (uint32_t)(st & SNAP_MASK);
        uint64_t dist_snap = (m >= SNAP_WINDOW) ? (uint64_t)((uint32_t)SNAP_MASK - m) : 0ULL;
        uint64_t dist = dist_snap < dist_max ? dist_snap : dist_max;
        if (dist < safe) safe = dist;
    }
    return (uint32_t)safe;
}

struct SlowBankResult {
    u140m acc;
    uint32_t am;
    uint32_t fr;
    uint32_t ds_cur;
    uint32_t steps_added;
    BankPrefHiRegs phr;
};

static constexpr uint32_t WS_DEGEN_FLAG = 1u << 31;

template <int B_BANK>
__device__ __noinline__ void warpspec_flush_dp_events(
    uint32_t dp_mask_ev,
    uint32_t b_off, uint32_t nthreads, uint32_t wtid,
    uint32_t ds_cur, uint32_t max_events,
    const uint4 * __restrict__ x_lo_buf, const uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf, const uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf, uint64_t * __restrict__ snap_buf,
    EccP131Event * __restrict__ events, RunCounters * __restrict__ counters
) {
    #pragma unroll 1
    for (int i = 0; i < B_BANK; i++) {
        if ((dp_mask_ev & (1u << i)) != 0u) {
            uint32_t idx = b_off + (uint32_t)i * nthreads + wtid;
            uint4 xlo = x_lo_buf[idx], ylo = y_lo_buf[idx];
            uint2 xy4 = xy4_buf[idx];
            xy4_buf[idx] = make_uint2(xy4.x, xy4.y & 0x00ffffffu); /* clear active bit */
            u140m x3 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
            u140m y3 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
            uint64_t st_new = steps_buf[idx] + (uint64_t)ds_cur + 1ULL;
            steps_buf[idx] = st_new;
            if ((st_new & SNAP_MASK) == 0ULL) {
                snap_buf[idx] = snap_tag28(x3, xy4.x >> 24);
            }
            emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
        }
    }
}

template <int B_BANK, int W_MODE>
__device__ __noinline__ SlowBankResult warpspec_slow_bank(
    uint32_t cur, uint32_t dir, uint32_t wid, uint32_t lane,
    uint32_t b_off, uint32_t p_off, uint32_t nthreads, uint32_t wtid,
    bool fast_step, uint32_t am, uint32_t fr, uint32_t ds_cur,
    u140m inv, BankPrefHiRegs phr,
    uint32_t w, uint64_t dp_mask, uint64_t max_len, uint32_t max_events,
    const uint4 *sh_rxp_lo, const uint4 *sh_ryp_lo, const uint2 *sh_rxy_hi,
    uint4 *sh_pref_lo,
    uint4 * __restrict__ x_lo_buf, uint4 * __restrict__ y_lo_buf, uint2 * __restrict__ xy4_buf,
    const uint64_t * __restrict__ t_buf, uint64_t * __restrict__ steps_buf, uint64_t * __restrict__ snap_buf,
    uint4 * __restrict__ pref_lo_buf, uint32_t * __restrict__ pref_hi_buf,
    EccP131Event * __restrict__ events, CycleItem131 * __restrict__ cycles, RunCounters * __restrict__ counters
) {
    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    constexpr uint32_t FULL_MASK = (1u << B_BANK) - 1u;
    am &= FULL_MASK;
    uint32_t next_degen = 0u;
    u140m acc = one_m;
    uint32_t steps_added = 0u;

    auto load_pref = [&](uint32_t slot) -> u140m {
        return ws_load_pref<B_BANK>(cur, p_off, slot, wid, lane, nthreads, wtid,
                                    sh_pref_lo, pref_lo_buf, pref_hi_buf, phr);
    };
    auto store_pref = [&](uint32_t slot, u140m val) {
        ws_store_pref<B_BANK>(cur, p_off, slot, wid, lane, nthreads, wtid,
                              sh_pref_lo, pref_lo_buf, pref_hi_buf, phr, val);
    };

    if (am == 0u) {
        #pragma unroll 1
        for (int k = 0; k < B_BANK - 1; k++) {
            uint32_t slot = dir ? (uint32_t)k : (uint32_t)(B_BANK - 2 - k);
            store_pref(slot, one_m);
        }
        return {one_m, am, fr, ds_cur, 0u, phr};
    }

    if (fast_step) {
        fr--;
    } else if (ds_cur > 0u) {
        uint64_t ds = (uint64_t)ds_cur;
        #pragma unroll 1
        for (int i = 0; i < B_BANK; i++) {
            if ((am >> i) & 1u) steps_buf[b_off + (uint32_t)i * nthreads + wtid] += ds;
        }
        ds_cur = 0u;
    }

    #pragma unroll 1
    for (int k = 0; k < B_BANK; k++) {
        uint32_t i = dir ? (uint32_t)k : (uint32_t)(B_BANK - 1 - k);
        uint32_t slot = dir ? (uint32_t)k : (uint32_t)(B_BANK - 2 - k);
        u140m d_new = one_m;

        if ((am >> i) & 1u) {
            uint32_t idx = b_off + i * nthreads + wtid;
            uint2 xy4 = ws_ldg_stream_v2(xy4_buf + idx);
            uint4 xlo = ws_ldg_stream_v4(x_lo_buf + idx);
            uint4 ylo = ws_ldg_stream_v4(y_lo_buf + idx);
            u140m di;
            if (k + 1 < B_BANK) {
                di = mont_mul28(inv, load_pref(slot));
            } else {
                di = inv;
            }
            uint32_t j = xy4.x >> 24;
            u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
            u140m y1 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
            uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
            uint2 rhi = sh_rxy_hi[j];
            u140m rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, rhi.x}};
            u140m ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, rhi.y}};
            bool is_degen = is_degen_rxp(rxp, x1);
            if (k + 1 < B_BANK && !is_degen) {
                inv = mont_mul28(inv, sub_pre_28(rxp, x1));
            }

            if (is_degen) {
                am &= ~(1u << i);
                xy4_buf[idx] = make_uint2(xy4.x, y1.v[4]);
                uint64_t cur_st = steps_buf[idx] + (uint64_t)ds_cur;
                steps_buf[idx] = cur_st;
                emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, x1, y1, max_events, events, counters);
            } else {
                u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                y3 = sub_if_ge_p(y3);
                if (ECCP131_EXPECT(y3.v[4] >= P4, 0)) y3 = sub_if_ge_p(y3);
                bool neg = (y3.v[0] & 1u) != 0u;
                if (neg) y3 = mod_neg28_nz(y3);

                uint32_t jn = branch_index28_t<W_MODE>(x3, w);
                if (neg && jn == j) {
                    if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                    jn = (j + 1u) & TABLE_MASK;
                }

                steps_added++;
                x_lo_buf[idx] = make_uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                y_lo_buf[idx] = make_uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

                bool hit_dp = is_dp28_t<W_MODE>(x3, dp_mask);
                bool stay_active = true;
                if (fast_step) {
                    if (hit_dp) {
                        stay_active = false;
                        uint64_t st_new = steps_buf[idx] + (uint64_t)ds_cur + 1ULL;
                        steps_buf[idx] = st_new;
                        emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                    }
                } else {
                    uint64_t st_new = steps_buf[idx] + 1ULL;
                    steps_buf[idx] = st_new;
                    uint32_t m = (uint32_t)(st_new & SNAP_MASK);
                    uint64_t stag = snap_tag28(x3, jn);
                    bool hit_cycle = false;
                    if (m == 0u) {
                        snap_buf[idx] = stag;
                    } else if (m <= SNAP_WINDOW && stag == snap_buf[idx]) {
                        hit_cycle = true;
                    }
                    if (hit_dp) {
                        stay_active = false;
                        emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                    } else if (hit_cycle) {
                        stay_active = false;
                        unsigned long long cslot = atomicAdd(&counters->cycle_count, 1ULL);
                        cycles[cslot].walk_idx = idx;
                        cycles[cslot].cycle_len = m;
                    } else if (st_new >= max_len) {
                        stay_active = false;
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                    }
                }

                if (stay_active) {
                    xy4_buf[idx] = make_uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
                    uint4 lo = sh_rxp_lo[jn];
                    u140m rxp_n = {{lo.x, lo.y, lo.z, lo.w, sh_rxy_hi[jn].x}};
                    d_new = sub_pre_28(rxp_n, x3);
                    if (u140_eq_p(d_new)) {
                        next_degen = WS_DEGEN_FLAG;
                        d_new = one_m;
                    }
                } else {
                    am &= ~(1u << i);
                    xy4_buf[idx] = make_uint2(x3.v[4] | (jn << 24), y3.v[4]);
                }
            }
        }
        acc = (k == 0) ? d_new : mont_mul28(acc, d_new);
        if (k + 1 < B_BANK) store_pref(slot, acc);
    }
    if (fast_step) ds_cur++;
    return {acc, am | next_degen, fr, ds_cur, steps_added, phr};
}

template <int B_BANK, int W_MODE>
__global__ __launch_bounds__(WS_CTA_THREADS, 1)
void eccp131_walk_warpspec_kernel(
    EccP131Params params,
    const DeviceTable131 * __restrict__ g_tbl,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    uint4 * __restrict__ pref_lo_buf,
    uint32_t * __restrict__ pref_hi_buf,
    EccP131Event * __restrict__ events,
    CycleItem131 * __restrict__ cycles,
    RunCounters * __restrict__ counters
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    extern __shared__ uint32_t smem[];
    constexpr uint32_t N_GRP      = 5u;  /* 5 symmetric 3-warp groups (0..14) */
    constexpr uint32_t COMM_SLOTS = 10u; /* 2 peer slots per group (gr=0 stages in sh_grp!) */
    constexpr uint32_t TBL_WORDS  = TABLE_LEN * 10u;

    uint32_t *sh_tbl_raw = smem;
    uint4    *sh_comm_lo = reinterpret_cast<uint4 *>(sh_tbl_raw + TBL_WORDS);
    uint4    *sh_grp_lo  = sh_comm_lo + COMM_SLOTS * 32u;
    uint4    *sh_pref_lo = sh_grp_lo  + (2u * N_GRP) * 32u;
    uint32_t *sh_comm_hi = reinterpret_cast<uint32_t *>(sh_pref_lo + (2u * WS_SH_PREF * WS_W_WALK) * 32u);
    uint32_t *sh_grp_hi  = sh_comm_hi + COMM_SLOTS * 32u;

    uint4 *sh_rxp_lo = reinterpret_cast<uint4 *>(sh_tbl_raw);
    uint4 *sh_ryp_lo = sh_rxp_lo + TABLE_LEN;
    uint2 *sh_rxy_hi = reinterpret_cast<uint2 *>(sh_ryp_lo + TABLE_LEN);

    if (threadIdx.x < TABLE_LEN) {
        sh_rxp_lo[threadIdx.x] = g_tbl->rxp_lo[threadIdx.x];
        /* Pre-bias ry_p by +p in excess-borrow 28-bit form for borrow-free sub_red_28(ryp, y1). */
        uint4 ryp_in = g_tbl->ryp_lo[threadIdx.x];
        uint2 hi_in  = g_tbl->rxy_hi[threadIdx.x];
        uint32_t s, c = 0u;
        s = ryp_in.x + P0;      uint32_t r0 = s & MASK28; c = s >> 28;
        s = ryp_in.y + P1 + c;  uint32_t r1 = s & MASK28; c = s >> 28;
        s = ryp_in.z + P2 + c;  uint32_t r2 = s & MASK28; c = s >> 28;
        s = ryp_in.w + P3 + c;  uint32_t r3 = s & MASK28; c = s >> 28;
        uint32_t r4 = hi_in.y + P4 + c;
        sh_ryp_lo[threadIdx.x] = make_uint4(r0 + (1u << 28),
                                            r1 - 1u + (1u << 28),
                                            r2 - 1u + (1u << 28),
                                            r3 - 1u + (1u << 28));
        sh_rxy_hi[threadIdx.x] = make_uint2(hi_in.x, r4 - 1u);
    }
    __syncthreads();

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_half_steps = params.num_steps * 2u;

    const uint32_t nthreads = params.num_threads;
    const uint32_t wtid = blockIdx.x * WS_WALKER_THREADS + wid * 32u + lane;
    const uint32_t bank_stride = (uint32_t)B_BANK * nthreads;
    constexpr uint32_t G_PREF_SLOTS = (B_BANK - 1 > (int)WS_SH_PREF) ? (uint32_t)(B_BANK - 1 - WS_SH_PREF) : 1u;
    const uint32_t pref_bank_stride = G_PREF_SLOTS * nthreads;

    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    const uint32_t w = params.w;
    const uint64_t dp_mask = params.dp_mask;
    const uint64_t max_len = params.max_len;
    const uint32_t max_events = params.max_events;
    constexpr uint32_t FULL_MASK = (1u << B_BANK) - 1u;

    const uint32_t grp = wid / 3u;
    const uint32_t gr = wid - grp * 3u;

    auto load_rxp_only = [&](uint32_t j) -> u140m {
        uint4 lo = sh_rxp_lo[j];
        uint32_t hi = sh_rxy_hi[j].x;
        return {{lo.x, lo.y, lo.z, lo.w, hi}};
    };
    auto load_rxp_ryp = [&](uint32_t j, u140m &rxp, u140m &ryp) {
        uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
        uint2 hi = sh_rxy_hi[j];
        rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, hi.x}};
        ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, hi.y}};
    };
    BankPrefHiRegs phr0 = {0u, 0u}, phr1 = {0u, 0u};
    u140m pp0 = one_m, pp1 = one_m;

    auto load_pref = [&](uint32_t bank, uint32_t p_off, uint32_t slot, BankPrefHiRegs phr) -> u140m {
        return ws_load_pref<B_BANK>(bank, p_off, slot, wid, lane, nthreads, wtid,
                                    sh_pref_lo, pref_lo_buf, pref_hi_buf, phr);
    };
    auto store_pref = [&](uint32_t bank, uint32_t p_off, uint32_t slot, BankPrefHiRegs &phr, u140m val) {
        ws_store_pref<B_BANK>(bank, p_off, slot, wid, lane, nthreads, wtid,
                              sh_pref_lo, pref_lo_buf, pref_hi_buf, phr, val);
    };
    auto publish_acc = [&](uint32_t bank, u140m acc) {
        const uint32_t gslot = bank * N_GRP + grp;
        const uint32_t c0 = grp * 2u;
        if (gr == 0u)      sh_store5_vec(sh_grp_lo, sh_grp_hi, gslot, lane, acc);
        else if (gr == 1u) sh_store5_vec(sh_comm_lo, sh_comm_hi, c0, lane, acc);
        else               sh_store5_vec(sh_comm_lo, sh_comm_hi, c0 + 1u, lane, acc);
        bar_sync_named(grp + 1u, 96u);
        u140m o1 = (gr == 0u) ? sh_load5_vec(sh_comm_lo, sh_comm_hi, c0, lane)
                              : sh_load5_vec(sh_grp_lo, sh_grp_hi, gslot, lane);
        u140m o2 = (gr == 2u) ? sh_load5_vec(sh_comm_lo, sh_comm_hi, c0, lane)
                              : sh_load5_vec(sh_comm_lo, sh_comm_hi, c0 + 1u, lane);
        u140m pp = mont_mul28(o1, o2); /* gr=0: a1*a2, gr=1: a0*a2, gr=2: a0*a1 */
        bar_sync_named(grp + 1u, 96u); /* ensure gr=1,2 read sh_grp before gr=0 overwrites gslot */
        if (gr == 0u) {
            sh_store5_vec(sh_grp_lo, sh_grp_hi, gslot, lane, mont_mul28(acc, pp));
        }
        if (bank) pp1 = pp; else pp0 = pp;
    };
    auto acquire_inv = [&](uint32_t bank) -> u140m {
        u140m ginv = sh_load5_vec(sh_grp_lo, sh_grp_hi, bank * N_GRP + grp, lane);
        bar_sync_named(grp + 1u, 96u); /* ensure gr=0,1,2 load ginv before gr=0 can overwrite gslot in publish_acc */
        return mont_mul28(ginv, bank ? pp1 : pp0);
    };
    auto invert_bank = [&](uint32_t bank) {
        const uint32_t ab = bank * N_GRP;
        u140m a0 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 0u, lane);
        u140m a1 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 1u, lane);
        u140m a2 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 2u, lane);
        u140m a3 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 3u, lane);
        u140m a4 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 4u, lane);
        u140m p1 = mont_mul28(a0, a1);
        u140m p2 = mont_mul28(p1, a2);
        u140m p3 = mont_mul28(p2, a3);
        u140m rinv = mont_inv28_divsteps_ee(mont_mul28(p3, a4));
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 4u, lane, mont_mul28(rinv, p3)); rinv = mont_mul28(rinv, a4);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 3u, lane, mont_mul28(rinv, p2)); rinv = mont_mul28(rinv, a3);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 2u, lane, mont_mul28(rinv, p1)); rinv = mont_mul28(rinv, a2);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 1u, lane, mont_mul28(rinv, a0)); rinv = mont_mul28(rinv, a1);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 0u, lane, rinv);
    };

    uint32_t act0 = 0u, act1 = 0u;
    uint32_t fast0 = 0u, fast1 = 0u;
    uint32_t def0 = 0u, def1 = 0u;
    unsigned long long local_steps = 0ULL;

    /* Prologue: walker warps (0..14) load active bitmasks & initial forward products for BOTH banks */
    if (wid < WS_W_WALK) {
        for (uint32_t bank = 0u; bank < 2u; bank++) {
            uint32_t b_off = bank * bank_stride;
            uint32_t p_off = bank * pref_bank_stride;
            uint32_t bm = 0u;
            u140m acc = one_m;
            bool has_acc = false;
            #pragma unroll 1
            for (int i = 0; i < B_BANK; i++) {
                uint32_t idx = b_off + (uint32_t)i * nthreads + wtid;
                uint2 xy4 = xy4_buf[idx];
                if ((xy4.y >> 24) & 1u) {
                    bm |= (1u << i);
                    uint4 xlo = x_lo_buf[idx];
                    u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
                    u140m d = sub_pre_28(load_rxp_only(xy4.x >> 24), x1);
                    if (u140_eq_p(d)) {
                        bm |= WS_DEGEN_FLAG;
                    } else {
                        acc = has_acc ? mont_mul28(acc, d) : d;
                        has_acc = true;
                    }
                }
                if (i + 1 < B_BANK) store_pref(bank, p_off, (uint32_t)i, bank ? phr1 : phr0, acc);
            }
            if (bank == 0u) act0 = bm; else act1 = bm;
            publish_acc(bank, acc);
        }
    }
    __syncthreads(); /* initial bank 0 & bank 1 accs ready (single CTA-convergent barrier!) */
    if (wid == WS_W_WALK) {
        invert_bank(0u); /* dedicated inverter warp inverts bank 0 before step 0 */
    }
    __syncthreads(); /* bank 0 inv ready */

    for (uint32_t s = 0u; s < total_half_steps; s++) {
        if (wid < WS_W_WALK) {
            /* === WALKER WARPS (wid = 0..14): update bank (s & 1) === */
            const uint32_t cur = s & 1u;
            const uint32_t dir = (s >> 1) & 1u;
            const uint32_t b_off = cur * bank_stride;
            const uint32_t p_off = cur * pref_bank_stride;

            u140m inv = acquire_inv(cur);
            uint32_t am = cur ? act1 : act0;
            uint32_t fr = cur ? fast1 : fast0;
            uint32_t ds_cur = cur ? def1 : def0;
            BankPrefHiRegs phr = cur ? phr1 : phr0;

            const uint32_t am_slots = am & FULL_MASK;
            if (ECCP131_EXPECT(fr == 0u && ds_cur == 0u && am_slots != 0u, 0)) {
                fr = warpspec_compute_fast_rem<B_BANK>(am_slots, b_off, nthreads, wtid,
                                                       params.num_steps - (s >> 1), max_len, steps_buf);
            }
            const bool fast_step = (am_slots == 0u) || (fr > 0u);
            u140m acc;

            /* Warp-uniform hot path: 100% of warp in fast_step, all active, and ZERO degenerate slots
             * (WS_DEGEN_FLAG in bit 31 of am ensures am == FULL_MASK iff all active && !has_degen). */
            if (ECCP131_EXPECT(__all_sync(0xffffffffu, fast_step && am == FULL_MASK), 1)) {
                fr--;
                uint32_t dp_mask_ev = 0u;
                uint32_t i = dir ? 0u : (uint32_t)(B_BANK - 1);
                const uint32_t di_step = dir ? 1u : 0xffffffffu;
                uint32_t idx = b_off + i * nthreads + wtid;
                const uint32_t idx_step = dir ? nthreads : (0u - nthreads);
                #pragma unroll 1
                for (int k = 0; k < B_BANK; k++) {
                    const uint32_t slot = dir ? i : (i - 1u);
                    const bool has_pref = (k + 1 < B_BANK);

                    /* Issue L1D-bypass + L2-evict_last state loads onto LSU scoreboards BEFORE load_pref +
                     * di = mont_mul28(inv, prev) so ~240+ cycles of IMAD.WIDE compute hide L2 latency. */
                    uint2 xy4 = ws_ldg_stream_v2(xy4_buf + idx);
                    uint4 xlo = ws_ldg_stream_v4(x_lo_buf + idx);
                    uint4 ylo = ws_ldg_stream_v4(y_lo_buf + idx);

                    u140m di;
                    if (has_pref) {
                        u140m prev = load_pref(cur, p_off, slot, phr);
                        di = mont_mul28(inv, prev);
                    } else {
                        di = inv;
                    }

                    uint32_t j = xy4.x >> 24;
                    u140m rxp, ryp;
                    load_rxp_ryp(j, rxp, ryp);
                    u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
                    u140m y1 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
                    if (has_pref) {
                        inv = mont_mul28(inv, sub_pre_28(rxp, x1));
                    }

                    u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                    u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                    u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                    y3 = sub_if_ge_p(y3);
                    if (ECCP131_EXPECT(y3.v[4] >= P4, 0)) y3 = sub_if_ge_p(y3);

                    bool neg = (y3.v[0] & 1u) != 0u;
                    if (neg) y3 = mod_neg28_nz(y3);

                    uint32_t jn = branch_index28_t<W_MODE>(x3, w);
                    if (ECCP131_EXPECT(neg && jn == j, 0)) {
                        if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                        jn = (j + 1u) & TABLE_MASK;
                    }

                    x_lo_buf[idx] = make_uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                    y_lo_buf[idx] = make_uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);
                    xy4_buf[idx]  = make_uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));

                    u140m d_new = sub_pre_28(load_rxp_only(jn), x3);
                    bool maybe_rare = ((W_MODE == 28 || W_MODE == 30 || W_MODE == 32)
                                           ? (x3.v[0] == 0u)
                                           : is_dp28_t<W_MODE>(x3, dp_mask))
                                      || (d_new.v[0] == P0);
                    if (ECCP131_EXPECT(maybe_rare, 0)) {
                        if (is_dp28_t<W_MODE>(x3, dp_mask)) {
                            am &= ~(1u << i);
                            dp_mask_ev |= (1u << i);
                            d_new = one_m;
                        } else if (u140_eq_p(d_new)) {
                            am |= WS_DEGEN_FLAG;
                            d_new = one_m;
                        }
                    }

                    acc = (k == 0) ? d_new : mont_mul28(acc, d_new);
                    if (has_pref) store_pref(cur, p_off, slot, phr, acc);
                    i += di_step;
                    idx += idx_step;
                }
                if (ECCP131_EXPECT(dp_mask_ev != 0u, 0)) {
                    warpspec_flush_dp_events<B_BANK>(
                        dp_mask_ev, b_off, nthreads, wtid,
                        ds_cur, max_events, x_lo_buf, y_lo_buf, xy4_buf,
                        t_buf, steps_buf, snap_buf, events, counters
                    );
                }
                local_steps += (unsigned long long)B_BANK;
                ds_cur++;
            } else {
                SlowBankResult sbr = warpspec_slow_bank<B_BANK, W_MODE>(
                    cur, dir, wid, lane, b_off, p_off, nthreads, wtid,
                    fast_step, am, fr, ds_cur, inv, phr,
                    w, dp_mask, max_len, max_events,
                    sh_rxp_lo, sh_ryp_lo, sh_rxy_hi, sh_pref_lo,
                    x_lo_buf, y_lo_buf, xy4_buf, t_buf, steps_buf, snap_buf,
                    pref_lo_buf, pref_hi_buf, events, cycles, counters
                );
                acc = sbr.acc;
                am = sbr.am;
                fr = sbr.fr;
                ds_cur = sbr.ds_cur;
                phr = sbr.phr;
                local_steps += (unsigned long long)sbr.steps_added;
            }

            if (cur) { act1 = am; fast1 = fr; def1 = ds_cur; phr1 = phr; }
            else     { act0 = am; fast0 = fr; def0 = ds_cur; phr0 = phr; }

            publish_acc(cur, acc);
        } else {
            /* === DEDICATED INVERTER WARP (wid == 15): invert opposite bank === */
            if (s + 1u < total_half_steps) {
                invert_bank((s & 1u) ^ 1u);
            }
        }
        __syncthreads(); /* single CTA-convergent barrier for all 16 warps! */
    }

    /* Epilogue: walker warps flush any remaining deferred steps & total step count */
    if (wid < WS_W_WALK) {
        if (def0 > 0u) {
            uint64_t ds = (uint64_t)def0;
            #pragma unroll 1
            for (int i = 0; i < B_BANK; i++) {
                if ((act0 >> i) & 1u) steps_buf[(uint32_t)i * nthreads + wtid] += ds;
            }
        }
        if (def1 > 0u) {
            uint64_t ds = (uint64_t)def1;
            #pragma unroll 1
            for (int i = 0; i < B_BANK; i++) {
                if ((act1 >> i) & 1u) steps_buf[bank_stride + (uint32_t)i * nthreads + wtid] += ds;
            }
        }
        if (local_steps > 0ULL) {
            atomicAdd(&counters->steps_total, local_steps);
        }
    }
#else
    (void)params; (void)g_tbl; (void)x_lo_buf; (void)y_lo_buf; (void)xy4_buf;
    (void)t_buf; (void)steps_buf; (void)snap_buf; (void)pref_lo_buf; (void)pref_hi_buf;
    (void)events; (void)cycles; (void)counters;
#endif
}

/* ==========================================================================
 * KERNEL 1B: PHASE-LOCKED PURE-FAST WARPSPEC KERNEL (ZERO SNAP/CYCLE LOGIC)
 *
 * Precondition (enforced by host phase tracker in eccp131_cuda_run):
 *   - All active slots start at a common phase ph >= SNAP_WINDOW (mod SNAP_MASK+1)
 *   - (max_len & SNAP_MASK) == 0 so no active slot can reach max_len before m == 0
 *   - params.num_steps <= (SNAP_MASK + 1) - ph (no interior snap boundary crossed)
 * Benefits vs unified kernel:
 *   - Eliminates warpspec_slow_bank / warpspec_compute_fast_rem / fast0/1 / def0/1 /
 *     cycles / snap_buf from the hot loop, freeing ~25-30 registers under the 128-reg
 *     CTA cap and keeping >99.4% of warp-banks on the uniform fast path in multi-hour
 *     production runs (0% cycle-escape phase desync!).
 *   - Uses unpacked 5-register FastPrefHiRegs (0 pack/unpack ALU ops on SMEM slots 2..4).
 *   - Writes snap_buf and checks max_len ONCE in the epilogue when save_snap_on_exit == 1.
 * ========================================================================== */

struct FastPartialBankResult {
    u140m acc;
    uint32_t am;
    uint32_t steps_added;
    FastPrefHiRegs phr;
};

template <int B_BANK, int W_MODE>
__device__ __noinline__ FastPartialBankResult warpspec_fast_partial_bank(
    uint32_t cur, uint32_t dir, uint32_t wid, uint32_t lane,
    uint32_t b_off, uint32_t p_off, uint32_t nthreads, uint32_t wtid,
    uint32_t step_idx, uint32_t am, u140m inv, FastPrefHiRegs phr,
    uint32_t w, uint64_t dp_mask, uint32_t max_events,
    const uint4 *sh_rxp_lo, const uint4 *sh_ryp_lo, const uint2 *sh_rxy_hi,
    uint4 *sh_pref_lo,
    uint4 * __restrict__ x_lo_buf, uint4 * __restrict__ y_lo_buf, uint2 * __restrict__ xy4_buf,
    const uint64_t * __restrict__ t_buf, uint64_t * __restrict__ steps_buf, uint64_t * __restrict__ snap_buf,
    uint4 * __restrict__ pref_lo_buf, uint32_t * __restrict__ pref_hi_buf,
    EccP131Event * __restrict__ events, RunCounters * __restrict__ counters
) {
    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    constexpr uint32_t FULL_MASK = (1u << B_BANK) - 1u;
    const bool no_degen = __all_sync(0xffffffffu, (am & WS_DEGEN_FLAG) == 0u);
    am &= FULL_MASK;
    uint32_t next_degen = 0u;
    u140m acc = one_m;
    uint32_t steps_added = 0u;

    auto load_pref = [&](uint32_t slot) -> u140m {
        return ws_load_pref_fast<B_BANK>(cur, p_off, slot, wid, lane, nthreads, wtid,
                                         sh_pref_lo, pref_lo_buf, pref_hi_buf, phr);
    };
    auto store_pref = [&](uint32_t slot, u140m val) {
        ws_store_pref_fast<B_BANK>(cur, p_off, slot, wid, lane, nthreads, wtid,
                                   sh_pref_lo, pref_lo_buf, pref_hi_buf, phr, val);
    };

    if (__all_sync(0xffffffffu, am == 0u)) {
        #pragma unroll 1
        for (int k = 0; k < B_BANK - 1; k++) {
            uint32_t slot = dir ? (uint32_t)k : (uint32_t)(B_BANK - 2 - k);
            store_pref(slot, one_m);
        }
        return {one_m, 0u, 0u, phr};
    }

    /* Fast predicated non-divergent path for DP-depleted warps (no_degen == true):
     * keeps active lanes at full unrolled streaming speed so a single DP hit in one
     * warp no longer turns its CTA into a straggler that stalls all other SMs. */
    if (ECCP131_EXPECT(no_degen, 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint64_t l2_pol = ws_l2_evict_last_policy();
        asm volatile("" : "+l"(l2_pol) :: "memory");
#else
        uint64_t l2_pol = 0ULL;
#endif
        uint32_t dp_mask_ev = 0u;
        uint32_t idx = b_off + (dir ? 0u : (uint32_t)(B_BANK - 1)) * nthreads + wtid;
        const uint32_t idx_step = dir ? nthreads : (0u - nthreads);
#if ECCP131_WS_UNPACKED_PREF
        constexpr bool direct_smem = (B_BANK - 1 <= (int)WS_SH_PREF);
        uint4 *pref_ptr = nullptr;
        int32_t pref_step = 0;
        (void)pref_ptr;
        (void)pref_step;
        if constexpr (direct_smem) {
            static_assert(B_BANK == 5 || B_BANK == 6,
                          "direct_smem unpacked prefix path expects B_BANK in {5, 6}");
            pref_ptr = sh_pref_lo + (((cur * WS_SH_PREF) * WS_W_WALK + wid) << 5) + lane
                       + (dir ? 0u : (uint32_t)(B_BANK - 2) * (WS_W_WALK << 5));
            pref_step = dir ? (int32_t)(WS_W_WALK << 5) : -(int32_t)(WS_W_WALK << 5);
        }
#endif
        steps_added = __popc(am);
        #pragma unroll
        for (int k = 0; k < B_BANK; k++) {
            const uint32_t ii = dir ? (uint32_t)k : (uint32_t)(B_BANK - 1 - k);
            const uint32_t slot = dir ? (uint32_t)k : (uint32_t)(B_BANK - 2 - k);
            (void)slot;
            const bool has_pref = (k + 1 < B_BANK);
            const bool is_act = ((am >> ii) & 1u) != 0u;

            uint2 xy4 = ws_ldg_stream_v2_pol(xy4_buf + idx, l2_pol);
            uint4 xlo = ws_ldg_stream_v4_pol(x_lo_buf + idx, l2_pol);
            uint4 ylo = ws_ldg_stream_v4_pol(y_lo_buf + idx, l2_pol);
            uint32_t idx_next = idx + idx_step;

            u140m di;
            if (has_pref) {
                u140m prev;
#if ECCP131_WS_UNPACKED_PREF
                if constexpr (direct_smem) {
                    uint4 lo = *pref_ptr;
                    uint32_t hi;
                    if constexpr (B_BANK == 6) {
                        hi = (k == 0) ? (dir ? phr.h0 : phr.h4)
                           : (k == 1) ? (dir ? phr.h1 : phr.h3)
                           : (k == 2) ? phr.h2
                           : (k == 3) ? (dir ? phr.h3 : phr.h1)
                                      : (dir ? phr.h4 : phr.h0);
                    } else {
                        hi = (k == 0) ? (dir ? phr.h0 : phr.h3)
                           : (k == 1) ? (dir ? phr.h1 : phr.h2)
                           : (k == 2) ? (dir ? phr.h2 : phr.h1)
                                      : (dir ? phr.h3 : phr.h0);
                    }
                    prev = {{lo.x, lo.y, lo.z, lo.w, hi}};
                } else {
                    prev = load_pref(slot);
                }
#else
                prev = load_pref(slot);
#endif
                di = mont_mul28(inv, prev);
            } else {
                di = inv;
            }

            uint32_t j = xy4.x >> 24;
            uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
            uint2 rhi = sh_rxy_hi[j];
            u140m rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, rhi.x}};
            u140m ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, rhi.y}};
            u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
            u140m y1 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
            if (has_pref) {
                u140m inv_n = mont_mul28(inv, sub_pre_28(rxp, x1));
                inv.v[0] = is_act ? inv_n.v[0] : inv.v[0];
                inv.v[1] = is_act ? inv_n.v[1] : inv.v[1];
                inv.v[2] = is_act ? inv_n.v[2] : inv.v[2];
                inv.v[3] = is_act ? inv_n.v[3] : inv.v[3];
                inv.v[4] = is_act ? inv_n.v[4] : inv.v[4];
            }

            u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
            u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
            u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
            y3 = sub_if_ge_p(y3);
            if (ECCP131_EXPECT((y3.v[4] > P4) || (y3.v[4] == P4 && y3.v[3] >= P3), 0)) y3 = sub_if_ge_p(y3);

            bool neg = (y3.v[0] & 1u) != 0u;
            {
                u140m yn = mod_neg28_nz(y3);
                y3.v[0] = neg ? yn.v[0] : y3.v[0];
                y3.v[1] = neg ? yn.v[1] : y3.v[1];
                y3.v[2] = neg ? yn.v[2] : y3.v[2];
                y3.v[3] = neg ? yn.v[3] : y3.v[3];
                y3.v[4] = neg ? yn.v[4] : y3.v[4];
            }
            uint32_t jn = branch_index28_t<W_MODE>(x3, w);
            if (ECCP131_EXPECT(is_act && neg && jn == j, 0)) {
                if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                jn = (j + 1u) & TABLE_MASK;
            }
            if (ECCP131_EXPECT(is_act, 1)) {
                ws_stg_stream_v4_pol(x_lo_buf + idx, make_uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]), l2_pol);
                ws_stg_stream_v4_pol(y_lo_buf + idx, make_uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]), l2_pol);
                ws_stg_stream_v2_pol(xy4_buf + idx,  make_uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24)), l2_pol);
            }

            uint4 nlo = sh_rxp_lo[jn];
            u140m d_new = sub_pre_28({{nlo.x, nlo.y, nlo.z, nlo.w, sh_rxy_hi[jn].x}}, x3);
            if (ECCP131_EXPECT(!is_act, 0)) {
                d_new = one_m;
            } else {
                bool maybe_rare = ((W_MODE == 28 || W_MODE == 30 || W_MODE == 32)
                                       ? (x3.v[0] == 0u)
                                       : is_dp28_t<W_MODE>(x3, dp_mask))
                                  || (d_new.v[0] == P0);
                if (ECCP131_EXPECT(maybe_rare, 0)) {
                    if (is_dp28_t<W_MODE>(x3, dp_mask)) {
                        am &= ~(1u << ii);
                        dp_mask_ev |= (1u << ii);
                        d_new = one_m;
                    } else if (u140_eq_p(d_new)) {
                        next_degen = WS_DEGEN_FLAG;
                        d_new = one_m;
                    }
                }
            }
            acc = (k == 0) ? d_new : mont_mul28(acc, d_new);
            if (has_pref) {
#if ECCP131_WS_UNPACKED_PREF
                if constexpr (direct_smem) {
                    *pref_ptr = make_uint4(acc.v[0], acc.v[1], acc.v[2], acc.v[3]);
                    if constexpr (B_BANK == 6) {
                        if (k == 0)      { if (dir) phr.h0 = acc.v[4]; else phr.h4 = acc.v[4]; }
                        else if (k == 1) { if (dir) phr.h1 = acc.v[4]; else phr.h3 = acc.v[4]; }
                        else if (k == 2) { phr.h2 = acc.v[4]; }
                        else if (k == 3) { if (dir) phr.h3 = acc.v[4]; else phr.h1 = acc.v[4]; }
                        else             { if (dir) phr.h4 = acc.v[4]; else phr.h0 = acc.v[4]; }
                    } else {
                        if (k == 0)      { if (dir) phr.h0 = acc.v[4]; else phr.h3 = acc.v[4]; }
                        else if (k == 1) { if (dir) phr.h1 = acc.v[4]; else phr.h2 = acc.v[4]; }
                        else if (k == 2) { if (dir) phr.h2 = acc.v[4]; else phr.h1 = acc.v[4]; }
                        else             { if (dir) phr.h3 = acc.v[4]; else phr.h0 = acc.v[4]; }
                    }
                    if (k + 2 < B_BANK) pref_ptr += pref_step;
                } else {
                    store_pref(slot, acc);
                }
#else
                store_pref(slot, acc);
#endif
            }
            idx = idx_next;
        }
        asm volatile("" ::: "memory");
        if (ECCP131_EXPECT(dp_mask_ev != 0u, 0)) {
            warpspec_flush_dp_events<B_BANK>(
                dp_mask_ev, b_off, nthreads, wtid,
                step_idx, max_events, x_lo_buf, y_lo_buf, xy4_buf,
                t_buf, steps_buf, snap_buf, events, counters
            );
        }
        return {acc, am | next_degen, steps_added, phr};
    }

    /* Rare degenerate fallback (WS_DEGEN_FLAG set on at least one lane in the warp) */
    #pragma unroll 1
    for (int k = 0; k < B_BANK; k++) {
        uint32_t i = dir ? (uint32_t)k : (uint32_t)(B_BANK - 1 - k);
        uint32_t slot = dir ? (uint32_t)k : (uint32_t)(B_BANK - 2 - k);
        u140m d_new = one_m;

        if ((am >> i) & 1u) {
            uint32_t idx = b_off + i * nthreads + wtid;
            uint2 xy4 = ws_ldg_stream_v2(xy4_buf + idx);
            uint4 xlo = ws_ldg_stream_v4(x_lo_buf + idx);
            uint4 ylo = ws_ldg_stream_v4(y_lo_buf + idx);
            u140m di = (k + 1 < B_BANK) ? mont_mul28(inv, load_pref(slot)) : inv;

            uint32_t j = xy4.x >> 24;
            u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
            u140m y1 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
            uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
            uint2 rhi = sh_rxy_hi[j];
            u140m rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, rhi.x}};
            u140m ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, rhi.y}};
            bool is_degen = is_degen_rxp(rxp, x1);
            if (k + 1 < B_BANK && !is_degen) {
                inv = mont_mul28(inv, sub_pre_28(rxp, x1));
            }

            if (is_degen) {
                am &= ~(1u << i);
                xy4_buf[idx] = make_uint2(xy4.x, y1.v[4]);
                uint64_t cur_st = steps_buf[idx] + (uint64_t)step_idx;
                steps_buf[idx] = cur_st;
                emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, x1, y1, max_events, events, counters);
            } else {
                u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                y3 = sub_if_ge_p(y3);
                if (ECCP131_EXPECT(y3.v[4] >= P4, 0)) y3 = sub_if_ge_p(y3);
                bool neg = (y3.v[0] & 1u) != 0u;
                if (neg) y3 = mod_neg28_nz(y3);

                uint32_t jn = branch_index28_t<W_MODE>(x3, w);
                if (neg && jn == j) {
                    if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                    jn = (j + 1u) & TABLE_MASK;
                }

                steps_added++;
                x_lo_buf[idx] = make_uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                y_lo_buf[idx] = make_uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

                if (ECCP131_EXPECT(is_dp28_t<W_MODE>(x3, dp_mask), 0)) {
                    am &= ~(1u << i);
                    xy4_buf[idx] = make_uint2(x3.v[4] | (jn << 24), y3.v[4]);
                    uint64_t st_new = steps_buf[idx] + (uint64_t)step_idx + 1ULL;
                    steps_buf[idx] = st_new;
                    if ((st_new & SNAP_MASK) == 0ULL) {
                        snap_buf[idx] = snap_tag28(x3, jn);
                    }
                    emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                } else {
                    xy4_buf[idx] = make_uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
                    uint4 lo = sh_rxp_lo[jn];
                    u140m rxp_n = {{lo.x, lo.y, lo.z, lo.w, sh_rxy_hi[jn].x}};
                    d_new = sub_pre_28(rxp_n, x3);
                    if (u140_eq_p(d_new)) {
                        next_degen = WS_DEGEN_FLAG;
                        d_new = one_m;
                    }
                }
            }
        }
        acc = (k == 0) ? d_new : mont_mul28(acc, d_new);
        if (k + 1 < B_BANK) store_pref(slot, acc);
    }
    return {acc, am | next_degen, steps_added, phr};
}

template <int B_BANK, int W_MODE>
__global__ __launch_bounds__(WS_CTA_THREADS, 1)
void eccp131_walk_warpspec_fast_kernel(
    EccP131Params params,
    uint32_t save_snap_on_exit,
    const DeviceTable131 * __restrict__ g_tbl,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    const uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    uint4 * __restrict__ pref_lo_buf,
    uint32_t * __restrict__ pref_hi_buf,
    EccP131Event * __restrict__ events,
    RunCounters * __restrict__ counters
) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
    extern __shared__ uint32_t smem[];
    constexpr uint32_t N_GRP      = 5u;
    constexpr uint32_t COMM_SLOTS = 10u;
    constexpr uint32_t TBL_WORDS  = TABLE_LEN * 10u;

    uint32_t *sh_tbl_raw = smem;
    uint4    *sh_comm_lo = reinterpret_cast<uint4 *>(sh_tbl_raw + TBL_WORDS);
    uint4    *sh_grp_lo  = sh_comm_lo + COMM_SLOTS * 32u;
    uint4    *sh_pref_lo = sh_grp_lo  + (2u * N_GRP) * 32u;
    uint32_t *sh_comm_hi = reinterpret_cast<uint32_t *>(sh_pref_lo + (2u * WS_SH_PREF * WS_W_WALK) * 32u);
    uint32_t *sh_grp_hi  = sh_comm_hi + COMM_SLOTS * 32u;

    uint4 *sh_rxp_lo = reinterpret_cast<uint4 *>(sh_tbl_raw);
    uint4 *sh_ryp_lo = sh_rxp_lo + TABLE_LEN;
    uint2 *sh_rxy_hi = reinterpret_cast<uint2 *>(sh_ryp_lo + TABLE_LEN);

    if (threadIdx.x < TABLE_LEN) {
        sh_rxp_lo[threadIdx.x] = g_tbl->rxp_lo[threadIdx.x];
        /* Pre-bias ry_p by +p in excess-borrow 28-bit form for borrow-free sub_red_28(ryp, y1). */
        uint4 ryp_in = g_tbl->ryp_lo[threadIdx.x];
        uint2 hi_in  = g_tbl->rxy_hi[threadIdx.x];
        uint32_t s, c = 0u;
        s = ryp_in.x + P0;      uint32_t r0 = s & MASK28; c = s >> 28;
        s = ryp_in.y + P1 + c;  uint32_t r1 = s & MASK28; c = s >> 28;
        s = ryp_in.z + P2 + c;  uint32_t r2 = s & MASK28; c = s >> 28;
        s = ryp_in.w + P3 + c;  uint32_t r3 = s & MASK28; c = s >> 28;
        uint32_t r4 = hi_in.y + P4 + c;
        sh_ryp_lo[threadIdx.x] = make_uint4(r0 + (1u << 28),
                                            r1 - 1u + (1u << 28),
                                            r2 - 1u + (1u << 28),
                                            r3 - 1u + (1u << 28));
        sh_rxy_hi[threadIdx.x] = make_uint2(hi_in.x, r4 - 1u);
    }
    __syncthreads();

    const uint32_t wid = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_half_steps = params.num_steps * 2u;

    const uint32_t nthreads = params.num_threads;
    const uint32_t wtid = blockIdx.x * WS_WALKER_THREADS + wid * 32u + lane;
    const uint32_t bank_stride = (uint32_t)B_BANK * nthreads;
    constexpr uint32_t G_PREF_SLOTS = (B_BANK - 1 > (int)WS_SH_PREF) ? (uint32_t)(B_BANK - 1 - WS_SH_PREF) : 1u;
    const uint32_t pref_bank_stride = G_PREF_SLOTS * nthreads;

    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    const uint32_t w = params.w;
    const uint64_t dp_mask = params.dp_mask;
    const uint32_t max_events = params.max_events;
    constexpr uint32_t FULL_MASK = (1u << B_BANK) - 1u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t l2_pol = ws_l2_evict_last_policy();
#else
    uint64_t l2_pol = 0ULL;
#endif

    const uint32_t grp = wid / 3u;
    const uint32_t gr = wid - grp * 3u;

    auto load_rxp_only = [&](uint32_t j) -> u140m {
        uint4 lo = sh_rxp_lo[j];
        uint32_t hi = sh_rxy_hi[j].x;
        return {{lo.x, lo.y, lo.z, lo.w, hi}};
    };
    auto load_rxp_ryp = [&](uint32_t j, u140m &rxp, u140m &ryp) {
        uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
        uint2 hi = sh_rxy_hi[j];
        rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, hi.x}};
        ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, hi.y}};
    };
    FastPrefHiRegs phr0 = {}, phr1 = {};
    u140m pp0 = one_m, pp1 = one_m;

    auto load_pref = [&](uint32_t bank, uint32_t p_off, uint32_t slot, FastPrefHiRegs phr) -> u140m {
        return ws_load_pref_fast<B_BANK>(bank, p_off, slot, wid, lane, nthreads, wtid,
                                         sh_pref_lo, pref_lo_buf, pref_hi_buf, phr);
    };
    (void)load_pref;
    auto store_pref = [&](uint32_t bank, uint32_t p_off, uint32_t slot, FastPrefHiRegs &phr, u140m val) {
        ws_store_pref_fast<B_BANK>(bank, p_off, slot, wid, lane, nthreads, wtid,
                                   sh_pref_lo, pref_lo_buf, pref_hi_buf, phr, val);
    };
    auto publish_acc = [&](uint32_t bank, u140m acc) {
        const uint32_t gslot = bank * N_GRP + grp;
        const uint32_t c0 = grp * 2u;
        if (gr == 0u)      sh_store5_vec(sh_grp_lo, sh_grp_hi, gslot, lane, acc);
        else if (gr == 1u) sh_store5_vec(sh_comm_lo, sh_comm_hi, c0, lane, acc);
        else               sh_store5_vec(sh_comm_lo, sh_comm_hi, c0 + 1u, lane, acc);
        bar_sync_named(grp + 1u, 96u);
        u140m o1 = (gr == 0u) ? sh_load5_vec(sh_comm_lo, sh_comm_hi, c0, lane)
                              : sh_load5_vec(sh_grp_lo, sh_grp_hi, gslot, lane);
        u140m o2 = (gr == 2u) ? sh_load5_vec(sh_comm_lo, sh_comm_hi, c0, lane)
                              : sh_load5_vec(sh_comm_lo, sh_comm_hi, c0 + 1u, lane);
        u140m pp = mont_mul28(o1, o2);
        bar_sync_named(grp + 1u, 96u);
        if (gr == 0u) {
            sh_store5_vec(sh_grp_lo, sh_grp_hi, gslot, lane, mont_mul28(acc, pp));
        }
        if (bank) pp1 = pp; else pp0 = pp;
    };
    auto acquire_inv = [&](uint32_t bank) -> u140m {
        u140m ginv = sh_load5_vec(sh_grp_lo, sh_grp_hi, bank * N_GRP + grp, lane);
        bar_sync_named(grp + 1u, 96u);
        return mont_mul28(ginv, bank ? pp1 : pp0);
    };
    auto invert_bank = [&](uint32_t bank) {
        const uint32_t ab = bank * N_GRP;
        u140m a0 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 0u, lane);
        u140m a1 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 1u, lane);
        u140m a2 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 2u, lane);
        u140m a3 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 3u, lane);
        u140m a4 = sh_load5_vec(sh_grp_lo, sh_grp_hi, ab + 4u, lane);
        u140m p1 = mont_mul28(a0, a1);
        u140m p2 = mont_mul28(p1, a2);
        u140m p3 = mont_mul28(p2, a3);
        u140m rinv = mont_inv28_divsteps_ee(mont_mul28(p3, a4));
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 4u, lane, mont_mul28(rinv, p3)); rinv = mont_mul28(rinv, a4);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 3u, lane, mont_mul28(rinv, p2)); rinv = mont_mul28(rinv, a3);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 2u, lane, mont_mul28(rinv, p1)); rinv = mont_mul28(rinv, a2);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 1u, lane, mont_mul28(rinv, a0)); rinv = mont_mul28(rinv, a1);
        sh_store5_vec(sh_grp_lo, sh_grp_hi, ab + 0u, lane, rinv);
    };

    uint32_t act0 = 0u, act1 = 0u;
    unsigned long long local_steps = 0ULL;

    /* Prologue: load active masks & initial forward prefix products for BOTH banks */
    if (wid < WS_W_WALK) {
        for (uint32_t bank = 0u; bank < 2u; bank++) {
            uint32_t b_off = bank * bank_stride;
            uint32_t p_off = bank * pref_bank_stride;
            uint32_t bm = 0u;
            u140m acc = one_m;
            bool has_acc = false;
            #pragma unroll 1
            for (int i = 0; i < B_BANK; i++) {
                uint32_t idx = b_off + (uint32_t)i * nthreads + wtid;
                uint2 xy4 = ws_ldg_stream_v2(xy4_buf + idx);
                if ((xy4.y >> 24) & 1u) {
                    bm |= (1u << i);
                    uint4 xlo = ws_ldg_stream_v4(x_lo_buf + idx);
                    u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
                    u140m d = sub_pre_28(load_rxp_only(xy4.x >> 24), x1);
                    if (u140_eq_p(d)) {
                        bm |= WS_DEGEN_FLAG;
                    } else {
                        acc = has_acc ? mont_mul28(acc, d) : d;
                        has_acc = true;
                    }
                }
                if (i + 1 < B_BANK) store_pref(bank, p_off, (uint32_t)i, bank ? phr1 : phr0, acc);
            }
            if (bank == 0u) act0 = bm; else act1 = bm;
            publish_acc(bank, acc);
        }
    }
    __syncthreads();
    if (wid == WS_W_WALK) {
        invert_bank(0u);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < total_half_steps; s++) {
        if (wid < WS_W_WALK) {
            const uint32_t cur = s & 1u;
            const uint32_t dir = (s >> 1) & 1u;
            const uint32_t b_off = cur * bank_stride;
            const uint32_t p_off = cur * pref_bank_stride;

            u140m inv = acquire_inv(cur);
            uint32_t am = cur ? act1 : act0;
            FastPrefHiRegs phr = cur ? phr1 : phr0;
            u140m acc;

            if (ECCP131_EXPECT(__all_sync(0xffffffffu, am == FULL_MASK), 1)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                /* Epoch-stamp l2_pol with a memory clobber once per s-iteration so non-volatile
                 * ws_ldg_stream_*_pol cannot be CSE'd or hoisted across s iterations/barriers,
                 * while k=0..B_BANK-1 access disjoint idx and stay free to overlap within s. */
                asm volatile("" : "+l"(l2_pol) :: "memory");
#endif
                uint32_t dp_mask_ev = 0u;
                uint32_t idx = b_off + (dir ? 0u : (uint32_t)(B_BANK - 1)) * nthreads + wtid;
                const uint32_t idx_step = dir ? nthreads : (0u - nthreads);
#if ECCP131_WS_UNPACKED_PREF
                constexpr bool direct_smem = (B_BANK - 1 <= (int)WS_SH_PREF);
                uint4 *pref_ptr = nullptr;
                int32_t pref_step = 0;
                (void)pref_ptr;
                (void)pref_step;
                if constexpr (direct_smem) {
                    static_assert(B_BANK == 5 || B_BANK == 6,
                                  "direct_smem unpacked prefix path expects B_BANK in {5, 6}");
                    pref_ptr = sh_pref_lo + (((cur * WS_SH_PREF) * WS_W_WALK + wid) << 5) + lane
                               + (dir ? 0u : (uint32_t)(B_BANK - 2) * (WS_W_WALK << 5));
                    pref_step = dir ? (int32_t)(WS_W_WALK << 5) : -(int32_t)(WS_W_WALK << 5);
                }
#endif
                #pragma unroll
                for (int k = 0; k < B_BANK; k++) {
                    const uint32_t ii = dir ? (uint32_t)k : (uint32_t)(B_BANK - 1 - k);
                    const uint32_t slot = dir ? (uint32_t)k : (uint32_t)(B_BANK - 2 - k);
                    (void)slot;
                    const bool has_pref = (k + 1 < B_BANK);

                    uint2 xy4 = ws_ldg_stream_v2_pol(xy4_buf + idx, l2_pol);
                    uint4 xlo = ws_ldg_stream_v4_pol(x_lo_buf + idx, l2_pol);
                    uint4 ylo = ws_ldg_stream_v4_pol(y_lo_buf + idx, l2_pol);
                    uint32_t idx_next = idx + idx_step;

                    u140m di;
                    if (has_pref) {
                        u140m prev;
#if ECCP131_WS_UNPACKED_PREF
                        if constexpr (direct_smem) {
                            uint4 lo = *pref_ptr;
                            uint32_t hi;
                            if constexpr (B_BANK == 6) {
                                hi = (k == 0) ? (dir ? phr.h0 : phr.h4)
                                   : (k == 1) ? (dir ? phr.h1 : phr.h3)
                                   : (k == 2) ? phr.h2
                                   : (k == 3) ? (dir ? phr.h3 : phr.h1)
                                              : (dir ? phr.h4 : phr.h0);
                            } else {
                                hi = (k == 0) ? (dir ? phr.h0 : phr.h3)
                                   : (k == 1) ? (dir ? phr.h1 : phr.h2)
                                   : (k == 2) ? (dir ? phr.h2 : phr.h1)
                                              : (dir ? phr.h3 : phr.h0);
                            }
                            prev = {{lo.x, lo.y, lo.z, lo.w, hi}};
                        } else {
                            prev = load_pref(cur, p_off, slot, phr);
                        }
#else
                        prev = load_pref(cur, p_off, slot, phr);
#endif
                        di = mont_mul28(inv, prev);
                    } else {
                        di = inv;
                    }

                    uint32_t j = xy4.x >> 24;
                    u140m rxp, ryp;
                    load_rxp_ryp(j, rxp, ryp);
                    u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
                    u140m y1 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
                    if (has_pref) {
                        inv = mont_mul28(inv, sub_pre_28(rxp, x1));
                    }

                    u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                    u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                    u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                    y3 = sub_if_ge_p(y3);
                    if (ECCP131_EXPECT((y3.v[4] > P4) || (y3.v[4] == P4 && y3.v[3] >= P3), 0)) y3 = sub_if_ge_p(y3);

                    bool neg = (y3.v[0] & 1u) != 0u;
                    {
                        u140m yn = mod_neg28_nz(y3);
                        y3.v[0] = neg ? yn.v[0] : y3.v[0];
                        y3.v[1] = neg ? yn.v[1] : y3.v[1];
                        y3.v[2] = neg ? yn.v[2] : y3.v[2];
                        y3.v[3] = neg ? yn.v[3] : y3.v[3];
                        y3.v[4] = neg ? yn.v[4] : y3.v[4];
                    }

                    uint32_t jn = branch_index28_t<W_MODE>(x3, w);
                    if (ECCP131_EXPECT(neg && jn == j, 0)) {
                        if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                        jn = (j + 1u) & TABLE_MASK;
                    }

                    ws_stg_stream_v4_pol(x_lo_buf + idx, make_uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]), l2_pol);
                    ws_stg_stream_v4_pol(y_lo_buf + idx, make_uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]), l2_pol);
                    ws_stg_stream_v2_pol(xy4_buf + idx,  make_uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24)), l2_pol);

                    u140m d_new = sub_pre_28(load_rxp_only(jn), x3);
                    bool maybe_rare = ((W_MODE == 28 || W_MODE == 30 || W_MODE == 32)
                                           ? (x3.v[0] == 0u)
                                           : is_dp28_t<W_MODE>(x3, dp_mask))
                                      || (d_new.v[0] == P0);
                    if (ECCP131_EXPECT(maybe_rare, 0)) {
                        if (is_dp28_t<W_MODE>(x3, dp_mask)) {
                            am &= ~(1u << ii);
                            dp_mask_ev |= (1u << ii);
                            d_new = one_m;
                        } else if (u140_eq_p(d_new)) {
                            am |= WS_DEGEN_FLAG;
                            d_new = one_m;
                        }
                    }

                    acc = (k == 0) ? d_new : mont_mul28(acc, d_new);
                    if (has_pref) {
#if ECCP131_WS_UNPACKED_PREF
                        if constexpr (direct_smem) {
                            *pref_ptr = make_uint4(acc.v[0], acc.v[1], acc.v[2], acc.v[3]);
                            if constexpr (B_BANK == 6) {
                                if (k == 0)      { if (dir) phr.h0 = acc.v[4]; else phr.h4 = acc.v[4]; }
                                else if (k == 1) { if (dir) phr.h1 = acc.v[4]; else phr.h3 = acc.v[4]; }
                                else if (k == 2) { phr.h2 = acc.v[4]; }
                                else if (k == 3) { if (dir) phr.h3 = acc.v[4]; else phr.h1 = acc.v[4]; }
                                else             { if (dir) phr.h4 = acc.v[4]; else phr.h0 = acc.v[4]; }
                            } else {
                                if (k == 0)      { if (dir) phr.h0 = acc.v[4]; else phr.h3 = acc.v[4]; }
                                else if (k == 1) { if (dir) phr.h1 = acc.v[4]; else phr.h2 = acc.v[4]; }
                                else if (k == 2) { if (dir) phr.h2 = acc.v[4]; else phr.h1 = acc.v[4]; }
                                else             { if (dir) phr.h3 = acc.v[4]; else phr.h0 = acc.v[4]; }
                            }
                            if (k + 2 < B_BANK) pref_ptr += pref_step;
                        } else {
                            store_pref(cur, p_off, slot, phr, acc);
                        }
#else
                        store_pref(cur, p_off, slot, phr, acc);
#endif
                    }
                    idx = idx_next;
                }
                if (ECCP131_EXPECT(dp_mask_ev != 0u, 0)) {
                    asm volatile("" ::: "memory");
                    warpspec_flush_dp_events<B_BANK>(
                        dp_mask_ev, b_off, nthreads, wtid,
                        s >> 1, max_events, x_lo_buf, y_lo_buf, xy4_buf,
                        t_buf, steps_buf, snap_buf, events, counters
                    );
                }
                local_steps += (unsigned long long)B_BANK;
            } else {
                FastPartialBankResult fpr = warpspec_fast_partial_bank<B_BANK, W_MODE>(
                    cur, dir, wid, lane, b_off, p_off, nthreads, wtid,
                    s >> 1, am, inv, phr,
                    w, dp_mask, max_events,
                    sh_rxp_lo, sh_ryp_lo, sh_rxy_hi, sh_pref_lo,
                    x_lo_buf, y_lo_buf, xy4_buf, t_buf, steps_buf, snap_buf,
                    pref_lo_buf, pref_hi_buf, events, counters
                );
                acc = fpr.acc;
                am = fpr.am;
                phr = fpr.phr;
                local_steps += (unsigned long long)fpr.steps_added;
            }

            if (cur) { act1 = am; phr1 = phr; }
            else     { act0 = am; phr0 = phr; }

            publish_acc(cur, acc);
        } else {
            if (s + 1u < total_half_steps) {
                invert_bank((s & 1u) ^ 1u);
            }
        }
        __syncthreads();
    }

    /* Epilogue: flush steps_buf (+ snap_buf & max_len abandon ONCE when landing on m == 0) */
    if (wid < WS_W_WALK) {
        const uint64_t ds = (uint64_t)params.num_steps;
        const uint64_t max_len = params.max_len;
        const uint32_t act_masks[2] = {act0 & FULL_MASK, act1 & FULL_MASK};
        #pragma unroll
        for (uint32_t bank = 0u; bank < 2u; bank++) {
            uint32_t bm = act_masks[bank];
            uint32_t b_off = bank * bank_stride;
            #pragma unroll 1
            for (int i = 0; i < B_BANK; i++) {
                if ((bm >> i) & 1u) {
                    uint32_t idx = b_off + (uint32_t)i * nthreads + wtid;
                    uint64_t st_new = steps_buf[idx] + ds;
                    steps_buf[idx] = st_new;
                    if (save_snap_on_exit != 0u) {
                        uint4 xlo = x_lo_buf[idx];
                        uint2 xy4 = xy4_buf[idx];
                        u140m x3 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
                        uint32_t jn = xy4.x >> 24;
                        snap_buf[idx] = snap_tag28(x3, jn);
                        if (ECCP131_EXPECT(st_new >= max_len, 0)) {
                            uint4 ylo = y_lo_buf[idx];
                            u140m y3 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
                            xy4_buf[idx] = make_uint2(xy4.x, xy4.y & 0x00ffffffu);
                            emit_event(idx, EVENT_ABANDONED, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                        }
                    }
                }
            }
        }
        if (local_steps > 0ULL) {
            atomicAdd(&counters->steps_total, local_steps);
        }
    }
#else
    (void)params; (void)save_snap_on_exit; (void)g_tbl; (void)x_lo_buf; (void)y_lo_buf;
    (void)xy4_buf; (void)t_buf; (void)steps_buf; (void)snap_buf; (void)pref_lo_buf;
    (void)pref_hi_buf; (void)events; (void)counters;
#endif
}

/* ==========================================================================
 * KERNEL 2: GENERAL FALLBACK WALK KERNEL (ARBITRARY num_threads & B)
 * Uses the exact same x_lo/y_lo/xy4 + DeviceTable131 + pref_lo/pref_hi layout!
 * ========================================================================== */

__device__ __forceinline__ void gen_store_pref(
    uint32_t i, uint32_t sh_slots, uint32_t nthreads, uint32_t tid,
    uint32_t * __restrict__ sh_pref,
    uint4 * __restrict__ pref_lo_buf, uint32_t * __restrict__ pref_hi_buf,
    u140m acc
) {
    if (i < sh_slots) {
        uint32_t sb = i * 5u * blockDim.x + threadIdx.x;
        sh_pref[sb]                   = acc.v[0];
        sh_pref[sb + blockDim.x]      = acc.v[1];
        sh_pref[sb + 2u * blockDim.x] = acc.v[2];
        sh_pref[sb + 3u * blockDim.x] = acc.v[3];
        sh_pref[sb + 4u * blockDim.x] = acc.v[4];
    } else {
        uint32_t pidx = (i - sh_slots) * nthreads + tid;
        pref_lo_buf[pidx] = make_uint4(acc.v[0], acc.v[1], acc.v[2], acc.v[3]);
        pref_hi_buf[pidx] = acc.v[4];
    }
}

__device__ __forceinline__ u140m gen_load_pref(
    uint32_t i, uint32_t sh_slots, uint32_t nthreads, uint32_t tid,
    const uint32_t * __restrict__ sh_pref,
    const uint4 * __restrict__ pref_lo_buf, const uint32_t * __restrict__ pref_hi_buf
) {
    if (i < sh_slots) {
        uint32_t sb = i * 5u * blockDim.x + threadIdx.x;
        u140m r = {{
            sh_pref[sb],
            sh_pref[sb + blockDim.x],
            sh_pref[sb + 2u * blockDim.x],
            sh_pref[sb + 3u * blockDim.x],
            sh_pref[sb + 4u * blockDim.x]
        }};
        return r;
    }
    uint32_t pidx = (i - sh_slots) * nthreads + tid;
    uint4 lo = pref_lo_buf[pidx];
    u140m r = {{lo.x, lo.y, lo.z, lo.w, pref_hi_buf[pidx]}};
    return r;
}

__global__ __launch_bounds__(WALK_BLOCK_SIZE, 4)
void eccp131_walk_general_kernel(
    EccP131Params params,
    uint32_t sh_pref_slots,
    const DeviceTable131 * __restrict__ g_tbl,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    uint4 * __restrict__ pref_lo_buf,
    uint32_t * __restrict__ pref_hi_buf,
    EccP131Event * __restrict__ events,
    CycleItem131 * __restrict__ cycles,
    RunCounters * __restrict__ counters
) {
    extern __shared__ uint32_t smem[];
    uint4 *sh_rxp_lo = reinterpret_cast<uint4 *>(smem);
    uint4 *sh_ryp_lo = sh_rxp_lo + TABLE_LEN;
    uint2 *sh_rxy_hi = reinterpret_cast<uint2 *>(sh_ryp_lo + TABLE_LEN);
    uint32_t *sh_pref = smem + TABLE_LEN * 10u;

    for (uint32_t k = threadIdx.x; k < TABLE_LEN; k += blockDim.x) {
        sh_rxp_lo[k] = g_tbl->rxp_lo[k];
        sh_ryp_lo[k] = g_tbl->ryp_lo[k];
        sh_rxy_hi[k] = g_tbl->rxy_hi[k];
    }
    __syncthreads();

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nthreads = params.num_threads;
    if (tid >= nthreads) return;

    const uint32_t B = params.batch_per_thread;
    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    const uint32_t w = params.w;
    const uint64_t dp_mask = params.dp_mask;
    const uint64_t max_len = params.max_len;
    const uint32_t num_steps = params.num_steps;
    const uint32_t max_events = params.max_events;

    auto load_rxp_only = [&](uint32_t j) -> u140m {
        uint4 lo = sh_rxp_lo[j];
        return {{lo.x, lo.y, lo.z, lo.w, sh_rxy_hi[j].x}};
    };
    auto load_rxp_ryp = [&](uint32_t j, u140m &rxp, u140m &ryp) {
        uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
        uint2 hi = sh_rxy_hi[j];
        rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, hi.x}};
        ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, hi.y}};
    };

    const bool use_reg_active = (B <= 32u);
    const uint32_t full_mask = (B >= 32u) ? 0xffffffffu : ((1u << B) - 1u);
    uint32_t active_mask = 0u;
    if (use_reg_active) {
        for (uint32_t i = 0u; i < B; i++) {
            uint2 xy4 = xy4_buf[i * nthreads + tid];
            if (((xy4.y >> 24) & 1u) != 0u) active_mask |= (1u << i);
        }
    }

    unsigned long long local_steps = 0ULL;
    uint32_t deferred_steps = 0u;
    uint32_t fast_remaining = 0u;

    for (uint32_t s = 0u; s < num_steps; s++) {
        if (use_reg_active && active_mask == 0u) break;

        if (fast_remaining == 0u && deferred_steps == 0u) {
            uint64_t safe = (uint64_t)(num_steps - s);
            bool any = false;
            for (uint32_t i = 0u; i < B; i++) {
                uint32_t idx = i * nthreads + tid;
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
                if (!is_act) continue;
                any = true;
                uint64_t st = steps_buf[idx];
                uint64_t dist_max = (st < max_len) ? (max_len - st - 1ULL) : 0ULL;
                uint32_t m = (uint32_t)(st & SNAP_MASK);
                uint64_t dist_snap = (m >= SNAP_WINDOW) ? (uint64_t)((uint32_t)SNAP_MASK - m) : 0ULL;
                uint64_t dist = dist_snap < dist_max ? dist_snap : dist_max;
                if (dist < safe) safe = dist;
            }
            if (!any) break;
            fast_remaining = (uint32_t)safe;
        }

        const bool fast_step = (fast_remaining > 0u);
        if (fast_step) fast_remaining--;
        const bool all_act = use_reg_active && (active_mask == full_mask);

        if (!fast_step && deferred_steps > 0u) {
            for (uint32_t i = 0u; i < B; i++) {
                uint32_t idx = i * nthreads + tid;
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
                if (is_act) steps_buf[idx] += (uint64_t)deferred_steps;
            }
            deferred_steps = 0u;
        }

        u140m acc = one_m;
        bool any_active = all_act;
        bool has_acc = false;

        #pragma unroll 1
        for (uint32_t i = 0u; i < B; i++) {
            uint32_t idx = i * nthreads + tid;
            uint2 xy4 = xy4_buf[idx];
            if (!all_act) {
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (((xy4.y >> 24) & 1u) != 0u);
                if (!is_act) {
                    if (i + 1u < B) gen_store_pref(i, sh_pref_slots, nthreads, tid, sh_pref, pref_lo_buf, pref_hi_buf, acc);
                    continue;
                }
                any_active = true;
            }
            uint4 xlo = x_lo_buf[idx];
            u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
            u140m d = sub_pre_28(load_rxp_only(xy4.x >> 24), x1);
            if (!u140_eq_p(d)) {
                acc = has_acc ? mont_mul28(acc, d) : d;
                has_acc = true;
            }
            if (i + 1u < B) gen_store_pref(i, sh_pref_slots, nthreads, tid, sh_pref, pref_lo_buf, pref_hi_buf, acc);
        }

        if (!any_active) break;

        u140m inv = mont_inv28_divsteps_ee(acc);

        #pragma unroll 1
        for (int i = (int)B - 1; i >= 0; i--) {
            uint32_t idx = (uint32_t)i * nthreads + tid;
            uint2 xy4 = xy4_buf[idx];
            if (!all_act) {
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (((xy4.y >> 24) & 1u) != 0u);
                if (!is_act) continue;
            }
            uint32_t j = xy4.x >> 24;
            uint4 xlo = x_lo_buf[idx];
            uint4 ylo = y_lo_buf[idx];
            u140m x1 = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
            u140m y1 = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
            u140m rxp, ryp;
            load_rxp_ryp(j, rxp, ryp);
            u140m d_old = sub_pre_28(rxp, x1);
            bool is_degen = u140_eq_p(d_old);

            u140m di;
            if (i > 0) {
                u140m prev_pref = gen_load_pref((uint32_t)(i - 1), sh_pref_slots, nthreads, tid, sh_pref, pref_lo_buf, pref_hi_buf);
                di = mont_mul28(inv, prev_pref);
                if (!is_degen) inv = mont_mul28(inv, d_old);
            } else {
                di = inv;
            }

            if (is_degen) {
                if (use_reg_active) active_mask &= ~(1u << i);
                xy4_buf[idx] = make_uint2(xy4.x, y1.v[4]);
                uint64_t cur_st = steps_buf[idx] + (uint64_t)deferred_steps;
                steps_buf[idx] = cur_st;
                emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, x1, y1, max_events, events, counters);
                continue;
            }

            u140m lam = mont_mul28(sub_pre_28(ryp, y1), di);
            u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
            u140m y3 = mont_mul_sub_p_28(lam, sub_p_28(x1, x3), y1);
            y3 = sub_if_ge_p(y3);
            if (ECCP131_EXPECT(y3.v[4] >= P4, 0)) y3 = sub_if_ge_p(y3);

            bool neg = (y3.v[0] & 1u) != 0u;
            if (neg) y3 = mod_neg28_nz(y3);

            uint32_t jn = branch_index28(x3, w);
            if (neg && jn == j) {
                if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                jn = (j + 1u) & TABLE_MASK;
            }

            local_steps++;
            x_lo_buf[idx] = make_uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
            y_lo_buf[idx] = make_uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

            bool hit_dp = is_dp28(x3, w, dp_mask);
            bool stay_active = true;
            if (fast_step) {
                if (hit_dp) {
                    stay_active = false;
                    uint64_t st_new = steps_buf[idx] + (uint64_t)deferred_steps + 1ULL;
                    steps_buf[idx] = st_new;
                    emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                }
            } else {
                uint64_t st_new = steps_buf[idx] + 1ULL;
                steps_buf[idx] = st_new;
                uint32_t m = (uint32_t)(st_new & SNAP_MASK);
                uint64_t stag = snap_tag28(x3, jn);
                bool hit_cycle = false;
                if (m == 0u) {
                    snap_buf[idx] = stag;
                } else if (m <= SNAP_WINDOW && stag == snap_buf[idx]) {
                    hit_cycle = true;
                }
                if (hit_dp) {
                    stay_active = false;
                    emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                } else if (hit_cycle) {
                    stay_active = false;
                    unsigned long long cslot = atomicAdd(&counters->cycle_count, 1ULL);
                    cycles[cslot].walk_idx = idx;
                    cycles[cslot].cycle_len = m;
                } else if (st_new >= max_len) {
                    stay_active = false;
                    emit_event(idx, EVENT_ABANDONED, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                }
            }

            if (stay_active) {
                xy4_buf[idx] = make_uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
            } else {
                if (use_reg_active) active_mask &= ~(1u << i);
                xy4_buf[idx] = make_uint2(x3.v[4] | (jn << 24), y3.v[4]);
            }
        }
        if (fast_step) deferred_steps++;
    }

    if (deferred_steps > 0u) {
        for (uint32_t i = 0u; i < B; i++) {
            uint32_t idx = i * nthreads + tid;
            bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
            if (is_act) steps_buf[idx] += (uint64_t)deferred_steps;
        }
    }

    if (local_steps > 0ULL) {
        atomicAdd(&counters->steps_total, local_steps);
    }
}

/* ==========================================================================
 * ON-GPU CANONICAL-VERTEX SHORT-CYCLE ESCAPE KERNELS (ZERO HOST STALLS!)
 * ========================================================================== */

__device__ __forceinline__ bool eccp131_step_one_point_dev(
    u140m &cur_x, u140m &cur_y, uint32_t &cur_j,
    uint32_t w, const DeviceTable131 * __restrict__ g_tbl
) {
    uint4 rxl = g_tbl->rxp_lo[cur_j], ryl = g_tbl->ryp_lo[cur_j];
    uint2 hi = g_tbl->rxy_hi[cur_j];
    u140m rxp = {{rxl.x, rxl.y, rxl.z, rxl.w, hi.x}};
    u140m ryp = {{ryl.x, ryl.y, ryl.z, ryl.w, hi.y}};
    u140m dx_m = sub_pre_28(rxp, cur_x);
    if (u140_eq_p(dx_m)) return false;

    u140m inv_dx = mont_inv28_divsteps_ee(dx_m);
    u140m lam_m = mont_mul28(sub_pre_28(ryp, cur_y), inv_dx);

    u140m x3_m = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam_m, cur_x, rxp)));
    u140m y3_m = mont_mul_sub_p_28(lam_m, sub_p_28(cur_x, x3_m), cur_y);
    y3_m = sub_if_ge_p(y3_m);
    if (y3_m.v[4] >= P4) y3_m = sub_if_ge_p(y3_m);

    bool negated = (y3_m.v[0] & 1u) != 0u;
    if (negated) y3_m = mod_neg28_nz(y3_m);

    uint32_t j_new = branch_index28(x3_m, w);
    if (negated && j_new == cur_j) {
        if (u140_lt(x3_m, cur_x)) { cur_x = x3_m; cur_y = y3_m; }
        cur_j = (cur_j + 1u) & TABLE_MASK;
    } else {
        cur_x = x3_m; cur_y = y3_m; cur_j = j_new;
    }
    return true;
}

__device__ __forceinline__ bool eccp131_escape_one_cycle_dev(
    u140m cur_x, u140m cur_y, uint32_t cur_j,
    uint32_t cycle_len, uint32_t w,
    const DeviceTable131 * __restrict__ g_tbl,
    u140m &out_x, u140m &out_y, uint32_t &out_j, uint64_t &out_snap,
    u140m &fail_x, u140m &fail_y
) {
    u140m best_x = cur_x;
    u140m best_y = cur_y;

    for (uint32_t k = 0u; k < cycle_len; k++) {
        if (!eccp131_step_one_point_dev(cur_x, cur_y, cur_j, w, g_tbl)) {
            fail_x = cur_x; fail_y = cur_y;
            return false;
        }
        if (u140_lt(cur_x, best_x)) { best_x = cur_x; best_y = cur_y; }
    }

    /* Deterministic, age-independent escape: canon(2 * best_pt) */
    u140m den_m = add_mod_p_28(best_y, best_y);
    if ((den_m.v[0] | den_m.v[1] | den_m.v[2] | den_m.v[3] | den_m.v[4]) == 0u) {
        fail_x = best_x; fail_y = best_y;
        return false;
    }

    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    u140m x2_m = sub_if_ge_p(mont_sqr28(best_x));
    u140m x2_2 = add_mod_p_28(x2_m, x2_m);
    u140m x2_3 = add_mod_p_28(x2_2, x2_m);
    u140m num_m = add_mod_p_28(x2_3, a_m);
    u140m lam_m = mont_mul28(num_m, mont_inv28_divsteps_ee(den_m));
    u140m lam2_m = mont_sqr28(lam_m);

    u140m esc_x = sub_if_ge_p(sub_if_ge_p2(sub2_p2_28(lam2_m, best_x, best_x)));
    u140m esc_y = mont_mul_sub_p_28(lam_m, sub_p_28(best_x, esc_x), best_y);
    esc_y = sub_if_ge_p(esc_y);
    if (esc_y.v[4] >= P4) esc_y = sub_if_ge_p(esc_y);
    if (esc_y.v[0] & 1u) esc_y = mod_neg28_nz(esc_y);

    uint32_t esc_j = branch_index28(esc_x, w);
    out_x = esc_x;
    out_y = esc_y;
    out_j = esc_j;
    out_snap = snap_tag28(esc_x, esc_j);
    return true;
}

__global__ void eccp131_escape_cycles_kernel(
    EccP131Params params,
    uint32_t cycle_count,
    const CycleItem131 * __restrict__ cycles,
    const DeviceTable131 * __restrict__ g_tbl,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    EccP131Event * __restrict__ events,
    RunCounters * __restrict__ counters
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= cycle_count) return;

    uint32_t idx = cycles[tid].walk_idx;
    uint32_t cycle_len = cycles[tid].cycle_len;
    uint32_t w = params.w;
    uint64_t dp_mask = params.dp_mask;
    uint32_t max_events = params.max_events;

    uint4 xlo = x_lo_buf[idx], ylo = y_lo_buf[idx];
    uint2 xy4 = xy4_buf[idx];
    u140m cur_x = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
    u140m cur_y = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
    uint32_t cur_j = xy4.x >> 24;

    u140m esc_x, esc_y, fail_x, fail_y;
    uint32_t esc_j = 0u;
    uint64_t esc_snap = 0ULL;
    if (!eccp131_escape_one_cycle_dev(cur_x, cur_y, cur_j, cycle_len, w, g_tbl,
                                      esc_x, esc_y, esc_j, esc_snap, fail_x, fail_y)) {
        emit_event(idx, EVENT_ABANDONED, t_buf[idx], steps_buf[idx], fail_x, fail_y, max_events, events, counters);
        return;
    }

    x_lo_buf[idx] = make_uint4(esc_x.v[0], esc_x.v[1], esc_x.v[2], esc_x.v[3]);
    y_lo_buf[idx] = make_uint4(esc_y.v[0], esc_y.v[1], esc_y.v[2], esc_y.v[3]);
    snap_buf[idx] = esc_snap;
    atomicAdd(&counters->escaped_count, 1ULL);

    uint64_t cur_st = steps_buf[idx];
    if (is_dp28(esc_x, w, dp_mask)) {
        xy4_buf[idx] = make_uint2(esc_x.v[4] | (esc_j << 24), esc_y.v[4]); /* active = 0 */
        emit_event(idx, EVENT_DP, t_buf[idx], cur_st, esc_x, esc_y, max_events, events, counters);
    } else if (cur_st >= params.max_len) {
        xy4_buf[idx] = make_uint2(esc_x.v[4] | (esc_j << 24), esc_y.v[4]); /* active = 0 */
        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, esc_x, esc_y, max_events, events, counters);
    } else {
        xy4_buf[idx] = make_uint2(esc_x.v[4] | (esc_j << 24), esc_y.v[4] | (1u << 24)); /* active = 1 */
    }
}

/* Phase-locked cycle escape + micro-catchup kernel (grid-stride, zero host sync):
 * Escapes every short cycle detected during [ph..target_phase] and advances each
 * surviving escaped walk by (target_phase - m) <= SNAP_WINDOW - 1 steps so 100% of
 * active GPU slots exit phase-aligned at target_phase while remaining bit-identical
 * to deterministic age-based CPU replay_walk(). */
__global__ void eccp131_escape_cycles_catchup_kernel(
    EccP131Params params,
    uint32_t target_phase,
    const CycleItem131 * __restrict__ cycles,
    const DeviceTable131 * __restrict__ g_tbl,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    const uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    EccP131Event * __restrict__ events,
    RunCounters * __restrict__ counters
) {
    uint32_t cycle_count = (uint32_t)counters->cycle_count;
    if (cycle_count == 0u) return;

    const uint32_t w = params.w;
    const uint64_t dp_mask = params.dp_mask;
    const uint32_t max_events = params.max_events;
    const uint32_t stride = gridDim.x * blockDim.x;
    unsigned long long local_extra_steps = 0ULL;

    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < cycle_count; tid += stride) {
        uint32_t idx = cycles[tid].walk_idx;
        uint32_t cycle_len = cycles[tid].cycle_len;

        uint4 xlo = x_lo_buf[idx], ylo = y_lo_buf[idx];
        uint2 xy4 = xy4_buf[idx];
        u140m cur_x = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
        u140m cur_y = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
        uint32_t cur_j = xy4.x >> 24;
        uint64_t cur_st = steps_buf[idx];

        u140m esc_x, esc_y, fail_x, fail_y;
        uint32_t esc_j = 0u;
        uint64_t cur_snap = 0ULL;
        if (!eccp131_escape_one_cycle_dev(cur_x, cur_y, cur_j, cycle_len, w, g_tbl,
                                          esc_x, esc_y, esc_j, cur_snap, fail_x, fail_y)) {
            emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, fail_x, fail_y, max_events, events, counters);
            continue;
        }
        cur_x = esc_x; cur_y = esc_y; cur_j = esc_j;
        atomicAdd(&counters->escaped_count, 1ULL);

        bool still_active = true;
        if (is_dp28(cur_x, w, dp_mask)) {
            still_active = false;
            emit_event(idx, EVENT_DP, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
        } else if (cur_st >= params.max_len) {
            still_active = false;
            emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
        }

        if (still_active) {
            uint32_t m_cur = (uint32_t)(cur_st & SNAP_MASK);
            uint32_t catchup = (m_cur < target_phase) ? (target_phase - m_cur) : 0u;
            for (uint32_t c = 0u; c < catchup; c++) {
                if (!eccp131_step_one_point_dev(cur_x, cur_y, cur_j, w, g_tbl)) {
                    still_active = false;
                    emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
                    break;
                }
                cur_st++;
                local_extra_steps++;
                /* 1 <= m_cur < target_phase <= SNAP_WINDOW guarantees m_step in [2, SNAP_WINDOW]. */
                uint32_t m_step = (uint32_t)(cur_st & SNAP_MASK);
                uint64_t stag = snap_tag28(cur_x, cur_j);
                if (is_dp28(cur_x, w, dp_mask)) {
                    still_active = false;
                    emit_event(idx, EVENT_DP, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
                    break;
                } else if (m_step <= SNAP_WINDOW && stag == cur_snap) {
                    if (!eccp131_escape_one_cycle_dev(cur_x, cur_y, cur_j, m_step, w, g_tbl,
                                                      esc_x, esc_y, esc_j, cur_snap, fail_x, fail_y)) {
                        still_active = false;
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, fail_x, fail_y, max_events, events, counters);
                        break;
                    }
                    cur_x = esc_x; cur_y = esc_y; cur_j = esc_j;
                    atomicAdd(&counters->escaped_count, 1ULL);
                    if (is_dp28(cur_x, w, dp_mask)) {
                        still_active = false;
                        emit_event(idx, EVENT_DP, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
                        break;
                    } else if (cur_st >= params.max_len) {
                        still_active = false;
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
                        break;
                    }
                } else if (cur_st >= params.max_len) {
                    still_active = false;
                    emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
                    break;
                }
            }
        }

        x_lo_buf[idx]  = make_uint4(cur_x.v[0], cur_x.v[1], cur_x.v[2], cur_x.v[3]);
        y_lo_buf[idx]  = make_uint4(cur_y.v[0], cur_y.v[1], cur_y.v[2], cur_y.v[3]);
        xy4_buf[idx]   = make_uint2(cur_x.v[4] | (cur_j << 24), cur_y.v[4] | (still_active ? (1u << 24) : 0u));
        steps_buf[idx] = cur_st;
        snap_buf[idx]  = cur_snap;
    }

    if (local_extra_steps > 0ULL) {
        atomicAdd(&counters->steps_total, local_extra_steps);
    }
}

/* ==========================================================================
 * SLOT PATCH / READ HELPER KERNELS
 * ========================================================================== */

__global__ void eccp131_apply_patches_kernel(
    const SlotPatch131 * __restrict__ patches,
    uint32_t count,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    const SlotPatch131 p = patches[tid];
    uint32_t idx = p.idx;
    x_lo_buf[idx]  = make_uint4(p.x_m.v[0], p.x_m.v[1], p.x_m.v[2], p.x_m.v[3]);
    y_lo_buf[idx]  = make_uint4(p.y_m.v[0], p.y_m.v[1], p.y_m.v[2], p.y_m.v[3]);
    xy4_buf[idx]   = make_uint2(p.x_m.v[4] | ((uint32_t)p.branch_j << 24),
                                p.y_m.v[4] | ((uint32_t)(p.active & 1u) << 24));
    t_buf[idx]     = p.t;
    steps_buf[idx] = p.steps;
    snap_buf[idx]  = p.snap_x;
}

__global__ void eccp131_read_slot_kernel(
    uint32_t idx,
    const uint4 * __restrict__ x_lo_buf,
    const uint4 * __restrict__ y_lo_buf,
    const uint2 * __restrict__ xy4_buf,
    const uint64_t * __restrict__ t_buf,
    const uint64_t * __restrict__ steps_buf,
    const uint64_t * __restrict__ snap_buf,
    SlotPatch131 * __restrict__ out_slot
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    SlotPatch131 p = {};
    uint4 xlo = x_lo_buf[idx], ylo = y_lo_buf[idx];
    uint2 xy4 = xy4_buf[idx];
    p.idx      = idx;
    p.x_m      = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
    p.y_m      = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
    p.branch_j = (uint8_t)(xy4.x >> 24);
    p.active   = (uint8_t)((xy4.y >> 24) & 1u);
    p.t        = t_buf[idx];
    p.steps    = steps_buf[idx];
    p.snap_x   = snap_buf[idx];
    *out_slot  = p;
}

__device__ __forceinline__ bool u140_is_zero(u140m a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0u;
}

__device__ __forceinline__ u140m fe_sub_mod28(u140m a, u140m b) {
    return sub_if_ge_p(sub_p_28(a, b));
}

__device__ __forceinline__ u140m fe_mul_mod28(u140m a, u140m b) {
    return sub_if_ge_p(mont_mul28(a, b));
}

__device__ __forceinline__ u140m fe_sqr_mod28(u140m a) {
    return sub_if_ge_p(mont_sqr28(a));
}

/* Jacobian point doubling (dbl-2007-bl) on y^2 = x^3 + a*x + b in canonical Montgomery 5x28 */
__device__ __forceinline__ void jac_dbl_28(u140m &X1, u140m &Y1, u140m &Z1) {
    if (u140_is_zero(Z1) || u140_is_zero(Y1)) {
        const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
        const u140m zero_m = {{0u, 0u, 0u, 0u, 0u}};
        X1 = one_m; Y1 = one_m; Z1 = zero_m;
        return;
    }
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    u140m XX = fe_sqr_mod28(X1);
    u140m YY = fe_sqr_mod28(Y1);
    u140m YYYY = fe_sqr_mod28(YY);
    u140m ZZ = fe_sqr_mod28(Z1);
    u140m t1 = fe_sqr_mod28(add_mod_p_28(X1, YY));
    u140m S = fe_sub_mod28(fe_sub_mod28(t1, XX), YYYY);
    S = add_mod_p_28(S, S);
    u140m XX2 = add_mod_p_28(XX, XX);
    u140m M = add_mod_p_28(add_mod_p_28(XX2, XX), fe_mul_mod28(a_m, fe_sqr_mod28(ZZ)));
    u140m S2 = add_mod_p_28(S, S);
    u140m T = fe_sub_mod28(fe_sqr_mod28(M), S2);
    u140m YYYY2 = add_mod_p_28(YYYY, YYYY);
    u140m YYYY4 = add_mod_p_28(YYYY2, YYYY2);
    u140m YYYY8 = add_mod_p_28(YYYY4, YYYY4);
    u140m Y3 = fe_sub_mod28(fe_mul_mod28(M, fe_sub_mod28(S, T)), YYYY8);
    u140m Z3 = fe_sub_mod28(fe_sub_mod28(fe_sqr_mod28(add_mod_p_28(Y1, Z1)), YY), ZZ);
    X1 = T; Y1 = Y3; Z1 = Z3;
}

/* Mixed Jacobian + affine addition (madd-2007-bl) in canonical Montgomery 5x28 */
__device__ __forceinline__ void jac_madd_28(u140m &X1, u140m &Y1, u140m &Z1, u140m x2, u140m y2) {
    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    if (u140_is_zero(Z1)) {
        X1 = x2; Y1 = y2; Z1 = one_m;
        return;
    }
    u140m Z1Z1 = fe_sqr_mod28(Z1);
    u140m U2 = fe_mul_mod28(x2, Z1Z1);
    u140m S2 = fe_mul_mod28(y2, fe_mul_mod28(Z1, Z1Z1));
    u140m H = fe_sub_mod28(U2, X1);
    u140m r = fe_sub_mod28(S2, Y1);
    r = add_mod_p_28(r, r);
    if (u140_is_zero(H)) {
        if (u140_is_zero(r)) {
            jac_dbl_28(X1, Y1, Z1);
        } else {
            const u140m zero_m = {{0u, 0u, 0u, 0u, 0u}};
            X1 = one_m; Y1 = one_m; Z1 = zero_m;
        }
        return;
    }
    u140m HH = fe_sqr_mod28(H);
    u140m HH2 = add_mod_p_28(HH, HH);
    u140m I = add_mod_p_28(HH2, HH2);
    u140m J = fe_mul_mod28(H, I);
    u140m V = fe_mul_mod28(X1, I);
    u140m V2 = add_mod_p_28(V, V);
    u140m X3 = fe_sub_mod28(fe_sub_mod28(fe_sqr_mod28(r), J), V2);
    u140m Y1J = fe_mul_mod28(Y1, J);
    u140m Y3 = fe_sub_mod28(fe_mul_mod28(r, fe_sub_mod28(V, X3)), add_mod_p_28(Y1J, Y1J));
    u140m Z3 = fe_sub_mod28(fe_sub_mod28(fe_sqr_mod28(add_mod_p_28(Z1, H)), Z1Z1), HH);
    X1 = X3; Y1 = Y3; Z1 = Z3;
}

/* Jacobian + Jacobian addition (add-2007-bl) in canonical Montgomery 5x28 */
__device__ __forceinline__ void jac_add_28(u140m &X1, u140m &Y1, u140m &Z1,
                                           u140m X2, u140m Y2, u140m Z2) {
    if (u140_is_zero(Z2)) return;
    if (u140_is_zero(Z1)) { X1 = X2; Y1 = Y2; Z1 = Z2; return; }
    u140m Z1Z1 = fe_sqr_mod28(Z1);
    u140m Z2Z2 = fe_sqr_mod28(Z2);
    u140m U1 = fe_mul_mod28(X1, Z2Z2);
    u140m U2 = fe_mul_mod28(X2, Z1Z1);
    u140m S1 = fe_mul_mod28(Y1, fe_mul_mod28(Z2, Z2Z2));
    u140m S2 = fe_mul_mod28(Y2, fe_mul_mod28(Z1, Z1Z1));
    u140m H = fe_sub_mod28(U2, U1);
    u140m r = fe_sub_mod28(S2, S1);
    r = add_mod_p_28(r, r);
    if (u140_is_zero(H)) {
        if (u140_is_zero(r)) {
            jac_dbl_28(X1, Y1, Z1);
        } else {
            const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
            const u140m zero_m = {{0u, 0u, 0u, 0u, 0u}};
            X1 = one_m; Y1 = one_m; Z1 = zero_m;
        }
        return;
    }
    u140m I = fe_sqr_mod28(add_mod_p_28(H, H));
    u140m J = fe_mul_mod28(H, I);
    u140m V = fe_mul_mod28(U1, I);
    u140m X3 = fe_sub_mod28(fe_sub_mod28(fe_sqr_mod28(r), J), add_mod_p_28(V, V));
    u140m S1J = fe_mul_mod28(S1, J);
    u140m Y3 = fe_sub_mod28(fe_mul_mod28(r, fe_sub_mod28(V, X3)), add_mod_p_28(S1J, S1J));
    u140m Z3 = fe_mul_mod28(fe_sub_mod28(fe_sub_mod28(fe_sqr_mod28(add_mod_p_28(Z1, Z2)), Z1Z1), Z2Z2), H);
    X1 = X3; Y1 = Y3; Z1 = Z3;
}

/* Precompute 16 byte-shifted affine bases 2^{8k}*P, 2^{8k}*Q, 2^{8k}*(P+Q) (cached per P,Q).
 * If a synthetic off-curve point hits Z == 0 under doubling, bit 31 of ax.v[4] flags infinity. */
__global__ void eccp131_precompute_init_bases_kernel(
    u140m px_m, u140m py_m,
    u140m qx_m, u140m qy_m,
    u140m pqx_m, u140m pqy_m,
    u140m * __restrict__ out_bases /* 96 u140m: [k*6 + 0..5] = (Px,Py,Qx,Qy,PQx,PQy) */
) {
    uint32_t lane = threadIdx.x;
    if (lane >= 3u) return;
    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    u140m X = (lane == 0u) ? px_m : (lane == 1u) ? qx_m : pqx_m;
    u140m Y = (lane == 0u) ? py_m : (lane == 1u) ? qy_m : pqy_m;
    u140m Z = one_m;
    for (int k = 0; k < 16; k++) {
        u140m ax = X, ay = Y;
        if (k > 0) {
            /* Keep all 3 lanes converged through mont_inv28_divsteps_ee even if Z == 0. */
            u140m zi = sub_if_ge_p(mont_inv28_divsteps_ee(Z));
            if (u140_is_zero(Z)) {
                ax = {{0u, 0u, 0u, 0u, 1u << 31}};
                ay = {{0u, 0u, 0u, 0u, 0u}};
            } else {
                u140m zi2 = fe_sqr_mod28(zi);
                u140m zi3 = fe_mul_mod28(zi2, zi);
                ax = fe_mul_mod28(X, zi2);
                ay = fe_mul_mod28(Y, zi3);
            }
        }
        out_bases[k * 6 + lane * 2 + 0] = ax;
        out_bases[k * 6 + lane * 2 + 1] = ay;
        if (k + 1 < 16) {
            for (int d = 0; d < 8; d++) jac_dbl_28(X, Y, Z);
        }
    }
}

/* 16-thread-per-walk parallel byte-sliced Shamir init for low-latency DP refills (count < 4096):
 * cuts sequential depth from 128 dbls + ~96 madds down to 7 dbls + ~6 madds + 4 shfl-tree jadds.
 * Block size MUST be a multiple of 32 so every 16-lane half-warp shares uniform walk_i < count. */
__global__ void eccp131_init_slots_par16_kernel(
    const SlotInitReq131 * __restrict__ reqs,
    uint32_t count,
    uint32_t w,
    const u140m * __restrict__ bases96,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    uint32_t * __restrict__ inf_count
) {
    uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t walk_i = gtid >> 4;
    uint32_t k = gtid & 15u; /* byte index 0..15 */
    if (walk_i >= count) return;
    SlotInitReq131 req = reqs[walk_i];

    u140m px  = bases96[k * 6 + 0], py  = bases96[k * 6 + 1];
    u140m qx  = bases96[k * 6 + 2], qy  = bases96[k * 6 + 3];
    u140m pqx = bases96[k * 6 + 4], pqy = bases96[k * 6 + 5];

    uint32_t a_byte = (k >= 8u) ? (uint32_t)((req.a_hi >> ((k - 8u) * 8u)) & 0xffu)
                                : (uint32_t)((req.a_lo >> (k * 8u)) & 0xffu);
    uint32_t b_byte = (k >= 8u) ? (uint32_t)((req.b_hi >> ((k - 8u) * 8u)) & 0xffu)
                                : (uint32_t)((req.b_lo >> (k * 8u)) & 0xffu);

    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    const u140m zero_m = {{0u, 0u, 0u, 0u, 0u}};
    u140m X = one_m, Y = one_m, Z = zero_m;

    #pragma unroll 1
    for (int bit = 7; bit >= 0; bit--) {
        if (!u140_is_zero(Z)) jac_dbl_28(X, Y, Z);
        uint32_t sel = ((a_byte >> bit) & 1u) | (((b_byte >> bit) & 1u) << 1);
        if (sel == 1u) {
            if ((px.v[4] >> 31) == 0u) jac_madd_28(X, Y, Z, px, py);
        } else if (sel == 2u) {
            if ((qx.v[4] >> 31) == 0u) jac_madd_28(X, Y, Z, qx, qy);
        } else if (sel == 3u) {
            if ((pqx.v[4] >> 31) == 0u) jac_madd_28(X, Y, Z, pqx, pqy);
        }
    }

    const uint32_t mask16 = ((threadIdx.x & 16u) != 0u) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        u140m X2, Y2, Z2;
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            X2.v[i] = __shfl_down_sync(mask16, X.v[i], off, 16);
            Y2.v[i] = __shfl_down_sync(mask16, Y.v[i], off, 16);
            Z2.v[i] = __shfl_down_sync(mask16, Z.v[i], off, 16);
        }
        if (k < (uint32_t)off) {
            jac_add_28(X, Y, Z, X2, Y2, Z2);
        }
    }

    if (k == 0u) {
        uint32_t idx = req.idx;
        if (u140_is_zero(Z)) {
            xy4_buf[idx] = make_uint2(0u, 0u);
            t_buf[idx] = req.t;
            steps_buf[idx] = 0ULL;
            snap_buf[idx] = 0ULL;
            atomicAdd(inf_count, 1u);
            return;
        }
        u140m zi = sub_if_ge_p(mont_inv28_divsteps_ee(Z));
        u140m zi2 = fe_sqr_mod28(zi);
        u140m zi3 = fe_mul_mod28(zi2, zi);
        u140m x_m = fe_mul_mod28(X, zi2);
        u140m y_m = fe_mul_mod28(Y, zi3);
        if ((y_m.v[0] & 1u) != 0u) {
            y_m = mod_neg28_nz(y_m);
        }
        uint32_t br = branch_index28(x_m, w);
        uint64_t sn = snap_tag28(x_m, br);
        x_lo_buf[idx] = make_uint4(x_m.v[0], x_m.v[1], x_m.v[2], x_m.v[3]);
        y_lo_buf[idx] = make_uint4(y_m.v[0], y_m.v[1], y_m.v[2], y_m.v[3]);
        xy4_buf[idx]  = make_uint2(x_m.v[4] | (br << 24), y_m.v[4] | (1u << 24));
        t_buf[idx]    = req.t;
        steps_buf[idx] = 0ULL;
        snap_buf[idx]  = sn;
    }
}

__global__ void eccp131_init_slots_kernel(
    const SlotInitReq131 * __restrict__ reqs,
    uint32_t count,
    uint32_t w,
    u140m px_m, u140m py_m,
    u140m qx_m, u140m qy_m,
    u140m pqx_m, u140m pqy_m,
    uint4 * __restrict__ x_lo_buf,
    uint4 * __restrict__ y_lo_buf,
    uint2 * __restrict__ xy4_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint64_t * __restrict__ snap_buf,
    uint32_t * __restrict__ inf_count
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    SlotInitReq131 req = reqs[tid];

    const u140m one_m = {{ONE0, ONE1, ONE2, ONE3, ONE4}};
    const u140m zero_m = {{0u, 0u, 0u, 0u, 0u}};
    u140m X = one_m, Y = one_m, Z = zero_m;

    #pragma unroll 1
    for (int bit = 127; bit >= 0; bit--) {
        if (!u140_is_zero(Z)) jac_dbl_28(X, Y, Z);
        uint32_t ab = (bit >= 64) ? (uint32_t)((req.a_hi >> (bit - 64)) & 1ULL)
                                  : (uint32_t)((req.a_lo >> bit) & 1ULL);
        uint32_t bb = (bit >= 64) ? (uint32_t)((req.b_hi >> (bit - 64)) & 1ULL)
                                  : (uint32_t)((req.b_lo >> bit) & 1ULL);
        uint32_t sel = ab | (bb << 1);
        if (sel == 1u) {
            jac_madd_28(X, Y, Z, px_m, py_m);
        } else if (sel == 2u) {
            jac_madd_28(X, Y, Z, qx_m, qy_m);
        } else if (sel == 3u) {
            jac_madd_28(X, Y, Z, pqx_m, pqy_m);
        }
    }

    uint32_t idx = req.idx;
    if (u140_is_zero(Z)) {
        xy4_buf[idx] = make_uint2(0u, 0u);
        t_buf[idx] = req.t;
        steps_buf[idx] = 0ULL;
        snap_buf[idx] = 0ULL;
        atomicAdd(inf_count, 1u);
        return;
    }

    u140m zi = sub_if_ge_p(mont_inv28_divsteps_ee(Z));
    u140m zi2 = fe_sqr_mod28(zi);
    u140m zi3 = fe_mul_mod28(zi2, zi);
    u140m x_m = fe_mul_mod28(X, zi2);
    u140m y_m = fe_mul_mod28(Y, zi3);
    if ((y_m.v[0] & 1u) != 0u) {
        y_m = mod_neg28_nz(y_m);
    }
    uint32_t br = branch_index28(x_m, w);
    uint64_t sn = snap_tag28(x_m, br);

    x_lo_buf[idx] = make_uint4(x_m.v[0], x_m.v[1], x_m.v[2], x_m.v[3]);
    y_lo_buf[idx] = make_uint4(y_m.v[0], y_m.v[1], y_m.v[2], y_m.v[3]);
    xy4_buf[idx]  = make_uint2(x_m.v[4] | (br << 24), y_m.v[4] | (1u << 24));
    t_buf[idx]    = req.t;
    steps_buf[idx] = 0ULL;
    snap_buf[idx]  = sn;
}

/* ==========================================================================
 * HOST CONTEXT & C ABI
 * ========================================================================== */

typedef struct {
    int device_id;
    cudaStream_t stream;
    cudaEvent_t sync_event;
    DeviceTable131 *d_table;
    u140m *d_init_bases;
    u140m init_bases_key[6];
    int init_bases_valid;
    uint4 *d_x_lo;
    uint4 *d_y_lo;
    uint2 *d_xy4;
    uint64_t *d_t;
    uint64_t *d_steps;
    uint64_t *d_snap;
    uint4 *d_pref_lo;
    uint32_t *d_pref_hi;
    EccP131Event *d_events;
    EccP131Event *h_events;
    CycleItem131 *d_cycles;
    RunCounters *d_counters;
    RunCounters *h_counters;
    SlotPatch131 *d_patches;
    SlotPatch131 *d_read_slot;
    SlotPatch131 *h_patches;
    int32_t *patch_pos;
    uint8_t *slot_active;
    size_t active_count;
    int slot_active_valid;
    size_t d_patch_cap;
    size_t h_patch_cap;
    size_t patch_count;
    EccP131Params params;
    size_t total_walks;
    int use_warpspec;
    int slots_aligned;
    int has_active_slots;
    uint32_t aligned_phase;
    uint32_t sh_pref_slots;
    size_t shmem_bytes;
    uint64_t total_cycle_escapes;
    int poisoned;
    char device_name[128];
} EccP131Context;

static bool host_u140_lt_p(const u140m *a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    for (int i = 0; i < 5; i++) {
        if ((a->v[i] & ~MASK28) != 0u) return false;
    }
    for (int i = 4; i >= 0; i--) {
        if (a->v[i] != P[i]) return a->v[i] < P[i];
    }
    return false;
}

static u140m host_add_p(const u140m *a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    u140m r;
    uint32_t c = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a->v[i] + P[i] + c;
        r.v[i] = (i < 4) ? (t & MASK28) : t;
        c = t >> 28;
    }
    return r;
}

struct CudaDeviceGuard {
    int prev_dev;
    bool switched;
    bool ok;

    explicit CudaDeviceGuard(int target_dev) : prev_dev(-1), switched(false), ok(true) {
        bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (!has_prev) {
            (void)cudaGetLastError();
            prev_dev = -1;
        }
        if (!has_prev || prev_dev != target_dev) {
            if (cudaSetDevice(target_dev) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
            } else {
                switched = has_prev;
            }
        }
    }

    ~CudaDeviceGuard() {
        if (switched) {
            cudaError_t err = cudaSetDevice(prev_dev);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(stderr, "[eccp131_cuda] failed to restore CUDA device %d: %s\n",
                        prev_dev, cudaGetErrorString(err));
            }
        }
    }
};

static int eccp131_flush_patches(EccP131Context *ctx) {
    if (ctx->patch_count == 0) return 0;
    size_t offset = 0;
    while (offset < ctx->patch_count) {
        size_t chunk = ctx->patch_count - offset;
        if (chunk > ctx->d_patch_cap) chunk = ctx->d_patch_cap;
        cudaError_t err = cudaMemcpyAsync(
            ctx->d_patches,
            ctx->h_patches + offset,
            chunk * sizeof(SlotPatch131),
            cudaMemcpyHostToDevice,
            ctx->stream
        );
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            fprintf(stderr, "[eccp131_cuda] patch H2D failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
        uint32_t n = (uint32_t)chunk;
        uint32_t block = n < 256u ? n : 256u;
        uint32_t grid = (n + block - 1u) / block;
        (void)cudaGetLastError();
        eccp131_apply_patches_kernel<<<grid, block, 0, ctx->stream>>>(
            ctx->d_patches, n,
            ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "[eccp131_cuda] apply_patches launch failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
        offset += chunk;
    }
    if (ctx->patch_count == ctx->total_walks) {
        ctx->slots_aligned = 1;
        ctx->has_active_slots = 0;
        ctx->aligned_phase = 0u;
        ctx->active_count = 0;
        ctx->slot_active_valid = 1;
        for (size_t k = 0; k < ctx->patch_count; k++) {
            const SlotPatch131 &hp = ctx->h_patches[k];
            uint8_t act = (hp.active != 0u) ? 1u : 0u;
            ctx->slot_active[hp.idx] = act;
            if (act) {
                ctx->active_count++;
                if (ctx->slots_aligned) {
                    uint32_t ph = (uint32_t)(hp.steps & SNAP_MASK);
                    if (!ctx->has_active_slots) {
                        ctx->aligned_phase = ph;
                        ctx->has_active_slots = 1;
                    } else if (ph != ctx->aligned_phase) {
                        ctx->slots_aligned = 0;
                    }
                }
            }
            ctx->patch_pos[hp.idx] = -1;
        }
    } else if (ctx->slot_active_valid) {
        for (size_t k = 0; k < ctx->patch_count; k++) {
            uint32_t sidx = ctx->h_patches[k].idx;
            if (ctx->slot_active[sidx]) {
                ctx->slot_active[sidx] = 0;
                ctx->active_count--;
            }
        }
        if (ctx->active_count == 0) {
            ctx->slots_aligned = 1;
            ctx->has_active_slots = 0;
            ctx->aligned_phase = 0u;
        }
        for (size_t k = 0; k < ctx->patch_count; k++) {
            const SlotPatch131 &hp = ctx->h_patches[k];
            if (hp.active != 0u) {
                ctx->slot_active[hp.idx] = 1;
                ctx->active_count++;
                if (ctx->slots_aligned) {
                    uint32_t ph = (uint32_t)(hp.steps & SNAP_MASK);
                    if (!ctx->has_active_slots) {
                        ctx->aligned_phase = ph;
                        ctx->has_active_slots = 1;
                    } else if (ph != ctx->aligned_phase) {
                        ctx->slots_aligned = 0;
                    }
                }
            }
            ctx->patch_pos[hp.idx] = -1;
        }
    } else {
        for (size_t k = 0; k < ctx->patch_count; k++) {
            const SlotPatch131 &hp = ctx->h_patches[k];
            if (ctx->slots_aligned && hp.active != 0u) {
                uint32_t ph = (uint32_t)(hp.steps & SNAP_MASK);
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = ph;
                    ctx->has_active_slots = 1;
                } else if (ph != ctx->aligned_phase) {
                    ctx->slots_aligned = 0;
                }
            }
            ctx->patch_pos[hp.idx] = -1;
        }
    }
    ctx->patch_count = 0;
    return 0;
}

static u140m host_sub_if_ge_p(u140m a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    uint32_t d[5], bw = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a.v[i] - P[i] - bw;
        d[i] = t & MASK28;
        bw = t >> 31;
    }
    if (bw) return a;
    return {{d[0], d[1], d[2], d[3], d[4]}};
}

static u140m host_add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a.v[i] + b.v[i] + c;
        r.v[i] = (i < 4) ? (t & MASK28) : t;
        c = t >> 28;
    }
    return host_sub_if_ge_p(r);
}

static u140m host_mont_mul28(u140m a, u140m b) {
    const uint64_t P[5] = {P0, P1, P2, P3, P4};
    uint64_t t[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    for (int i = 0; i < 5; i++) {
        uint64_t ai = a.v[i];
        t[0] += ai * b.v[0];
        t[1] += ai * b.v[1];
        t[2] += ai * b.v[2];
        t[3] += ai * b.v[3];
        t[4]  = ai * b.v[4];
        uint64_t m = ((uint32_t)t[0] * N0INV28) & MASK28;
        t[0] += m * P[0];
        t[1] += (t[0] >> 28);
        t[0]  = t[1] + m * P[1];
        t[1]  = t[2] + m * P[2];
        t[2]  = t[3] + m * P[3];
        t[3]  = t[4] + m * P[4];
    }
    u140m r;
    r.v[0] = (uint32_t)t[0] & MASK28; t[1] += (t[0] >> 28);
    r.v[1] = (uint32_t)t[1] & MASK28; t[2] += (t[1] >> 28);
    r.v[2] = (uint32_t)t[2] & MASK28; t[3] += (t[2] >> 28);
    r.v[3] = (uint32_t)t[3] & MASK28;
    r.v[4] = (uint32_t)(t[3] >> 28);
    return host_sub_if_ge_p(r);
}

static bool host_u140_on_curve(const u140m *x_m, const u140m *y_m) {
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    const u140m b_m = {{B_M0, B_M1, B_M2, B_M3, B_M4}};
    u140m y2 = host_mont_mul28(*y_m, *y_m);
    u140m x2 = host_mont_mul28(*x_m, *x_m);
    u140m rhs = host_add_mod_p_28(host_mont_mul28(host_add_mod_p_28(x2, a_m), *x_m), b_m);
    for (int i = 0; i < 5; i++) {
        if (y2.v[i] != rhs.v[i]) return false;
    }
    return true;
}

template <int B_BANK, int W_MODE>
static bool configure_warpspec_smem(void) {
    cudaError_t err = cudaFuncSetAttribute(
        eccp131_walk_warpspec_kernel<B_BANK, W_MODE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)WS_SMEM_BYTES
    );
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaFuncSetAttribute(
            eccp131_walk_warpspec_kernel<B_BANK, W_MODE>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    err = cudaFuncSetAttribute(
        eccp131_walk_warpspec_fast_kernel<B_BANK, W_MODE>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        (int)WS_SMEM_BYTES
    );
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaFuncSetAttribute(
            eccp131_walk_warpspec_fast_kernel<B_BANK, W_MODE>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return true;
}

template <int B_BANK>
static bool configure_warpspec_for_b(uint32_t w) {
    if (w == 28u) return configure_warpspec_smem<B_BANK, 28>();
    if (w == 30u) return configure_warpspec_smem<B_BANK, 30>();
    if (w == 32u) return configure_warpspec_smem<B_BANK, 32>();
    return configure_warpspec_smem<B_BANK, 0>();
}

template <int B_BANK>
static void launch_warpspec_for_b(
    uint32_t grid, size_t shmem_bytes, cudaStream_t stream,
    const EccP131Params &p, EccP131Context *ctx
) {
    if (p.w == 28u) {
        eccp131_walk_warpspec_kernel<B_BANK, 28><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_cycles, ctx->d_counters);
    } else if (p.w == 30u) {
        eccp131_walk_warpspec_kernel<B_BANK, 30><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_cycles, ctx->d_counters);
    } else if (p.w == 32u) {
        eccp131_walk_warpspec_kernel<B_BANK, 32><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_cycles, ctx->d_counters);
    } else {
        eccp131_walk_warpspec_kernel<B_BANK, 0><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_cycles, ctx->d_counters);
    }
}

template <int B_BANK>
static void launch_warpspec_fast_for_b(
    uint32_t grid, size_t shmem_bytes, cudaStream_t stream,
    const EccP131Params &p, uint32_t save_snap_on_exit, EccP131Context *ctx
) {
    if (p.w == 28u) {
        eccp131_walk_warpspec_fast_kernel<B_BANK, 28><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, save_snap_on_exit, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_counters);
    } else if (p.w == 30u) {
        eccp131_walk_warpspec_fast_kernel<B_BANK, 30><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, save_snap_on_exit, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_counters);
    } else if (p.w == 32u) {
        eccp131_walk_warpspec_fast_kernel<B_BANK, 32><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, save_snap_on_exit, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_counters);
    } else {
        eccp131_walk_warpspec_fast_kernel<B_BANK, 0><<<grid, WS_CTA_THREADS, shmem_bytes, stream>>>(
            p, save_snap_on_exit, ctx->d_table, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_pref_lo, ctx->d_pref_hi,
            ctx->d_events, ctx->d_counters);
    }
}

static void launch_warpspec_dispatch(
    uint32_t grid, size_t shmem_bytes, cudaStream_t stream,
    const EccP131Params &p, EccP131Context *ctx
) {
    if (p.batch_per_thread == 10u) {
        launch_warpspec_for_b<5>(grid, shmem_bytes, stream, p, ctx);
    } else if (p.batch_per_thread == 12u) {
        launch_warpspec_for_b<6>(grid, shmem_bytes, stream, p, ctx);
    } else if (p.batch_per_thread == 14u) {
        launch_warpspec_for_b<7>(grid, shmem_bytes, stream, p, ctx);
    } else if (p.batch_per_thread == 16u) {
        launch_warpspec_for_b<8>(grid, shmem_bytes, stream, p, ctx);
    } else {
        launch_warpspec_for_b<9>(grid, shmem_bytes, stream, p, ctx);
    }
}

static void launch_warpspec_fast_dispatch(
    uint32_t grid, size_t shmem_bytes, cudaStream_t stream,
    const EccP131Params &p, uint32_t save_snap_on_exit, EccP131Context *ctx
) {
    if (p.batch_per_thread == 10u) {
        launch_warpspec_fast_for_b<5>(grid, shmem_bytes, stream, p, save_snap_on_exit, ctx);
    } else if (p.batch_per_thread == 12u) {
        launch_warpspec_fast_for_b<6>(grid, shmem_bytes, stream, p, save_snap_on_exit, ctx);
    } else if (p.batch_per_thread == 14u) {
        launch_warpspec_fast_for_b<7>(grid, shmem_bytes, stream, p, save_snap_on_exit, ctx);
    } else if (p.batch_per_thread == 16u) {
        launch_warpspec_fast_for_b<8>(grid, shmem_bytes, stream, p, save_snap_on_exit, ctx);
    } else {
        launch_warpspec_fast_for_b<9>(grid, shmem_bytes, stream, p, save_snap_on_exit, ctx);
    }
}

extern "C" {

ECCP131_API void eccp131_cuda_destroy(void *vctx);

ECCP131_API uint32_t eccp131_cuda_abi_version(void) {
    return ECCP131_CUDA_ABI_VERSION;
}

ECCP131_API uint64_t eccp131_cuda_walk_config(void) {
    return ((uint64_t)TABLE_LEN << 32) | ((uint64_t)SNAP_MASK << 8) | (uint64_t)SNAP_WINDOW;
}

ECCP131_API uint32_t eccp131_cuda_params_size(void) {
    return (uint32_t)sizeof(EccP131Params);
}

ECCP131_API int eccp131_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count < 0) {
        (void)cudaGetLastError();
        return 0;
    }
    return count;
}

ECCP131_API int eccp131_cuda_has_device(void) {
    return eccp131_cuda_device_count() > 0 ? 1 : 0;
}

ECCP131_API uint32_t eccp131_cuda_recommended_threads_for_device(int device_id) {
    if (device_id < -1) return 0u;
    int count = eccp131_cuda_device_count();
    if (count <= 0) return (device_id <= 0) ? 81600u : 0u;
    int dev = device_id;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
    }
    if (dev < 0 || dev >= count) return 0u;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.multiProcessorCount <= 0) {
        (void)cudaGetLastError();
        return 81600u;
    }
    return (uint32_t)prop.multiProcessorCount * WS_WALKER_THREADS;
}

/* Recommended num_threads for peak WarpSpec 15+1 throughput on active GPU (sm_count * 480) */
ECCP131_API uint32_t eccp131_cuda_recommended_threads(void) {
    return eccp131_cuda_recommended_threads_for_device(-1);
}

/* Compute capability encoded as major*10 + minor (e.g. 120 for sm_120, 89 for sm_89, 86 for sm_86),
 * or 0 on invalid/unavailable device (or unsupported minor >= 10). */
ECCP131_API uint32_t eccp131_cuda_device_compute_cap(int device_id) {
    if (device_id < -1) return 0u;
    int count = eccp131_cuda_device_count();
    if (count <= 0) return 0u;
    int dev = device_id;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
    }
    if (dev < 0 || dev >= count) return 0u;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0u;
    }
    if (prop.major <= 0 || prop.minor < 0 || prop.minor >= 10) return 0u;
    return (uint32_t)(prop.major * 10 + prop.minor);
}

/* Empirically optimal WarpSpec 15+1 M=3 batch size B by GPU architecture:
 * - Blackwell (sm_120+): B=12 (native 64-bit Pornin XGCD finishes ahead of 15 walker warps)
 * - Ada Lovelace (sm_89): B=16 (+4.7% on RTX 4090 by amortizing inverter warp across 16 walks;
 *   working set fits comfortably in Ada's 32-72 MB L2 cache)
 * - Other architectures / fallback: B=12
 */
ECCP131_API uint32_t eccp131_cuda_recommended_batch_for_device(int device_id) {
    if (device_id < -1) return 0u;
    int count = eccp131_cuda_device_count();
    if (count <= 0) return (device_id <= 0) ? 12u : 0u;
    int dev = device_id;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
    }
    if (dev < 0 || dev >= count) return 0u;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 12u;
    }
    if (prop.major <= 0 || prop.minor < 0) return 12u;
    return (prop.major == 8 && prop.minor == 9) ? 16u : 12u;
}

ECCP131_API uint32_t eccp131_cuda_recommended_batch(void) {
    return eccp131_cuda_recommended_batch_for_device(-1);
}

ECCP131_API void *eccp131_cuda_create_on_device(
    const EccP131Params *params,
    const TableEntry131 *table,
    int device_id
) {
    if (!params || !table ||
        params->w < 1u || params->w > 63u ||
        params->dp_mask != ((1ULL << params->w) - 1ULL) ||
        params->max_len == 0ULL ||
        params->num_threads == 0u || params->batch_per_thread == 0u ||
        params->batch_per_thread > (uint32_t)INT32_MAX ||
        params->max_events == 0u) {
        fprintf(stderr, "[eccp131_cuda] invalid create parameters\n");
        return NULL;
    }
    for (uint32_t i = 0; i < TABLE_LEN; i++) {
        if (!host_u140_lt_p(&table[i].rx_m) || !host_u140_lt_p(&table[i].ry_m)) {
            fprintf(stderr, "[eccp131_cuda] noncanonical walk table entry\n");
            return NULL;
        }
    }

    uint64_t total_walks_u64 = (uint64_t)params->num_threads * (uint64_t)params->batch_per_thread;
    if (total_walks_u64 == 0 ||
        total_walks_u64 > (uint64_t)INT32_MAX ||
        total_walks_u64 > SIZE_MAX / sizeof(uint4) ||
        total_walks_u64 > SIZE_MAX / sizeof(SlotPatch131) ||
        (uint64_t)params->max_events > SIZE_MAX / sizeof(EccP131Event)) {
        fprintf(stderr, "[eccp131_cuda] allocation size overflow\n");
        return NULL;
    }

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        fprintf(stderr, "[eccp131_cuda] no CUDA device found\n");
        (void)cudaGetLastError();
        return NULL;
    }
    if (device_id < -1 || device_id >= count) {
        fprintf(stderr, "[eccp131_cuda] invalid CUDA device_id=%d (count=%d)\n", device_id, count);
        return NULL;
    }
    int dev = device_id;
    if (dev < 0) {
        err = cudaGetDevice(&dev);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
            err = cudaSetDevice(dev);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(stderr, "[eccp131_cuda] cudaSetDevice failed: %s\n", cudaGetErrorString(err));
                return NULL;
            }
        }
    }
    CudaDeviceGuard dev_guard(dev);
    if (!dev_guard.ok) {
        fprintf(stderr, "[eccp131_cuda] unable to select CUDA device %d\n", dev);
        return NULL;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "[eccp131_cuda] cudaGetDeviceProperties failed: %s\n", cudaGetErrorString(err));
        return NULL;
    }

    size_t total_walks = (size_t)total_walks_u64;
    EccP131Context *ctx = (EccP131Context *)calloc(1, sizeof(EccP131Context));
    if (!ctx) return NULL;

    ctx->device_id = dev;
    ctx->params = *params;
    ctx->total_walks = total_walks;
    ctx->slots_aligned = 1;
    ctx->has_active_slots = 0;
    ctx->aligned_phase = 0u;
    size_t nlen = strlen(prop.name);
    if (nlen >= sizeof(ctx->device_name)) nlen = sizeof(ctx->device_name) - 1;
    memcpy(ctx->device_name, prop.name, nlen);
    ctx->device_name[nlen] = '\0';

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        eccp131_cuda_destroy(ctx);
        return NULL;
    }
    /* Blocking-sync event avoids 100% CPU busy-spinning inside cudaStreamSynchronize
     * on multi-GPU hosts while adding negligible (~20 us) latency per ~135 ms step. */
    if (cudaEventCreateWithFlags(&ctx->sync_event, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        ctx->sync_event = NULL;
    }

    /* Check WarpSpec 15+1 eligibility (sm_80+, num_threads % 480 == 0, B in {10, 12, 14, 16, 18}, <= 99 KiB SMEM) */
    ctx->use_warpspec = 0;
    if (prop.major >= 8 && (params->num_threads % WS_WALKER_THREADS) == 0u) {
        if (params->batch_per_thread == 10u && configure_warpspec_for_b<5>(params->w)) {
            ctx->use_warpspec = 1;
        } else if (params->batch_per_thread == 12u && configure_warpspec_for_b<6>(params->w)) {
            ctx->use_warpspec = 1;
        } else if (params->batch_per_thread == 14u && configure_warpspec_for_b<7>(params->w)) {
            ctx->use_warpspec = 1;
        } else if (params->batch_per_thread == 16u && configure_warpspec_for_b<8>(params->w)) {
            ctx->use_warpspec = 1;
        } else if (params->batch_per_thread == 18u && configure_warpspec_for_b<9>(params->w)) {
            ctx->use_warpspec = 1;
        }
    }

    size_t global_pref_elems = 0u;
    if (ctx->use_warpspec) {
        uint32_t b_bank = params->batch_per_thread / 2u;
        uint32_t g_slots_per_bank = (b_bank - 1u > WS_SH_PREF) ? (b_bank - 1u - WS_SH_PREF) : 0u;
        ctx->sh_pref_slots = WS_SH_PREF;
        ctx->shmem_bytes = WS_SMEM_BYTES;
        global_pref_elems = (size_t)(2u * g_slots_per_bank) * (size_t)params->num_threads;
    } else {
        uint32_t block = params->num_threads < WALK_BLOCK_SIZE ? params->num_threads : WALK_BLOCK_SIZE;
        size_t table_smem = (size_t)TABLE_LEN * 40u;
        size_t slot_bytes = 5u * (size_t)block * sizeof(uint32_t);
        size_t shmem_cap = SHMEM_GEN_CAP;
        if (cudaFuncSetAttribute(eccp131_walk_general_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)SHMEM_GEN_CAP) != cudaSuccess) {
            (void)cudaGetLastError();
            shmem_cap = 20480u;
        } else {
            if (cudaFuncSetAttribute(eccp131_walk_general_kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
        uint32_t max_sh_slots = (shmem_cap > table_smem)
            ? (uint32_t)((shmem_cap - table_smem) / slot_bytes)
            : 0u;
        uint32_t need_pref = (params->batch_per_thread > 1u) ? (params->batch_per_thread - 1u) : 0u;
        ctx->sh_pref_slots = (need_pref < max_sh_slots) ? need_pref : max_sh_slots;
        ctx->shmem_bytes = table_smem + (size_t)ctx->sh_pref_slots * slot_bytes;
        global_pref_elems = (need_pref > ctx->sh_pref_slots)
            ? (size_t)(need_pref - ctx->sh_pref_slots) * (size_t)params->num_threads
            : 0u;
    }

    size_t pref_lo_bytes = global_pref_elems > 0u ? global_pref_elems * sizeof(uint4) : sizeof(uint4);
    size_t pref_hi_bytes = (ctx->use_warpspec && params->batch_per_thread <= 14u)
        ? sizeof(uint32_t)
        : (global_pref_elems > 0u ? global_pref_elems * sizeof(uint32_t) : sizeof(uint32_t));
    size_t events_bytes = (size_t)params->max_events * sizeof(EccP131Event);
    ctx->d_patch_cap = total_walks < PATCH_CHUNK_MAX ? total_walks : PATCH_CHUNK_MAX;
    ctx->h_patch_cap = total_walks;

    if (cudaMalloc(&ctx->d_table, sizeof(DeviceTable131)) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_lo, total_walks * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_lo, total_walks * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&ctx->d_xy4, total_walks * sizeof(uint2)) != cudaSuccess ||
        cudaMalloc(&ctx->d_t, total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_steps, total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_snap, total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_pref_lo, pref_lo_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_pref_hi, pref_hi_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_events, events_bytes) != cudaSuccess ||
        cudaMallocHost(&ctx->h_events, events_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_cycles, total_walks * sizeof(CycleItem131)) != cudaSuccess ||
        cudaMalloc(&ctx->d_counters, sizeof(RunCounters)) != cudaSuccess ||
        cudaMallocHost(&ctx->h_counters, sizeof(RunCounters)) != cudaSuccess ||
        cudaMalloc(&ctx->d_patches, ctx->d_patch_cap * sizeof(SlotPatch131)) != cudaSuccess ||
        cudaMalloc(&ctx->d_read_slot, sizeof(SlotPatch131)) != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "[eccp131_cuda] CUDA buffer allocation failed\n");
        eccp131_cuda_destroy(ctx);
        return NULL;
    }

    ctx->h_patches = (SlotPatch131 *)malloc(ctx->h_patch_cap * sizeof(SlotPatch131));
    ctx->patch_pos = (int32_t *)malloc(total_walks * sizeof(int32_t));
    ctx->slot_active = (uint8_t *)calloc(total_walks, sizeof(uint8_t));
    if (!ctx->h_patches || !ctx->patch_pos || !ctx->slot_active) {
        eccp131_cuda_destroy(ctx);
        return NULL;
    }
    ctx->active_count = 0;
    ctx->slot_active_valid = 1;
    for (size_t i = 0; i < total_walks; i++) ctx->patch_pos[i] = -1;

    /* Pre-add p to table entries on host -> zero runtime +p in hot loop */
    DeviceTable131 h_dev_tbl;
    for (uint32_t i = 0; i < TABLE_LEN; i++) {
        u140m rxp = host_add_p(&table[i].rx_m);
        u140m ryp = host_add_p(&table[i].ry_m);
        h_dev_tbl.rxp_lo[i] = make_uint4(rxp.v[0], rxp.v[1], rxp.v[2], rxp.v[3]);
        h_dev_tbl.ryp_lo[i] = make_uint4(ryp.v[0], ryp.v[1], ryp.v[2], ryp.v[3]);
        h_dev_tbl.rxy_hi[i] = make_uint2(rxp.v[4], ryp.v[4]);
    }

    err = cudaMemcpyAsync(ctx->d_table, &h_dev_tbl, sizeof(DeviceTable131),
                          cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(ctx->d_x_lo, 0, total_walks * sizeof(uint4), ctx->stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(ctx->d_y_lo, 0, total_walks * sizeof(uint4), ctx->stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(ctx->d_xy4, 0, total_walks * sizeof(uint2), ctx->stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(ctx->d_t, 0, total_walks * sizeof(uint64_t), ctx->stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(ctx->d_steps, 0, total_walks * sizeof(uint64_t), ctx->stream);
    if (err == cudaSuccess) err = cudaMemsetAsync(ctx->d_snap, 0, total_walks * sizeof(uint64_t), ctx->stream);
    cudaError_t sync_err = ctx->sync_event
        ? ((cudaEventRecord(ctx->sync_event, ctx->stream) == cudaSuccess)
           ? cudaEventSynchronize(ctx->sync_event)
           : cudaGetLastError())
        : cudaStreamSynchronize(ctx->stream);
    if (err == cudaSuccess) err = sync_err;
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "[eccp131_cuda] initialization failed: %s\n", cudaGetErrorString(err));
        eccp131_cuda_destroy(ctx);
        return NULL;
    }
    return (void *)ctx;
}

ECCP131_API void *eccp131_cuda_create(
    const EccP131Params *params,
    const TableEntry131 *table
) {
    return eccp131_cuda_create_on_device(params, table, -1);
}

ECCP131_API int eccp131_cuda_context_device_id(void *vctx) {
    if (!vctx) return -1;
    return ((EccP131Context *)vctx)->device_id;
}

ECCP131_API int eccp131_cuda_is_warpspec(void *vctx) {
    if (!vctx) return 0;
    return ((EccP131Context *)vctx)->use_warpspec;
}

ECCP131_API int eccp131_cuda_is_phase_aligned(void *vctx) {
    if (!vctx) return 0;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) return 0;
    if (ctx->patch_count == 0) {
        return (ctx->slots_aligned && ctx->has_active_slots) ? 1 : 0;
    }
    /* Read-only simulation of eccp131_flush_patches() so queued patches are reflected immediately. */
    int sim_aligned = ctx->slots_aligned;
    int sim_has_active = ctx->has_active_slots;
    uint32_t sim_phase = ctx->aligned_phase;
    if (ctx->patch_count == ctx->total_walks) {
        sim_aligned = 1;
        sim_has_active = 0;
        sim_phase = 0u;
    } else if (ctx->slot_active_valid) {
        size_t rem_active = ctx->active_count;
        for (size_t k = 0; k < ctx->patch_count; k++) {
            if (ctx->slot_active[ctx->h_patches[k].idx]) {
                rem_active--;
            }
        }
        if (rem_active == 0) {
            sim_aligned = 1;
            sim_has_active = 0;
            sim_phase = 0u;
        }
    }
    for (size_t k = 0; k < ctx->patch_count; k++) {
        const SlotPatch131 &hp = ctx->h_patches[k];
        if (sim_aligned && hp.active != 0u) {
            uint32_t ph = (uint32_t)(hp.steps & SNAP_MASK);
            if (!sim_has_active) {
                sim_phase = ph;
                sim_has_active = 1;
            } else if (ph != sim_phase) {
                sim_aligned = 0;
            }
        }
    }
    return (sim_aligned && sim_has_active) ? 1 : 0;
}

ECCP131_API uint64_t eccp131_cuda_cycle_escapes(void *vctx) {
    if (!vctx) return 0ULL;
    return ((EccP131Context *)vctx)->total_cycle_escapes;
}

ECCP131_API int eccp131_cuda_set_cycle_escapes(void *vctx, uint64_t val) {
    if (!vctx) return -1;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) return -1;
    ctx->total_cycle_escapes = val;
    return 0;
}

static inline cudaError_t eccp131_sync_stream(EccP131Context *ctx) {
    if (ctx->sync_event) {
        cudaError_t e = cudaEventRecord(ctx->sync_event, ctx->stream);
        if (e != cudaSuccess) return e;
        return cudaEventSynchronize(ctx->sync_event);
    }
    return cudaStreamSynchronize(ctx->stream);
}

ECCP131_API int eccp131_cuda_export_slots(
    void *vctx,
    void *out_x_lo,
    void *out_y_lo,
    void *out_xy4,
    void *out_t,
    void *out_steps,
    void *out_snap
) {
    if (!vctx || !out_x_lo || !out_y_lo || !out_xy4 || !out_t || !out_steps || !out_snap) return -1;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) return -1;

    CudaDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) return -1;
    if (eccp131_flush_patches(ctx) != 0) {
        ctx->poisoned = 1;
        return -1;
    }

    size_t n = ctx->total_walks;
    cudaError_t err = cudaMemcpyAsync(out_x_lo, ctx->d_x_lo, n * sizeof(uint4), cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(out_y_lo, ctx->d_y_lo, n * sizeof(uint4), cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(out_xy4, ctx->d_xy4, n * sizeof(uint2), cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(out_t, ctx->d_t, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(out_steps, ctx->d_steps, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(out_snap, ctx->d_snap, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        ctx->poisoned = 1;
        return -1;
    }
    return 0;
}

ECCP131_API int eccp131_cuda_import_slots(
    void *vctx,
    const void *in_x_lo,
    const void *in_y_lo,
    const void *in_xy4,
    const void *in_t,
    const void *in_steps,
    const void *in_snap
) {
    if (!vctx || !in_x_lo || !in_y_lo || !in_xy4 || !in_t || !in_steps || !in_snap) return -1;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) return -1;

    /* Pre-validate every slot on host BEFORE touching GPU memory (using alignment-safe
     * memcpy loads so arbitrary host buffers cannot trigger 16-byte SIMD alignment UB) so
     * invalid/corrupt imports return -2 atomically without modifying live device state. */
    size_t n = ctx->total_walks;
    uint64_t max_len = ctx->params.max_len;
    const uint8_t *p_x_lo = (const uint8_t *)in_x_lo;
    const uint8_t *p_y_lo = (const uint8_t *)in_y_lo;
    const uint8_t *p_xy4 = (const uint8_t *)in_xy4;
    const uint8_t *p_steps = (const uint8_t *)in_steps;
    int imp_aligned = 1;
    int imp_has_active = 0;
    uint32_t imp_phase = 0u;
    for (size_t i = 0; i < n; i++) {
        uint4 xlo, ylo;
        uint2 xy4;
        uint64_t steps_i;
        memcpy(&xlo, p_x_lo + i * sizeof(uint4), sizeof(uint4));
        memcpy(&ylo, p_y_lo + i * sizeof(uint4), sizeof(uint4));
        memcpy(&xy4, p_xy4 + i * sizeof(uint2), sizeof(uint2));
        memcpy(&steps_i, p_steps + i * sizeof(uint64_t), sizeof(uint64_t));
        if ((xy4.y & 0xfe000000u) != 0u) return -2; /* only bit 24 is active flag */
        u140m xm = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
        u140m ym = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
        if (!host_u140_lt_p(&xm) || !host_u140_lt_p(&ym)) return -2;
        uint32_t active = (xy4.y >> 24) & 1u;
        if (active != 0u) {
            if (steps_i >= max_len) return -2;
            if ((ym.v[0] & 1u) != 0u) return -2; /* active negation-map points have canonical even y_m */
            if (!host_u140_on_curve(&xm, &ym)) return -2;
            uint32_t ph = (uint32_t)(steps_i & SNAP_MASK);
            if (!imp_has_active) {
                imp_phase = ph;
                imp_has_active = 1;
            } else if (ph != imp_phase) {
                imp_aligned = 0;
            }
        }
    }

    CudaDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) return -1;

    for (size_t k = 0; k < ctx->patch_count; k++) {
        ctx->patch_pos[ctx->h_patches[k].idx] = -1;
    }
    ctx->patch_count = 0;

    cudaError_t err = cudaMemcpyAsync(ctx->d_x_lo, in_x_lo, n * sizeof(uint4), cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->d_y_lo, in_y_lo, n * sizeof(uint4), cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->d_xy4, in_xy4, n * sizeof(uint2), cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->d_t, in_t, n * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->d_steps, in_steps, n * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->d_snap, in_snap, n * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        ctx->poisoned = 1;
        return -1;
    }
    size_t imp_active_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        uint2 xy4;
        memcpy(&xy4, p_xy4 + i * sizeof(uint2), sizeof(uint2));
        uint8_t act = (uint8_t)((xy4.y >> 24) & 1u);
        ctx->slot_active[i] = act;
        imp_active_cnt += act;
    }
    ctx->active_count = imp_active_cnt;
    ctx->slot_active_valid = 1;
    ctx->slots_aligned = imp_aligned;
    ctx->has_active_slots = imp_has_active;
    ctx->aligned_phase = imp_phase;
    return 0;
}

ECCP131_API int eccp131_cuda_set_slot(
    void *vctx,
    uint32_t idx,
    const u140m *x_m,
    const u140m *y_m,
    uint64_t t,
    uint64_t steps,
    uint64_t snap_x,
    uint8_t active,
    uint8_t branch_j
) {
    if (!vctx || !x_m || !y_m) return -1;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) return -1;
    if ((size_t)idx >= ctx->total_walks) return -1;
    if (active > 1u) return -1;
    if (active != 0u && steps >= ctx->params.max_len) return -1;
    if (!host_u140_lt_p(x_m) || !host_u140_lt_p(y_m)) return -1;
    if (active != 0u && (((y_m->v[0] & 1u) != 0u) || !host_u140_on_curve(x_m, y_m))) return -1;

    SlotPatch131 p;
    memset(&p, 0, sizeof(SlotPatch131));
    p.idx = idx;
    p.active = active;
    p.branch_j = branch_j;
    p.snap_x = snap_x;
    p.t = t;
    p.steps = steps;
    p.x_m = *x_m;
    p.y_m = *y_m;

    int32_t pos = ctx->patch_pos[idx];
    if (pos >= 0) {
        ctx->h_patches[pos] = p;
    } else {
        ctx->patch_pos[idx] = (int32_t)ctx->patch_count;
        ctx->h_patches[ctx->patch_count++] = p;
    }
    return 0;
}

ECCP131_API int eccp131_cuda_get_slot(
    void *vctx,
    uint32_t idx,
    u140m *x_m,
    u140m *y_m,
    uint64_t *t,
    uint64_t *steps,
    uint64_t *snap_x,
    uint8_t *active,
    uint8_t *branch_j
) {
    if (!vctx) return -1;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned || (size_t)idx >= ctx->total_walks) return -1;

    SlotPatch131 p;
    int32_t pos = ctx->patch_pos[idx];
    if (pos >= 0) {
        p = ctx->h_patches[pos];
    } else {
        CudaDeviceGuard dev_guard(ctx->device_id);
        if (!dev_guard.ok) return -1;
        (void)cudaGetLastError();
        eccp131_read_slot_kernel<<<1, 1, 0, ctx->stream>>>(
            idx, ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
            ctx->d_t, ctx->d_steps, ctx->d_snap,
            ctx->d_read_slot
        );
        if (cudaGetLastError() != cudaSuccess) return -1;
        if (cudaMemcpyAsync(&p, ctx->d_read_slot, sizeof(SlotPatch131),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
        if (eccp131_sync_stream(ctx) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    if (x_m) *x_m = p.x_m;
    if (y_m) *y_m = p.y_m;
    if (t) *t = p.t;
    if (steps) *steps = p.steps;
    if (snap_x) *snap_x = p.snap_x;
    if (active) *active = p.active;
    if (branch_j) *branch_j = p.branch_j;
    return 0;
}

ECCP131_API int eccp131_cuda_init_slots_batch(
    void *vctx,
    const SlotInitReq131 *reqs,
    uint32_t count,
    const u140m *px_m, const u140m *py_m,
    const u140m *qx_m, const u140m *qy_m,
    const u140m *pqx_m, const u140m *pqy_m,
    uint32_t *out_inf_count
) {
    if (out_inf_count) *out_inf_count = 0u;
    if (!vctx || !px_m || !py_m || !qx_m || !qy_m || !pqx_m || !pqy_m) return -1;
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) return -1;
    if (count == 0u) return 0;
    if (!reqs) return -1;
    if (!host_u140_lt_p(px_m) || !host_u140_lt_p(py_m) ||
        !host_u140_lt_p(qx_m) || !host_u140_lt_p(qy_m) ||
        !host_u140_lt_p(pqx_m) || !host_u140_lt_p(pqy_m)) {
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        if ((size_t)reqs[i].idx >= ctx->total_walks) return -1;
    }

    CudaDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) return -1;
    if (eccp131_flush_patches(ctx) != 0) {
        ctx->poisoned = 1;
        return -1;
    }
    /* Reject duplicate slot indices (patch_pos is all -1 after flush) to prevent competing GPU writes. */
    int has_dup = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t sidx = reqs[i].idx;
        if (ctx->patch_pos[sidx] != -1) {
            has_dup = 1;
            break;
        }
        ctx->patch_pos[sidx] = 1;
    }
    for (uint32_t i = 0; i < count; i++) {
        ctx->patch_pos[reqs[i].idx] = -1;
    }
    if (has_dup) return -1;
    if (cudaMemsetAsync(&ctx->d_counters->overflow, 0, sizeof(uint32_t), ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        ctx->poisoned = 1;
        return -1;
    }

    const bool use_par16 = (count < 4096u);
    if (use_par16) {
        if (!ctx->d_init_bases) {
            if (cudaMalloc(&ctx->d_init_bases, 96u * sizeof(u140m)) != cudaSuccess) {
                ctx->d_init_bases = NULL;
                (void)cudaGetLastError();
                ctx->poisoned = 1;
                return -1;
            }
        }
        u140m key[6] = {*px_m, *py_m, *qx_m, *qy_m, *pqx_m, *pqy_m};
        if (!ctx->init_bases_valid || memcmp(ctx->init_bases_key, key, sizeof(key)) != 0) {
            (void)cudaGetLastError();
            eccp131_precompute_init_bases_kernel<<<1u, 32u, 0, ctx->stream>>>(
                *px_m, *py_m, *qx_m, *qy_m, *pqx_m, *pqy_m, ctx->d_init_bases
            );
            if (cudaGetLastError() != cudaSuccess) {
                ctx->poisoned = 1;
                return -1;
            }
            memcpy(ctx->init_bases_key, key, sizeof(key));
            ctx->init_bases_valid = 1;
        }
    }

    size_t offset = 0;
    while (offset < (size_t)count) {
        size_t chunk = (size_t)count - offset;
        if (chunk > ctx->d_patch_cap) chunk = ctx->d_patch_cap;
        cudaError_t err = cudaMemcpyAsync(
            ctx->d_patches,
            reqs + offset,
            chunk * sizeof(SlotInitReq131),
            cudaMemcpyHostToDevice,
            ctx->stream
        );
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            ctx->poisoned = 1;
            return -1;
        }
        uint32_t n = (uint32_t)chunk;
        (void)cudaGetLastError();
        if (use_par16) {
            uint32_t tot_t = n * 16u;
            uint32_t block = (n <= 512u) ? 32u : 128u;
            uint32_t grid = (tot_t + block - 1u) / block;
            eccp131_init_slots_par16_kernel<<<grid, block, 0, ctx->stream>>>(
                reinterpret_cast<const SlotInitReq131 *>(ctx->d_patches),
                n,
                ctx->params.w,
                ctx->d_init_bases,
                ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
                ctx->d_t, ctx->d_steps, ctx->d_snap,
                &ctx->d_counters->overflow
            );
        } else {
            uint32_t block = n < 256u ? n : 256u;
            uint32_t grid = (n + block - 1u) / block;
            eccp131_init_slots_kernel<<<grid, block, 0, ctx->stream>>>(
                reinterpret_cast<const SlotInitReq131 *>(ctx->d_patches),
                n,
                ctx->params.w,
                *px_m, *py_m, *qx_m, *qy_m, *pqx_m, *pqy_m,
                ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
                ctx->d_t, ctx->d_steps, ctx->d_snap,
                &ctx->d_counters->overflow
            );
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            ctx->poisoned = 1;
            return -1;
        }
        offset += chunk;
    }

    uint32_t inf_cnt = 0u;
    cudaError_t err = cudaMemcpyAsync(&inf_cnt, &ctx->d_counters->overflow, sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        ctx->poisoned = 1;
        return -1;
    }
    if (out_inf_count) *out_inf_count = inf_cnt;
    if (inf_cnt == 0u) {
        if ((size_t)count == ctx->total_walks) {
            memset(ctx->slot_active, 1, ctx->total_walks);
            ctx->active_count = ctx->total_walks;
            ctx->slot_active_valid = 1;
            ctx->slots_aligned = 1;
            ctx->aligned_phase = 0u;
            ctx->has_active_slots = 1;
        } else if (ctx->slot_active_valid) {
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sidx = reqs[i].idx;
                if (ctx->slot_active[sidx]) {
                    ctx->slot_active[sidx] = 0;
                    ctx->active_count--;
                }
            }
            if (ctx->active_count == 0) {
                ctx->slots_aligned = 1;
                ctx->has_active_slots = 0;
                ctx->aligned_phase = 0u;
            }
            for (uint32_t i = 0; i < count; i++) {
                ctx->slot_active[reqs[i].idx] = 1;
            }
            ctx->active_count += (size_t)count;
            if (ctx->slots_aligned) {
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = 0u;
                    ctx->has_active_slots = 1;
                } else if (ctx->aligned_phase != 0u) {
                    ctx->slots_aligned = 0;
                }
            }
        } else {
            if (ctx->slots_aligned) {
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = 0u;
                    ctx->has_active_slots = 1;
                } else if (ctx->aligned_phase != 0u) {
                    ctx->slots_aligned = 0;
                }
            }
        }
    } else if (inf_cnt == count) {
        if ((size_t)count == ctx->total_walks) {
            memset(ctx->slot_active, 0, ctx->total_walks);
            ctx->active_count = 0;
            ctx->slot_active_valid = 1;
            ctx->slots_aligned = 1;
            ctx->aligned_phase = 0u;
            ctx->has_active_slots = 0;
        } else if (ctx->slot_active_valid) {
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sidx = reqs[i].idx;
                if (ctx->slot_active[sidx]) {
                    ctx->slot_active[sidx] = 0;
                    ctx->active_count--;
                }
            }
            if (ctx->active_count == 0) {
                ctx->slots_aligned = 1;
                ctx->has_active_slots = 0;
                ctx->aligned_phase = 0u;
            }
        }
    } else {
        /* Rare partial-infinity init (~2^-131): fall back conservatively on slot_active tracking. */
        ctx->slot_active_valid = 0;
        if ((size_t)count == ctx->total_walks) {
            ctx->slots_aligned = 1;
            ctx->aligned_phase = 0u;
            ctx->has_active_slots = 1;
        } else {
            if (ctx->slots_aligned) {
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = 0u;
                    ctx->has_active_slots = 1;
                } else if (ctx->aligned_phase != 0u) {
                    ctx->slots_aligned = 0;
                }
            }
        }
    }
    return 0;
}

ECCP131_API void *eccp131_cuda_events_ptr(void *vctx) {
    if (!vctx) return NULL;
    return (void *)((EccP131Context *)vctx)->h_events;
}

ECCP131_API const char *eccp131_cuda_device_name(void *vctx) {
    if (!vctx) return "";
    return ((EccP131Context *)vctx)->device_name;
}

ECCP131_API uint64_t eccp131_cuda_run(void *vctx, uint32_t num_steps, uint32_t *out_events, int *out_err) {
    if (out_events) *out_events = 0;
    if (out_err) *out_err = 0;
    if (!vctx) {
        if (out_err) *out_err = -1;
        return 0;
    }
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (ctx->poisoned) {
        if (out_err) *out_err = -1;
        return 0;
    }
    if (num_steps == 0u) return 0ULL;
    if (ctx->use_warpspec && num_steps > (UINT32_MAX / 2u)) {
        /* Recoverable invalid argument: do NOT poison context */
        if (out_err) *out_err = -3;
        return 0;
    }

    CudaDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) {
        if (out_err) *out_err = -1;
        return 0;
    }
    if (eccp131_flush_patches(ctx) != 0) {
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0;
    }
    if (cudaMemsetAsync(ctx->d_counters, 0, sizeof(RunCounters), ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0;
    }

    EccP131Params p = ctx->params;
    p.num_steps = num_steps;

    const bool use_split_fast = (ECCP131_WS_SPLIT_FAST != 0) &&
                                ctx->use_warpspec &&
                                ctx->slots_aligned &&
                                ctx->has_active_slots &&
                                ((p.max_len & SNAP_MASK) == 0ULL);

    (void)cudaGetLastError();
    cudaError_t err = cudaSuccess;
    if (use_split_fast) {
        uint32_t grid = p.num_threads / WS_WALKER_THREADS;
        uint32_t ph = ctx->aligned_phase;
        uint32_t rem = num_steps;
        uint32_t queued_ops = 0u;
        bool counters_synced = false;
        while (rem > 0u) {
            if (ph < SNAP_WINDOW) {
                uint32_t snap_n = SNAP_WINDOW - ph;
                if (snap_n > rem) snap_n = rem;
                uint32_t target_ph = ph + snap_n;
                p.num_steps = snap_n;
                launch_warpspec_dispatch(grid, ctx->shmem_bytes, ctx->stream, p, ctx);
                err = cudaGetLastError();
                if (err != cudaSuccess) break;
                eccp131_escape_cycles_catchup_kernel<<<64u, 128u, 0, ctx->stream>>>(
                    p, target_ph, ctx->d_cycles, ctx->d_table,
                    ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
                    ctx->d_t, ctx->d_steps, ctx->d_snap,
                    ctx->d_events, ctx->d_counters
                );
                err = cudaGetLastError();
                if (err != cudaSuccess) break;
                err = cudaMemsetAsync(&ctx->d_counters->cycle_count, 0,
                                      sizeof(unsigned long long), ctx->stream);
                if (err != cudaSuccess) break;
                ph = target_ph;
                rem -= snap_n;
                queued_ops += 3u;
            } else {
                uint32_t fast_max = (uint32_t)(SNAP_MASK + 1ULL) - ph;
                uint32_t fast_n = (rem < fast_max) ? rem : fast_max;
                uint32_t save_snap = (ph + fast_n == (uint32_t)(SNAP_MASK + 1ULL)) ? 1u : 0u;
                p.num_steps = fast_n;
                launch_warpspec_fast_dispatch(grid, ctx->shmem_bytes, ctx->stream, p, save_snap, ctx);
                err = cudaGetLastError();
                if (err != cudaSuccess) break;
                ph = (ph + fast_n) & (uint32_t)SNAP_MASK;
                rem -= fast_n;
                queued_ops += 1u;
            }
            /* Bound in-flight stream queue depth (every 64 macro-cycles = 65,536 steps) and stop early on overflow. */
            if (rem > 0u && queued_ops >= 256u) {
                err = cudaMemcpyAsync(ctx->h_counters, ctx->d_counters, sizeof(RunCounters),
                                      cudaMemcpyDeviceToHost, ctx->stream);
                if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
                if (err != cudaSuccess) break;
                queued_ops = 0u;
                if (ctx->h_counters->overflow != 0u ||
                    (uint64_t)ctx->h_counters->ev_count > (uint64_t)ctx->params.max_events) {
                    counters_synced = true;
                    break;
                }
            }
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            ctx->poisoned = 1;
            fprintf(stderr, "[eccp131_cuda] split fast/snap launch/sync failed: %s\n", cudaGetErrorString(err));
            if (out_err) *out_err = -1;
            return 0;
        }
        if (!counters_synced) {
            err = cudaMemcpyAsync(ctx->h_counters, ctx->d_counters, sizeof(RunCounters),
                                  cudaMemcpyDeviceToHost, ctx->stream);
            if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                ctx->poisoned = 1;
                fprintf(stderr, "[eccp131_cuda] split fast/snap execution failed: %s\n", cudaGetErrorString(err));
                if (out_err) *out_err = -1;
                return 0;
            }
        }
        ctx->aligned_phase = ph;
        ctx->total_cycle_escapes += (uint64_t)ctx->h_counters->escaped_count;
    } else {
        if (ctx->use_warpspec) {
            uint32_t grid = p.num_threads / WS_WALKER_THREADS;
            launch_warpspec_dispatch(grid, ctx->shmem_bytes, ctx->stream, p, ctx);
        } else {
            uint32_t nthreads = p.num_threads;
            uint32_t block = nthreads < WALK_BLOCK_SIZE ? nthreads : WALK_BLOCK_SIZE;
            uint32_t grid = (nthreads + block - 1u) / block;
            eccp131_walk_general_kernel<<<grid, block, ctx->shmem_bytes, ctx->stream>>>(
                p, ctx->sh_pref_slots, ctx->d_table,
                ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
                ctx->d_t, ctx->d_steps, ctx->d_snap,
                ctx->d_pref_lo, ctx->d_pref_hi,
                ctx->d_events, ctx->d_cycles, ctx->d_counters
            );
        }

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            ctx->poisoned = 1;
            fprintf(stderr, "[eccp131_cuda] kernel launch failed: %s\n", cudaGetErrorString(err));
            if (out_err) *out_err = -1;
            return 0;
        }
        err = cudaMemcpyAsync(ctx->h_counters, ctx->d_counters, sizeof(RunCounters),
                              cudaMemcpyDeviceToHost, ctx->stream);
        if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            ctx->poisoned = 1;
            fprintf(stderr, "[eccp131_cuda] kernel execution failed: %s\n", cudaGetErrorString(err));
            if (out_err) *out_err = -1;
            return 0;
        }

        uint64_t cycle_cnt = (uint64_t)ctx->h_counters->cycle_count;
        if (cycle_cnt > 0ULL) {
            uint32_t c_n = (uint32_t)cycle_cnt;
            uint32_t c_block = c_n < 128u ? c_n : 128u;
            uint32_t c_grid = (c_n + c_block - 1u) / c_block;
            (void)cudaGetLastError();
            eccp131_escape_cycles_kernel<<<c_grid, c_block, 0, ctx->stream>>>(
                p, c_n, ctx->d_cycles, ctx->d_table,
                ctx->d_x_lo, ctx->d_y_lo, ctx->d_xy4,
                ctx->d_t, ctx->d_steps, ctx->d_snap,
                ctx->d_events, ctx->d_counters
            );
            err = cudaGetLastError();
            if (err == cudaSuccess) {
                err = cudaMemcpyAsync(ctx->h_counters, ctx->d_counters, sizeof(RunCounters),
                                      cudaMemcpyDeviceToHost, ctx->stream);
            }
            if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                ctx->poisoned = 1;
                fprintf(stderr, "[eccp131_cuda] cycle-escape kernel failed: %s\n", cudaGetErrorString(err));
                if (out_err) *out_err = -1;
                return 0;
            }
            ctx->total_cycle_escapes += (uint64_t)ctx->h_counters->escaped_count;
            ctx->slots_aligned = 0; /* unaligned escape pauses leave slots at mixed phases */
        } else if (ctx->slots_aligned && ctx->has_active_slots) {
            ctx->aligned_phase = (uint32_t)(((uint64_t)ctx->aligned_phase + (uint64_t)num_steps) & SNAP_MASK);
        }
    }

    uint64_t ev = (uint64_t)ctx->h_counters->ev_count;
    uint32_t overflow = ctx->h_counters->overflow;
    uint64_t total_steps = (uint64_t)ctx->h_counters->steps_total;

    if (overflow != 0u || ev > (uint64_t)ctx->params.max_events) {
        ctx->poisoned = 1;
        fprintf(stderr, "[eccp131_cuda] event buffer overflow: count=%llu max=%u sticky=%u\n",
                (unsigned long long)ev, ctx->params.max_events, overflow);
        if (out_events) *out_events = 0;
        if (out_err) *out_err = -2;
        return total_steps;
    }

    if (ev > 0ULL) {
        err = cudaMemcpyAsync(ctx->h_events, ctx->d_events, (size_t)ev * sizeof(EccP131Event),
                              cudaMemcpyDeviceToHost, ctx->stream);
        if (err == cudaSuccess) err = eccp131_sync_stream(ctx);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            ctx->poisoned = 1;
            fprintf(stderr, "[eccp131_cuda] event D2H failed: %s\n", cudaGetErrorString(err));
            if (out_events) *out_events = 0;
            if (out_err) *out_err = -1;
            return 0;
        }
        if (ctx->slot_active_valid) {
            for (uint64_t i = 0; i < ev; i++) {
                uint32_t widx = ctx->h_events[i].walk_idx;
                if ((size_t)widx < ctx->total_walks && ctx->slot_active[widx]) {
                    ctx->slot_active[widx] = 0;
                    ctx->active_count--;
                }
            }
            if (ctx->active_count == 0) {
                ctx->has_active_slots = 0;
                ctx->slots_aligned = 1;
                ctx->aligned_phase = 0u;
            }
        }
    }
    if (out_events) *out_events = (uint32_t)ev;
    return total_steps;
}

ECCP131_API void eccp131_cuda_destroy(void *vctx) {
    EccP131Context *ctx = (EccP131Context *)vctx;
    if (!ctx) return;
    CudaDeviceGuard dev_guard(ctx->device_id);
    if (dev_guard.ok) {
        if (ctx->stream) {
            (void)cudaStreamSynchronize(ctx->stream);
        }
        if (ctx->sync_event) {
            (void)cudaEventDestroy(ctx->sync_event);
        }
        if (ctx->stream) {
            (void)cudaStreamDestroy(ctx->stream);
        }
        if (ctx->d_table)      cudaFree(ctx->d_table);
        if (ctx->d_init_bases) cudaFree(ctx->d_init_bases);
        if (ctx->d_x_lo)      cudaFree(ctx->d_x_lo);
        if (ctx->d_y_lo)      cudaFree(ctx->d_y_lo);
        if (ctx->d_xy4)       cudaFree(ctx->d_xy4);
        if (ctx->d_t)         cudaFree(ctx->d_t);
        if (ctx->d_steps)     cudaFree(ctx->d_steps);
        if (ctx->d_snap)      cudaFree(ctx->d_snap);
        if (ctx->d_pref_lo)   cudaFree(ctx->d_pref_lo);
        if (ctx->d_pref_hi)   cudaFree(ctx->d_pref_hi);
        if (ctx->d_events)    cudaFree(ctx->d_events);
        if (ctx->h_events)    cudaFreeHost(ctx->h_events);
        if (ctx->d_cycles)    cudaFree(ctx->d_cycles);
        if (ctx->d_counters)  cudaFree(ctx->d_counters);
        if (ctx->h_counters)  cudaFreeHost(ctx->h_counters);
        if (ctx->d_patches)   cudaFree(ctx->d_patches);
        if (ctx->d_read_slot) cudaFree(ctx->d_read_slot);
    } else {
        fprintf(stderr, "[eccp131_cuda] warning: unable to select device %d during destroy\n",
                ctx->device_id);
    }
    free(ctx->h_patches);
    free(ctx->patch_pos);
    free(ctx->slot_active);
    free(ctx);
}

} /* extern "C" */
