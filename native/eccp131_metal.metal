/*
 * Apple Silicon Metal GPU solver shaders for Certicom ECCp-131 (challenge-2009.pdf, p. 48).
 *
 * Prime field:
 *   p = 0x04_8E1D43F2_93469E33_194C4318_6B3ABC0B  (131 bits, R = 2^140 in 5x28-bit)
 *
 * Architecture (ABI v1; 100% bit-identical to native/eccp131_cuda.cu & native/eccp131_cpu_replay.c):
 *   1. 5x28-bit Montgomery arithmetic (R = 2^140, literal immediates for p/2p/3p, fused
 *      mont_sqr_sub2_p3_28 + mont_mul_sub_p_28 via excess-borrow decomposition, borrow-free
 *      sub_p_28_red / sub_red_28, branchless mod_neg28_nz, zero mont_reduce in hot loop).
 *   2. Unified 1-loop Pornin 2020 5x30-bit binary XGCD modular inversion (mont_inv28_divsteps_ee)
 *      with branchless 64-bit inner step, u = R^2 mod p initialization, and SIMD-group-convergent
 *      60-bit exact tail + xa==0 early exit in walk kernels (scalar per-lane in divergent kernels).
 *   3. Ping-Pong Fused Single-Pass walk kernels (1 read + 1 write of 40 B/walk per step):
 *        - eccp131_walk_fast_metal_kernel: phase-locked pure-fast kernel (zero snap/cycle logic
 *          during steps 16..1023 mod 1024; snap + max_len check once on exit when landing on m==0).
 *        - eccp131_walk_metal_kernel: full snap/cycle/max_len kernel for arbitrary phases & sizes.
 *        - Threadgroup-memory 256-entry pre-added walk table (10 KB) + threadgroup prefix slots
 *          (remaining <= 22 KB), spilling overflow prefix slots to unified device memory.
 *        - Zero 64-bit device atomics: atomic_uint for ev_count/cycle_count/escaped_count/overflow
 *          and per-threadgroup tree reduction of ulong step totals into tg_steps[].
 *   4. On-GPU canonical-vertex doubling cycle-escape kernels (eccp131_escape_cycles_metal_kernel
 *      and phase-locked eccp131_escape_cycles_catchup_metal_kernel) + Shamir 128-bit batch init
 *      kernel (eccp131_init_slots_metal_kernel).
 */

#include <metal_stdlib>
using namespace metal;

constant uint FC_W [[function_constant(0)]];
constant uint FC_B [[function_constant(1)]];
constant bool FC_USE_TG_TBL [[function_constant(2)]];
constant uint FC_INV_LEVELS [[function_constant(3)]];
constant uint FC_SH_PREF_SLOTS [[function_constant(4)]];

constant uint EVENT_DP          = 2u;
constant uint EVENT_ABANDONED   = 3u;
constant uint MASK28            = 0x0fffffffu;
constant uint MASK30            = 0x3fffffffu;
constant uint TABLE_LEN         = 256u;
constant uint TABLE_MASK        = 255u;
constant ulong SNAP_MASK        = 1023UL;
constant uint SNAP_WINDOW       = 16u;
constant ulong DEGEN_FLAG       = 1UL << 63;

/* Certicom ECCp-131 prime p in 5x28-bit little-endian limbs (R = 2^140) */
constant uint P0  = 0x0b3abc0bu;
constant uint P1  = 0x04c43186u;
constant uint P2  = 0x069e3319u;
constant uint P3  = 0x043f2934u;
constant uint P4  = 0x00048e1du;

/* 2*p in 5x28-bit little-endian limbs */
constant uint P2_0 = 0x06757816u;
constant uint P2_1 = 0x0988630du;
constant uint P2_2 = 0x0d3c6632u;
constant uint P2_3 = 0x087e5268u;
constant uint P2_4 = 0x00091c3au;

/* 3*p in 5x28-bit little-endian limbs */
constant uint P3_0 = 0x01b03421u;
constant uint P3_1 = 0x0e4c9494u;
constant uint P3_2 = 0x03da994bu;
constant uint P3_3 = 0x0cbd7b9du;
constant uint P3_4 = 0x000daa57u;

/* Montgomery constants for R = 2^140 mod p */
constant uint N0INV28 = 0x085b105du;
constant uint N0INV32 = 0x985b105du;
constant uint PINV30  = (0u - N0INV32) & MASK30;

constant uint ONE0 = 0x00bda55fu;
constant uint ONE1 = 0x030613f7u;
constant uint ONE2 = 0x02728e29u;
constant uint ONE3 = 0x06324cf0u;
constant uint ONE4 = 0x0000ef3au;

/* R^2 mod p = (2^140)^2 mod p in 5x30-bit little-endian limbs */
constant int R2_30_0 = 0x289f60e3;
constant int R2_30_1 = 0x3b1b057a;
constant int R2_30_2 = 0x0b84fd30;
constant int R2_30_3 = 0x39084f6e;
constant int R2_30_4 = 0x0000034b;

/* Certicom ECCp-131 curve parameters a, b in Montgomery form */
constant uint A_M0 = 0x099c805fu;
constant uint A_M1 = 0x0e2a2234u;
constant uint A_M2 = 0x01010b35u;
constant uint A_M3 = 0x0a92e521u;
constant uint A_M4 = 0x00026dc2u;

/* p in 5x30-bit little-endian limbs for Pornin 2020 binary XGCD */
constant uint P30_0 = (P0 | (P1 << 28)) & MASK30;
constant uint P30_1 = ((P1 >> 2) | (P2 << 26)) & MASK30;
constant uint P30_2 = ((P2 >> 4) | (P3 << 24)) & MASK30;
constant uint P30_3 = ((P3 >> 6) | (P4 << 22)) & MASK30;
constant uint P30_4 = (P4 >> 8);
constant uint P30_TOP32 = (P30_4 << 21) | (P30_3 >> 9);
constant ulong P30_X62  = (ulong(P30_TOP32) << 30) | ulong(P30_0);

/* Excess-borrow decompositions for borrow-free redundant subtractions */
constant uint P2_R0 = P2_0 + (1u << 28);
constant uint P2_R1 = P2_1 - 1u + (1u << 28);
constant uint P2_R2 = P2_2 - 1u + (1u << 28);
constant uint P2_R3 = P2_3 - 1u + (1u << 28);
constant uint P2_R4 = P2_4 - 1u;

constant uint P3_EX0  = P3_0 + (2u << 28);
constant uint P3_EX1  = P3_1 - 2u + (2u << 28);
constant uint P3_EX2  = P3_2 - 2u + (2u << 28);
constant ulong P3_EX34 = ulong(P3_3 - 2u) | (ulong(P3_4) << 28);

constant uint P1_EX0  = P0 + (1u << 28);
constant uint P1_EX1  = P1 - 1u + (1u << 28);
constant uint P1_EX2  = P2 - 1u + (1u << 28);
constant ulong P1_EX34 = ulong(P3 - 1u) | (ulong(P4) << 28);

/* Shared host/device ABI structs (verified via static_assert to match C ABI byte-for-byte) */
struct u140m {
    uint v[5];
};

struct s150 {
    int v[5];
};

struct DeviceTable131 {
    uint4 rxp_lo[TABLE_LEN];
    uint4 ryp_lo[TABLE_LEN];
    uint2 rxy_hi[TABLE_LEN];
};

struct EccP131Params {
    uint w;
    uint _pad0;
    ulong dp_mask;
    ulong max_len;
    uint num_threads;
    uint batch_per_thread;
    uint num_steps;
    uint max_events;
};

struct EccP131Event {
    uint walk_idx;
    uint kind;
    ulong t;
    ulong steps;
    uint cycle_len;
    uint _pad;
    u140m x;
    u140m y;
};

struct MetalRunCounters {
    atomic_uint ev_count;
    atomic_uint cycle_count;
    atomic_uint escaped_count;
    atomic_uint overflow;
};

struct CycleItem131 {
    uint walk_idx;
    uint cycle_len;
};

struct SlotInitReq131 {
    uint idx;
    uint _pad;
    ulong t;
    ulong a_lo;
    ulong a_hi;
    ulong b_lo;
    ulong b_hi;
};

struct MetalWalkAux {
    uint sh_pref_slots;
    uint save_snap_on_exit;
    uint target_phase;
    uint _pad;
};

struct MetalInitParams {
    uint count;
    uint w;
    u140m px_m;
    u140m py_m;
    u140m qx_m;
    u140m qy_m;
    u140m pqx_m;
    u140m pqy_m;
};

static_assert(P30_TOP32 == 0x91c3a87eu, "P30_TOP32 mismatch");
static_assert(sizeof(u140m) == 20, "u140m size mismatch");
static_assert(sizeof(DeviceTable131) == 10240, "DeviceTable131 size mismatch");
static_assert(sizeof(EccP131Params) == 40, "EccP131Params size mismatch");
static_assert(sizeof(EccP131Event) == 72, "EccP131Event size mismatch");
static_assert(sizeof(MetalRunCounters) == 16, "MetalRunCounters size mismatch");
static_assert(sizeof(CycleItem131) == 8, "CycleItem131 size mismatch");
static_assert(sizeof(SlotInitReq131) == 48, "SlotInitReq131 size mismatch");
static_assert(sizeof(MetalWalkAux) == 16, "MetalWalkAux size mismatch");
static_assert(sizeof(MetalInitParams) == 128, "MetalInitParams size mismatch");

/* ==========================================================================
 * 5x28-BIT MONTGOMERY ARITHMETIC (R = 2^140)
 * ========================================================================== */

inline ulong mul_wide_u32(uint a, uint b) {
    return ulong(a) * ulong(b);
}

inline ulong mad_wide_u32(uint a, uint b, ulong c) {
    return ulong(a) * ulong(b) + c;
}

inline long mul_wide_s32(int a, int b) {
    return long(a) * long(b);
}

inline long mad_wide_s32(int a, int b, long c) {
    return long(a) * long(b) + c;
}

inline uint shr28_u32(ulong t) {
    return uint(t >> 28);
}

inline u140m make_u140(uint v0, uint v1, uint v2, uint v3, uint v4) {
    u140m r;
    r.v[0] = v0; r.v[1] = v1; r.v[2] = v2; r.v[3] = v3; r.v[4] = v4;
    return r;
}

inline u140m u140_one() {
    return make_u140(ONE0, ONE1, ONE2, ONE3, ONE4);
}

inline u140m u140_to_u150(u140m a) {
    return make_u140(
        (a.v[0] | (a.v[1] << 28)) & MASK30,
        ((a.v[1] >> 2) | (a.v[2] << 26)) & MASK30,
        ((a.v[2] >> 4) | (a.v[3] << 24)) & MASK30,
        ((a.v[3] >> 6) | (a.v[4] << 22)) & MASK30,
        a.v[4] >> 8
    );
}

inline u140m u150_to_u140(u140m a) {
    return make_u140(
        a.v[0] & MASK28,
        ((a.v[0] >> 28) | (a.v[1] << 2)) & MASK28,
        ((a.v[1] >> 26) | (a.v[2] << 4)) & MASK28,
        ((a.v[2] >> 24) | (a.v[3] << 6)) & MASK28,
        ((a.v[3] >> 22) | (a.v[4] << 8)) & MASK28
    );
}

inline u140m u140_to_u160_packed(u140m a) {
    return make_u140(
        a.v[0] | (a.v[1] << 28),
        (a.v[1] >> 4) | (a.v[2] << 24),
        (a.v[2] >> 8) | (a.v[3] << 20),
        (a.v[3] >> 12) | (a.v[4] << 16),
        a.v[4] >> 16
    );
}

inline bool u140_is_zero(u140m a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0u;
}

inline bool u140_eq_p(u140m a) {
    return a.v[0] == P0 && a.v[1] == P1 && a.v[2] == P2 && a.v[3] == P3 && a.v[4] == P4;
}

inline bool u140_lt(u140m a, u140m b) {
    if (a.v[4] != b.v[4]) return a.v[4] < b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] < b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[0] < b.v[0];
}

inline bool u140_ge(u140m a, u140m b) {
    return !u140_lt(a, b);
}

inline u140m u150_sub(u140m a, u140m b) {
    u140m r;
    uint bw = 0u;
    for (int i = 0; i < 5; i++) {
        uint d = a.v[i] - b.v[i] - bw;
        r.v[i] = d & MASK30;
        bw = (d >> 31);
    }
    return r;
}

inline u140m sub_pre_28(u140m ap, u140m b) {
    u140m r;
    uint bw = 0u, t;
    t = ap.v[0] - b.v[0];      r.v[0] = t & MASK28; bw = t >> 31;
    t = ap.v[1] - b.v[1] - bw; r.v[1] = t & MASK28; bw = t >> 31;
    t = ap.v[2] - b.v[2] - bw; r.v[2] = t & MASK28; bw = t >> 31;
    t = ap.v[3] - b.v[3] - bw; r.v[3] = t & MASK28; bw = t >> 31;
    r.v[4] = ap.v[4] - b.v[4] - bw;
    return r;
}

inline u140m sub_p_28_red(u140m a, u140m b) {
    return make_u140(
        P2_R0 + a.v[0] - b.v[0],
        P2_R1 + a.v[1] - b.v[1],
        P2_R2 + a.v[2] - b.v[2],
        P2_R3 + a.v[3] - b.v[3],
        P2_R4 + a.v[4] - b.v[4]
    );
}

inline u140m sub_red_28(u140m ap_r, u140m b) {
    return make_u140(
        ap_r.v[0] - b.v[0],
        ap_r.v[1] - b.v[1],
        ap_r.v[2] - b.v[2],
        ap_r.v[3] - b.v[3],
        ap_r.v[4] - b.v[4]
    );
}

inline u140m sub_p_28(u140m a, u140m b) {
    u140m r;
    int c = 0, t;
    t = int(a.v[0]) + int(P0) - int(b.v[0]);     r.v[0] = uint(t) & MASK28; c = t >> 28;
    t = int(a.v[1]) + int(P1) - int(b.v[1]) + c; r.v[1] = uint(t) & MASK28; c = t >> 28;
    t = int(a.v[2]) + int(P2) - int(b.v[2]) + c; r.v[2] = uint(t) & MASK28; c = t >> 28;
    t = int(a.v[3]) + int(P3) - int(b.v[3]) + c; r.v[3] = uint(t) & MASK28; c = t >> 28;
    r.v[4] = uint(int(a.v[4]) + int(P4) - int(b.v[4]) + c);
    return r;
}

inline u140m sub2_p2_28(u140m a, u140m b, u140m c_in) {
    u140m r;
    int carry = 0, t;
    t = int(a.v[0]) + int(P2_0) - int(b.v[0]) - int(c_in.v[0]);         r.v[0] = uint(t) & MASK28; carry = t >> 28;
    t = int(a.v[1]) + int(P2_1) - int(b.v[1]) - int(c_in.v[1]) + carry; r.v[1] = uint(t) & MASK28; carry = t >> 28;
    t = int(a.v[2]) + int(P2_2) - int(b.v[2]) - int(c_in.v[2]) + carry; r.v[2] = uint(t) & MASK28; carry = t >> 28;
    t = int(a.v[3]) + int(P2_3) - int(b.v[3]) - int(c_in.v[3]) + carry; r.v[3] = uint(t) & MASK28; carry = t >> 28;
    r.v[4] = uint(int(a.v[4]) + int(P2_4) - int(b.v[4]) - int(c_in.v[4]) + carry);
    return r;
}

inline u140m sub_if_ge_p2(u140m a) {
    uint d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P2_0;      d0 = t & MASK28; bw = t >> 31;
    t = a.v[1] - P2_1 - bw; d1 = t & MASK28; bw = t >> 31;
    t = a.v[2] - P2_2 - bw; d2 = t & MASK28; bw = t >> 31;
    t = a.v[3] - P2_3 - bw; d3 = t & MASK28; bw = t >> 31;
    t = a.v[4] - P2_4 - bw; d4 = t;          bw = t >> 31;
    return make_u140(bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4);
}

inline u140m sub_if_ge_p(u140m a) {
    uint d0, d1, d2, d3, d4, bw = 0u, t;
    t = a.v[0] - P0;      d0 = t & MASK28; bw = t >> 31;
    t = a.v[1] - P1 - bw; d1 = t & MASK28; bw = t >> 31;
    t = a.v[2] - P2 - bw; d2 = t & MASK28; bw = t >> 31;
    t = a.v[3] - P3 - bw; d3 = t & MASK28; bw = t >> 31;
    t = a.v[4] - P4 - bw; d4 = t;          bw = t >> 31;
    return make_u140(bw ? a.v[0] : d0, bw ? a.v[1] : d1, bw ? a.v[2] : d2, bw ? a.v[3] : d3, bw ? a.v[4] : d4);
}

inline u140m add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint c = 0u, t;
    t = a.v[0] + b.v[0];     r.v[0] = t & MASK28; c = t >> 28;
    t = a.v[1] + b.v[1] + c; r.v[1] = t & MASK28; c = t >> 28;
    t = a.v[2] + b.v[2] + c; r.v[2] = t & MASK28; c = t >> 28;
    t = a.v[3] + b.v[3] + c; r.v[3] = t & MASK28; c = t >> 28;
    r.v[4] = a.v[4] + b.v[4] + c;
    return sub_if_ge_p(r);
}

inline u140m mod_neg28_nz(u140m a) {
    u140m r;
    uint bw = 0u, t;
    t = P0 - a.v[0];      r.v[0] = t & MASK28; bw = t >> 31;
    t = P1 - a.v[1] - bw; r.v[1] = t & MASK28; bw = t >> 31;
    t = P2 - a.v[2] - bw; r.v[2] = t & MASK28; bw = t >> 31;
    t = P3 - a.v[3] - bw; r.v[3] = t & MASK28; bw = t >> 31;
    r.v[4] = P4 - a.v[4] - bw;
    return r;
}

inline void mont_red_col_mask(thread ulong &c0, thread ulong &c1, thread ulong &c2,
                              thread ulong &c3, thread ulong &c4) {
    uint m = (uint(c0) * N0INV28) & MASK28;
    c0 = mad_wide_u32(m, P0, c0);
    c1 = mad_wide_u32(m, P1, c1 + ulong(shr28_u32(c0)));
    c2 = mad_wide_u32(m, P2, c2);
    c3 = mad_wide_u32(m, P3, c3);
    c4 = mad_wide_u32(m, P4, c4);
}

/* 5x28 Montgomery multiplication (masked row-0 m handles both canonical < 2p and
 * excess-borrow redundant b < 3p with b.v[0..3] < 2 * 2^28 without exceeding 2^60). */
inline u140m mont_mul28(u140m a, u140m b) {
    ulong t0, t1, t2, t3, t4;
    {
        uint a0 = a.v[0];
        t0 = mul_wide_u32(a0, b.v[0]);
        t1 = mul_wide_u32(a0, b.v[1]);
        t2 = mul_wide_u32(a0, b.v[2]);
        t3 = mul_wide_u32(a0, b.v[3]);
        t4 = mul_wide_u32(a0, b.v[4]);
        uint m = (uint(t0) * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = t1 + ulong(shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    #pragma unroll
    for (int i = 1; i < 5; i++) {
        uint ai = a.v[i];
        t0 = mad_wide_u32(ai, b.v[0], t0);
        t1 = mad_wide_u32(ai, b.v[1], t1);
        t2 = mad_wide_u32(ai, b.v[2], t2);
        t3 = mad_wide_u32(ai, b.v[3], t3);
        t4 = mul_wide_u32(ai, b.v[4]);
        uint m = (uint(t0) * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = t1 + ulong(shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    u140m r;
    r.v[0] = uint(t0) & MASK28; t1 += ulong(shr28_u32(t0));
    r.v[1] = uint(t1) & MASK28; t2 += ulong(shr28_u32(t1));
    r.v[2] = uint(t2) & MASK28; t3 += ulong(shr28_u32(t2));
    r.v[3] = uint(t3) & MASK28;
    r.v[4] = shr28_u32(t3);
    return r;
}

inline u140m mont_sqr28(u140m a) {
    uint a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint a0x2 = a0 << 1, a1x2 = a1 << 1, a2x2 = a2 << 1, a3x2 = a3 << 1;
    ulong t0 = mul_wide_u32(a0, a0);
    ulong t1 = mul_wide_u32(a0x2, a1);
    ulong t2 = mad_wide_u32(a1, a1, mul_wide_u32(a0x2, a2));
    ulong t3 = mad_wide_u32(a1x2, a2, mul_wide_u32(a0x2, a3));
    ulong t4 = mad_wide_u32(a2, a2, mad_wide_u32(a1x2, a3, mul_wide_u32(a0x2, a4)));
    ulong t5 = mad_wide_u32(a2x2, a3, mul_wide_u32(a1x2, a4));
    ulong t6 = mad_wide_u32(a3, a3, mul_wide_u32(a2x2, a4));
    ulong t7 = mul_wide_u32(a3x2, a4);
    ulong t8 = mul_wide_u32(a4, a4);
    mont_red_col_mask(t0, t1, t2, t3, t4);
    mont_red_col_mask(t1, t2, t3, t4, t5);
    mont_red_col_mask(t2, t3, t4, t5, t6);
    mont_red_col_mask(t3, t4, t5, t6, t7);
    mont_red_col_mask(t4, t5, t6, t7, t8);
    u140m r;
    r.v[0] = uint(t5) & MASK28; t6 += ulong(shr28_u32(t5));
    r.v[1] = uint(t6) & MASK28; t7 += ulong(shr28_u32(t6));
    r.v[2] = uint(t7) & MASK28; t8 += ulong(shr28_u32(t7));
    r.v[3] = uint(t8) & MASK28;
    r.v[4] = shr28_u32(t8);
    return r;
}

inline u140m mont_sqr_sub2_p3_28(u140m a, u140m x1, u140m rxp) {
    uint a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint a0x2 = a0 + a0, a1x2 = a1 + a1, a2x2 = a2 + a2, a3x2 = a3 + a3;
    ulong b0  = ulong(P3_EX0 - x1.v[0] - rxp.v[0]);
    ulong b1  = ulong(P3_EX1 - x1.v[1] - rxp.v[1]);
    ulong b2  = ulong(P3_EX2 - x1.v[2] - rxp.v[2]);
    ulong s34 = ulong(x1.v[3] + rxp.v[3]) + (ulong(x1.v[4] + rxp.v[4]) << 28);
    ulong b34 = P3_EX34 - s34;

    ulong t0 = mul_wide_u32(a0, a0);
    ulong t1 = mul_wide_u32(a0x2, a1);
    ulong t2 = mad_wide_u32(a1, a1, mul_wide_u32(a0x2, a2));
    ulong t3 = mad_wide_u32(a1x2, a2, mul_wide_u32(a0x2, a3));
    ulong t4 = mad_wide_u32(a2, a2, mad_wide_u32(a1x2, a3, mul_wide_u32(a0x2, a4)));
    ulong t5 = mad_wide_u32(a2x2, a3, mad_wide_u32(a1x2, a4, b0));
    ulong t6 = mad_wide_u32(a3, a3, mad_wide_u32(a2x2, a4, b1));
    ulong t7 = mad_wide_u32(a3x2, a4, b2);
    ulong t8 = mad_wide_u32(a4, a4, b34);
    mont_red_col_mask(t0, t1, t2, t3, t4);
    mont_red_col_mask(t1, t2, t3, t4, t5);
    mont_red_col_mask(t2, t3, t4, t5, t6);
    mont_red_col_mask(t3, t4, t5, t6, t7);
    mont_red_col_mask(t4, t5, t6, t7, t8);
    u140m r;
    r.v[0] = uint(t5) & MASK28; t6 += ulong(shr28_u32(t5));
    r.v[1] = uint(t6) & MASK28; t7 += ulong(shr28_u32(t6));
    r.v[2] = uint(t7) & MASK28; t8 += ulong(shr28_u32(t7));
    r.v[3] = uint(t8) & MASK28;
    r.v[4] = shr28_u32(t8);
    return r;
}

inline u140m mont_mul_sub_p_28(u140m a, u140m b, u140m y1) {
    ulong t0, t1, t2, t3, t4;
    {
        uint a0 = a.v[0];
        t0 = mul_wide_u32(a0, b.v[0]);
        t1 = mul_wide_u32(a0, b.v[1]);
        t2 = mul_wide_u32(a0, b.v[2]);
        t3 = mul_wide_u32(a0, b.v[3]);
        t4 = mul_wide_u32(a0, b.v[4]);
        uint m = (uint(t0) * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = t1 + ulong(shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    #pragma unroll
    for (int i = 1; i < 5; i++) {
        uint ai = a.v[i];
        ulong bi = (i == 1) ? ulong(P1_EX0 - y1.v[0])
                 : (i == 2) ? ulong(P1_EX1 - y1.v[1])
                 : (i == 3) ? ulong(P1_EX2 - y1.v[2])
                            : (P1_EX34 - (ulong(y1.v[3]) | (ulong(y1.v[4]) << 28)));
        t0 = mad_wide_u32(ai, b.v[0], t0);
        t1 = mad_wide_u32(ai, b.v[1], t1);
        t2 = mad_wide_u32(ai, b.v[2], t2);
        t3 = mad_wide_u32(ai, b.v[3], t3);
        t4 = mad_wide_u32(ai, b.v[4], bi);
        uint m = (uint(t0) * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 = mad_wide_u32(m, P1, t1);
        t2 = mad_wide_u32(m, P2, t2);
        t3 = mad_wide_u32(m, P3, t3);
        t4 = mad_wide_u32(m, P4, t4);
        t0 = t1 + ulong(shr28_u32(t0));
        t1 = t2; t2 = t3; t3 = t4;
    }
    u140m r;
    r.v[0] = uint(t0) & MASK28; t1 += ulong(shr28_u32(t0));
    r.v[1] = uint(t1) & MASK28; t2 += ulong(shr28_u32(t1));
    r.v[2] = uint(t2) & MASK28; t3 += ulong(shr28_u32(t2));
    r.v[3] = uint(t3) & MASK28;
    r.v[4] = shr28_u32(t3);
    return r;
}

inline u140m mont_reduce28(u140m a) {
    ulong t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = a.v[4];
    for (int i = 0; i < 5; i++) {
        uint m = (uint(t0) * N0INV28) & MASK28;
        t0 = mad_wide_u32(m, P0, t0);
        t1 += ulong(shr28_u32(t0));
        t0 = mad_wide_u32(m, P1, t1);
        t1 = mad_wide_u32(m, P2, t2);
        t2 = mad_wide_u32(m, P3, t3);
        t3 = mad_wide_u32(m, P4, t4);
        t4 = 0UL;
    }
    u140m r;
    r.v[0] = uint(t0) & MASK28; t1 += ulong(shr28_u32(t0));
    r.v[1] = uint(t1) & MASK28; t2 += ulong(shr28_u32(t1));
    r.v[2] = uint(t2) & MASK28; t3 += ulong(shr28_u32(t2));
    r.v[3] = uint(t3) & MASK28;
    r.v[4] = shr28_u32(t3);
    return sub_if_ge_p(r);
}

/* ==========================================================================
 * UNIFIED 1-LOOP PORNIN 2020 5x30-BIT BINARY XGCD MODULAR INVERSION
 * ========================================================================== */

inline void neg_s150(thread s150 &x) {
    long c = 0;
    for (int i = 0; i < 5; i++) {
        long val = -long(x.v[i]) + c;
        x.v[i] = (i < 4) ? (int(val) & int(MASK30)) : int(val);
        c = val >> 30;
    }
}

inline void extract_pornin62(thread const s150 &a, thread const s150 &b,
                             thread ulong &xa, thread ulong &xb) {
    uint m4 = uint(a.v[4] | b.v[4]);
    uint m3 = uint(a.v[3] | b.v[3]);
    uint m2 = uint(a.v[2] | b.v[2]);
    if (m4 != 0u) {
        int sh = 30 - int(clz(m4));
        ulong ah = (ulong(uint(a.v[4])) << 30) | ulong(uint(a.v[3]));
        ulong bh = (ulong(uint(b.v[4])) << 30) | ulong(uint(b.v[3]));
        uint at = (sh >= 0) ? uint(ah >> sh) : uint((ah << 1) | ulong(uint(a.v[2]) >> 29));
        uint bt = (sh >= 0) ? uint(bh >> sh) : uint((bh << 1) | ulong(uint(b.v[2]) >> 29));
        xa = (ulong(at) << 30) | ulong(uint(a.v[0]));
        xb = (ulong(bt) << 30) | ulong(uint(b.v[0]));
    } else if (m3 != 0u) {
        int sh = 30 - int(clz(m3));
        ulong ah = (ulong(uint(a.v[3])) << 30) | ulong(uint(a.v[2]));
        ulong bh = (ulong(uint(b.v[3])) << 30) | ulong(uint(b.v[2]));
        uint at = (sh >= 0) ? uint(ah >> sh) : uint((ah << 1) | ulong(uint(a.v[1]) >> 29));
        uint bt = (sh >= 0) ? uint(bh >> sh) : uint((bh << 1) | ulong(uint(b.v[1]) >> 29));
        xa = (ulong(at) << 30) | ulong(uint(a.v[0]));
        xb = (ulong(bt) << 30) | ulong(uint(b.v[0]));
    } else if (m2 != 0u) {
        int lz = int(clz(m2));
        if (lz >= 30) {
            xa = (ulong(uint(a.v[2])) << 60) | (ulong(uint(a.v[1])) << 30) | ulong(uint(a.v[0]));
            xb = (ulong(uint(b.v[2])) << 60) | (ulong(uint(b.v[1])) << 30) | ulong(uint(b.v[0]));
        } else {
            int sh = 30 - lz;
            ulong ah = (ulong(uint(a.v[2])) << 30) | ulong(uint(a.v[1]));
            ulong bh = (ulong(uint(b.v[2])) << 30) | ulong(uint(b.v[1]));
            xa = ((ah >> sh) << 30) | ulong(uint(a.v[0]));
            xb = ((bh >> sh) << 30) | ulong(uint(b.v[0]));
        }
    } else {
        xa = (ulong(uint(a.v[1])) << 30) | ulong(uint(a.v[0]));
        xb = (ulong(uint(b.v[1])) << 30) | ulong(uint(b.v[0]));
    }
}

inline s150 pornin_update_uv_one(thread const s150 &u, thread const s150 &v,
                                 int f, int g, int u_neg, int v_neg) {
    s150 res;
    int m = (f & u_neg) + (g & v_neg);
    long c = mad_wide_s32(g, v.v[0], mul_wide_s32(f, u.v[0]));
    m -= int(((PINV30 * uint(c)) + uint(m)) & MASK30);
    c = mad_wide_s32(int(P30_0), m, c) >> 30;
    c = mad_wide_s32(int(P30_1), m, mad_wide_s32(g, v.v[1], mad_wide_s32(f, u.v[1], c))); res.v[0] = int(c) & int(MASK30); c >>= 30;
    c = mad_wide_s32(int(P30_2), m, mad_wide_s32(g, v.v[2], mad_wide_s32(f, u.v[2], c))); res.v[1] = int(c) & int(MASK30); c >>= 30;
    c = mad_wide_s32(int(P30_3), m, mad_wide_s32(g, v.v[3], mad_wide_s32(f, u.v[3], c))); res.v[2] = int(c) & int(MASK30); c >>= 30;
    c = mad_wide_s32(int(P30_4), m, mad_wide_s32(g, v.v[4], mad_wide_s32(f, u.v[4], c))); res.v[3] = int(c) & int(MASK30); res.v[4] = int(c >> 30);
    return res;
}

template <bool USE_SIMD_SYNC>
u140m mont_inv28_divsteps_ee(u140m a_in) {
    u140m a30 = u140_to_u150(sub_if_ge_p(sub_if_ge_p2(a_in)));
    const bool is_zero = (a30.v[0] | a30.v[1] | a30.v[2] | a30.v[3] | a30.v[4]) == 0u;
    if (is_zero) a30.v[0] = 1u;

    const u140m p30 = make_u140(P30_0, P30_1, P30_2, P30_3, P30_4);
    s150 a = {{int(a30.v[0]), int(a30.v[1]), int(a30.v[2]), int(a30.v[3]), int(a30.v[4])}};
    s150 b = {{int(P30_0), int(P30_1), int(P30_2), int(P30_3), int(P30_4)}};
    s150 u = {{R2_30_0, R2_30_1, R2_30_2, R2_30_3, R2_30_4}};
    s150 v = {{0, 0, 0, 0, 0}};

    bool exact = false;
    ulong xa = 0UL, xb = 0UL;
    for (int round = 0; round < 18; round++) {
        if (!exact) {
            if (round == 0) {
                uint at = (uint(a.v[4]) << 21) | (uint(a.v[3]) >> 9);
                xa = (ulong(at) << 30) | ulong(uint(a.v[0]));
                xb = P30_X62;
            } else {
                uint hi_or = uint(a.v[2] | a.v[3] | a.v[4] | b.v[2] | b.v[3] | b.v[4]);
                bool all_small = USE_SIMD_SYNC ? simd_all(hi_or == 0u) : (hi_or == 0u);
                if (round >= 3 && all_small) {
                    exact = true;
                    xa = (ulong(uint(a.v[1])) << 30) | ulong(uint(a.v[0]));
                    xb = (ulong(uint(b.v[1])) << 30) | ulong(uint(b.v[0]));
                } else {
                    extract_pornin62(a, b, xa, xb);
                }
            }
        }
        ulong fg0 = 1UL << 32, fg1 = 1UL;
        for (int i = 0; i < 30; i++) {
            bool is_odd = (xa & 1UL) != 0UL;
            bool do_swap = is_odd && (xa < xb);
            ulong x0 = do_swap ? xb : xa;
            ulong x1 = do_swap ? xa : xb;
            ulong f0_ = do_swap ? fg1 : fg0;
            ulong f1_ = do_swap ? fg0 : fg1;
            xa = (x0 - (is_odd ? x1 : 0UL)) >> 1;
            xb = x1;
            fg0 = f0_ - (is_odd ? f1_ : 0UL);
            fg1 = f1_ + f1_;
        }
        int g0 = int(uint(fg0));
        int f0 = int(uint(fg0 >> 32) + (uint(g0) >> 31));
        int g1 = int(uint(fg1));
        int f1 = int(uint(fg1 >> 32) + (uint(g1) >> 31));

        if (!exact) {
            s150 a_n, b_n;
            long ca = mad_wide_s32(g0, b.v[0], mul_wide_s32(f0, a.v[0])) >> 30;
            long cb = mad_wide_s32(g1, b.v[0], mul_wide_s32(f1, a.v[0])) >> 30;
            ca = mad_wide_s32(g0, b.v[1], mad_wide_s32(f0, a.v[1], ca)); a_n.v[0] = int(ca) & int(MASK30); ca >>= 30;
            cb = mad_wide_s32(g1, b.v[1], mad_wide_s32(f1, a.v[1], cb)); b_n.v[0] = int(cb) & int(MASK30); cb >>= 30;
            ca = mad_wide_s32(g0, b.v[2], mad_wide_s32(f0, a.v[2], ca)); a_n.v[1] = int(ca) & int(MASK30); ca >>= 30;
            cb = mad_wide_s32(g1, b.v[2], mad_wide_s32(f1, a.v[2], cb)); b_n.v[1] = int(cb) & int(MASK30); cb >>= 30;
            ca = mad_wide_s32(g0, b.v[3], mad_wide_s32(f0, a.v[3], ca)); a_n.v[2] = int(ca) & int(MASK30); ca >>= 30;
            cb = mad_wide_s32(g1, b.v[3], mad_wide_s32(f1, a.v[3], cb)); b_n.v[2] = int(cb) & int(MASK30); cb >>= 30;
            ca = mad_wide_s32(g0, b.v[4], mad_wide_s32(f0, a.v[4], ca)); a_n.v[3] = int(ca) & int(MASK30); a_n.v[4] = int(ca >> 30);
            cb = mad_wide_s32(g1, b.v[4], mad_wide_s32(f1, a.v[4], cb)); b_n.v[3] = int(cb) & int(MASK30); b_n.v[4] = int(cb >> 30);
            if (a_n.v[4] < 0) { neg_s150(a_n); f0 = -f0; g0 = -g0; }
            if (b_n.v[4] < 0) { neg_s150(b_n); f1 = -f1; g1 = -g1; }
            a = a_n; b = b_n;
        }
        int u_neg = u.v[4] >> 31, v_neg = v.v[4] >> 31;
        s150 v_n = pornin_update_uv_one(u, v, f1, g1, u_neg, v_neg);
        bool done_exact = exact && (USE_SIMD_SYNC ? simd_all(xa == 0UL) : (xa == 0UL));
        if (done_exact) { v = v_n; break; }
        s150 u_n = pornin_update_uv_one(u, v, f0, g0, u_neg, v_neg);
        u = u_n; v = v_n;
    }

    if (is_zero) return make_u140(0u, 0u, 0u, 0u, 0u);
    for (int pass = 0; pass < 2; pass++) {
        if (v.v[4] < 0) {
            long c = 0;
            for (int i = 0; i < 5; i++) {
                long val = long(v.v[i]) + long(p30.v[i]) + c;
                v.v[i] = (i < 4) ? (int(val) & int(MASK30)) : int(val);
                c = val >> 30;
            }
        }
    }
    u140m vu = make_u140(uint(v.v[0]), uint(v.v[1]), uint(v.v[2]), uint(v.v[3]), uint(v.v[4]));
    if (u140_ge(vu, p30)) vu = u150_sub(vu, p30);
    return u150_to_u140(vu);
}

/* ==========================================================================
 * SHARED HELPERS: BIT EXTRACTION, EVENT EMISSION, PREFIX STORAGE
 * ========================================================================== */

inline ulong u140_lo64(u140m x) {
    return ulong(x.v[0]) | (ulong(x.v[1]) << 28) | (ulong(x.v[2]) << 56);
}

inline ulong snap_tag28(u140m x, uint j) {
    return (u140_lo64(x) << 8) | ulong(j & TABLE_MASK);
}

inline uint branch_index28_fc(u140m x_m, uint w) {
    if (FC_W == 28u) {
        return x_m.v[1] & TABLE_MASK;
    } else if (FC_W == 30u) {
        return (x_m.v[1] >> 2) & TABLE_MASK;
    } else if (FC_W == 32u) {
        return (x_m.v[1] >> 4) & TABLE_MASK;
    } else {
        ulong lo = u140_lo64(x_m);
        ulong hi = ulong(x_m.v[2] >> 8) | (ulong(x_m.v[3]) << 20) | (ulong(x_m.v[4]) << 48);
        ulong shifted = (lo >> w) | (hi << (64u - w));
        return uint(shifted) & TABLE_MASK;
    }
}

inline bool is_dp28_fc(u140m x_m, ulong dp_mask) {
    if (FC_W == 28u) {
        return x_m.v[0] == 0u;
    } else if (FC_W == 30u) {
        return (x_m.v[0] | (x_m.v[1] & 0x3u)) == 0u;
    } else if (FC_W == 32u) {
        return (x_m.v[0] | (x_m.v[1] & 0xfu)) == 0u;
    } else {
        return (u140_lo64(x_m) & dp_mask) == 0UL;
    }
}

inline uint branch_index28_rt(u140m x_m, uint w) {
    if (w == 28u) return x_m.v[1] & TABLE_MASK;
    if (w == 30u) return (x_m.v[1] >> 2) & TABLE_MASK;
    if (w == 32u) return (x_m.v[1] >> 4) & TABLE_MASK;
    ulong lo = u140_lo64(x_m);
    ulong hi = ulong(x_m.v[2] >> 8) | (ulong(x_m.v[3]) << 20) | (ulong(x_m.v[4]) << 48);
    ulong shifted = (lo >> w) | (hi << (64u - w));
    return uint(shifted) & TABLE_MASK;
}

inline bool is_dp28_rt(u140m x_m, uint w, ulong dp_mask) {
    if (w == 28u) return x_m.v[0] == 0u;
    if (w == 30u) return (x_m.v[0] | (x_m.v[1] & 0x3u)) == 0u;
    if (w == 32u) return (x_m.v[0] | (x_m.v[1] & 0xfu)) == 0u;
    return (u140_lo64(x_m) & dp_mask) == 0UL;
}

inline bool is_degen_rxp(u140m rxp, u140m x1) {
    if (((rxp.v[0] - x1.v[0]) & MASK28) != P0) return false;
    return u140_eq_p(sub_pre_28(rxp, x1));
}

inline void emit_event(
    uint idx, uint kind, ulong t_val, ulong steps_val,
    u140m x_m, u140m y_m, uint max_events,
    device EccP131Event *events, device MetalRunCounters *counters
) {
    uint slot = atomic_fetch_add_explicit(&counters->ev_count, 1u, memory_order_relaxed);
    if (slot < max_events) {
        events[slot].walk_idx  = idx;
        events[slot].kind      = kind;
        events[slot].t         = t_val;
        events[slot].steps     = steps_val;
        events[slot].cycle_len = 0u;
        events[slot]._pad      = 0u;
        events[slot].x         = u140_to_u160_packed(mont_reduce28(x_m));
        events[slot].y         = u140_to_u160_packed(mont_reduce28(y_m));
    } else {
        atomic_store_explicit(&counters->overflow, 1u, memory_order_relaxed);
    }
}

/* Threadgroup + device fallback prefix storage (each slot: uint4 lo + uint hi) */
inline void store_pref(
    uint slot, uint nthreads, uint tid, uint lid, uint tg_size,
    threadgroup uint4 *sh_pref_lo, threadgroup uint *sh_pref_hi,
    device uint4 *pref_lo_buf, device uint *pref_hi_buf,
    u140m val
) {
    if (slot < FC_SH_PREF_SLOTS) {
        uint sidx = slot * tg_size + lid;
        sh_pref_lo[sidx] = uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
        sh_pref_hi[sidx] = val.v[4];
    } else {
        uint pidx = (slot - FC_SH_PREF_SLOTS) * nthreads + tid;
        pref_lo_buf[pidx] = uint4(val.v[0], val.v[1], val.v[2], val.v[3]);
        pref_hi_buf[pidx] = val.v[4];
    }
}

inline u140m load_pref(
    uint slot, uint nthreads, uint tid, uint lid, uint tg_size,
    threadgroup const uint4 *sh_pref_lo, threadgroup const uint *sh_pref_hi,
    device const uint4 *pref_lo_buf, device const uint *pref_hi_buf
) {
    if (slot < FC_SH_PREF_SLOTS) {
        uint sidx = slot * tg_size + lid;
        uint4 lo = sh_pref_lo[sidx];
        return make_u140(lo.x, lo.y, lo.z, lo.w, sh_pref_hi[sidx]);
    }
    uint pidx = (slot - FC_SH_PREF_SLOTS) * nthreads + tid;
    uint4 lo = pref_lo_buf[pidx];
    return make_u140(lo.x, lo.y, lo.z, lo.w, pref_hi_buf[pidx]);
}

/* Workgroup-cooperative M-way Montgomery tree batch inversion (M = 1 << FC_INV_LEVELS).
 * Precondition: caller already stored acc into sh_inv_lo/hi[lid] and executed a threadgroup
 * barrier, and tg_size = inv_w << FC_INV_LEVELS where inv_w is a multiple of SIMD width.
 * Only lanes [0..inv_w-1] execute Pornin XGCD (100% SIMD-convergent), cutting inversion cost
 * by 2x/4x/8x while reusing only tg_size * 20 B of threadgroup memory with zero hazards. */
inline u140m cooperative_mont_inv_after_store(
    u140m acc,
    uint lid,
    uint tg_size,
    threadgroup uint4 *sh_inv_lo,
    threadgroup uint  *sh_inv_hi
) {
    const uint s1 = tg_size >> 1;
    u140m sib1 = acc;
    u140m p1 = acc;
    if (lid < s1) {
        uint4 lo = sh_inv_lo[lid + s1];
        sib1 = make_u140(lo.x, lo.y, lo.z, lo.w, sh_inv_hi[lid + s1]);
        p1 = mont_mul28(acc, sib1);
        if (FC_INV_LEVELS >= 2u) {
            sh_inv_lo[lid] = uint4(p1.v[0], p1.v[1], p1.v[2], p1.v[3]);
            sh_inv_hi[lid] = p1.v[4];
        }
    }
    if (FC_INV_LEVELS >= 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint s2 = tg_size >> 2;
    u140m sib2 = p1;
    u140m p2 = p1;
    if (FC_INV_LEVELS >= 2u && lid < s2) {
        uint4 lo = sh_inv_lo[lid + s2];
        sib2 = make_u140(lo.x, lo.y, lo.z, lo.w, sh_inv_hi[lid + s2]);
        p2 = mont_mul28(p1, sib2);
        if (FC_INV_LEVELS >= 3u) {
            sh_inv_lo[lid] = uint4(p2.v[0], p2.v[1], p2.v[2], p2.v[3]);
            sh_inv_hi[lid] = p2.v[4];
        }
    }
    if (FC_INV_LEVELS >= 3u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint s3 = tg_size >> 3;
    u140m sib3 = p2;
    u140m p3 = p2;
    if (FC_INV_LEVELS >= 3u && lid < s3) {
        uint4 lo = sh_inv_lo[lid + s3];
        sib3 = make_u140(lo.x, lo.y, lo.z, lo.w, sh_inv_hi[lid + s3]);
        p3 = mont_mul28(p2, sib3);
    }

    const uint inv_w = tg_size >> FC_INV_LEVELS;
    u140m inv_cur = p3;
    if (lid < inv_w) {
        u140m root = (FC_INV_LEVELS == 1u) ? p1 : ((FC_INV_LEVELS == 2u) ? p2 : p3);
        inv_cur = mont_inv28_divsteps_ee<true>(root);
    }

    if (FC_INV_LEVELS >= 3u) {
        if (lid < s3) {
            u140m inv_hi = mont_mul28(inv_cur, p2);
            inv_cur = mont_mul28(inv_cur, sib3);
            sh_inv_lo[lid + s3] = uint4(inv_hi.v[0], inv_hi.v[1], inv_hi.v[2], inv_hi.v[3]);
            sh_inv_hi[lid + s3] = inv_hi.v[4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid >= s3 && lid < s2) {
            uint4 lo = sh_inv_lo[lid];
            inv_cur = make_u140(lo.x, lo.y, lo.z, lo.w, sh_inv_hi[lid]);
        }
    }

    if (FC_INV_LEVELS >= 2u) {
        if (lid < s2) {
            u140m inv_hi = mont_mul28(inv_cur, p1);
            inv_cur = mont_mul28(inv_cur, sib2);
            sh_inv_lo[lid + s2] = uint4(inv_hi.v[0], inv_hi.v[1], inv_hi.v[2], inv_hi.v[3]);
            sh_inv_hi[lid + s2] = inv_hi.v[4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid >= s2 && lid < s1) {
            uint4 lo = sh_inv_lo[lid];
            inv_cur = make_u140(lo.x, lo.y, lo.z, lo.w, sh_inv_hi[lid]);
        }
    }

    if (lid < s1) {
        u140m inv_hi = mont_mul28(inv_cur, acc);
        inv_cur = mont_mul28(inv_cur, sib1);
        sh_inv_lo[lid + s1] = uint4(inv_hi.v[0], inv_hi.v[1], inv_hi.v[2], inv_hi.v[3]);
        sh_inv_hi[lid + s1] = inv_hi.v[4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid >= s1) {
        uint4 lo = sh_inv_lo[lid];
        inv_cur = make_u140(lo.x, lo.y, lo.z, lo.w, sh_inv_hi[lid]);
    }
    return inv_cur;
}

/* Copy host-prebiased walk table into threadgroup memory when FC_USE_TG_TBL is enabled. */
inline void load_sh_table_copy(
    uint lid, uint tg_size,
    constant DeviceTable131 &g_tbl,
    threadgroup uint4 *sh_rxp_lo,
    threadgroup uint4 *sh_ryp_lo,
    threadgroup uint2 *sh_rxy_hi
) {
    for (uint k = lid; k < TABLE_LEN; k += tg_size) {
        sh_rxp_lo[k] = g_tbl.rxp_lo[k];
        sh_ryp_lo[k] = g_tbl.ryp_lo[k];
        sh_rxy_hi[k] = g_tbl.rxy_hi[k];
    }
}

inline u140m tbl_load_rxp(
    uint j,
    constant DeviceTable131 &g_tbl,
    threadgroup const uint4 *sh_rxp_lo,
    threadgroup const uint2 *sh_rxy_hi
) {
    if (FC_USE_TG_TBL) {
        uint4 lo = sh_rxp_lo[j];
        return make_u140(lo.x, lo.y, lo.z, lo.w, sh_rxy_hi[j].x);
    }
    uint4 lo = g_tbl.rxp_lo[j];
    return make_u140(lo.x, lo.y, lo.z, lo.w, g_tbl.rxy_hi[j].x);
}

inline void tbl_load_rxp_ryp(
    uint j,
    constant DeviceTable131 &g_tbl,
    threadgroup const uint4 *sh_rxp_lo,
    threadgroup const uint4 *sh_ryp_lo,
    threadgroup const uint2 *sh_rxy_hi,
    thread u140m &rxp,
    thread u140m &ryp
) {
    if (FC_USE_TG_TBL) {
        uint4 rxl = sh_rxp_lo[j], ryl = sh_ryp_lo[j];
        uint2 rhi = sh_rxy_hi[j];
        rxp = make_u140(rxl.x, rxl.y, rxl.z, rxl.w, rhi.x);
        ryp = make_u140(ryl.x, ryl.y, ryl.z, ryl.w, rhi.y);
    } else {
        uint4 rxl = g_tbl.rxp_lo[j], ryl = g_tbl.ryp_lo[j];
        uint2 rhi = g_tbl.rxy_hi[j];
        rxp = make_u140(rxl.x, rxl.y, rxl.z, rxl.w, rhi.x);
        ryp = make_u140(ryl.x, ryl.y, ryl.z, ryl.w, rhi.y);
    }
}

/* Reduce ulong local_steps across threadgroup reusing the 10 KiB table scratch space
 * (safe for tg_size <= 1024, zero extra threadgroup memory, zero 64-bit device atomics). */
inline void reduce_and_add_tg_steps(
    uint lid, uint tg_size, uint tg_id, ulong local_steps,
    threadgroup uint *tg_raw, device ulong *tg_steps
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup ulong *sh_steps = reinterpret_cast<threadgroup ulong *>(tg_raw);
    sh_steps[lid] = local_steps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* Handle arbitrary (including non-power-of-two) tg_size cleanly */
    uint active = tg_size;
    while (active > 1u) {
        uint half_sz = active >> 1;
        if (lid < half_sz) {
            sh_steps[lid] += sh_steps[lid + half_sz];
        }
        if ((active & 1u) != 0u && lid == 0u) {
            sh_steps[0] += sh_steps[active - 1u];
        }
        active = half_sz;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        tg_steps[tg_id] += sh_steps[0];
    }
}

/* ==========================================================================
 * KERNEL 1: PHASE-LOCKED PURE-FAST PING-PONG WALK KERNEL
 *
 * Precondition (enforced by host phase tracker in eccp131_metal_run):
 *   - All active slots start at a common phase ph >= SNAP_WINDOW (mod 1024)
 *   - (max_len & SNAP_MASK) == 0 so no active slot reaches max_len before m == 0
 *   - params.num_steps <= 1024 - ph
 * ========================================================================== */

kernel void eccp131_walk_fast_metal_kernel(
    constant EccP131Params &params           [[buffer(0)]],
    constant MetalWalkAux &aux               [[buffer(1)]],
    constant DeviceTable131 &g_tbl           [[buffer(2)]],
    device uint4 *x_lo_buf                   [[buffer(3)]],
    device uint4 *y_lo_buf                   [[buffer(4)]],
    device uint2 *xy4_buf                    [[buffer(5)]],
    device const ulong *t_buf                [[buffer(6)]],
    device ulong *steps_buf                  [[buffer(7)]],
    device ulong *snap_buf                   [[buffer(8)]],
    device uint4 *pref_lo_buf                [[buffer(9)]],
    device uint *pref_hi_buf                 [[buffer(10)]],
    device EccP131Event *events              [[buffer(11)]],
    device MetalRunCounters *counters        [[buffer(12)]],
    device ulong *tg_steps                   [[buffer(13)]],
    threadgroup uint *tg_raw                 [[threadgroup(0)]],
    uint tid                                 [[thread_position_in_grid]],
    uint lid                                 [[thread_position_in_threadgroup]],
    uint tg_size                             [[threads_per_threadgroup]],
    uint tg_id                               [[threadgroup_position_in_grid]]
) {
    threadgroup uint4 *sh_rxp_lo  = reinterpret_cast<threadgroup uint4 *>(tg_raw);
    threadgroup uint4 *sh_ryp_lo  = sh_rxp_lo + TABLE_LEN;
    threadgroup uint2 *sh_rxy_hi  = reinterpret_cast<threadgroup uint2 *>(sh_ryp_lo + TABLE_LEN);
    const uint tbl_u32 = FC_USE_TG_TBL ? (TABLE_LEN * 10u) : 0u;
    threadgroup uint4 *sh_inv_lo  = reinterpret_cast<threadgroup uint4 *>(tg_raw + tbl_u32);
    threadgroup uint  *sh_inv_hi  = tg_raw + tbl_u32 + tg_size * 4u;
    threadgroup atomic_uint *sh_wg_act = reinterpret_cast<threadgroup atomic_uint *>(tg_raw + tbl_u32 + tg_size * 5u);
    const uint inv_u32 = (FC_INV_LEVELS > 0u) ? (tg_size * 5u + 4u) : 0u;
    threadgroup uint4 *sh_pref_lo = reinterpret_cast<threadgroup uint4 *>(tg_raw + tbl_u32 + inv_u32);
    threadgroup uint  *sh_pref_hi = reinterpret_cast<threadgroup uint *>(sh_pref_lo + FC_SH_PREF_SLOTS * tg_size);

    if (FC_USE_TG_TBL) {
        load_sh_table_copy(lid, tg_size, g_tbl, sh_rxp_lo, sh_ryp_lo, sh_rxy_hi);
    }
    if (FC_INV_LEVELS > 0u && lid == 0u) {
        atomic_store_explicit(&sh_wg_act[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&sh_wg_act[1], 0u, memory_order_relaxed);
    }
    if (FC_USE_TG_TBL || FC_INV_LEVELS > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint nthreads = params.num_threads;
    const bool valid = (tid < nthreads);
    const uint B = FC_B;
    const uint w = params.w;
    const ulong dp_mask = params.dp_mask;
    const uint num_steps = params.num_steps;
    const uint max_events = params.max_events;
    const u140m one_m = u140_one();

    const bool use_reg_active = (B <= 63u);
    const ulong FULL_MASK = use_reg_active ? ((1UL << (use_reg_active ? B : 0u)) - 1UL) : 0UL;
    ulong am = 0UL;
    u140m acc = one_m;
    bool has_acc = false;

    /* Prologue: build initial forward prefix products 0..B-1 */
    if (valid) {
        for (uint i = 0u; i < B; i++) {
            uint idx = i * nthreads + tid;
            uint2 xy4 = xy4_buf[idx];
            if (((xy4.y >> 24) & 1u) != 0u) {
                if (use_reg_active) am |= (1UL << i);
                uint4 xlo = x_lo_buf[idx];
                u140m x1 = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
                uint j = xy4.x >> 24;
                u140m rxp = tbl_load_rxp(j, g_tbl, sh_rxp_lo, sh_rxy_hi);
                u140m d = sub_pre_28(rxp, x1);
                if (u140_eq_p(d)) {
                    if (use_reg_active) am |= DEGEN_FLAG;
                } else {
                    acc = has_acc ? mont_mul28(acc, d) : d;
                    has_acc = true;
                }
            }
            if (i + 1u < B) {
                store_pref(i, nthreads, tid, lid, tg_size,
                           sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf, acc);
            }
        }
    }

    ulong local_steps = 0UL;

    for (uint s = 0u; s < num_steps; s++) {
        u140m inv;
        if (FC_INV_LEVELS == 0u) {
            if (use_reg_active && simd_all(!valid || (am & FULL_MASK) == 0UL)) break;
            inv = mont_inv28_divsteps_ee<true>(acc);
        } else {
            const uint cur_b = s & 1u;
            const uint nxt_b = cur_b ^ 1u;
            sh_inv_lo[lid] = uint4(acc.v[0], acc.v[1], acc.v[2], acc.v[3]);
            sh_inv_hi[lid] = acc.v[4];
            if (use_reg_active) {
                bool sg_has_act = simd_any(valid && (am & FULL_MASK) != 0UL);
                if (sg_has_act && simd_is_first()) {
                    atomic_fetch_or_explicit(&sh_wg_act[cur_b], 1u, memory_order_relaxed);
                }
                if (lid == 0u) {
                    atomic_store_explicit(&sh_wg_act[nxt_b], 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (use_reg_active && atomic_load_explicit(&sh_wg_act[cur_b], memory_order_relaxed) == 0u) {
                break;
            }
            inv = cooperative_mont_inv_after_store(acc, lid, tg_size, sh_inv_lo, sh_inv_hi);
        }
        const uint dir = s & 1u;

        if (use_reg_active && simd_all(valid && am == FULL_MASK)) {
            /* Ultra-fast uniform SIMD path: all lanes valid, all B slots active, 0 degeneracies.
             * Software-pipelined: prefetches walk k+1's (xy4, xlo, ylo, prev) before walk k's
             * 5M+1S math block to hide unified-memory/L2 load latency behind ALU execution. */
            uint i = dir ? 0u : (B - 1u);
            const uint di_step = dir ? 1u : 0xffffffffu;
            uint idx = i * nthreads + tid;
            const uint idx_step = dir ? nthreads : (0u - nthreads);

            uint cur_slot = dir ? i : (i - 1u);
            uint2 cur_xy4 = xy4_buf[idx];
            uint4 cur_xlo = x_lo_buf[idx];
            uint4 cur_ylo = y_lo_buf[idx];
            u140m cur_prev = (B > 1u)
                ? load_pref(cur_slot, nthreads, tid, lid, tg_size,
                            sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf)
                : one_m;

            for (uint k = 0u; k < B; k++) {
                const bool has_pref = (k + 1u < B);

                u140m di = has_pref ? mont_mul28(inv, cur_prev) : inv;

                uint j = cur_xy4.x >> 24;
                u140m rxp, ryp;
                tbl_load_rxp_ryp(j, g_tbl, sh_rxp_lo, sh_ryp_lo, sh_rxy_hi, rxp, ryp);
                u140m x1 = make_u140(cur_xlo.x, cur_xlo.y, cur_xlo.z, cur_xlo.w, cur_xy4.x & 0x00ffffffu);
                u140m y1 = make_u140(cur_ylo.x, cur_ylo.y, cur_ylo.z, cur_ylo.w, cur_xy4.y & 0x00ffffffu);
                if (has_pref) {
                    inv = mont_mul28(inv, sub_pre_28(rxp, x1));
                }

                /* Prefetch walk k+1 state & prefix before the 3M+1S curve-addition ALU block */
                uint next_i = i + di_step;
                uint next_idx = idx + idx_step;
                uint next_slot = dir ? next_i : (next_i - 1u);
                uint2 next_xy4 = cur_xy4;
                uint4 next_xlo = cur_xlo;
                uint4 next_ylo = cur_ylo;
                u140m next_prev = cur_prev;
                if (has_pref) {
                    next_xy4 = xy4_buf[next_idx];
                    next_xlo = x_lo_buf[next_idx];
                    next_ylo = y_lo_buf[next_idx];
                    if (k + 2u < B) {
                        next_prev = load_pref(next_slot, nthreads, tid, lid, tg_size,
                                              sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf);
                    }
                }

                u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                y3 = sub_if_ge_p(y3);
                if ((y3.v[4] > P4) || (y3.v[4] == P4 && y3.v[3] >= P3)) y3 = sub_if_ge_p(y3);

                bool neg = (y3.v[0] & 1u) != 0u;
                {
                    u140m yn = mod_neg28_nz(y3);
                    y3.v[0] = neg ? yn.v[0] : y3.v[0];
                    y3.v[1] = neg ? yn.v[1] : y3.v[1];
                    y3.v[2] = neg ? yn.v[2] : y3.v[2];
                    y3.v[3] = neg ? yn.v[3] : y3.v[3];
                    y3.v[4] = neg ? yn.v[4] : y3.v[4];
                }

                uint jn = branch_index28_fc(x3, w);
                if (neg && jn == j) {
                    if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                    jn = (j + 1u) & TABLE_MASK;
                }

                x_lo_buf[idx] = uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                y_lo_buf[idx] = uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

                u140m rxp_n = tbl_load_rxp(jn, g_tbl, sh_rxp_lo, sh_rxy_hi);
                u140m d_new = sub_pre_28(rxp_n, x3);

                bool hit_dp = is_dp28_fc(x3, dp_mask);
                if (hit_dp) {
                    am &= ~(1UL << i);
                    xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4]);
                    ulong st_new = steps_buf[idx] + ulong(s) + 1UL;
                    steps_buf[idx] = st_new;
                    if ((st_new & SNAP_MASK) == 0UL) {
                        snap_buf[idx] = snap_tag28(x3, jn);
                    }
                    emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                    d_new = one_m;
                } else {
                    xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
                    if (d_new.v[0] == P0 && u140_eq_p(d_new)) {
                        am |= DEGEN_FLAG;
                        d_new = one_m;
                    }
                }

                acc = (k == 0u) ? d_new : mont_mul28(acc, d_new);
                if (has_pref) {
                    store_pref(cur_slot, nthreads, tid, lid, tg_size,
                               sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf, acc);
                }
                i = next_i;
                idx = next_idx;
                cur_slot = next_slot;
                cur_xy4 = next_xy4;
                cur_xlo = next_xlo;
                cur_ylo = next_ylo;
                cur_prev = next_prev;
            }
            local_steps += ulong(B);
        } else if (valid) {
            /* Partial-active or B > 63 or degenerate slot path */
            if (use_reg_active) am &= FULL_MASK;
            ulong next_degen = 0UL;
            u140m next_acc = one_m;

            for (uint k = 0u; k < B; k++) {
                uint i = dir ? k : (B - 1u - k);
                uint slot = dir ? k : (B - 2u - k);
                bool has_pref = (k + 1u < B);
                u140m d_new = one_m;

                uint idx = i * nthreads + tid;
                uint2 xy4 = xy4_buf[idx];
                bool is_act = use_reg_active ? (((am >> i) & 1UL) != 0UL) : (((xy4.y >> 24) & 1u) != 0u);

                if (is_act) {
                    uint4 xlo = x_lo_buf[idx];
                    uint4 ylo = y_lo_buf[idx];
                    u140m di = has_pref
                        ? mont_mul28(inv, load_pref(slot, nthreads, tid, lid, tg_size,
                                                    sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf))
                        : inv;

                    uint j = xy4.x >> 24;
                    u140m x1 = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
                    u140m y1 = make_u140(ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu);
                    u140m rxp, ryp;
                    tbl_load_rxp_ryp(j, g_tbl, sh_rxp_lo, sh_ryp_lo, sh_rxy_hi, rxp, ryp);
                    bool is_degen = is_degen_rxp(rxp, x1);
                    if (has_pref && !is_degen) {
                        inv = mont_mul28(inv, sub_pre_28(rxp, x1));
                    }

                    if (is_degen) {
                        if (use_reg_active) am &= ~(1UL << i);
                        xy4_buf[idx] = uint2(xy4.x, y1.v[4]);
                        ulong cur_st = steps_buf[idx] + ulong(s);
                        steps_buf[idx] = cur_st;
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, x1, y1, max_events, events, counters);
                    } else {
                        u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                        u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                        u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                        y3 = sub_if_ge_p(y3);
                        if (y3.v[4] >= P4) y3 = sub_if_ge_p(y3);
                        bool neg = (y3.v[0] & 1u) != 0u;
                        if (neg) y3 = mod_neg28_nz(y3);

                        uint jn = branch_index28_fc(x3, w);
                        if (neg && jn == j) {
                            if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                            jn = (j + 1u) & TABLE_MASK;
                        }

                        local_steps++;
                        x_lo_buf[idx] = uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                        y_lo_buf[idx] = uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

                        if (is_dp28_fc(x3, dp_mask)) {
                            if (use_reg_active) am &= ~(1UL << i);
                            xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4]);
                            ulong st_new = steps_buf[idx] + ulong(s) + 1UL;
                            steps_buf[idx] = st_new;
                            if ((st_new & SNAP_MASK) == 0UL) {
                                snap_buf[idx] = snap_tag28(x3, jn);
                            }
                            emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                        } else {
                            xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
                            u140m rxp_n = tbl_load_rxp(jn, g_tbl, sh_rxp_lo, sh_rxy_hi);
                            d_new = sub_pre_28(rxp_n, x3);
                            if (u140_eq_p(d_new)) {
                                next_degen = DEGEN_FLAG;
                                d_new = one_m;
                            }
                        }
                    }
                }
                next_acc = (k == 0u) ? d_new : mont_mul28(next_acc, d_new);
                if (has_pref) {
                    store_pref(slot, nthreads, tid, lid, tg_size,
                               sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf, next_acc);
                }
            }
            acc = next_acc;
            if (use_reg_active) am |= next_degen;
        }
    }

    /* Epilogue: flush deferred steps (+ snap_buf & max_len abandon ONCE when landing on m == 0) */
    if (valid) {
        const ulong ds = ulong(num_steps);
        const ulong max_len = params.max_len;
        const uint save_snap = aux.save_snap_on_exit;
        for (uint i = 0u; i < B; i++) {
            uint idx = i * nthreads + tid;
            bool is_act = use_reg_active ? (((am >> i) & 1UL) != 0UL) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
            if (is_act) {
                ulong st_new = steps_buf[idx] + ds;
                steps_buf[idx] = st_new;
                if (save_snap != 0u) {
                    uint4 xlo = x_lo_buf[idx];
                    uint2 xy4 = xy4_buf[idx];
                    u140m x3 = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
                    uint jn = xy4.x >> 24;
                    snap_buf[idx] = snap_tag28(x3, jn);
                    if (st_new >= max_len) {
                        uint4 ylo = y_lo_buf[idx];
                        u140m y3 = make_u140(ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu);
                        xy4_buf[idx] = uint2(xy4.x, xy4.y & 0x00ffffffu);
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                    }
                }
            }
        }
    }

    reduce_and_add_tg_steps(lid, tg_size, tg_id, local_steps, tg_raw, tg_steps);
}

/* ==========================================================================
 * KERNEL 2: FULL SNAP / CYCLE-DETECT PING-PONG WALK KERNEL
 * Handles arbitrary num_threads, B >= 1, arbitrary mixed phases & max_len.
 * ========================================================================== */

kernel void eccp131_walk_metal_kernel(
    constant EccP131Params &params           [[buffer(0)]],
    constant MetalWalkAux &aux               [[buffer(1)]],
    constant DeviceTable131 &g_tbl           [[buffer(2)]],
    device uint4 *x_lo_buf                   [[buffer(3)]],
    device uint4 *y_lo_buf                   [[buffer(4)]],
    device uint2 *xy4_buf                    [[buffer(5)]],
    device const ulong *t_buf                [[buffer(6)]],
    device ulong *steps_buf                  [[buffer(7)]],
    device ulong *snap_buf                   [[buffer(8)]],
    device uint4 *pref_lo_buf                [[buffer(9)]],
    device uint *pref_hi_buf                 [[buffer(10)]],
    device EccP131Event *events              [[buffer(11)]],
    device CycleItem131 *cycles              [[buffer(12)]],
    device MetalRunCounters *counters        [[buffer(13)]],
    device ulong *tg_steps                   [[buffer(14)]],
    threadgroup uint *tg_raw                 [[threadgroup(0)]],
    uint tid                                 [[thread_position_in_grid]],
    uint lid                                 [[thread_position_in_threadgroup]],
    uint tg_size                             [[threads_per_threadgroup]],
    uint tg_id                               [[threadgroup_position_in_grid]]
) {
    threadgroup uint4 *sh_rxp_lo  = reinterpret_cast<threadgroup uint4 *>(tg_raw);
    threadgroup uint4 *sh_ryp_lo  = sh_rxp_lo + TABLE_LEN;
    threadgroup uint2 *sh_rxy_hi  = reinterpret_cast<threadgroup uint2 *>(sh_ryp_lo + TABLE_LEN);
    const uint tbl_u32 = FC_USE_TG_TBL ? (TABLE_LEN * 10u) : 0u;
    threadgroup uint4 *sh_inv_lo  = reinterpret_cast<threadgroup uint4 *>(tg_raw + tbl_u32);
    threadgroup uint  *sh_inv_hi  = tg_raw + tbl_u32 + tg_size * 4u;
    threadgroup atomic_uint *sh_wg_act = reinterpret_cast<threadgroup atomic_uint *>(tg_raw + tbl_u32 + tg_size * 5u);
    const uint inv_u32 = (FC_INV_LEVELS > 0u) ? (tg_size * 5u + 4u) : 0u;
    threadgroup uint4 *sh_pref_lo = reinterpret_cast<threadgroup uint4 *>(tg_raw + tbl_u32 + inv_u32);
    threadgroup uint  *sh_pref_hi = reinterpret_cast<threadgroup uint *>(sh_pref_lo + FC_SH_PREF_SLOTS * tg_size);

    if (FC_USE_TG_TBL) {
        load_sh_table_copy(lid, tg_size, g_tbl, sh_rxp_lo, sh_ryp_lo, sh_rxy_hi);
    }
    if (FC_INV_LEVELS > 0u && lid == 0u) {
        atomic_store_explicit(&sh_wg_act[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&sh_wg_act[1], 0u, memory_order_relaxed);
    }
    if (FC_USE_TG_TBL || FC_INV_LEVELS > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint nthreads = params.num_threads;
    const bool valid = (tid < nthreads);
    const uint B = FC_B;
    const uint w = params.w;
    const ulong dp_mask = params.dp_mask;
    const ulong max_len = params.max_len;
    const uint num_steps = params.num_steps;
    const uint max_events = params.max_events;
    const u140m one_m = u140_one();

    const bool use_reg_active = (B <= 63u);
    const ulong FULL_MASK = use_reg_active ? ((1UL << (use_reg_active ? B : 0u)) - 1UL) : 0UL;
    ulong am = 0UL;
    u140m acc = one_m;
    bool has_acc = false;

    if (valid) {
        for (uint i = 0u; i < B; i++) {
            uint idx = i * nthreads + tid;
            uint2 xy4 = xy4_buf[idx];
            if (((xy4.y >> 24) & 1u) != 0u) {
                if (use_reg_active) am |= (1UL << i);
                uint4 xlo = x_lo_buf[idx];
                u140m x1 = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
                uint j = xy4.x >> 24;
                u140m rxp = tbl_load_rxp(j, g_tbl, sh_rxp_lo, sh_rxy_hi);
                u140m d = sub_pre_28(rxp, x1);
                if (u140_eq_p(d)) {
                    if (use_reg_active) am |= DEGEN_FLAG;
                } else {
                    acc = has_acc ? mont_mul28(acc, d) : d;
                    has_acc = true;
                }
            }
            if (i + 1u < B) {
                store_pref(i, nthreads, tid, lid, tg_size,
                           sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf, acc);
            }
        }
    }

    ulong local_steps = 0UL;
    uint deferred_steps = 0u;
    uint fast_remaining = 0u;

    for (uint s = 0u; s < num_steps; s++) {
        u140m inv;
        if (FC_INV_LEVELS == 0u) {
            if (use_reg_active && simd_all(!valid || (am & FULL_MASK) == 0UL)) break;
            inv = mont_inv28_divsteps_ee<true>(acc);
        } else {
            const uint cur_b = s & 1u;
            const uint nxt_b = cur_b ^ 1u;
            sh_inv_lo[lid] = uint4(acc.v[0], acc.v[1], acc.v[2], acc.v[3]);
            sh_inv_hi[lid] = acc.v[4];
            if (use_reg_active) {
                bool sg_has_act = simd_any(valid && (am & FULL_MASK) != 0UL);
                if (sg_has_act && simd_is_first()) {
                    atomic_fetch_or_explicit(&sh_wg_act[cur_b], 1u, memory_order_relaxed);
                }
                if (lid == 0u) {
                    atomic_store_explicit(&sh_wg_act[nxt_b], 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (use_reg_active && atomic_load_explicit(&sh_wg_act[cur_b], memory_order_relaxed) == 0u) {
                break;
            }
            inv = cooperative_mont_inv_after_store(acc, lid, tg_size, sh_inv_lo, sh_inv_hi);
        }
        const uint dir = s & 1u;

        bool fast_step = true;
        if (valid) {
            ulong am_slots = use_reg_active ? (am & FULL_MASK) : 1UL;
            if (fast_remaining == 0u && deferred_steps == 0u && am_slots != 0UL) {
                ulong safe = ulong(num_steps - s);
                bool any = false;
                for (uint i = 0u; i < B; i++) {
                    uint idx = i * nthreads + tid;
                    bool is_act = use_reg_active ? (((am_slots >> i) & 1UL) != 0UL) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
                    if (!is_act) continue;
                    any = true;
                    ulong st = steps_buf[idx];
                    ulong dist_max = (st < max_len) ? (max_len - st - 1UL) : 0UL;
                    uint m = uint(st & SNAP_MASK);
                    ulong dist_snap = (m >= SNAP_WINDOW) ? ulong(uint(SNAP_MASK) - m) : 0UL;
                    ulong dist = dist_snap < dist_max ? dist_snap : dist_max;
                    if (dist < safe) safe = dist;
                }
                fast_remaining = any ? uint(safe) : 0u;
            }
            fast_step = (use_reg_active && am_slots == 0UL) || (fast_remaining > 0u);
        }

        if (use_reg_active && simd_all(valid && fast_step && am == FULL_MASK)) {
            fast_remaining--;
            uint i = dir ? 0u : (B - 1u);
            const uint di_step = dir ? 1u : 0xffffffffu;
            uint idx = i * nthreads + tid;
            const uint idx_step = dir ? nthreads : (0u - nthreads);

            for (uint k = 0u; k < B; k++) {
                const uint slot = dir ? i : (i - 1u);
                const bool has_pref = (k + 1u < B);

                uint2 xy4 = xy4_buf[idx];
                uint4 xlo = x_lo_buf[idx];
                uint4 ylo = y_lo_buf[idx];

                u140m di;
                if (has_pref) {
                    u140m prev = load_pref(slot, nthreads, tid, lid, tg_size,
                                           sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf);
                    di = mont_mul28(inv, prev);
                } else {
                    di = inv;
                }

                uint j = xy4.x >> 24;
                u140m rxp, ryp;
                tbl_load_rxp_ryp(j, g_tbl, sh_rxp_lo, sh_ryp_lo, sh_rxy_hi, rxp, ryp);
                u140m x1 = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
                u140m y1 = make_u140(ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu);
                if (has_pref) {
                    inv = mont_mul28(inv, sub_pre_28(rxp, x1));
                }

                u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                y3 = sub_if_ge_p(y3);
                if (y3.v[4] >= P4) y3 = sub_if_ge_p(y3);

                bool neg = (y3.v[0] & 1u) != 0u;
                if (neg) y3 = mod_neg28_nz(y3);

                uint jn = branch_index28_fc(x3, w);
                if (neg && jn == j) {
                    if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                    jn = (j + 1u) & TABLE_MASK;
                }

                x_lo_buf[idx] = uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                y_lo_buf[idx] = uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

                u140m rxp_n = tbl_load_rxp(jn, g_tbl, sh_rxp_lo, sh_rxy_hi);
                u140m d_new = sub_pre_28(rxp_n, x3);

                if (is_dp28_fc(x3, dp_mask)) {
                    am &= ~(1UL << i);
                    xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4]);
                    ulong st_new = steps_buf[idx] + ulong(deferred_steps) + 1UL;
                    steps_buf[idx] = st_new;
                    emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                    d_new = one_m;
                } else {
                    xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
                    if (d_new.v[0] == P0 && u140_eq_p(d_new)) {
                        am |= DEGEN_FLAG;
                        d_new = one_m;
                    }
                }

                acc = (k == 0u) ? d_new : mont_mul28(acc, d_new);
                if (has_pref) {
                    store_pref(slot, nthreads, tid, lid, tg_size,
                               sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf, acc);
                }
                i += di_step;
                idx += idx_step;
            }
            local_steps += ulong(B);
            deferred_steps++;
        } else if (valid) {
            if (use_reg_active) am &= FULL_MASK;
            ulong next_degen = 0UL;
            u140m next_acc = one_m;

            if (fast_step) {
                if (fast_remaining > 0u) fast_remaining--;
            } else if (deferred_steps > 0u) {
                ulong ds = ulong(deferred_steps);
                for (uint i = 0u; i < B; i++) {
                    uint idx = i * nthreads + tid;
                    bool is_act = use_reg_active ? (((am >> i) & 1UL) != 0UL) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
                    if (is_act) steps_buf[idx] += ds;
                }
                deferred_steps = 0u;
            }

            for (uint k = 0u; k < B; k++) {
                uint i = dir ? k : (B - 1u - k);
                uint slot = dir ? k : (B - 2u - k);
                bool has_pref = (k + 1u < B);
                u140m d_new = one_m;

                uint idx = i * nthreads + tid;
                uint2 xy4 = xy4_buf[idx];
                bool is_act = use_reg_active ? (((am >> i) & 1UL) != 0UL) : (((xy4.y >> 24) & 1u) != 0u);

                if (is_act) {
                    uint4 xlo = x_lo_buf[idx];
                    uint4 ylo = y_lo_buf[idx];
                    u140m di = has_pref
                        ? mont_mul28(inv, load_pref(slot, nthreads, tid, lid, tg_size,
                                                    sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf))
                        : inv;

                    uint j = xy4.x >> 24;
                    u140m x1 = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
                    u140m y1 = make_u140(ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu);
                    u140m rxp, ryp;
                    tbl_load_rxp_ryp(j, g_tbl, sh_rxp_lo, sh_ryp_lo, sh_rxy_hi, rxp, ryp);
                    bool is_degen = is_degen_rxp(rxp, x1);
                    if (has_pref && !is_degen) {
                        inv = mont_mul28(inv, sub_pre_28(rxp, x1));
                    }

                    if (is_degen) {
                        if (use_reg_active) am &= ~(1UL << i);
                        xy4_buf[idx] = uint2(xy4.x, y1.v[4]);
                        ulong cur_st = steps_buf[idx] + ulong(deferred_steps);
                        steps_buf[idx] = cur_st;
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, x1, y1, max_events, events, counters);
                    } else {
                        u140m lam = mont_mul28(di, sub_red_28(ryp, y1));
                        u140m x3 = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam, x1, rxp)));
                        u140m y3 = mont_mul_sub_p_28(lam, sub_p_28_red(x1, x3), y1);
                        y3 = sub_if_ge_p(y3);
                        if (y3.v[4] >= P4) y3 = sub_if_ge_p(y3);
                        bool neg = (y3.v[0] & 1u) != 0u;
                        if (neg) y3 = mod_neg28_nz(y3);

                        uint jn = branch_index28_fc(x3, w);
                        if (neg && jn == j) {
                            if (!u140_lt(x3, x1)) { x3 = x1; y3 = y1; }
                            jn = (j + 1u) & TABLE_MASK;
                        }

                        local_steps++;
                        x_lo_buf[idx] = uint4(x3.v[0], x3.v[1], x3.v[2], x3.v[3]);
                        y_lo_buf[idx] = uint4(y3.v[0], y3.v[1], y3.v[2], y3.v[3]);

                        bool hit_dp = is_dp28_fc(x3, dp_mask);
                        bool stay_active = true;
                        if (fast_step) {
                            if (hit_dp) {
                                stay_active = false;
                                ulong st_new = steps_buf[idx] + ulong(deferred_steps) + 1UL;
                                steps_buf[idx] = st_new;
                                emit_event(idx, EVENT_DP, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                            }
                        } else {
                            ulong st_new = steps_buf[idx] + 1UL;
                            steps_buf[idx] = st_new;
                            uint m = uint(st_new & SNAP_MASK);
                            ulong stag = snap_tag28(x3, jn);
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
                                uint cslot = atomic_fetch_add_explicit(&counters->cycle_count, 1u, memory_order_relaxed);
                                cycles[cslot].walk_idx = idx;
                                cycles[cslot].cycle_len = m;
                            } else if (st_new >= max_len) {
                                stay_active = false;
                                emit_event(idx, EVENT_ABANDONED, t_buf[idx], st_new, x3, y3, max_events, events, counters);
                            }
                        }

                        if (stay_active) {
                            xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4] | (1u << 24));
                            u140m rxp_n = tbl_load_rxp(jn, g_tbl, sh_rxp_lo, sh_rxy_hi);
                            d_new = sub_pre_28(rxp_n, x3);
                            if (u140_eq_p(d_new)) {
                                next_degen = DEGEN_FLAG;
                                d_new = one_m;
                            }
                        } else {
                            if (use_reg_active) am &= ~(1UL << i);
                            xy4_buf[idx] = uint2(x3.v[4] | (jn << 24), y3.v[4]);
                        }
                    }
                }
                next_acc = (k == 0u) ? d_new : mont_mul28(next_acc, d_new);
                if (has_pref) {
                    store_pref(slot, nthreads, tid, lid, tg_size,
                               sh_pref_lo, sh_pref_hi, pref_lo_buf, pref_hi_buf, next_acc);
                }
            }
            if (fast_step && (!use_reg_active || am != 0UL)) deferred_steps++;
            acc = next_acc;
            if (use_reg_active) am |= next_degen;
        }
    }

    if (valid && deferred_steps > 0u) {
        ulong ds = ulong(deferred_steps);
        for (uint i = 0u; i < B; i++) {
            uint idx = i * nthreads + tid;
            bool is_act = use_reg_active ? (((am >> i) & 1UL) != 0UL) : (((xy4_buf[idx].y >> 24) & 1u) != 0u);
            if (is_act) steps_buf[idx] += ds;
        }
    }

    reduce_and_add_tg_steps(lid, tg_size, tg_id, local_steps, tg_raw, tg_steps);
}

/* ==========================================================================
 * ON-GPU CANONICAL-VERTEX SHORT-CYCLE ESCAPE KERNELS
 * ========================================================================== */

inline bool eccp131_step_one_point_dev(
    thread u140m &cur_x, thread u140m &cur_y, thread uint &cur_j,
    uint w, constant DeviceTable131 &g_tbl
) {
    uint4 rxl = g_tbl.rxp_lo[cur_j], ryl = g_tbl.ryp_lo[cur_j];
    uint2 hi = g_tbl.rxy_hi[cur_j];
    u140m rxp = make_u140(rxl.x, rxl.y, rxl.z, rxl.w, hi.x);
    u140m ryp = make_u140(ryl.x, ryl.y, ryl.z, ryl.w, hi.y);
    u140m dx_m = sub_pre_28(rxp, cur_x);
    if (u140_eq_p(dx_m)) return false;

    u140m inv_dx = mont_inv28_divsteps_ee<false>(dx_m);
    u140m lam_m = mont_mul28(inv_dx, sub_red_28(ryp, cur_y));

    u140m x3_m = sub_if_ge_p(sub_if_ge_p2(mont_sqr_sub2_p3_28(lam_m, cur_x, rxp)));
    u140m y3_m = mont_mul_sub_p_28(lam_m, sub_p_28(cur_x, x3_m), cur_y);
    y3_m = sub_if_ge_p(y3_m);
    if (y3_m.v[4] >= P4) y3_m = sub_if_ge_p(y3_m);

    bool negated = (y3_m.v[0] & 1u) != 0u;
    if (negated) y3_m = mod_neg28_nz(y3_m);

    uint j_new = branch_index28_rt(x3_m, w);
    if (negated && j_new == cur_j) {
        if (u140_lt(x3_m, cur_x)) { cur_x = x3_m; cur_y = y3_m; }
        cur_j = (cur_j + 1u) & TABLE_MASK;
    } else {
        cur_x = x3_m; cur_y = y3_m; cur_j = j_new;
    }
    return true;
}

inline bool eccp131_escape_one_cycle_dev(
    u140m cur_x, u140m cur_y, uint cur_j,
    uint cycle_len, uint w,
    constant DeviceTable131 &g_tbl,
    thread u140m &out_x, thread u140m &out_y, thread uint &out_j, thread ulong &out_snap,
    thread u140m &fail_x, thread u140m &fail_y
) {
    u140m best_x = cur_x;
    u140m best_y = cur_y;

    for (uint k = 0u; k < cycle_len; k++) {
        if (!eccp131_step_one_point_dev(cur_x, cur_y, cur_j, w, g_tbl)) {
            fail_x = cur_x; fail_y = cur_y;
            return false;
        }
        if (u140_lt(cur_x, best_x)) { best_x = cur_x; best_y = cur_y; }
    }

    u140m den_m = add_mod_p_28(best_y, best_y);
    if (u140_is_zero(den_m)) {
        fail_x = best_x; fail_y = best_y;
        return false;
    }

    const u140m a_m = make_u140(A_M0, A_M1, A_M2, A_M3, A_M4);
    u140m x2_m = sub_if_ge_p(mont_sqr28(best_x));
    u140m x2_2 = add_mod_p_28(x2_m, x2_m);
    u140m x2_3 = add_mod_p_28(x2_2, x2_m);
    u140m num_m = add_mod_p_28(x2_3, a_m);
    u140m lam_m = mont_mul28(num_m, mont_inv28_divsteps_ee<false>(den_m));
    u140m lam2_m = mont_sqr28(lam_m);

    u140m esc_x = sub_if_ge_p(sub_if_ge_p2(sub2_p2_28(lam2_m, best_x, best_x)));
    u140m esc_y = mont_mul_sub_p_28(lam_m, sub_p_28(best_x, esc_x), best_y);
    esc_y = sub_if_ge_p(esc_y);
    if (esc_y.v[4] >= P4) esc_y = sub_if_ge_p(esc_y);
    if (esc_y.v[0] & 1u) esc_y = mod_neg28_nz(esc_y);

    uint esc_j = branch_index28_rt(esc_x, w);
    out_x = esc_x;
    out_y = esc_y;
    out_j = esc_j;
    out_snap = snap_tag28(esc_x, esc_j);
    return true;
}

kernel void eccp131_escape_cycles_metal_kernel(
    constant EccP131Params &params           [[buffer(0)]],
    constant uint &cycle_count               [[buffer(1)]],
    device const CycleItem131 *cycles        [[buffer(2)]],
    constant DeviceTable131 &g_tbl           [[buffer(3)]],
    device uint4 *x_lo_buf                   [[buffer(4)]],
    device uint4 *y_lo_buf                   [[buffer(5)]],
    device uint2 *xy4_buf                    [[buffer(6)]],
    device const ulong *t_buf                [[buffer(7)]],
    device const ulong *steps_buf            [[buffer(8)]],
    device ulong *snap_buf                   [[buffer(9)]],
    device EccP131Event *events              [[buffer(10)]],
    device MetalRunCounters *counters        [[buffer(11)]],
    uint tid                                 [[thread_position_in_grid]]
) {
    if (tid >= cycle_count) return;

    uint idx = cycles[tid].walk_idx;
    uint cycle_len = cycles[tid].cycle_len;
    uint w = params.w;
    ulong dp_mask = params.dp_mask;
    uint max_events = params.max_events;

    uint4 xlo = x_lo_buf[idx], ylo = y_lo_buf[idx];
    uint2 xy4 = xy4_buf[idx];
    u140m cur_x = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
    u140m cur_y = make_u140(ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu);
    uint cur_j = xy4.x >> 24;

    u140m esc_x, esc_y, fail_x, fail_y;
    uint esc_j = 0u;
    ulong esc_snap = 0UL;
    if (!eccp131_escape_one_cycle_dev(cur_x, cur_y, cur_j, cycle_len, w, g_tbl,
                                      esc_x, esc_y, esc_j, esc_snap, fail_x, fail_y)) {
        emit_event(idx, EVENT_ABANDONED, t_buf[idx], steps_buf[idx], fail_x, fail_y, max_events, events, counters);
        return;
    }

    x_lo_buf[idx] = uint4(esc_x.v[0], esc_x.v[1], esc_x.v[2], esc_x.v[3]);
    y_lo_buf[idx] = uint4(esc_y.v[0], esc_y.v[1], esc_y.v[2], esc_y.v[3]);
    snap_buf[idx] = esc_snap;
    atomic_fetch_add_explicit(&counters->escaped_count, 1u, memory_order_relaxed);

    ulong cur_st = steps_buf[idx];
    if (is_dp28_rt(esc_x, w, dp_mask)) {
        xy4_buf[idx] = uint2(esc_x.v[4] | (esc_j << 24), esc_y.v[4]);
        emit_event(idx, EVENT_DP, t_buf[idx], cur_st, esc_x, esc_y, max_events, events, counters);
    } else if (cur_st >= params.max_len) {
        xy4_buf[idx] = uint2(esc_x.v[4] | (esc_j << 24), esc_y.v[4]);
        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, esc_x, esc_y, max_events, events, counters);
    } else {
        xy4_buf[idx] = uint2(esc_x.v[4] | (esc_j << 24), esc_y.v[4] | (1u << 24));
    }
}

kernel void eccp131_escape_cycles_catchup_metal_kernel(
    constant EccP131Params &params           [[buffer(0)]],
    constant MetalWalkAux &aux               [[buffer(1)]],
    device const CycleItem131 *cycles        [[buffer(2)]],
    constant DeviceTable131 &g_tbl           [[buffer(3)]],
    device uint4 *x_lo_buf                   [[buffer(4)]],
    device uint4 *y_lo_buf                   [[buffer(5)]],
    device uint2 *xy4_buf                    [[buffer(6)]],
    device const ulong *t_buf                [[buffer(7)]],
    device ulong *steps_buf                  [[buffer(8)]],
    device ulong *snap_buf                   [[buffer(9)]],
    device EccP131Event *events              [[buffer(10)]],
    device MetalRunCounters *counters        [[buffer(11)]],
    device ulong *tg_steps                   [[buffer(12)]],
    threadgroup uint *tg_raw                 [[threadgroup(0)]],
    uint tid                                 [[thread_position_in_grid]],
    uint lid                                 [[thread_position_in_threadgroup]],
    uint tg_size                             [[threads_per_threadgroup]],
    uint tg_id                               [[threadgroup_position_in_grid]],
    uint grid_threads                        [[threads_per_grid]]
) {
    uint cycle_count = atomic_load_explicit(&counters->cycle_count, memory_order_relaxed);
    ulong local_extra_steps = 0UL;

    if (cycle_count > 0u) {
        const uint w = params.w;
        const ulong dp_mask = params.dp_mask;
        const uint max_events = params.max_events;
        const uint target_phase = aux.target_phase;

        for (uint c_idx = tid; c_idx < cycle_count; c_idx += grid_threads) {
            uint idx = cycles[c_idx].walk_idx;
            uint cycle_len = cycles[c_idx].cycle_len;

            uint4 xlo = x_lo_buf[idx], ylo = y_lo_buf[idx];
            uint2 xy4 = xy4_buf[idx];
            u140m cur_x = make_u140(xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu);
            u140m cur_y = make_u140(ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu);
            uint cur_j = xy4.x >> 24;
            ulong cur_st = steps_buf[idx];

            u140m esc_x, esc_y, fail_x, fail_y;
            uint esc_j = 0u;
            ulong cur_snap = 0UL;
            if (!eccp131_escape_one_cycle_dev(cur_x, cur_y, cur_j, cycle_len, w, g_tbl,
                                              esc_x, esc_y, esc_j, cur_snap, fail_x, fail_y)) {
                emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, fail_x, fail_y, max_events, events, counters);
                continue;
            }
            cur_x = esc_x; cur_y = esc_y; cur_j = esc_j;
            atomic_fetch_add_explicit(&counters->escaped_count, 1u, memory_order_relaxed);

            bool still_active = true;
            if (is_dp28_rt(cur_x, w, dp_mask)) {
                still_active = false;
                emit_event(idx, EVENT_DP, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
            } else if (cur_st >= params.max_len) {
                still_active = false;
                emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
            }

            if (still_active) {
                uint m_cur = uint(cur_st & SNAP_MASK);
                uint catchup = (m_cur < target_phase) ? (target_phase - m_cur) : 0u;
                for (uint c = 0u; c < catchup; c++) {
                    if (!eccp131_step_one_point_dev(cur_x, cur_y, cur_j, w, g_tbl)) {
                        still_active = false;
                        emit_event(idx, EVENT_ABANDONED, t_buf[idx], cur_st, cur_x, cur_y, max_events, events, counters);
                        break;
                    }
                    cur_st++;
                    local_extra_steps++;
                    uint m_step = uint(cur_st & SNAP_MASK);
                    ulong stag = snap_tag28(cur_x, cur_j);
                    if (is_dp28_rt(cur_x, w, dp_mask)) {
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
                        atomic_fetch_add_explicit(&counters->escaped_count, 1u, memory_order_relaxed);
                        if (is_dp28_rt(cur_x, w, dp_mask)) {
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

            x_lo_buf[idx]  = uint4(cur_x.v[0], cur_x.v[1], cur_x.v[2], cur_x.v[3]);
            y_lo_buf[idx]  = uint4(cur_y.v[0], cur_y.v[1], cur_y.v[2], cur_y.v[3]);
            xy4_buf[idx]   = uint2(cur_x.v[4] | (cur_j << 24), cur_y.v[4] | (still_active ? (1u << 24) : 0u));
            steps_buf[idx] = cur_st;
            snap_buf[idx]  = cur_snap;
        }
    }

    reduce_and_add_tg_steps(lid, tg_size, tg_id, local_extra_steps, tg_raw, tg_steps);
}

/* ==========================================================================
 * SHAMIR 128-BIT BATCH WALK INITIALIZATION KERNEL
 * ========================================================================== */

inline u140m fe_sub_mod28(u140m a, u140m b) {
    return sub_if_ge_p(sub_p_28(a, b));
}

inline u140m fe_mul_mod28(u140m a, u140m b) {
    return sub_if_ge_p(mont_mul28(a, b));
}

inline u140m fe_sqr_mod28(u140m a) {
    return sub_if_ge_p(mont_sqr28(a));
}

inline void jac_dbl_28(thread u140m &X1, thread u140m &Y1, thread u140m &Z1) {
    if (u140_is_zero(Z1) || u140_is_zero(Y1)) {
        X1 = u140_one();
        Y1 = u140_one();
        Z1 = make_u140(0u, 0u, 0u, 0u, 0u);
        return;
    }
    const u140m a_m = make_u140(A_M0, A_M1, A_M2, A_M3, A_M4);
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

inline void jac_madd_28(thread u140m &X1, thread u140m &Y1, thread u140m &Z1, u140m x2, u140m y2) {
    if (u140_is_zero(Z1)) {
        X1 = x2; Y1 = y2; Z1 = u140_one();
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
            X1 = u140_one();
            Y1 = u140_one();
            Z1 = make_u140(0u, 0u, 0u, 0u, 0u);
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

kernel void eccp131_init_slots_metal_kernel(
    constant MetalInitParams &ip             [[buffer(0)]],
    device const SlotInitReq131 *reqs        [[buffer(1)]],
    device uint4 *x_lo_buf                   [[buffer(2)]],
    device uint4 *y_lo_buf                   [[buffer(3)]],
    device uint2 *xy4_buf                    [[buffer(4)]],
    device ulong *t_buf                      [[buffer(5)]],
    device ulong *steps_buf                  [[buffer(6)]],
    device ulong *snap_buf                   [[buffer(7)]],
    device atomic_uint *inf_count            [[buffer(8)]],
    uint tid                                 [[thread_position_in_grid]]
) {
    if (tid >= ip.count) return;
    SlotInitReq131 req = reqs[tid];

    u140m X = u140_one();
    u140m Y = u140_one();
    u140m Z = make_u140(0u, 0u, 0u, 0u, 0u);

    for (int bit = 127; bit >= 0; bit--) {
        if (!u140_is_zero(Z)) jac_dbl_28(X, Y, Z);
        uint ab = (bit >= 64) ? uint((req.a_hi >> (bit - 64)) & 1UL)
                              : uint((req.a_lo >> bit) & 1UL);
        uint bb = (bit >= 64) ? uint((req.b_hi >> (bit - 64)) & 1UL)
                              : uint((req.b_lo >> bit) & 1UL);
        uint sel = ab | (bb << 1);
        if (sel == 1u) {
            jac_madd_28(X, Y, Z, ip.px_m, ip.py_m);
        } else if (sel == 2u) {
            jac_madd_28(X, Y, Z, ip.qx_m, ip.qy_m);
        } else if (sel == 3u) {
            jac_madd_28(X, Y, Z, ip.pqx_m, ip.pqy_m);
        }
    }

    uint idx = req.idx;
    if (u140_is_zero(Z)) {
        xy4_buf[idx] = uint2(0u, 0u);
        t_buf[idx] = req.t;
        steps_buf[idx] = 0UL;
        snap_buf[idx] = 0UL;
        atomic_fetch_add_explicit(inf_count, 1u, memory_order_relaxed);
        return;
    }

    u140m zi = sub_if_ge_p(mont_inv28_divsteps_ee<false>(Z));
    u140m zi2 = fe_sqr_mod28(zi);
    u140m zi3 = fe_mul_mod28(zi2, zi);
    u140m x_m = fe_mul_mod28(X, zi2);
    u140m y_m = fe_mul_mod28(Y, zi3);
    if ((y_m.v[0] & 1u) != 0u) {
        y_m = mod_neg28_nz(y_m);
    }
    uint br = branch_index28_rt(x_m, ip.w);
    ulong sn = snap_tag28(x_m, br);

    x_lo_buf[idx] = uint4(x_m.v[0], x_m.v[1], x_m.v[2], x_m.v[3]);
    y_lo_buf[idx] = uint4(y_m.v[0], y_m.v[1], y_m.v[2], y_m.v[3]);
    xy4_buf[idx]  = uint2(x_m.v[4] | (br << 24), y_m.v[4] | (1u << 24));
    t_buf[idx]    = req.t;
    steps_buf[idx] = 0UL;
    snap_buf[idx]  = sn;
}
