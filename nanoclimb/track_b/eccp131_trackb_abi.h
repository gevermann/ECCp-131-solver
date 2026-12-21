/*
 * Clean-slate Track B C ABI for Certicom ECCp-131 Pollard's rho kernel discovery.
 *
 * Unlike Track A (which locks R = 2^140 Montgomery parity and ABI v11), Track B
 * keeps ONLY normal affine curve coordinates (0 <= x, y < p) and group scalars
 * (0 <= a, b < n) at the ABI boundary. Implementations are free to choose ANY
 * internal limb representation (e.g. 4x32+3 with R=2^132, R=2^128 + Barrett,
 * 5x28, Karatsuba, RNS), ANY DP predicate of density 2^-w, ANY symmetric
 * negation-map parity rule, ANY table_len >= 16, ANY cycle-escape rule, and ANY
 * GPU CTA/warp/inversion architecture — provided `cpu_ref.c` and `kernel.cu`
 * agree bit-for-bit and pass all host cryptographic & statistical audits.
 */
#ifndef ECCP131_TRACKB_ABI_H
#define ECCP131_TRACKB_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECCP131_TRACKB_ABI_VERSION 1u

/* 131-bit unsigned integer in 5x32-bit little-endian words (v[4] <= 4 mod p, n). */
typedef struct {
    uint32_t v[5];
} tb_u160;

typedef struct {
    uint32_t abi_version;      /* Must equal ECCP131_TRACKB_ABI_VERSION */
    uint32_t w;                /* Distinguished-point bit width requested by host */
    uint32_t table_len;        /* r-adding walk table size (must be in [16, 4096]) */
    uint32_t snap_mask;        /* Cycle snapshot period mask (0 if unused, else 2^k - 1) */
    uint32_t negation_map;     /* 1 if {P, -P} canonicalized symmetrically, 0 otherwise */
    uint32_t total_walks;      /* Concurrent GPU walk slots in this context (0 on CPU) */
    char     arch_tag[64];     /* Short NUL-terminated identifier for logging */
} TrackBInfo;

typedef struct {
    uint64_t seed_t;           /* Walk seed assigned by host */
    uint64_t steps;            /* Exact step count from walk start to this DP (> 0) */
    tb_u160  x;                /* Normal affine x in [0, p) */
    tb_u160  y;                /* Normal affine canonical y in [0, p) */
} TrackBDpRecord;

/* Certicom ECCp-131 parameters (challenge-2009.pdf, p. 48) in 5x32-bit little-endian:
 *   p  = 0x048E1D43F293469E33194C43186B3ABC0B
 *   a  = 0x041CB121CE2B31F608A76FC8F23D73CB66
 *   b  = 0x02F74F717E8DEC90991E5EA9B2FF03DA58
 *   n  = 0x048E1D43F293469E317F7ED728F6B8E6F1
 *   Px = 0x03DF84A96B5688EF574FA91A32E197198A
 *   Py = 0x014721161917A44FB7B4626F36F0942E71
 *   Qx = 0x03AA6F004FC62E2DA1ED0BFB62C3FFB568
 *   Qy = 0x009C21C284BA8A445BB2701BF55E3A67ED
 */
#define TB_P0  0x6b3abc0bu
#define TB_P1  0x194c4318u
#define TB_P2  0x93469e33u
#define TB_P3  0x8e1d43f2u
#define TB_P4  0x00000004u

#define TB_A0  0x3d73cb66u
#define TB_A1  0xa76fc8f2u
#define TB_A2  0x2b31f608u
#define TB_A3  0x1cb121ceu
#define TB_A4  0x00000004u

#define TB_B0  0xff03da58u
#define TB_B1  0x1e5ea9b2u
#define TB_B2  0x8dec9099u
#define TB_B3  0xf74f717eu
#define TB_B4  0x00000002u

#define TB_N0  0xf6b8e6f1u
#define TB_N1  0x7f7ed728u
#define TB_N2  0x93469e31u
#define TB_N3  0x8e1d43f2u
#define TB_N4  0x00000004u

#define TB_PX0 0xe197198au
#define TB_PX1 0x4fa91a32u
#define TB_PX2 0x5688ef57u
#define TB_PX3 0xdf84a96bu
#define TB_PX4 0x00000003u

#define TB_PY0 0xf0942e71u
#define TB_PY1 0xb4626f36u
#define TB_PY2 0x17a44fb7u
#define TB_PY3 0x47211619u
#define TB_PY4 0x00000001u

/* ---- Required CPU Reference ABI (cpu_ref.c -> libtrackb_cpu.{so,dylib}) ---- */

uint32_t trackb_cpu_abi_version(void);
int      trackb_cpu_get_info(uint32_t w, TrackBInfo *out_info);

/* Return 1 iff normal affine (x_norm, y_norm) satisfies the w-bit DP predicate, else 0. */
int      trackb_cpu_is_dp(uint32_t w, const tb_u160 *x_norm, const tb_u160 *y_norm);

/* Canonicalize normal affine (x_norm, y_norm) under the implementation's negation rule.
 * Returns 0 on success, sets *out_y_norm and *out_negated (0 or 1). */
int      trackb_cpu_canonicalize(
    const tb_u160 *x_norm,
    const tb_u160 *y_norm,
    tb_u160 *out_y_norm,
    int *out_negated
);

/* Replay a walk starting from canonicalized (init_a*P + init_b*Q) for up to target_steps.
 * If stop_on_first_dp != 0, halts immediately upon hitting a w-bit DP.
 * If out_trace_x64 != NULL, writes the low 64 bits of normal affine x after each step
 * for steps 1..min(steps_taken, max_trace_steps).
 * Returns 0 on success, -1 on degeneracy or invalid input. */
int      trackb_cpu_replay_walk(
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
);

/* ---- Required GPU Solver ABI (kernel.cu -> libtrackb_gpu.so) ---- */

uint32_t trackb_gpu_abi_version(void);

/* Create GPU walk context for target Q = (q_x, q_y) and DP width w on device_id.
 * Populates *out_info (including total_walks chosen by the implementation). */
void    *trackb_gpu_create(
    const tb_u160 *q_x,
    const tb_u160 *q_y,
    uint32_t w,
    int device_id,
    TrackBInfo *out_info
);

/* Initialize `count` slots from host-supplied (slot_indices[i], seeds[i], init_a[i], init_b[i])
 * at steps = 0 starting at canonical(init_a[i]*P + init_b[i]*Q). Returns 0 on success. */
int      trackb_gpu_init_slots(
    void *ctx,
    const uint32_t *slot_indices,
    const uint64_t *seeds,
    const tb_u160 *init_a,
    const tb_u160 *init_b,
    uint32_t count
);

/* Advance all active GPU slots by up to num_steps steps.
 * Slots hitting a DP become inactive and are appended to out_dps / out_dp_slot_indices
 * (up to max_dps). Degenerate/abandoned slots also become inactive. Returns 0 on success
 * (-2 on DP buffer overflow, -1 on error). */
int      trackb_gpu_step(
    void *ctx,
    uint32_t num_steps,
    TrackBDpRecord *out_dps,
    uint32_t *out_dp_slot_indices,
    uint32_t max_dps,
    uint32_t *out_num_dps,
    uint64_t *out_steps_done,
    uint64_t *out_cycle_escapes
);

/* Read back one live GPU walk slot in normal affine coordinates for parity checks. */
int      trackb_gpu_get_slot_point(
    void *ctx,
    uint32_t slot_idx,
    uint64_t *out_seed,
    uint64_t *out_steps,
    int *out_active,
    tb_u160 *out_x,
    tb_u160 *out_y
);

void     trackb_gpu_destroy(void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* ECCP131_TRACKB_ABI_H */
