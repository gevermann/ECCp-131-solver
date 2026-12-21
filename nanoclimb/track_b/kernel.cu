/*
 * Clean-slate Track B CUDA starter implementation (textbook 5x32 Montgomery, R = 2^160).
 *
 * Deliberately minimal, readable baseline with zero architecture lock-in:
 *   - Plain 5x32-bit CIOS Montgomery arithmetic (R = 2^160)
 *   - Textbook Fermat a^(p-2) modular inversion amortized across B = 16 walks/thread
 *   - Bit-identical to `cpu_ref.c` and implements `eccp131_trackb_abi.h`
 */
#include "eccp131_trackb_abi.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr uint32_t TB_TABLE_LEN   = 256u;
static constexpr uint32_t TB_TABLE_MASK  = 255u;
static constexpr uint32_t TB_SNAP_MASK   = 1023u;
static constexpr uint32_t TB_SNAP_WINDOW = 8u;
static constexpr uint32_t TB_N0INV32     = 0x985b105du;
static constexpr uint32_t TB_BLOCK_SIZE  = 256u;
static constexpr uint32_t TB_BATCH       = 16u;

__host__ __device__ __forceinline__ tb_u160 c_p()   { return {{TB_P0, TB_P1, TB_P2, TB_P3, TB_P4}}; }
__host__ __device__ __forceinline__ tb_u160 c_n()   { return {{TB_N0, TB_N1, TB_N2, TB_N3, TB_N4}}; }
__host__ __device__ __forceinline__ tb_u160 c_pm2() { return {{TB_P0 - 2u, TB_P1, TB_P2, TB_P3, TB_P4}}; }
__host__ __device__ __forceinline__ tb_u160 c_px()  { return {{TB_PX0, TB_PX1, TB_PX2, TB_PX3, TB_PX4}}; }
__host__ __device__ __forceinline__ tb_u160 c_py()  { return {{TB_PY0, TB_PY1, TB_PY2, TB_PY3, TB_PY4}}; }
__host__ __device__ __forceinline__ tb_u160 c_r1()  { return {{0x32b6d0c7u, 0x6e7743dau, 0x4c1a8f0bu, 0x88c614d6u, 0x00000000u}}; }
__host__ __device__ __forceinline__ tb_u160 c_r2()  { return {{0x92600513u, 0xf95d709fu, 0xb65ef639u, 0xf3d6fa1fu, 0x00000003u}}; }
__host__ __device__ __forceinline__ tb_u160 c_a_m() { return {{0xcee8709au, 0xe7f7f250u, 0xa8ec1522u, 0xacd15fe1u, 0x00000000u}}; }

__host__ __device__ __forceinline__ bool u160_is_zero(tb_u160 a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0u;
}

__host__ __device__ __forceinline__ bool u160_eq(tb_u160 a, tb_u160 b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) |
            (a.v[3] ^ b.v[3]) | (a.v[4] ^ b.v[4])) == 0u;
}

__host__ __device__ __forceinline__ bool u160_lt(tb_u160 a, tb_u160 b) {
    for (int i = 4; i >= 0; i--) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

__host__ __device__ __forceinline__ bool u160_ge(tb_u160 a, tb_u160 b) {
    return !u160_lt(a, b);
}

__host__ __device__ __forceinline__ tb_u160 u160_add_raw(tb_u160 a, tb_u160 b) {
    tb_u160 r;
    uint64_t c = 0;
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (int i = 0; i < 5; i++) {
        uint64_t s = (uint64_t)a.v[i] + b.v[i] + c;
        r.v[i] = (uint32_t)s;
        c = s >> 32;
    }
    return r;
}

__host__ __device__ __forceinline__ tb_u160 u160_sub_raw(tb_u160 a, tb_u160 b) {
    tb_u160 r;
    uint64_t bw = 0;
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (int i = 0; i < 5; i++) {
        uint64_t ai = a.v[i];
        uint64_t bi = (uint64_t)b.v[i] + bw;
        r.v[i] = (uint32_t)(ai - bi);
        bw = (ai < bi) ? 1ULL : 0ULL;
    }
    return r;
}

__host__ __device__ __forceinline__ tb_u160 fp_add(tb_u160 a, tb_u160 b) {
    tb_u160 p = c_p();
    tb_u160 r = u160_add_raw(a, b);
    if (u160_ge(r, p)) r = u160_sub_raw(r, p);
    return r;
}

__host__ __device__ __forceinline__ tb_u160 fp_sub(tb_u160 a, tb_u160 b) {
    if (u160_ge(a, b)) return u160_sub_raw(a, b);
    return u160_sub_raw(u160_add_raw(a, c_p()), b);
}

__host__ __device__ __forceinline__ tb_u160 fp_neg(tb_u160 a) {
    if (u160_is_zero(a)) return a;
    return u160_sub_raw(c_p(), a);
}

__host__ __device__ __forceinline__ tb_u160 mont_mul(tb_u160 a, tb_u160 b) {
    const tb_u160 p = c_p();
    uint32_t t[6] = {0u, 0u, 0u, 0u, 0u, 0u};
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (int i = 0; i < 5; i++) {
        uint64_t carry = 0;
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int j = 0; j < 5; j++) {
            uint64_t prod = (uint64_t)a.v[i] * b.v[j] + t[j] + carry;
            t[j] = (uint32_t)prod;
            carry = prod >> 32;
        }
        uint64_t s = (uint64_t)t[5] + carry;
        t[5] = (uint32_t)s;
        uint32_t t6 = (uint32_t)(s >> 32);

        uint32_t m = t[0] * TB_N0INV32;
        uint64_t c2 = ((uint64_t)m * p.v[0] + t[0]) >> 32;
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (int j = 1; j < 5; j++) {
            uint64_t red = (uint64_t)m * p.v[j] + t[j] + c2;
            t[j - 1] = (uint32_t)red;
            c2 = red >> 32;
        }
        uint64_t red5 = (uint64_t)t[5] + c2;
        t[4] = (uint32_t)red5;
        t[5] = t6 + (uint32_t)(red5 >> 32);
    }
    tb_u160 r = {{t[0], t[1], t[2], t[3], t[4]}};
    if (u160_ge(r, p)) r = u160_sub_raw(r, p);
    return r;
}

__host__ __device__ __forceinline__ tb_u160 to_mont(tb_u160 x) {
    return mont_mul(x, c_r2());
}

__host__ __device__ __forceinline__ tb_u160 from_mont(tb_u160 xm) {
    const tb_u160 one = {{1u, 0u, 0u, 0u, 0u}};
    return mont_mul(xm, one);
}

__host__ __device__ tb_u160 mont_inv(tb_u160 a_m) {
    if (u160_is_zero(a_m)) return a_m;
    const tb_u160 pm2 = c_pm2();
    tb_u160 res = c_r1();
    tb_u160 base = a_m;
    for (int bit = 0; bit < 131; bit++) {
        if ((pm2.v[bit >> 5] >> (bit & 31)) & 1u) {
            res = mont_mul(res, base);
        }
        base = mont_mul(base, base);
    }
    return res;
}

typedef struct {
    tb_u160 x;
    tb_u160 y;
    bool inf;
} ec_pt;

__host__ __device__ ec_pt ec_add_m(ec_pt p1, ec_pt p2) {
    if (p1.inf) return p2;
    if (p2.inf) return p1;
    if (u160_eq(p1.x, p2.x)) {
        if (u160_is_zero(fp_add(p1.y, p2.y))) {
            return {{{0}}, {{0}}, true};
        }
        tb_u160 x2 = mont_mul(p1.x, p1.x);
        tb_u160 num = fp_add(fp_add(fp_add(x2, x2), x2), c_a_m());
        tb_u160 den = fp_add(p1.y, p1.y);
        tb_u160 lam = mont_mul(num, mont_inv(den));
        tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), p1.x), p1.x);
        tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(p1.x, x3)), p1.y);
        return {x3, y3, false};
    }
    tb_u160 lam = mont_mul(fp_sub(p2.y, p1.y), mont_inv(fp_sub(p2.x, p1.x)));
    tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), p1.x), p2.x);
    tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(p1.x, x3)), p1.y);
    return {x3, y3, false};
}

__host__ __device__ ec_pt ec_mul_m(tb_u160 k, ec_pt base) {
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

typedef struct {
    tb_u160 rx_m;
    tb_u160 ry_m;
} TbDevTableEntry;

typedef struct {
    unsigned long long steps_done;
    unsigned long long cycle_escapes;
    uint32_t dp_count;
    uint32_t overflow;
} TbCounters;

__host__ __device__ __forceinline__ uint64_t u160_lo64(tb_u160 x) {
    return (uint64_t)x.v[0] | ((uint64_t)x.v[1] << 32);
}

__host__ __device__ __forceinline__ uint32_t branch_of_xm(tb_u160 x_m, uint32_t w) {
    uint64_t lo = (uint64_t)x_m.v[0] | ((uint64_t)x_m.v[1] << 32);
    uint64_t hi = (uint64_t)x_m.v[2] | ((uint64_t)x_m.v[3] << 32);
    uint64_t shifted = (lo >> w) | (hi << (64u - w));
    return (uint32_t)shifted & TB_TABLE_MASK;
}

__host__ __device__ __forceinline__ bool is_dp_xm(tb_u160 x_m, uint32_t w) {
    return (u160_lo64(x_m) & ((1ULL << w) - 1ULL)) == 0ULL;
}

__host__ __device__ __forceinline__ uint64_t snap_tag_xm(tb_u160 x_m, uint32_t j) {
    return (u160_lo64(x_m) << 8) | (uint64_t)(j & TB_TABLE_MASK);
}

__device__ bool step_one_dev(const TbDevTableEntry *tbl, uint32_t w,
                             tb_u160 &x_m, tb_u160 &y_m, uint32_t &j_io) {
    uint32_t j = j_io;
    tb_u160 rx_m = tbl[j].rx_m;
    tb_u160 ry_m = tbl[j].ry_m;
    if (u160_eq(rx_m, x_m)) return false;
    tb_u160 lam = mont_mul(fp_sub(ry_m, y_m), mont_inv(fp_sub(rx_m, x_m)));
    tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), x_m), rx_m);
    tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(x_m, x3)), y_m);
    bool negated = (y3.v[0] & 1u) != 0u;
    if (negated) y3 = fp_neg(y3);
    uint32_t jn = branch_of_xm(x3, w);
    if (negated && jn == j) {
        if (u160_lt(x3, x_m)) { x_m = x3; y_m = y3; }
        j_io = (j + 1u) & TB_TABLE_MASK;
    } else {
        x_m = x3; y_m = y3; j_io = jn;
    }
    return true;
}

__device__ bool escape_cycle_dev(const TbDevTableEntry *tbl, uint32_t w, uint32_t cycle_len,
                                 tb_u160 &x_m, tb_u160 &y_m, uint32_t &j_io, uint64_t &snap_io) {
    tb_u160 best_x = x_m, best_y = y_m;
    tb_u160 cx = x_m, cy = y_m;
    uint32_t cj = j_io;
    for (uint32_t k = 0; k < cycle_len; k++) {
        if (!step_one_dev(tbl, w, cx, cy, cj)) return false;
        if (u160_lt(cx, best_x)) { best_x = cx; best_y = cy; }
    }
    ec_pt bp = {best_x, best_y, false};
    ec_pt dbl = ec_add_m(bp, bp);
    if (dbl.inf) return false;
    if (dbl.y.v[0] & 1u) dbl.y = fp_neg(dbl.y);
    uint32_t ej = branch_of_xm(dbl.x, w);
    x_m = dbl.x;
    y_m = dbl.y;
    j_io = ej;
    snap_io = snap_tag_xm(dbl.x, ej);
    return true;
}

__global__ void tb_init_slots_kernel(
    const uint32_t * __restrict__ slot_indices,
    const uint64_t * __restrict__ seeds,
    const tb_u160  * __restrict__ init_a,
    const tb_u160  * __restrict__ init_b,
    uint32_t count,
    uint32_t w,
    tb_u160 qx_m,
    tb_u160 qy_m,
    tb_u160  * __restrict__ d_x,
    tb_u160  * __restrict__ d_y,
    uint64_t * __restrict__ d_seed,
    uint64_t * __restrict__ d_steps,
    uint64_t * __restrict__ d_snap,
    uint8_t  * __restrict__ d_branch,
    uint8_t  * __restrict__ d_active
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    uint32_t idx = slot_indices[tid];
    ec_pt pm = {to_mont(c_px()), to_mont(c_py()), false};
    ec_pt qm = {qx_m, qy_m, false};
    ec_pt pt = ec_add_m(ec_mul_m(init_a[tid], pm), ec_mul_m(init_b[tid], qm));
    if (pt.inf) {
        tb_u160 zero = {{0u, 0u, 0u, 0u, 0u}};
        d_x[idx] = zero;
        d_y[idx] = zero;
        d_active[idx] = 0u;
        d_seed[idx] = seeds[tid];
        d_steps[idx] = 0ULL;
        d_snap[idx] = 0ULL;
        d_branch[idx] = 0u;
        return;
    }
    if (pt.y.v[0] & 1u) pt.y = fp_neg(pt.y);
    uint32_t br = branch_of_xm(pt.x, w);
    d_x[idx] = pt.x;
    d_y[idx] = pt.y;
    d_seed[idx] = seeds[tid];
    d_steps[idx] = 0ULL;
    d_snap[idx] = snap_tag_xm(pt.x, br);
    d_branch[idx] = (uint8_t)br;
    d_active[idx] = 1u;
}

__global__ void tb_walk_kernel(
    uint32_t nthreads,
    uint32_t w,
    uint32_t num_steps,
    uint32_t max_dps,
    const TbDevTableEntry * __restrict__ g_tbl,
    tb_u160  * __restrict__ d_x,
    tb_u160  * __restrict__ d_y,
    const uint64_t * __restrict__ d_seed,
    uint64_t * __restrict__ d_steps,
    uint64_t * __restrict__ d_snap,
    uint8_t  * __restrict__ d_branch,
    uint8_t  * __restrict__ d_active,
    TrackBDpRecord * __restrict__ d_dps,
    uint32_t * __restrict__ d_dp_slots,
    TbCounters * __restrict__ d_counters
) {
    __shared__ TbDevTableEntry sh_tbl[TB_TABLE_LEN];
    for (uint32_t k = threadIdx.x; k < TB_TABLE_LEN; k += blockDim.x) {
        sh_tbl[k] = g_tbl[k];
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads) return;

    const tb_u160 r1 = c_r1();
    tb_u160 pref[TB_BATCH];
    unsigned long long local_steps = 0ULL;
    unsigned long long local_escapes = 0ULL;

    for (uint32_t s = 0; s < num_steps; s++) {
        tb_u160 acc = r1;
        bool any = false;
        for (uint32_t b = 0; b < TB_BATCH; b++) {
            uint32_t idx = b * nthreads + tid;
            if (d_active[idx]) {
                any = true;
                tb_u160 x1 = d_x[idx];
                tb_u160 rx = sh_tbl[d_branch[idx]].rx_m;
                if (!u160_eq(rx, x1)) {
                    acc = mont_mul(acc, fp_sub(rx, x1));
                }
            }
            pref[b] = acc;
        }
        if (!any) break;

        tb_u160 inv = mont_inv(acc);

        for (int b = (int)TB_BATCH - 1; b >= 0; b--) {
            uint32_t idx = (uint32_t)b * nthreads + tid;
            if (!d_active[idx]) continue;

            uint32_t j = d_branch[idx];
            tb_u160 x1 = d_x[idx];
            tb_u160 y1 = d_y[idx];
            tb_u160 rx = sh_tbl[j].rx_m;
            tb_u160 ry = sh_tbl[j].ry_m;
            bool is_degen = u160_eq(rx, x1);

            tb_u160 di = (b > 0) ? mont_mul(inv, pref[b - 1]) : inv;
            if (!is_degen && b > 0) {
                inv = mont_mul(inv, fp_sub(rx, x1));
            }
            if (is_degen) {
                d_active[idx] = 0u;
                continue;
            }

            tb_u160 lam = mont_mul(fp_sub(ry, y1), di);
            tb_u160 x3 = fp_sub(fp_sub(mont_mul(lam, lam), x1), rx);
            tb_u160 y3 = fp_sub(mont_mul(lam, fp_sub(x1, x3)), y1);
            bool negated = (y3.v[0] & 1u) != 0u;
            if (negated) y3 = fp_neg(y3);

            uint32_t jn = branch_of_xm(x3, w);
            if (negated && jn == j) {
                if (!u160_lt(x3, x1)) { x3 = x1; y3 = y1; }
                jn = (j + 1u) & TB_TABLE_MASK;
            }

            uint64_t step = d_steps[idx] + 1ULL;
            d_steps[idx] = step;
            local_steps++;

            bool dp_now = is_dp_xm(x3, w);
            uint32_t m = (uint32_t)(step & TB_SNAP_MASK);
            uint64_t stag = snap_tag_xm(x3, jn);
            uint64_t sn = d_snap[idx];
            if (m == 0u) {
                sn = stag;
                d_snap[idx] = sn;
            } else if (m <= TB_SNAP_WINDOW && stag == sn && !dp_now) {
                if (!escape_cycle_dev(sh_tbl, w, m, x3, y3, jn, sn)) {
                    d_active[idx] = 0u;
                    continue;
                }
                d_snap[idx] = sn;
                local_escapes++;
                dp_now = is_dp_xm(x3, w);
            }

            d_x[idx] = x3;
            d_y[idx] = y3;
            d_branch[idx] = (uint8_t)jn;

            if (dp_now) {
                d_active[idx] = 0u;
                uint32_t slot = atomicAdd(&d_counters->dp_count, 1u);
                if (slot < max_dps) {
                    d_dps[slot].seed_t = d_seed[idx];
                    d_dps[slot].steps = step;
                    d_dps[slot].x = from_mont(x3);
                    d_dps[slot].y = from_mont(y3);
                    d_dp_slots[slot] = idx;
                } else {
                    atomicExch(&d_counters->overflow, 1u);
                }
            }
        }
    }

    if (local_steps) atomicAdd(&d_counters->steps_done, local_steps);
    if (local_escapes) atomicAdd(&d_counters->cycle_escapes, local_escapes);
}

typedef struct {
    int device_id;
    uint32_t w;
    uint32_t nthreads;
    uint32_t total_walks;
    tb_u160 qx_m;
    tb_u160 qy_m;
    cudaStream_t stream;
    TbDevTableEntry *d_table;
    tb_u160  *d_x;
    tb_u160  *d_y;
    uint64_t *d_seed;
    uint64_t *d_steps;
    uint64_t *d_snap;
    uint8_t  *d_branch;
    uint8_t  *d_active;
    TrackBDpRecord *d_dps;
    uint32_t *d_dp_slots;
    uint32_t dps_cap;
    TbCounters *d_counters;
    uint32_t *d_init_idx;
    uint64_t *d_init_seed;
    tb_u160  *d_init_a;
    tb_u160  *d_init_b;
    uint32_t init_cap;
    uint8_t  *h_slot_seen;
} TrackBGpuCtx;

struct TbDeviceGuard {
    int prev_dev;
    bool restore;
    bool ok;
    explicit TbDeviceGuard(int target_dev) : prev_dev(-1), restore(false), ok(false) {
        if (cudaGetDevice(&prev_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            prev_dev = -1;
        }
        if (prev_dev == target_dev) {
            ok = true;
            return;
        }
        if (cudaSetDevice(target_dev) == cudaSuccess) {
            ok = true;
            restore = (prev_dev >= 0);
        } else {
            (void)cudaGetLastError();
        }
    }
    ~TbDeviceGuard() {
        if (restore) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

static uint64_t host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

extern "C" {

uint32_t trackb_gpu_abi_version(void) {
    return ECCP131_TRACKB_ABI_VERSION;
}

void trackb_gpu_destroy(void *vctx) {
    TrackBGpuCtx *ctx = (TrackBGpuCtx *)vctx;
    if (!ctx) return;
    {
        TbDeviceGuard dev_guard(ctx->device_id);
        if (dev_guard.ok) {
            if (ctx->stream) {
                (void)cudaStreamSynchronize(ctx->stream);
                (void)cudaStreamDestroy(ctx->stream);
            }
            cudaFree(ctx->d_table);
            cudaFree(ctx->d_x);
            cudaFree(ctx->d_y);
            cudaFree(ctx->d_seed);
            cudaFree(ctx->d_steps);
            cudaFree(ctx->d_snap);
            cudaFree(ctx->d_branch);
            cudaFree(ctx->d_active);
            cudaFree(ctx->d_dps);
            cudaFree(ctx->d_dp_slots);
            cudaFree(ctx->d_counters);
            cudaFree(ctx->d_init_idx);
            cudaFree(ctx->d_init_seed);
            cudaFree(ctx->d_init_a);
            cudaFree(ctx->d_init_b);
        }
    }
    free(ctx->h_slot_seen);
    free(ctx);
}

void *trackb_gpu_create(
    const tb_u160 *q_x,
    const tb_u160 *q_y,
    uint32_t w,
    int device_id,
    TrackBInfo *out_info
) {
    if (!q_x || !q_y || !out_info || w < 1u || w > 63u) return NULL;
    if (!u160_lt(*q_x, c_p()) || !u160_lt(*q_y, c_p())) return NULL;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        return NULL;
    }
    int dev = (device_id < 0) ? 0 : device_id;
    if (dev < 0 || dev >= count) return NULL;
    TbDeviceGuard dev_guard(dev);
    if (!dev_guard.ok) return NULL;

    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.multiProcessorCount <= 0) {
        (void)cudaGetLastError();
        return NULL;
    }

    TrackBGpuCtx *ctx = (TrackBGpuCtx *)calloc(1, sizeof(TrackBGpuCtx));
    if (!ctx) return NULL;
    ctx->device_id = dev;
    ctx->w = w;
    ctx->nthreads = (uint32_t)prop.multiProcessorCount * TB_BLOCK_SIZE;
    ctx->total_walks = ctx->nthreads * TB_BATCH;
    ctx->qx_m = to_mont(*q_x);
    ctx->qy_m = to_mont(*q_y);
    ctx->dps_cap = 65536u;
    ctx->init_cap = 65536u;
    ctx->h_slot_seen = (uint8_t *)calloc(ctx->total_walks, sizeof(uint8_t));
    if (!ctx->h_slot_seen) {
        trackb_gpu_destroy(ctx);
        return NULL;
    }

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess ||
        cudaMalloc(&ctx->d_table, TB_TABLE_LEN * sizeof(TbDevTableEntry)) != cudaSuccess ||
        cudaMalloc(&ctx->d_x, ctx->total_walks * sizeof(tb_u160)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y, ctx->total_walks * sizeof(tb_u160)) != cudaSuccess ||
        cudaMalloc(&ctx->d_seed, ctx->total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_steps, ctx->total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_snap, ctx->total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_branch, ctx->total_walks * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_active, ctx->total_walks * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_dps, ctx->dps_cap * sizeof(TrackBDpRecord)) != cudaSuccess ||
        cudaMalloc(&ctx->d_dp_slots, ctx->dps_cap * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_counters, sizeof(TbCounters)) != cudaSuccess ||
        cudaMalloc(&ctx->d_init_idx, ctx->init_cap * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_init_seed, ctx->init_cap * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_init_a, ctx->init_cap * sizeof(tb_u160)) != cudaSuccess ||
        cudaMalloc(&ctx->d_init_b, ctx->init_cap * sizeof(tb_u160)) != cudaSuccess) {
        (void)cudaGetLastError();
        trackb_gpu_destroy(ctx);
        return NULL;
    }

    /* Build deterministic walk table on host (matches cpu_ref.c bit-for-bit). */
    TbDevTableEntry h_tbl[TB_TABLE_LEN];
    ec_pt pm = {to_mont(c_px()), to_mont(c_py()), false};
    ec_pt qm = {ctx->qx_m, ctx->qy_m, false};
    uint64_t rng = 0xecc13157a47e2026ULL;
    for (uint32_t j = 0; j < TB_TABLE_LEN; j++) {
        for (;;) {
            uint64_t c0 = host_splitmix64(&rng), c1 = host_splitmix64(&rng);
            uint64_t d0 = host_splitmix64(&rng), d1 = host_splitmix64(&rng);
            tb_u160 cj = {{(uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32), 0u}};
            tb_u160 dj = {{(uint32_t)d0, (uint32_t)(d0 >> 32), (uint32_t)d1, (uint32_t)(d1 >> 32), 0u}};
            if (u160_is_zero(cj)) cj.v[0] = 1u;
            if (u160_is_zero(dj)) dj.v[0] = 1u;
            ec_pt pt = ec_add_m(ec_mul_m(cj, pm), ec_mul_m(dj, qm));
            if (!pt.inf) {
                h_tbl[j].rx_m = pt.x;
                h_tbl[j].ry_m = pt.y;
                break;
            }
        }
    }

    if (cudaMemcpyAsync(ctx->d_table, h_tbl, sizeof(h_tbl), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemsetAsync(ctx->d_active, 0, ctx->total_walks * sizeof(uint8_t), ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        trackb_gpu_destroy(ctx);
        return NULL;
    }

    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = ECCP131_TRACKB_ABI_VERSION;
    out_info->w = w;
    out_info->table_len = TB_TABLE_LEN;
    out_info->snap_mask = TB_SNAP_MASK;
    out_info->negation_map = 1u;
    out_info->total_walks = ctx->total_walks;
    strncpy(out_info->arch_tag, "baseline-5x32-r160", sizeof(out_info->arch_tag) - 1u);
    return ctx;
}

int trackb_gpu_init_slots(
    void *vctx,
    const uint32_t *slot_indices,
    const uint64_t *seeds,
    const tb_u160 *init_a,
    const tb_u160 *init_b,
    uint32_t count
) {
    if (!vctx) return -1;
    if (count == 0u) return 0;
    if (!slot_indices || !seeds || !init_a || !init_b) return -1;
    TrackBGpuCtx *ctx = (TrackBGpuCtx *)vctx;
    const tb_u160 n_ord = c_n();
    for (uint32_t i = 0; i < count; i++) {
        if (slot_indices[i] >= ctx->total_walks ||
            !u160_lt(init_a[i], n_ord) ||
            !u160_lt(init_b[i], n_ord)) {
            return -1;
        }
    }
    bool has_dup = false;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t sidx = slot_indices[i];
        if (ctx->h_slot_seen[sidx]) {
            has_dup = true;
            break;
        }
        ctx->h_slot_seen[sidx] = 1u;
    }
    for (uint32_t i = 0; i < count; i++) {
        ctx->h_slot_seen[slot_indices[i]] = 0u;
    }
    if (has_dup) return -1;

    TbDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) return -1;

    uint32_t off = 0;
    while (off < count) {
        uint32_t chunk = count - off;
        if (chunk > ctx->init_cap) chunk = ctx->init_cap;
        if (cudaMemcpyAsync(ctx->d_init_idx, slot_indices + off, chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_init_seed, seeds + off, chunk * sizeof(uint64_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_init_a, init_a + off, chunk * sizeof(tb_u160), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_init_b, init_b + off, chunk * sizeof(tb_u160), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
        uint32_t grid = (chunk + 255u) / 256u;
        (void)cudaGetLastError();
        tb_init_slots_kernel<<<grid, 256u, 0, ctx->stream>>>(
            ctx->d_init_idx, ctx->d_init_seed, ctx->d_init_a, ctx->d_init_b,
            chunk, ctx->w, ctx->qx_m, ctx->qy_m,
            ctx->d_x, ctx->d_y, ctx->d_seed, ctx->d_steps, ctx->d_snap, ctx->d_branch, ctx->d_active
        );
        if (cudaGetLastError() != cudaSuccess) return -1;
        off += chunk;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return 0;
}

int trackb_gpu_step(
    void *vctx,
    uint32_t num_steps,
    TrackBDpRecord *out_dps,
    uint32_t *out_dp_slot_indices,
    uint32_t max_dps,
    uint32_t *out_num_dps,
    uint64_t *out_steps_done,
    uint64_t *out_cycle_escapes
) {
    if (!vctx || !out_num_dps || !out_steps_done || !out_cycle_escapes) return -1;
    *out_num_dps = 0u;
    *out_steps_done = 0ULL;
    *out_cycle_escapes = 0ULL;
    if (max_dps > 0u && (!out_dps || !out_dp_slot_indices)) return -1;
    if (num_steps == 0u) return 0;

    TrackBGpuCtx *ctx = (TrackBGpuCtx *)vctx;
    TbDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) return -1;

    uint32_t eff_cap = (max_dps < ctx->dps_cap) ? max_dps : ctx->dps_cap;
    if (cudaMemsetAsync(ctx->d_counters, 0, sizeof(TbCounters), ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    uint32_t grid = (ctx->nthreads + TB_BLOCK_SIZE - 1u) / TB_BLOCK_SIZE;
    (void)cudaGetLastError();
    tb_walk_kernel<<<grid, TB_BLOCK_SIZE, 0, ctx->stream>>>(
        ctx->nthreads, ctx->w, num_steps, eff_cap,
        ctx->d_table, ctx->d_x, ctx->d_y, ctx->d_seed, ctx->d_steps,
        ctx->d_snap, ctx->d_branch, ctx->d_active,
        ctx->d_dps, ctx->d_dp_slots, ctx->d_counters
    );
    if (cudaGetLastError() != cudaSuccess) return -1;

    TbCounters hc = {};
    if (cudaMemcpyAsync(&hc, ctx->d_counters, sizeof(TbCounters), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    *out_steps_done = (uint64_t)hc.steps_done;
    *out_cycle_escapes = (uint64_t)hc.cycle_escapes;
    if (hc.overflow != 0u || hc.dp_count > eff_cap) return -2;

    if (hc.dp_count > 0u) {
        if (cudaMemcpyAsync(out_dps, ctx->d_dps, hc.dp_count * sizeof(TrackBDpRecord), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
            cudaMemcpyAsync(out_dp_slot_indices, ctx->d_dp_slots, hc.dp_count * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    *out_num_dps = hc.dp_count;
    return 0;
}

int trackb_gpu_get_slot_point(
    void *vctx,
    uint32_t slot_idx,
    uint64_t *out_seed,
    uint64_t *out_steps,
    int *out_active,
    tb_u160 *out_x,
    tb_u160 *out_y
) {
    if (!vctx || !out_seed || !out_steps || !out_active || !out_x || !out_y) return -1;
    TrackBGpuCtx *ctx = (TrackBGpuCtx *)vctx;
    if (slot_idx >= ctx->total_walks) return -1;
    TbDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) return -1;

    tb_u160 xm, ym;
    uint64_t seed = 0, steps = 0;
    uint8_t act = 0;
    if (cudaMemcpyAsync(&xm, ctx->d_x + slot_idx, sizeof(tb_u160), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(&ym, ctx->d_y + slot_idx, sizeof(tb_u160), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(&seed, ctx->d_seed + slot_idx, sizeof(uint64_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(&steps, ctx->d_steps + slot_idx, sizeof(uint64_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(&act, ctx->d_active + slot_idx, sizeof(uint8_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    *out_seed = seed;
    *out_steps = steps;
    *out_active = (int)act;
    *out_x = from_mont(xm);
    *out_y = from_mont(ym);
    return 0;
}

} /* extern "C" */
