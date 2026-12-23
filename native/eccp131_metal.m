/*
 * Apple Silicon Metal GPU host bridge & C ABI for Certicom ECCp-131 solver.
 *
 * Compiled on macOS with standard Command Line Tools (no full Xcode install required):
 *   cc -O3 -fobjc-arc -Wall -Wextra -fPIC -shared \
 *      -framework Metal -framework Foundation \
 *      native/eccp131_metal.m -o native/libeccp131_metal.dylib
 *
 * Runtime shader compilation loads sibling native/eccp131_metal.metal via dladdr()
 * and compiles specialized MTLComputePipelineState objects using function constants
 * (FC_W, FC_B) on the target Apple Silicon / Metal GPU.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>

#include <dlfcn.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ECCP131_METAL_ABI_VERSION 1u
#define TABLE_LEN 256u

static const uint32_t MASK28          = 0x0fffffffu;
static const uint64_t SNAP_MASK       = 1023ULL;
static const uint32_t SNAP_WINDOW     = 16u;
static const size_t   INIT_CHUNK_MAX  = 65536u;
static const uint32_t CATCHUP_TGS     = 64u;
static const uint32_t CATCHUP_TG_SIZE = 128u;
static const uint64_t DEFAULT_STEPS_PER_CB_BUDGET = 268435456ULL; /* ~256M walk-steps/CB (~145ms on M6, UI-safe) */

/* Certicom ECCp-131 prime p in 5x28-bit little-endian limbs (R = 2^140) */
static const uint32_t P0 = 0x0b3abc0bu;
static const uint32_t P1 = 0x04c43186u;
static const uint32_t P2 = 0x069e3319u;
static const uint32_t P3 = 0x043f2934u;
static const uint32_t P4 = 0x00048e1du;

static const uint32_t N0INV28 = 0x085b105du;

static const uint32_t A_M0 = 0x099c805fu;
static const uint32_t A_M1 = 0x0e2a2234u;
static const uint32_t A_M2 = 0x01010b35u;
static const uint32_t A_M3 = 0x0a92e521u;
static const uint32_t A_M4 = 0x00026dc2u;

static const uint32_t B_M0 = 0x040d5d13u;
static const uint32_t B_M1 = 0x09ba4a39u;
static const uint32_t B_M2 = 0x0954e793u;
static const uint32_t B_M3 = 0x0359389fu;
static const uint32_t B_M4 = 0x0000fdc7u;

typedef struct {
    uint32_t v[5];
} u140m;

typedef struct {
    u140m rx_m;
    u140m ry_m;
} TableEntry131;

typedef struct {
    simd_uint4 rxp_lo[TABLE_LEN];
    simd_uint4 ryp_lo[TABLE_LEN];
    simd_uint2 rxy_hi[TABLE_LEN];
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
    u140m x;
    u140m y;
} EccP131Event;

typedef struct {
    uint32_t ev_count;
    uint32_t cycle_count;
    uint32_t escaped_count;
    uint32_t overflow;
} MetalRunCounters;

typedef struct {
    uint32_t walk_idx;
    uint32_t cycle_len;
} CycleItem131;

typedef struct {
    uint32_t idx;
    uint32_t _pad;
    uint64_t t;
    uint64_t a_lo;
    uint64_t a_hi;
    uint64_t b_lo;
    uint64_t b_hi;
} SlotInitReq131;

typedef struct {
    uint32_t sh_pref_slots;
    uint32_t save_snap_on_exit;
    uint32_t target_phase;
    uint32_t _pad;
} MetalWalkAux;

typedef struct {
    uint32_t count;
    uint32_t w;
    u140m px_m;
    u140m py_m;
    u140m qx_m;
    u140m qy_m;
    u140m pqx_m;
    u140m pqy_m;
} MetalInitParams;

_Static_assert(sizeof(u140m) == 20, "u140m size mismatch");
_Static_assert(sizeof(TableEntry131) == 40, "TableEntry131 size mismatch");
_Static_assert(sizeof(DeviceTable131) == 10240, "DeviceTable131 size mismatch");
_Static_assert(sizeof(EccP131Params) == 40, "EccP131Params size mismatch");
_Static_assert(sizeof(EccP131Event) == 72, "EccP131Event size mismatch");
_Static_assert(sizeof(MetalRunCounters) == 16, "MetalRunCounters size mismatch");
_Static_assert(sizeof(CycleItem131) == 8, "CycleItem131 size mismatch");
_Static_assert(sizeof(SlotInitReq131) == 48, "SlotInitReq131 size mismatch");
_Static_assert(sizeof(MetalWalkAux) == 16, "MetalWalkAux size mismatch");
_Static_assert(sizeof(MetalInitParams) == 128, "MetalInitParams size mismatch");

/* ==========================================================================
 * HOST FIELD & CURVE VALIDATION HELPERS
 * ========================================================================== */

static int host_u140_lt_p(const u140m *a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    for (int i = 0; i < 5; i++) {
        if ((a->v[i] & ~MASK28) != 0u) return 0;
    }
    for (int i = 4; i >= 0; i--) {
        if (a->v[i] != P[i]) return a->v[i] < P[i] ? 1 : 0;
    }
    return 0;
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

/* Excess-borrow +2p bias for ry_m so hot-loop sub_red_28(ryp_ex, y1) is 100% borrow-free. */
static void host_prebias_ry_ex(const u140m *ry_m, simd_uint4 *out_lo, uint32_t *out_hi) {
    u140m r1 = host_add_p(ry_m);
    u140m r2 = host_add_p(&r1);
    *out_lo = simd_make_uint4(
        r2.v[0] + (1u << 28),
        r2.v[1] - 1u + (1u << 28),
        r2.v[2] - 1u + (1u << 28),
        r2.v[3] - 1u + (1u << 28)
    );
    *out_hi = r2.v[4] - 1u;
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
    u140m r = {{d[0], d[1], d[2], d[3], d[4]}};
    return r;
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

static int host_u140_on_curve(const u140m *x_m, const u140m *y_m) {
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    const u140m b_m = {{B_M0, B_M1, B_M2, B_M3, B_M4}};
    u140m y2 = host_mont_mul28(*y_m, *y_m);
    u140m x2 = host_mont_mul28(*x_m, *x_m);
    u140m rhs = host_add_mod_p_28(host_mont_mul28(host_add_mod_p_28(x2, a_m), *x_m), b_m);
    for (int i = 0; i < 5; i++) {
        if (y2.v[i] != rhs.v[i]) return 0;
    }
    return 1;
}

/* ==========================================================================
 * METAL DEVICE ENUMERATION & SHADER LOADING
 * ========================================================================== */

static NSArray<id<MTLDevice>> *eccp131_metal_sorted_devices(void) {
    NSArray<id<MTLDevice>> *raw = MTLCopyAllDevices();
    if (!raw || raw.count == 0) {
        id<MTLDevice> def = MTLCreateSystemDefaultDevice();
        raw = def ? @[def] : @[];
    }
    NSMutableArray<id<MTLDevice>> *supported = [NSMutableArray arrayWithCapacity:raw.count];
    for (id<MTLDevice> d in raw) {
        /* Require Apple7+ (M1..M6) or Mac2 (macOS Metal 2.3+/3.0 with 64-bit ints & simd_all) */
        BOOL ok = [d supportsFamily:MTLGPUFamilyApple7];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (!ok) ok = [d supportsFamily:MTLGPUFamilyMac2];
#pragma clang diagnostic pop
        if (ok) {
            [supported addObject:d];
        }
    }
    [supported sortUsingComparator:^NSComparisonResult(id<MTLDevice> a, id<MTLDevice> b) {
        if (a.isLowPower != b.isLowPower) {
            return a.isLowPower ? NSOrderedDescending : NSOrderedAscending;
        }
        if (a.registryID < b.registryID) return NSOrderedAscending;
        if (a.registryID > b.registryID) return NSOrderedDescending;
        return NSOrderedSame;
    }];
    return supported;
}

static NSString *eccp131_metal_shader_source(NSError **outError) {
    Dl_info info;
    if (dladdr((const void *)&eccp131_metal_shader_source, &info) == 0 || !info.dli_fname) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"eccp131_metal" code:1
                                        userInfo:@{NSLocalizedDescriptionKey: @"dladdr failed to locate libeccp131_metal.dylib"}];
        }
        return nil;
    }
    NSString *dylibPath = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:info.dli_fname
                                    length:strlen(info.dli_fname)];
    if (!dylibPath) {
        if (outError) {
            *outError = [NSError errorWithDomain:@"eccp131_metal" code:2
                                        userInfo:@{NSLocalizedDescriptionKey: @"failed to decode libeccp131_metal.dylib path"}];
        }
        return nil;
    }
    NSString *metalPath = [[dylibPath stringByDeletingLastPathComponent]
        stringByAppendingPathComponent:@"eccp131_metal.metal"];
    return [NSString stringWithContentsOfFile:metalPath encoding:NSUTF8StringEncoding error:outError];
}

static uint32_t parse_env_u32(const char *name, uint32_t def_val, uint32_t min_val, uint32_t max_val) {
    const char *s = getenv(name);
    if (!s || !*s) return def_val;
    char *endp = NULL;
    unsigned long v = strtoul(s, &endp, 10);
    if (endp == s || *endp != '\0') return def_val;
    if (v < (unsigned long)min_val || v > (unsigned long)max_val) return def_val;
    return (uint32_t)v;
}

static uint64_t parse_env_u64(const char *name, uint64_t def_val, uint64_t min_val, uint64_t max_val) {
    const char *s = getenv(name);
    if (!s || !*s) return def_val;
    char *endp = NULL;
    unsigned long long v = strtoull(s, &endp, 10);
    if (endp == s || *endp != '\0') return def_val;
    if (v < (unsigned long long)min_val || v > (unsigned long long)max_val) return def_val;
    return (uint64_t)v;
}

/* ==========================================================================
 * OBJECTIVE-C CONTEXT OBJECT (ARC-MANAGED METAL RESOURCES)
 * ========================================================================== */

@interface EccP131MetalContextObj : NSObject {
@public
    int device_id;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_walk_fast;
    id<MTLComputePipelineState> pso_walk_snap;
    id<MTLComputePipelineState> pso_escape;
    id<MTLComputePipelineState> pso_catchup;
    id<MTLComputePipelineState> pso_init;

    id<MTLBuffer> buf_table;
    id<MTLBuffer> buf_x_lo;
    id<MTLBuffer> buf_y_lo;
    id<MTLBuffer> buf_xy4;
    id<MTLBuffer> buf_t;
    id<MTLBuffer> buf_steps;
    id<MTLBuffer> buf_snap;
    id<MTLBuffer> buf_pref_lo;
    id<MTLBuffer> buf_pref_hi;
    id<MTLBuffer> buf_events;
    id<MTLBuffer> buf_cycles;
    id<MTLBuffer> buf_counters;
    id<MTLBuffer> buf_tg_steps;
    id<MTLBuffer> buf_init_reqs;

    EccP131Params params;
    size_t total_walks;
    uint32_t tg_size;
    uint32_t walk_grid_tgs;
    uint32_t tg_steps_len;
    uint32_t sh_pref_slots;
    size_t shmem_bytes;
    size_t init_chunk_cap;
    uint32_t max_steps_per_cb;

    uint8_t *slot_active;
    uint8_t *dup_scratch;
    size_t active_count;
    int slot_active_valid;
    int slots_aligned;
    int has_active_slots;
    uint32_t aligned_phase;
    uint64_t total_cycle_escapes;
    int poisoned;
    char device_name[128];
}
@end

@implementation EccP131MetalContextObj
- (void)dealloc {
    free(slot_active);
    free(dup_scratch);
    slot_active = NULL;
    dup_scratch = NULL;
}
@end

static uint32_t eccp131_metal_compute_rec_threads(id<MTLDevice> dev) {
    uint32_t def_thr = 32768u;
    if (dev) {
        /* Scale default walker thread count with device memory/tier:
         * - Base M1/M2/M3/M4/M5/M6 (8-10 GPU cores): 32,768 threads (512 TGs @ tg=64, 1.78 B/s on M6)
         * - Pro (14-20 GPU cores): 49,152 threads
         * - Max (30-40 GPU cores): 65,536 threads
         * - Ultra (60-80 GPU cores): 131,072 threads
         * (Tuned empirically on Apple M6; override via --num-threads or ECCP131_METAL_THREADS.) */
        uint64_t ws_gb = dev.recommendedMaxWorkingSetSize / (1024ULL * 1024ULL * 1024ULL);
        NSString *name = dev.name ? dev.name.lowercaseString : @"";
        if ([name containsString:@"ultra"]) {
            def_thr = 131072u;
        } else if ([name containsString:@"max"]) {
            def_thr = 65536u;
        } else if ([name containsString:@"pro"]) {
            def_thr = 49152u;
        } else if (ws_gb >= 64ULL) {
            def_thr = 65536u;
        } else if (ws_gb >= 32ULL) {
            def_thr = 49152u;
        }
    }
    return parse_env_u32("ECCP131_METAL_THREADS", def_thr, 32u, 1048576u);
}

static uint32_t eccp131_metal_compute_rec_batch(id<MTLDevice> dev) {
    (void)dev;
    /* Empirically optimal on Apple Silicon (M6): B=32 amortizes Pornin XGCD across 32 walks
     * while staying within the 64-bit register active-mask uniform SIMD fast path. */
    return parse_env_u32("ECCP131_METAL_BATCH", 32u, 1u, 64u);
}

/* ==========================================================================
 * C ABI EXPORTS
 * ========================================================================== */

uint32_t eccp131_metal_abi_version(void) {
    return ECCP131_METAL_ABI_VERSION;
}

uint64_t eccp131_metal_walk_config(void) {
    return ((uint64_t)TABLE_LEN << 32) | ((uint64_t)SNAP_MASK << 8) | (uint64_t)SNAP_WINDOW;
}

uint32_t eccp131_metal_params_size(void) {
    return (uint32_t)sizeof(EccP131Params);
}

int eccp131_metal_device_count(void) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devs = eccp131_metal_sorted_devices();
        return (int)devs.count;
    }
}

int eccp131_metal_has_device(void) {
    return eccp131_metal_device_count() > 0 ? 1 : 0;
}

uint32_t eccp131_metal_recommended_threads_for_device(int device_id) {
    @autoreleasepool {
        if (device_id < -1) return 0u;
        NSArray<id<MTLDevice>> *devs = eccp131_metal_sorted_devices();
        if (devs.count == 0) return (device_id <= 0) ? eccp131_metal_compute_rec_threads(nil) : 0u;
        int dev = (device_id < 0) ? 0 : device_id;
        if (dev < 0 || (NSUInteger)dev >= devs.count) return 0u;
        return eccp131_metal_compute_rec_threads(devs[(NSUInteger)dev]);
    }
}

uint32_t eccp131_metal_recommended_threads(void) {
    return eccp131_metal_recommended_threads_for_device(-1);
}

uint32_t eccp131_metal_recommended_batch_for_device(int device_id) {
    @autoreleasepool {
        if (device_id < -1) return 0u;
        NSArray<id<MTLDevice>> *devs = eccp131_metal_sorted_devices();
        if (devs.count == 0) return (device_id <= 0) ? eccp131_metal_compute_rec_batch(nil) : 0u;
        int dev = (device_id < 0) ? 0 : device_id;
        if (dev < 0 || (NSUInteger)dev >= devs.count) return 0u;
        return eccp131_metal_compute_rec_batch(devs[(NSUInteger)dev]);
    }
}

uint32_t eccp131_metal_recommended_batch(void) {
    return eccp131_metal_recommended_batch_for_device(-1);
}

void eccp131_metal_destroy(void *vctx) {
    @autoreleasepool {
        if (!vctx) return;
        (void)(__bridge_transfer EccP131MetalContextObj *)vctx;
    }
}

void *eccp131_metal_create_on_device(
    const EccP131Params *params,
    const TableEntry131 *table,
    int device_id
) {
    @autoreleasepool {
        if (!params || !table ||
            params->w < 1u || params->w > 63u ||
            params->dp_mask != ((1ULL << params->w) - 1ULL) ||
            params->max_len == 0ULL ||
            params->num_threads == 0u || params->batch_per_thread == 0u ||
            params->batch_per_thread > (uint32_t)INT32_MAX ||
            params->max_events == 0u) {
            fprintf(stderr, "[eccp131_metal] invalid create parameters\n");
            return NULL;
        }
        for (uint32_t i = 0; i < TABLE_LEN; i++) {
            if (!host_u140_lt_p(&table[i].rx_m) || !host_u140_lt_p(&table[i].ry_m)) {
                fprintf(stderr, "[eccp131_metal] noncanonical walk table entry\n");
                return NULL;
            }
        }

        uint64_t total_walks_u64 = (uint64_t)params->num_threads * (uint64_t)params->batch_per_thread;
        if (total_walks_u64 == 0 ||
            total_walks_u64 > (uint64_t)INT32_MAX ||
            total_walks_u64 > SIZE_MAX / sizeof(simd_uint4) ||
            total_walks_u64 > SIZE_MAX / sizeof(CycleItem131) ||
            (uint64_t)params->max_events > SIZE_MAX / sizeof(EccP131Event)) {
            fprintf(stderr, "[eccp131_metal] allocation size overflow\n");
            return NULL;
        }

        NSArray<id<MTLDevice>> *devs = eccp131_metal_sorted_devices();
        if (devs.count == 0) {
            fprintf(stderr, "[eccp131_metal] no supported Metal GPU device found\n");
            return NULL;
        }
        if (device_id < -1 || (device_id >= 0 && (NSUInteger)device_id >= devs.count)) {
            fprintf(stderr, "[eccp131_metal] invalid Metal device_id=%d (count=%lu)\n",
                    device_id, (unsigned long)devs.count);
            return NULL;
        }
        int dev_idx = (device_id < 0) ? 0 : device_id;
        id<MTLDevice> dev = devs[(NSUInteger)dev_idx];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "[eccp131_metal] newCommandQueue failed\n");
            return NULL;
        }

        NSError *err = nil;
        NSString *src = eccp131_metal_shader_source(&err);
        if (!src) {
            fprintf(stderr, "[eccp131_metal] failed to load eccp131_metal.metal: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[eccp131_metal] shader compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown error");
            return NULL;
        }

        id<MTLFunction> fn_escape = [lib newFunctionWithName:@"eccp131_escape_cycles_metal_kernel"];
        id<MTLFunction> fn_catchup = [lib newFunctionWithName:@"eccp131_escape_cycles_catchup_metal_kernel"];
        id<MTLFunction> fn_init = [lib newFunctionWithName:@"eccp131_init_slots_metal_kernel"];
        if (!fn_escape || !fn_catchup || !fn_init) {
            fprintf(stderr, "[eccp131_metal] missing escape/catchup/init shader functions\n");
            return NULL;
        }
        id<MTLComputePipelineState> pso_escape = [dev newComputePipelineStateWithFunction:fn_escape error:&err];
        id<MTLComputePipelineState> pso_catchup = [dev newComputePipelineStateWithFunction:fn_catchup error:&err];
        id<MTLComputePipelineState> pso_init = [dev newComputePipelineStateWithFunction:fn_init error:&err];
        if (!pso_escape || !pso_catchup || !pso_init) {
            fprintf(stderr, "[eccp131_metal] helper pipeline creation failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return NULL;
        }

        /* Probe hardware SIMD width from helper pipeline before specializing walk kernels. */
        uint32_t probe_simd = (uint32_t)pso_init.threadExecutionWidth;
        if (probe_simd == 0u) probe_simd = 32u;

        uint32_t fc_w = params->w;
        uint32_t fc_b = params->batch_per_thread;
        bool fc_use_tg_tbl = parse_env_u32("ECCP131_METAL_TG_TBL", 0u, 0u, 1u) != 0u;
        uint32_t req_tg = parse_env_u32("ECCP131_METAL_TG_SIZE", 64u, 32u, 256u);
        uint32_t req_inv_levels = parse_env_u32("ECCP131_METAL_INV_LEVELS", 1u, 0u, 3u);
        /* Empirically optimal on Apple Silicon (M6): tg=64, L=1 (2-way cooperative inversion,
         * 1.28 KiB tree) + 8 threadgroup prefix slots (10.24 KiB, total 11.52 KiB) keeps full
         * shader-core occupancy while offloading 26% of global prefix traffic to on-chip SRAM. */
        uint32_t cap_sh_slots = parse_env_u32("ECCP131_METAL_MAX_SH_PREF", 8u, 0u, 64u);
        uint32_t need_pref = (params->batch_per_thread > 1u) ? (params->batch_per_thread - 1u) : 0u;
        size_t max_tg_mem = (size_t)dev.maxThreadgroupMemoryLength;

        id<MTLComputePipelineState> pso_fast = nil;
        id<MTLComputePipelineState> pso_snap = nil;
        uint32_t tg = 0u;
        uint32_t fc_inv_levels = req_inv_levels;
        uint32_t fc_sh_pref = 0u;
        size_t shmem_bytes = 0u;

        /* Specialize walk pipelines, clamping cooperative inversion levels / shared prefix slots
         * automatically if the compiled pipeline's maxTotalThreadsPerThreadgroup or available
         * threadgroup memory is tighter than requested. */
        for (int attempt = 0; attempt < 12; attempt++) {
            uint32_t cand_tg = req_tg;
            if (cand_tg < probe_simd) cand_tg = probe_simd;
            cand_tg = (cand_tg / probe_simd) * probe_simd;
            if (cand_tg == 0u) cand_tg = probe_simd;

            uint32_t cand_lvl = fc_inv_levels;
            while (cand_lvl > 0u) {
                uint32_t m_fac = 1u << cand_lvl;
                if (cand_tg >= probe_simd * m_fac && (cand_tg % (probe_simd * m_fac)) == 0u) {
                    break;
                }
                cand_lvl--;
            }

            size_t table_smem = fc_use_tg_tbl ? sizeof(DeviceTable131) : 0u;
            size_t inv_smem = (cand_lvl > 0u) ? ((size_t)cand_tg * 20u + 16u) : 0u;
            size_t slot_bytes = (size_t)cand_tg * 20u;
            uint32_t max_sh = (max_tg_mem > table_smem + inv_smem && slot_bytes > 0u)
                ? (uint32_t)((max_tg_mem - table_smem - inv_smem) / slot_bytes)
                : 0u;
            if (cap_sh_slots < max_sh) max_sh = cap_sh_slots;
            uint32_t cand_sh = (need_pref < max_sh) ? need_pref : max_sh;

            MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
            [fcv setConstantValue:&fc_w type:MTLDataTypeUInt atIndex:0];
            [fcv setConstantValue:&fc_b type:MTLDataTypeUInt atIndex:1];
            [fcv setConstantValue:&fc_use_tg_tbl type:MTLDataTypeBool atIndex:2];
            [fcv setConstantValue:&cand_lvl type:MTLDataTypeUInt atIndex:3];
            [fcv setConstantValue:&cand_sh type:MTLDataTypeUInt atIndex:4];

            id<MTLFunction> fn_fast = [lib newFunctionWithName:@"eccp131_walk_fast_metal_kernel"
                                                constantValues:fcv error:&err];
            if (!fn_fast) {
                fprintf(stderr, "[eccp131_metal] walk_fast function failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return NULL;
            }
            id<MTLFunction> fn_snap = [lib newFunctionWithName:@"eccp131_walk_metal_kernel"
                                                constantValues:fcv error:&err];
            if (!fn_snap) {
                fprintf(stderr, "[eccp131_metal] walk_snap function failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return NULL;
            }
            pso_fast = [dev newComputePipelineStateWithFunction:fn_fast error:&err];
            if (!pso_fast) {
                fprintf(stderr, "[eccp131_metal] pso_fast creation failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return NULL;
            }
            pso_snap = [dev newComputePipelineStateWithFunction:fn_snap error:&err];
            if (!pso_snap) {
                fprintf(stderr, "[eccp131_metal] pso_snap creation failed: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
                return NULL;
            }

            uint32_t simd_w = (uint32_t)pso_fast.threadExecutionWidth;
            if ((uint32_t)pso_snap.threadExecutionWidth > simd_w) {
                simd_w = (uint32_t)pso_snap.threadExecutionWidth;
            }
            if (simd_w == 0u) simd_w = 32u;
            uint32_t max_tg = (uint32_t)pso_fast.maxTotalThreadsPerThreadgroup;
            if ((uint32_t)pso_snap.maxTotalThreadsPerThreadgroup < max_tg) {
                max_tg = (uint32_t)pso_snap.maxTotalThreadsPerThreadgroup;
            }

            uint32_t eff_tg = cand_tg;
            if (eff_tg < simd_w && simd_w <= max_tg) eff_tg = simd_w;
            if (eff_tg > max_tg) eff_tg = max_tg;
            if (eff_tg > simd_w) eff_tg = (eff_tg / simd_w) * simd_w;
            if (eff_tg == 0u) eff_tg = (simd_w <= max_tg) ? simd_w : max_tg;

            size_t static_tg = (size_t)pso_fast.staticThreadgroupMemoryLength;
            if ((size_t)pso_snap.staticThreadgroupMemoryLength > static_tg) {
                static_tg = (size_t)pso_snap.staticThreadgroupMemoryLength;
            }
            size_t avail_tg_mem = (max_tg_mem > static_tg) ? (max_tg_mem - static_tg) : 0u;
            size_t eff_inv_smem = (cand_lvl > 0u) ? ((size_t)eff_tg * 20u + 16u) : 0u;
            size_t eff_pref_smem = (size_t)cand_sh * (size_t)eff_tg * 20u;
            size_t raw_smem = table_smem + eff_inv_smem + eff_pref_smem;
            size_t eff_smem = (raw_smem + 15u) & ~(size_t)15u;
            if (eff_smem < (size_t)eff_tg * sizeof(uint64_t)) {
                eff_smem = ((size_t)eff_tg * sizeof(uint64_t) + 15u) & ~(size_t)15u;
            }

            bool lvl_valid = (cand_lvl == 0u) ||
                (eff_tg >= simd_w * (1u << cand_lvl) && (eff_tg % (simd_w * (1u << cand_lvl))) == 0u);
            if (eff_tg > 0u && lvl_valid && eff_smem <= avail_tg_mem) {
                tg = eff_tg;
                fc_inv_levels = cand_lvl;
                fc_sh_pref = cand_sh;
                shmem_bytes = eff_smem;
                break;
            }

            /* Narrow limits and re-specialize cleanly */
            probe_simd = simd_w;
            req_tg = eff_tg;
            if (eff_smem > avail_tg_mem && cand_sh > 0u) {
                size_t fit_budget = (avail_tg_mem > table_smem + eff_inv_smem)
                    ? (avail_tg_mem - table_smem - eff_inv_smem) : 0u;
                uint32_t fit_sh = (eff_tg > 0u)
                    ? (uint32_t)(fit_budget / ((size_t)eff_tg * 20u)) : 0u;
                if (fit_sh >= cand_sh) fit_sh = cand_sh - 1u;
                cap_sh_slots = fit_sh;
            } else if (cand_lvl > 0u) {
                fc_inv_levels = cand_lvl - 1u;
            } else {
                fprintf(stderr, "[eccp131_metal] required threadgroup memory (%zu B) exceeds available (%zu B)\n",
                        eff_smem, avail_tg_mem);
                return NULL;
            }
        }
        if (tg == 0u || !pso_fast || !pso_snap) {
            fprintf(stderr, "[eccp131_metal] failed to configure valid threadgroup size\n");
            return NULL;
        }

        EccP131MetalContextObj *ctx = [[EccP131MetalContextObj alloc] init];
        if (!ctx) return NULL;

        ctx->device_id = dev_idx;
        ctx->device = dev;
        ctx->queue = queue;
        ctx->pso_walk_fast = pso_fast;
        ctx->pso_walk_snap = pso_snap;
        ctx->pso_escape = pso_escape;
        ctx->pso_catchup = pso_catchup;
        ctx->pso_init = pso_init;
        ctx->params = *params;
        ctx->total_walks = (size_t)total_walks_u64;
        ctx->slots_aligned = 1;
        ctx->has_active_slots = 0;
        ctx->aligned_phase = 0u;
        ctx->slot_active_valid = 1;
        ctx->active_count = 0;

        const char *cname = dev.name ? dev.name.UTF8String : "Apple Metal GPU";
        strlcpy(ctx->device_name, cname, sizeof(ctx->device_name));

        ctx->tg_size = tg;
        ctx->walk_grid_tgs = (params->num_threads + tg - 1u) / tg;
        ctx->tg_steps_len = ctx->walk_grid_tgs > CATCHUP_TGS ? ctx->walk_grid_tgs : CATCHUP_TGS;
        ctx->sh_pref_slots = fc_sh_pref;
        ctx->shmem_bytes = shmem_bytes;

        size_t global_pref_elems = (need_pref > ctx->sh_pref_slots)
            ? (size_t)(need_pref - ctx->sh_pref_slots) * (size_t)params->num_threads
            : 0u;
        size_t pref_lo_bytes = global_pref_elems > 0u ? global_pref_elems * sizeof(simd_uint4) : sizeof(simd_uint4);
        size_t pref_hi_bytes = global_pref_elems > 0u ? global_pref_elems * sizeof(uint32_t) : sizeof(uint32_t);
        size_t events_bytes = (size_t)params->max_events * sizeof(EccP131Event);
        size_t n = ctx->total_walks;
        ctx->init_chunk_cap = n < INIT_CHUNK_MAX ? n : INIT_CHUNK_MAX;

        /* Watchdog-safe per-command-buffer step budget */
        uint64_t cb_budget = parse_env_u64("ECCP131_METAL_CB_STEPS",
                                           DEFAULT_STEPS_PER_CB_BUDGET,
                                           65536ULL, 1000000000ULL);
        uint64_t per_cb = cb_budget / (uint64_t)n;
        if (per_cb < 1ULL) per_cb = 1ULL;
        if (per_cb > 1024ULL) per_cb = 1024ULL;
        ctx->max_steps_per_cb = (uint32_t)per_cb;

        MTLResourceOptions opts_shared = MTLResourceStorageModeShared;
        ctx->buf_table     = [dev newBufferWithLength:sizeof(DeviceTable131) options:opts_shared];
        ctx->buf_x_lo      = [dev newBufferWithLength:n * sizeof(simd_uint4) options:opts_shared];
        ctx->buf_y_lo      = [dev newBufferWithLength:n * sizeof(simd_uint4) options:opts_shared];
        ctx->buf_xy4       = [dev newBufferWithLength:n * sizeof(simd_uint2) options:opts_shared];
        ctx->buf_t         = [dev newBufferWithLength:n * sizeof(uint64_t) options:opts_shared];
        ctx->buf_steps     = [dev newBufferWithLength:n * sizeof(uint64_t) options:opts_shared];
        ctx->buf_snap      = [dev newBufferWithLength:n * sizeof(uint64_t) options:opts_shared];
        ctx->buf_pref_lo   = [dev newBufferWithLength:pref_lo_bytes options:opts_shared];
        ctx->buf_pref_hi   = [dev newBufferWithLength:pref_hi_bytes options:opts_shared];
        ctx->buf_events    = [dev newBufferWithLength:events_bytes options:opts_shared];
        ctx->buf_cycles    = [dev newBufferWithLength:n * sizeof(CycleItem131) options:opts_shared];
        ctx->buf_counters  = [dev newBufferWithLength:sizeof(MetalRunCounters) options:opts_shared];
        ctx->buf_tg_steps  = [dev newBufferWithLength:(size_t)ctx->tg_steps_len * sizeof(uint64_t) options:opts_shared];
        ctx->buf_init_reqs = [dev newBufferWithLength:ctx->init_chunk_cap * sizeof(SlotInitReq131) options:opts_shared];

        ctx->slot_active = (uint8_t *)calloc(n, sizeof(uint8_t));
        ctx->dup_scratch = (uint8_t *)calloc(n, sizeof(uint8_t));

        if (!ctx->buf_table || !ctx->buf_x_lo || !ctx->buf_y_lo || !ctx->buf_xy4 ||
            !ctx->buf_t || !ctx->buf_steps || !ctx->buf_snap || !ctx->buf_pref_lo ||
            !ctx->buf_pref_hi || !ctx->buf_events || !ctx->buf_cycles ||
            !ctx->buf_counters || !ctx->buf_tg_steps || !ctx->buf_init_reqs ||
            !ctx->slot_active || !ctx->dup_scratch) {
            fprintf(stderr, "[eccp131_metal] buffer allocation failed\n");
            return NULL;
        }

        /* Pre-add +p to rx_m and excess-borrow +2p to ry_m on host -> zero runtime table prep */
        DeviceTable131 *dev_tbl = (DeviceTable131 *)ctx->buf_table.contents;
        for (uint32_t i = 0; i < TABLE_LEN; i++) {
            u140m rxp = host_add_p(&table[i].rx_m);
            simd_uint4 ryp_ex_lo;
            uint32_t ryp_ex_hi;
            host_prebias_ry_ex(&table[i].ry_m, &ryp_ex_lo, &ryp_ex_hi);
            dev_tbl->rxp_lo[i] = simd_make_uint4(rxp.v[0], rxp.v[1], rxp.v[2], rxp.v[3]);
            dev_tbl->ryp_lo[i] = ryp_ex_lo;
            dev_tbl->rxy_hi[i] = simd_make_uint2(rxp.v[4], ryp_ex_hi);
        }

        memset(ctx->buf_x_lo.contents, 0, n * sizeof(simd_uint4));
        memset(ctx->buf_y_lo.contents, 0, n * sizeof(simd_uint4));
        memset(ctx->buf_xy4.contents, 0, n * sizeof(simd_uint2));
        memset(ctx->buf_t.contents, 0, n * sizeof(uint64_t));
        memset(ctx->buf_steps.contents, 0, n * sizeof(uint64_t));
        memset(ctx->buf_snap.contents, 0, n * sizeof(uint64_t));
        memset(ctx->buf_counters.contents, 0, sizeof(MetalRunCounters));
        memset(ctx->buf_tg_steps.contents, 0, (size_t)ctx->tg_steps_len * sizeof(uint64_t));

        return (__bridge_retained void *)ctx;
    }
}

void *eccp131_metal_create(const EccP131Params *params, const TableEntry131 *table) {
    return eccp131_metal_create_on_device(params, table, -1);
}

int eccp131_metal_context_device_id(void *vctx) {
    if (!vctx) return -1;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    return ctx->device_id;
}

int eccp131_metal_is_phase_aligned(void *vctx) {
    if (!vctx) return 0;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    if (ctx->poisoned) return 0;
    return (ctx->slots_aligned && ctx->has_active_slots) ? 1 : 0;
}

uint64_t eccp131_metal_cycle_escapes(void *vctx) {
    if (!vctx) return 0ULL;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    return ctx->total_cycle_escapes;
}

int eccp131_metal_set_cycle_escapes(void *vctx, uint64_t val) {
    if (!vctx) return -1;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    if (ctx->poisoned) return -1;
    ctx->total_cycle_escapes = val;
    return 0;
}

void *eccp131_metal_events_ptr(void *vctx) {
    if (!vctx) return NULL;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    return ctx->buf_events.contents;
}

const char *eccp131_metal_device_name(void *vctx) {
    if (!vctx) return "";
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    return ctx->device_name;
}

int eccp131_metal_set_slot(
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
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    if (ctx->poisoned) return -1;
    if ((size_t)idx >= ctx->total_walks) return -1;
    if (active > 1u) return -1;
    if (active != 0u && steps >= ctx->params.max_len) return -1;
    if (!host_u140_lt_p(x_m) || !host_u140_lt_p(y_m)) return -1;
    if (active != 0u && (((y_m->v[0] & 1u) != 0u) || !host_u140_on_curve(x_m, y_m))) return -1;

    simd_uint4 *x_lo = (simd_uint4 *)ctx->buf_x_lo.contents;
    simd_uint4 *y_lo = (simd_uint4 *)ctx->buf_y_lo.contents;
    simd_uint2 *xy4  = (simd_uint2 *)ctx->buf_xy4.contents;
    uint64_t   *t_b  = (uint64_t *)ctx->buf_t.contents;
    uint64_t   *st_b = (uint64_t *)ctx->buf_steps.contents;
    uint64_t   *sn_b = (uint64_t *)ctx->buf_snap.contents;

    x_lo[idx] = simd_make_uint4(x_m->v[0], x_m->v[1], x_m->v[2], x_m->v[3]);
    y_lo[idx] = simd_make_uint4(y_m->v[0], y_m->v[1], y_m->v[2], y_m->v[3]);
    xy4[idx]  = simd_make_uint2(x_m->v[4] | ((uint32_t)branch_j << 24),
                                y_m->v[4] | ((uint32_t)(active & 1u) << 24));
    t_b[idx]  = t;
    st_b[idx] = steps;
    sn_b[idx] = snap_x;

    if (ctx->slot_active_valid) {
        if (ctx->slot_active[idx]) {
            ctx->slot_active[idx] = 0;
            ctx->active_count--;
        }
        if (ctx->active_count == 0) {
            ctx->slots_aligned = 1;
            ctx->has_active_slots = 0;
            ctx->aligned_phase = 0u;
        }
        if (active != 0u) {
            ctx->slot_active[idx] = 1;
            ctx->active_count++;
            if (ctx->slots_aligned) {
                uint32_t ph = (uint32_t)(steps & SNAP_MASK);
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = ph;
                    ctx->has_active_slots = 1;
                } else if (ph != ctx->aligned_phase) {
                    ctx->slots_aligned = 0;
                }
            }
        }
    } else if (ctx->slots_aligned && active != 0u) {
        uint32_t ph = (uint32_t)(steps & SNAP_MASK);
        if (!ctx->has_active_slots) {
            ctx->aligned_phase = ph;
            ctx->has_active_slots = 1;
        } else if (ph != ctx->aligned_phase) {
            ctx->slots_aligned = 0;
        }
    }
    return 0;
}

int eccp131_metal_get_slot(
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
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    if (ctx->poisoned || (size_t)idx >= ctx->total_walks) return -1;

    const simd_uint4 *x_lo = (const simd_uint4 *)ctx->buf_x_lo.contents;
    const simd_uint4 *y_lo = (const simd_uint4 *)ctx->buf_y_lo.contents;
    const simd_uint2 *xy4  = (const simd_uint2 *)ctx->buf_xy4.contents;
    const uint64_t   *t_b  = (const uint64_t *)ctx->buf_t.contents;
    const uint64_t   *st_b = (const uint64_t *)ctx->buf_steps.contents;
    const uint64_t   *sn_b = (const uint64_t *)ctx->buf_snap.contents;

    simd_uint4 xl = x_lo[idx];
    simd_uint4 yl = y_lo[idx];
    simd_uint2 x4 = xy4[idx];

    if (x_m) {
        x_m->v[0] = xl.x; x_m->v[1] = xl.y; x_m->v[2] = xl.z; x_m->v[3] = xl.w;
        x_m->v[4] = x4.x & 0x00ffffffu;
    }
    if (y_m) {
        y_m->v[0] = yl.x; y_m->v[1] = yl.y; y_m->v[2] = yl.z; y_m->v[3] = yl.w;
        y_m->v[4] = x4.y & 0x00ffffffu;
    }
    if (t) *t = t_b[idx];
    if (steps) *steps = st_b[idx];
    if (snap_x) *snap_x = sn_b[idx];
    if (active) *active = (uint8_t)((x4.y >> 24) & 1u);
    if (branch_j) *branch_j = (uint8_t)(x4.x >> 24);
    return 0;
}

int eccp131_metal_export_slots(
    void *vctx,
    void *out_x_lo,
    void *out_y_lo,
    void *out_xy4,
    void *out_t,
    void *out_steps,
    void *out_snap
) {
    if (!vctx || !out_x_lo || !out_y_lo || !out_xy4 || !out_t || !out_steps || !out_snap) return -1;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    if (ctx->poisoned) return -1;

    size_t n = ctx->total_walks;
    memcpy(out_x_lo,  ctx->buf_x_lo.contents,  n * sizeof(simd_uint4));
    memcpy(out_y_lo,  ctx->buf_y_lo.contents,  n * sizeof(simd_uint4));
    memcpy(out_xy4,   ctx->buf_xy4.contents,   n * sizeof(simd_uint2));
    memcpy(out_t,     ctx->buf_t.contents,     n * sizeof(uint64_t));
    memcpy(out_steps, ctx->buf_steps.contents, n * sizeof(uint64_t));
    memcpy(out_snap,  ctx->buf_snap.contents,  n * sizeof(uint64_t));
    return 0;
}

int eccp131_metal_import_slots(
    void *vctx,
    const void *in_x_lo,
    const void *in_y_lo,
    const void *in_xy4,
    const void *in_t,
    const void *in_steps,
    const void *in_snap
) {
    if (!vctx || !in_x_lo || !in_y_lo || !in_xy4 || !in_t || !in_steps || !in_snap) return -1;
    EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
    if (ctx->poisoned) return -1;

    size_t n = ctx->total_walks;
    uint64_t max_len = ctx->params.max_len;
    const uint8_t *p_x_lo  = (const uint8_t *)in_x_lo;
    const uint8_t *p_y_lo  = (const uint8_t *)in_y_lo;
    const uint8_t *p_xy4   = (const uint8_t *)in_xy4;
    const uint8_t *p_steps = (const uint8_t *)in_steps;

    int imp_aligned = 1;
    int imp_has_active = 0;
    uint32_t imp_phase = 0u;

    for (size_t i = 0; i < n; i++) {
        simd_uint4 xlo, ylo;
        simd_uint2 xy4;
        uint64_t steps_i;
        memcpy(&xlo, p_x_lo + i * sizeof(simd_uint4), sizeof(simd_uint4));
        memcpy(&ylo, p_y_lo + i * sizeof(simd_uint4), sizeof(simd_uint4));
        memcpy(&xy4, p_xy4 + i * sizeof(simd_uint2), sizeof(simd_uint2));
        memcpy(&steps_i, p_steps + i * sizeof(uint64_t), sizeof(uint64_t));
        if ((xy4.y & 0xfe000000u) != 0u) return -2;
        u140m xm = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
        u140m ym = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
        if (!host_u140_lt_p(&xm) || !host_u140_lt_p(&ym)) return -2;
        uint32_t active = (xy4.y >> 24) & 1u;
        if (active != 0u) {
            if (steps_i >= max_len) return -2;
            if ((ym.v[0] & 1u) != 0u) return -2;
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

    memcpy(ctx->buf_x_lo.contents,  in_x_lo,  n * sizeof(simd_uint4));
    memcpy(ctx->buf_y_lo.contents,  in_y_lo,  n * sizeof(simd_uint4));
    memcpy(ctx->buf_xy4.contents,   in_xy4,   n * sizeof(simd_uint2));
    memcpy(ctx->buf_t.contents,     in_t,     n * sizeof(uint64_t));
    memcpy(ctx->buf_steps.contents, in_steps, n * sizeof(uint64_t));
    memcpy(ctx->buf_snap.contents,  in_snap,  n * sizeof(uint64_t));

    size_t imp_active_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        simd_uint2 xy4;
        memcpy(&xy4, p_xy4 + i * sizeof(simd_uint2), sizeof(simd_uint2));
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

int eccp131_metal_init_slots_batch(
    void *vctx,
    const SlotInitReq131 *reqs,
    uint32_t count,
    const u140m *px_m, const u140m *py_m,
    const u140m *qx_m, const u140m *qy_m,
    const u140m *pqx_m, const u140m *pqy_m,
    uint32_t *out_inf_count
) {
    @autoreleasepool {
        if (out_inf_count) *out_inf_count = 0u;
        if (!vctx || !px_m || !py_m || !qx_m || !qy_m || !pqx_m || !pqy_m) return -1;
        EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
        if (ctx->poisoned) return -1;
        if (count == 0u) return 0;
        if (!reqs || (size_t)count > ctx->total_walks) return -1;
        if (!host_u140_lt_p(px_m) || !host_u140_lt_p(py_m) ||
            !host_u140_lt_p(qx_m) || !host_u140_lt_p(qy_m) ||
            !host_u140_lt_p(pqx_m) || !host_u140_lt_p(pqy_m)) {
            return -1;
        }
        for (uint32_t i = 0; i < count; i++) {
            if ((size_t)reqs[i].idx >= ctx->total_walks) return -1;
        }

        /* Reject duplicate slot indices before dispatching */
        int has_dup = 0;
        uint32_t marked = 0;
        for (uint32_t i = 0; i < count; i++) {
            uint32_t sidx = reqs[i].idx;
            if (ctx->dup_scratch[sidx] != 0u) {
                has_dup = 1;
                break;
            }
            ctx->dup_scratch[sidx] = 1u;
            marked = i + 1u;
        }
        for (uint32_t i = 0; i < marked; i++) {
            ctx->dup_scratch[reqs[i].idx] = 0u;
        }
        if (has_dup) return -1;

        MetalRunCounters *cnts = (MetalRunCounters *)ctx->buf_counters.contents;
        cnts->overflow = 0u; /* reused as inf_count for init kernel */

        size_t offset = 0;
        while (offset < (size_t)count) {
            @autoreleasepool {
                size_t chunk = (size_t)count - offset;
                if (chunk > ctx->init_chunk_cap) chunk = ctx->init_chunk_cap;
                memcpy(ctx->buf_init_reqs.contents, reqs + offset, chunk * sizeof(SlotInitReq131));

                MetalInitParams ip;
                ip.count = (uint32_t)chunk;
                ip.w = ctx->params.w;
                ip.px_m = *px_m;   ip.py_m = *py_m;
                ip.qx_m = *qx_m;   ip.qy_m = *qy_m;
                ip.pqx_m = *pqx_m; ip.pqy_m = *pqy_m;

                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (!cb) {
                    ctx->poisoned = 1;
                    return -1;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) {
                    ctx->poisoned = 1;
                    return -1;
                }
                [enc setComputePipelineState:ctx->pso_init];
                [enc setBytes:&ip length:sizeof(MetalInitParams) atIndex:0];
                [enc setBuffer:ctx->buf_init_reqs offset:0 atIndex:1];
                [enc setBuffer:ctx->buf_x_lo offset:0 atIndex:2];
                [enc setBuffer:ctx->buf_y_lo offset:0 atIndex:3];
                [enc setBuffer:ctx->buf_xy4 offset:0 atIndex:4];
                [enc setBuffer:ctx->buf_t offset:0 atIndex:5];
                [enc setBuffer:ctx->buf_steps offset:0 atIndex:6];
                [enc setBuffer:ctx->buf_snap offset:0 atIndex:7];
                [enc setBuffer:ctx->buf_counters offset:offsetof(MetalRunCounters, overflow) atIndex:8];

                NSUInteger tg_w = 128u;
                if (tg_w > ctx->pso_init.maxTotalThreadsPerThreadgroup) {
                    tg_w = ctx->pso_init.maxTotalThreadsPerThreadgroup;
                }
                NSUInteger n_tgs = ((NSUInteger)chunk + tg_w - 1u) / tg_w;
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "[eccp131_metal] init_slots command buffer failed: %s\n",
                            cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
                    ctx->poisoned = 1;
                    return -1;
                }
                offset += chunk;
            }
        }

        uint32_t inf_cnt = cnts->overflow;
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
            } else if (ctx->slots_aligned) {
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = 0u;
                    ctx->has_active_slots = 1;
                } else if (ctx->aligned_phase != 0u) {
                    ctx->slots_aligned = 0;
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
            ctx->slot_active_valid = 0;
            if ((size_t)count == ctx->total_walks) {
                ctx->slots_aligned = 1;
                ctx->aligned_phase = 0u;
                ctx->has_active_slots = 1;
            } else if (ctx->slots_aligned) {
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = 0u;
                    ctx->has_active_slots = 1;
                } else if (ctx->aligned_phase != 0u) {
                    ctx->slots_aligned = 0;
                }
            }
        }
        return 0;
    }
}

static int encode_walk_fast_cb(
    EccP131MetalContextObj *ctx,
    const EccP131Params *p,
    uint32_t save_snap_on_exit
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;

        MetalWalkAux aux = {ctx->sh_pref_slots, save_snap_on_exit, 0u, 0u};
        [enc setComputePipelineState:ctx->pso_walk_fast];
        [enc setBytes:p length:sizeof(EccP131Params) atIndex:0];
        [enc setBytes:&aux length:sizeof(MetalWalkAux) atIndex:1];
        [enc setBuffer:ctx->buf_table offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_x_lo offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_y_lo offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_xy4 offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_t offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_steps offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_snap offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_pref_lo offset:0 atIndex:9];
        [enc setBuffer:ctx->buf_pref_hi offset:0 atIndex:10];
        [enc setBuffer:ctx->buf_events offset:0 atIndex:11];
        [enc setBuffer:ctx->buf_counters offset:0 atIndex:12];
        [enc setBuffer:ctx->buf_tg_steps offset:0 atIndex:13];
        [enc setThreadgroupMemoryLength:ctx->shmem_bytes atIndex:0];

        [enc dispatchThreadgroups:MTLSizeMake(ctx->walk_grid_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(ctx->tg_size, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[eccp131_metal] walk_fast command buffer failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        return 0;
    }
}

static int encode_walk_snap_and_opt_catchup_cb(
    EccP131MetalContextObj *ctx,
    const EccP131Params *p,
    int do_catchup,
    uint32_t target_phase
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -1;

        /* Pass 1: full snap/cycle-detect walk kernel */
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;
        MetalWalkAux aux = {ctx->sh_pref_slots, 0u, target_phase, 0u};
        [enc setComputePipelineState:ctx->pso_walk_snap];
        [enc setBytes:p length:sizeof(EccP131Params) atIndex:0];
        [enc setBytes:&aux length:sizeof(MetalWalkAux) atIndex:1];
        [enc setBuffer:ctx->buf_table offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_x_lo offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_y_lo offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_xy4 offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_t offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_steps offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_snap offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_pref_lo offset:0 atIndex:9];
        [enc setBuffer:ctx->buf_pref_hi offset:0 atIndex:10];
        [enc setBuffer:ctx->buf_events offset:0 atIndex:11];
        [enc setBuffer:ctx->buf_cycles offset:0 atIndex:12];
        [enc setBuffer:ctx->buf_counters offset:0 atIndex:13];
        [enc setBuffer:ctx->buf_tg_steps offset:0 atIndex:14];
        [enc setThreadgroupMemoryLength:ctx->shmem_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(ctx->walk_grid_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(ctx->tg_size, 1, 1)];
        [enc endEncoding];

        /* Pass 2 (phase-locked mode): escape detected cycles and catch up to target_phase */
        if (do_catchup) {
            id<MTLComputeCommandEncoder> enc2 = [cb computeCommandEncoder];
            if (!enc2) return -1;
            NSUInteger c_tg = CATCHUP_TG_SIZE;
            if (c_tg > ctx->pso_catchup.maxTotalThreadsPerThreadgroup) {
                c_tg = ctx->pso_catchup.maxTotalThreadsPerThreadgroup;
            }
            size_t c_smem = ((size_t)c_tg * sizeof(uint64_t) + 15u) & ~(size_t)15u;
            [enc2 setComputePipelineState:ctx->pso_catchup];
            [enc2 setBytes:p length:sizeof(EccP131Params) atIndex:0];
            [enc2 setBytes:&aux length:sizeof(MetalWalkAux) atIndex:1];
            [enc2 setBuffer:ctx->buf_cycles offset:0 atIndex:2];
            [enc2 setBuffer:ctx->buf_table offset:0 atIndex:3];
            [enc2 setBuffer:ctx->buf_x_lo offset:0 atIndex:4];
            [enc2 setBuffer:ctx->buf_y_lo offset:0 atIndex:5];
            [enc2 setBuffer:ctx->buf_xy4 offset:0 atIndex:6];
            [enc2 setBuffer:ctx->buf_t offset:0 atIndex:7];
            [enc2 setBuffer:ctx->buf_steps offset:0 atIndex:8];
            [enc2 setBuffer:ctx->buf_snap offset:0 atIndex:9];
            [enc2 setBuffer:ctx->buf_events offset:0 atIndex:10];
            [enc2 setBuffer:ctx->buf_counters offset:0 atIndex:11];
            [enc2 setBuffer:ctx->buf_tg_steps offset:0 atIndex:12];
            [enc2 setThreadgroupMemoryLength:c_smem atIndex:0];
            [enc2 dispatchThreadgroups:MTLSizeMake(CATCHUP_TGS, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(c_tg, 1, 1)];
            [enc2 endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[eccp131_metal] walk_snap command buffer failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        return 0;
    }
}

static int encode_escape_cycles_cb(
    EccP131MetalContextObj *ctx,
    const EccP131Params *p,
    uint32_t cycle_count
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -1;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -1;

        [enc setComputePipelineState:ctx->pso_escape];
        [enc setBytes:p length:sizeof(EccP131Params) atIndex:0];
        [enc setBytes:&cycle_count length:sizeof(uint32_t) atIndex:1];
        [enc setBuffer:ctx->buf_cycles offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_table offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_x_lo offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_y_lo offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_xy4 offset:0 atIndex:6];
        [enc setBuffer:ctx->buf_t offset:0 atIndex:7];
        [enc setBuffer:ctx->buf_steps offset:0 atIndex:8];
        [enc setBuffer:ctx->buf_snap offset:0 atIndex:9];
        [enc setBuffer:ctx->buf_events offset:0 atIndex:10];
        [enc setBuffer:ctx->buf_counters offset:0 atIndex:11];

        NSUInteger c_tg = cycle_count < 128u ? (NSUInteger)cycle_count : 128u;
        if (c_tg > ctx->pso_escape.maxTotalThreadsPerThreadgroup) {
            c_tg = ctx->pso_escape.maxTotalThreadsPerThreadgroup;
        }
        NSUInteger c_grid = ((NSUInteger)cycle_count + c_tg - 1u) / c_tg;
        [enc dispatchThreadgroups:MTLSizeMake(c_grid, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(c_tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[eccp131_metal] escape_cycles command buffer failed: %s\n",
                    cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        return 0;
    }
}

uint64_t eccp131_metal_run(void *vctx, uint32_t num_steps, uint32_t *out_events, int *out_err) {
    @autoreleasepool {
        if (out_events) *out_events = 0;
        if (out_err) *out_err = 0;
        if (!vctx) {
            if (out_err) *out_err = -1;
            return 0ULL;
        }
        EccP131MetalContextObj *ctx = (__bridge EccP131MetalContextObj *)vctx;
        if (ctx->poisoned) {
            if (out_err) *out_err = -1;
            return 0ULL;
        }
        if (num_steps == 0u) return 0ULL;

        MetalRunCounters *cnts = (MetalRunCounters *)ctx->buf_counters.contents;
        memset(cnts, 0, sizeof(MetalRunCounters));
        uint64_t *tg_steps = (uint64_t *)ctx->buf_tg_steps.contents;
        memset(tg_steps, 0, (size_t)ctx->tg_steps_len * sizeof(uint64_t));

        EccP131Params p = ctx->params;
        const int use_split_fast = ctx->slots_aligned &&
                                   ctx->has_active_slots &&
                                   ((p.max_len & SNAP_MASK) == 0ULL);

        uint64_t escaped_accum = 0ULL;
        if (use_split_fast) {
            uint32_t ph = ctx->aligned_phase;
            uint32_t rem = num_steps;
            while (rem > 0u) {
                if (ph < SNAP_WINDOW) {
                    uint32_t snap_n = SNAP_WINDOW - ph;
                    if (snap_n > rem) snap_n = rem;
                    uint32_t target_ph = ph + snap_n;
                    p.num_steps = snap_n;
                    cnts->cycle_count = 0u;
                    if (encode_walk_snap_and_opt_catchup_cb(ctx, &p, 1, target_ph) != 0) {
                        ctx->poisoned = 1;
                        if (out_err) *out_err = -1;
                        return 0ULL;
                    }
                    escaped_accum += (uint64_t)cnts->escaped_count;
                    cnts->escaped_count = 0u;
                    cnts->cycle_count = 0u;
                    ph = target_ph;
                    rem -= snap_n;
                } else {
                    uint32_t fast_max = (uint32_t)(SNAP_MASK + 1ULL) - ph;
                    uint32_t fast_n = rem < fast_max ? rem : fast_max;
                    if (fast_n > ctx->max_steps_per_cb) fast_n = ctx->max_steps_per_cb;
                    uint32_t save_snap = (ph + fast_n == (uint32_t)(SNAP_MASK + 1ULL)) ? 1u : 0u;
                    p.num_steps = fast_n;
                    if (encode_walk_fast_cb(ctx, &p, save_snap) != 0) {
                        ctx->poisoned = 1;
                        if (out_err) *out_err = -1;
                        return 0ULL;
                    }
                    ph = (ph + fast_n) & (uint32_t)SNAP_MASK;
                    rem -= fast_n;
                }
                if (cnts->overflow != 0u || cnts->ev_count > ctx->params.max_events) {
                    break;
                }
            }
            ctx->aligned_phase = ph;
        } else {
            uint32_t rem = num_steps;
            uint32_t executed_slices = 0u;
            int any_cycle = 0;
            while (rem > 0u) {
                uint32_t slice = rem < ctx->max_steps_per_cb ? rem : ctx->max_steps_per_cb;
                p.num_steps = slice;
                cnts->cycle_count = 0u;
                if (encode_walk_snap_and_opt_catchup_cb(ctx, &p, 0, 0u) != 0) {
                    ctx->poisoned = 1;
                    if (out_err) *out_err = -1;
                    return 0ULL;
                }
                executed_slices += slice;
                uint32_t c_cnt = cnts->cycle_count;
                if (c_cnt > 0u) {
                    any_cycle = 1;
                    if (encode_escape_cycles_cb(ctx, &p, c_cnt) != 0) {
                        ctx->poisoned = 1;
                        if (out_err) *out_err = -1;
                        return 0ULL;
                    }
                    escaped_accum += (uint64_t)cnts->escaped_count;
                    cnts->escaped_count = 0u;
                    cnts->cycle_count = 0u;
                }
                rem -= slice;
                if (cnts->overflow != 0u || cnts->ev_count > ctx->params.max_events) {
                    break;
                }
            }
            if (any_cycle) {
                ctx->slots_aligned = 0;
            } else if (ctx->slots_aligned && ctx->has_active_slots) {
                ctx->aligned_phase = (uint32_t)(((uint64_t)ctx->aligned_phase + (uint64_t)executed_slices) & SNAP_MASK);
            }
        }

        ctx->total_cycle_escapes += escaped_accum;

        uint64_t total_steps = 0ULL;
        for (uint32_t g = 0; g < ctx->tg_steps_len; g++) {
            total_steps += tg_steps[g];
        }

        uint32_t ev = cnts->ev_count;
        uint32_t overflow = cnts->overflow;
        if (overflow != 0u || ev > ctx->params.max_events) {
            ctx->poisoned = 1;
            fprintf(stderr, "[eccp131_metal] event buffer overflow: count=%u max=%u sticky=%u\n",
                    ev, ctx->params.max_events, overflow);
            if (out_events) *out_events = 0;
            if (out_err) *out_err = -2;
            return total_steps;
        }

        if (ev > 0u && ctx->slot_active_valid) {
            const EccP131Event *ev_buf = (const EccP131Event *)ctx->buf_events.contents;
            for (uint32_t i = 0; i < ev; i++) {
                uint32_t widx = ev_buf[i].walk_idx;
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

        if (out_events) *out_events = ev;
        return total_steps;
    }
}
