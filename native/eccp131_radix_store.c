/*
 * Fast C11 batch .dpbin verifier, 4-way set-associative hot collision cache,
 * and 256-shard LSD-radix disk collision scanner for distributed Certicom ECCp-131
 * campaigns.
 *
 * Validates the upper 26 bits of IEEE CRC-32, seed lease bounds, step bounds,
 * field range (< p), canonical even Montgomery y_m parity, Weierstrass curve
 * membership on ECCp-131, and w-bit distinguished-point masks with a fixed
 * 16 MiB steady-state hot collision cache and geometric 256-shard disk compaction.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define ECCP131_API __declspec(dllexport)
#else
#define ECCP131_API
#endif

#define ECCP131_RADIX_STORE_ABI_VERSION 1u

static const uint32_t MASK28 = 0x0fffffffu;

/* Certicom ECCp-131 prime p in 5x28-bit little-endian limbs */
static const uint32_t P0 = 0x0b3abc0bu;
static const uint32_t P1 = 0x04c43186u;
static const uint32_t P2 = 0x069e3319u;
static const uint32_t P3 = 0x043f2934u;
static const uint32_t P4 = 0x00048e1du;

/* -p^-1 mod 2^28 */
static const uint32_t N0INV28 = 0x085b105du;

/* R^2 mod p where R = 2^140 (for normal -> Montgomery conversion via mont_mul28(x, R^2)) */
static const uint32_t R2_0 = 0x089f60e3u;
static const uint32_t R2_1 = 0x0c6c15eau;
static const uint32_t R2_2 = 0x084fd30eu;
static const uint32_t R2_3 = 0x0213db8bu;
static const uint32_t R2_4 = 0x00034be4u;

/* Curve constants a*R mod p and b*R mod p in 5x28-bit Montgomery form */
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
    uint64_t key_lo;      /* bits [0..63] of (x_m >> w) */
    uint64_t key_hi_rec;  /* (key_hi16 << 48) | rec_id48; UINT64_MAX == empty sentinel */
} RadixEntry131;

typedef struct {
    uint64_t rec_id_a;
    uint64_t rec_id_b;
} CollisionPair131;

static inline uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline uint64_t load_le64(const uint8_t *p) {
    return (uint64_t)load_le32(p) | ((uint64_t)load_le32(p + 4) << 32);
}

/* Reflected IEEE 802.3 CRC-32 (bit-identical to Python zlib.crc32) */
static uint32_t crc32_ieee(const uint8_t *buf, size_t len) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
}

static bool u140_lt_p(u140m a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    for (int i = 0; i < 5; i++) {
        if ((a.v[i] & ~MASK28) != 0u) return false;
    }
    for (int i = 4; i >= 0; i--) {
        if (a.v[i] != P[i]) return a.v[i] < P[i];
    }
    return false;
}

static u140m sub_if_ge_p(u140m a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    uint32_t d[5];
    uint32_t bw = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a.v[i] - P[i] - bw;
        d[i] = t & MASK28;
        bw = t >> 31;
    }
    if (bw != 0u) return a;
    u140m r = {{d[0], d[1], d[2], d[3], d[4]}};
    return r;
}

static u140m add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a.v[i] + b.v[i] + c;
        r.v[i] = (i < 4) ? (t & MASK28) : t;
        c = t >> 28;
    }
    return sub_if_ge_p(r);
}

static u140m mont_mul28(u140m a, u140m b) {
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
    return sub_if_ge_p(r);
}

static bool u140_on_curve(u140m xm, u140m ym) {
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    const u140m b_m = {{B_M0, B_M1, B_M2, B_M3, B_M4}};
    u140m y2 = mont_mul28(ym, ym);
    u140m x2 = mont_mul28(xm, xm);
    u140m rhs = add_mod_p_28(mont_mul28(add_mod_p_28(x2, a_m), xm), b_m);
    for (int i = 0; i < 5; i++) {
        if (y2.v[i] != rhs.v[i]) return false;
    }
    return true;
}

static u140m unpack_raw_to_u140(uint64_t lo, uint64_t mid, uint32_t hi3) {
    /* Reconstruct 131-bit integer (lo | (mid << 64) | (hi3 << 128)) into 5x28-bit limbs */
    u140m r;
    r.v[0] = (uint32_t)(lo & MASK28);
    r.v[1] = (uint32_t)((lo >> 28) & MASK28);
    r.v[2] = (uint32_t)(((lo >> 56) | (mid << 8)) & MASK28);
    r.v[3] = (uint32_t)((mid >> 20) & MASK28);
    r.v[4] = (uint32_t)(((mid >> 48) | ((uint64_t)(hi3 & 0x7u) << 16)) & MASK28);
    return r;
}

static void extract_shifted_xm(u140m xm, uint32_t w, uint64_t *out_key_lo, uint16_t *out_key_hi16) {
    /* Compute s = xm >> w across 140 bits (1 <= w <= 63) without 128-bit overflow */
    uint64_t lo64 = (uint64_t)xm.v[0]
                  | ((uint64_t)xm.v[1] << 28)
                  | ((uint64_t)(xm.v[2] & 0xffu) << 56);
    uint64_t mid64 = (uint64_t)(xm.v[2] >> 8)
                   | ((uint64_t)xm.v[3] << 20)
                   | ((uint64_t)(xm.v[4] & 0xffffu) << 48);
    uint64_t top12 = (uint64_t)(xm.v[4] >> 16);

    uint64_t s_lo = (lo64 >> w) | (mid64 << (64u - w));
    uint64_t s_hi = (mid64 >> w) | (top12 << (64u - w));
    *out_key_lo = s_lo;
    *out_key_hi16 = (uint16_t)(s_hi & 0xffffu);
}

ECCP131_API uint32_t eccp131_radix_store_abi_version(void) {
    return ECCP131_RADIX_STORE_ABI_VERSION;
}

ECCP131_API int eccp131_verify_dpbin_batch(
    const uint8_t *raw_recs,
    size_t count,
    uint32_t w,
    int enforce_seed_range,
    uint64_t seed_lo,
    uint64_t seed_hi,
    uint64_t max_steps,
    uint8_t *out_shards,
    uint64_t *out_key_lo,
    uint16_t *out_key_hi16,
    uint64_t *out_t,
    uint64_t *out_steps,
    size_t *out_bad_idx
) {
    if (out_bad_idx) *out_bad_idx = 0u;
    if (w < 1u || w > 63u || max_steps == 0ULL) return -1;
    if (enforce_seed_range != 0 && seed_lo >= seed_hi) return -1;
    if (count == 0u) return 0;
    if (count > SIZE_MAX / 52u) return -1;
    if (!raw_recs || !out_shards || !out_key_lo || !out_key_hi16 || !out_t || !out_steps) {
        return -1;
    }

    const u140m r2_m = {{R2_0, R2_1, R2_2, R2_3, R2_4}};
    const uint64_t dp_mask = (1ULL << w) - 1ULL;

    for (size_t i = 0; i < count; i++) {
        const uint8_t *rec = raw_recs + i * 52u;
        uint32_t meta = load_le32(rec + 48u);
        uint8_t hi6 = (uint8_t)(meta & 0x3fu);
        uint32_t crc_stored = meta >> 6;

        uint8_t crc_buf[49];
        memcpy(crc_buf, rec, 48u);
        crc_buf[48] = hi6;
        uint32_t crc_calc = crc32_ieee(crc_buf, 49u) >> 6;
        if (crc_calc != crc_stored) {
            if (out_bad_idx) *out_bad_idx = i;
            return -2;
        }

        uint64_t t = load_le64(rec);
        uint64_t steps = load_le64(rec + 8u);
        if (enforce_seed_range != 0 && (t < seed_lo || t >= seed_hi)) {
            if (out_bad_idx) *out_bad_idx = i;
            return -3;
        }
        if (steps == 0ULL || steps > max_steps) {
            if (out_bad_idx) *out_bad_idx = i;
            return -4;
        }

        uint64_t x_lo = load_le64(rec + 16u);
        uint64_t x_mid = load_le64(rec + 24u);
        uint64_t y_lo = load_le64(rec + 32u);
        uint64_t y_mid = load_le64(rec + 40u);

        u140m x_norm = unpack_raw_to_u140(x_lo, x_mid, (uint32_t)(hi6 & 0x7u));
        u140m y_norm = unpack_raw_to_u140(y_lo, y_mid, (uint32_t)((hi6 >> 3) & 0x7u));
        if (!u140_lt_p(x_norm) || !u140_lt_p(y_norm)) {
            if (out_bad_idx) *out_bad_idx = i;
            return -5;
        }

        u140m xm = mont_mul28(x_norm, r2_m);
        u140m ym = mont_mul28(y_norm, r2_m);
        if ((ym.v[0] & 1u) != 0u || !u140_on_curve(xm, ym)) {
            if (out_bad_idx) *out_bad_idx = i;
            return -6;
        }

        uint64_t xm_lo64 = (uint64_t)xm.v[0]
                         | ((uint64_t)xm.v[1] << 28)
                         | ((uint64_t)(xm.v[2] & 0xffu) << 56);
        if ((xm_lo64 & dp_mask) != 0ULL) {
            if (out_bad_idx) *out_bad_idx = i;
            return -7;
        }

        uint64_t klo = 0ULL;
        uint16_t khi = 0u;
        extract_shifted_xm(xm, w, &klo, &khi);
        uint64_t mix = (klo ^ ((uint64_t)khi << 32)) * 0x9e3779b97f4a7c15ULL;
        out_shards[i] = (uint8_t)((mix >> 56) & 0xffu);
        out_key_lo[i] = klo;
        out_key_hi16[i] = khi;
        out_t[i] = t;
        out_steps[i] = steps;
    }
    return 0;
}

static inline bool entry_lt(RadixEntry131 a, RadixEntry131 b) {
    uint64_t ahi = a.key_hi_rec >> 48;
    uint64_t bhi = b.key_hi_rec >> 48;
    if (ahi != bhi) return ahi < bhi;
    if (a.key_lo != b.key_lo) return a.key_lo < b.key_lo;
    return (a.key_hi_rec & 0x0000ffffffffffffULL) < (b.key_hi_rec & 0x0000ffffffffffffULL);
}

static inline bool entry_eq(RadixEntry131 a, RadixEntry131 b) {
    return a.key_lo == b.key_lo && a.key_hi_rec == b.key_hi_rec;
}

static inline bool entry_same_fp80(RadixEntry131 a, RadixEntry131 b) {
    return a.key_lo == b.key_lo && ((a.key_hi_rec >> 48) == (b.key_hi_rec >> 48));
}

/* 4-way set-associative hot collision cache probe & insert.
 * Empty slots must be initialized to key_hi_rec == UINT64_MAX.
 * cap must be a power of two >= 4. Returns number of candidate pairs found
 * (up to max_pairs stored in out_pairs; returns -1 on invalid args). */
ECCP131_API int64_t eccp131_hot_cache_probe_insert(
    RadixEntry131 *cache,
    size_t cap,
    const uint64_t *key_lo,
    const uint16_t *key_hi16,
    uint64_t base_rec_id,
    size_t count,
    CollisionPair131 *out_pairs,
    size_t max_pairs
) {
    if (!cache || cap < 4u || (cap & (cap - 1u)) != 0u) return -1;
    if (count == 0u) return 0;
    if (!key_lo || !key_hi16 || (max_pairs > 0u && !out_pairs)) return -1;
    if (count > 0x0000ffffffffffffULL || base_rec_id > 0x0000ffffffffffffULL - count) return -1;

    const size_t num_sets = cap >> 2;
    const size_t set_mask = num_sets - 1u;
    size_t found = 0u;

    for (size_t i = 0; i < count; i++) {
        uint64_t klo = key_lo[i];
        uint64_t khi = (uint64_t)key_hi16[i];
        uint64_t rid = base_rec_id + (uint64_t)i;
        uint64_t khr = (khi << 48) | rid;

        uint64_t h = (klo * 0x9e3779b97f4a7c15ULL) ^ ((khi + 1ULL) * 0xbf58476d1ce4e5b9ULL);
        size_t base = ((size_t)(h >> 16) & set_mask) << 2;

        int empty_way = -1;
        int dup_exact = 0;
        for (int way = 0; way < 4; way++) {
            RadixEntry131 cur = cache[base + (size_t)way];
            if (cur.key_hi_rec == UINT64_MAX) {
                if (empty_way < 0) empty_way = way;
                continue;
            }
            if (cur.key_lo == klo && (cur.key_hi_rec >> 48) == khi) {
                uint64_t prev_rid = cur.key_hi_rec & 0x0000ffffffffffffULL;
                if (prev_rid == rid) {
                    dup_exact = 1;
                } else {
                    if (found < max_pairs) {
                        out_pairs[found].rec_id_a = prev_rid;
                        out_pairs[found].rec_id_b = rid;
                    }
                    found++;
                }
            }
        }
        if (!dup_exact) {
            int victim = (empty_way >= 0) ? empty_way : (int)(rid & 3ULL);
            cache[base + (size_t)victim].key_lo = klo;
            cache[base + (size_t)victim].key_hi_rec = khr;
        }
    }
    return (int64_t)found;
}

/* Worst-case O(N) non-recursive 16-byte LSD radix sort on entries[0..n) */
static int radix_sort_entries(RadixEntry131 *entries, size_t n, RadixEntry131 *scratch) {
    if (n <= 1u) return 0;
    if (n <= 32u) {
        /* Insertion sort for tiny deltas */
        for (size_t i = 1u; i < n; i++) {
            RadixEntry131 cur = entries[i];
            size_t j = i;
            while (j > 0u && entry_lt(cur, entries[j - 1u])) {
                entries[j] = entries[j - 1u];
                j--;
            }
            entries[j] = cur;
        }
        return 0;
    }

    /* 16 passes of 8-bit counting sort in exact comparison byte order:
     * bytes 0..5: rec_id48 (bits 0..47 of key_hi_rec)
     * bytes 6..13: key_lo (bits 0..63)
     * bytes 14..15: key_hi16 (bits 48..63 of key_hi_rec) */
    RadixEntry131 *src = entries;
    RadixEntry131 *dst = scratch;
    for (int pass = 0; pass < 16; pass++) {
        size_t cnt[256];
        memset(cnt, 0, sizeof(cnt));
        int use_lo = (pass >= 6 && pass < 14);
        unsigned shift = use_lo ? (unsigned)((pass - 6) * 8)
                                : (unsigned)((pass < 6 ? pass : (pass - 8)) * 8);

        for (size_t i = 0; i < n; i++) {
            uint64_t word = use_lo ? src[i].key_lo : src[i].key_hi_rec;
            uint8_t b = (uint8_t)((word >> shift) & 0xffu);
            cnt[b]++;
        }
        /* Skip pass if all elements share the exact same byte! */
        int trivial = 0;
        for (int b = 0; b < 256; b++) {
            if (cnt[b] == n) {
                trivial = 1;
                break;
            }
        }
        if (trivial) continue;

        size_t sum = 0u;
        for (int b = 0; b < 256; b++) {
            size_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; i++) {
            uint64_t word = use_lo ? src[i].key_lo : src[i].key_hi_rec;
            uint8_t b = (uint8_t)((word >> shift) & 0xffu);
            dst[cnt[b]++] = src[i];
        }
        RadixEntry131 *tmp = src;
        src = dst;
        dst = tmp;
    }
    if (src != entries) {
        memcpy(entries, src, n * sizeof(RadixEntry131));
    }
    return 0;
}

/* Scan an already-sorted, deduplicated shard array[0..uniq) and emit O(k) linear
 * equivalence-class pairs (r_anchor, r_member) for every equal-fp80 run whose newest
 * record ID >= min_new_rec_id. */
ECCP131_API int64_t eccp131_rescan_sorted_shard(
    const RadixEntry131 *entries,
    size_t uniq,
    uint64_t min_new_rec_id,
    CollisionPair131 *out_pairs,
    size_t max_pairs
) {
    if (uniq == 0u) return 0;
    if (!entries || (max_pairs > 0u && !out_pairs)) return -1;

    size_t found = 0u;
    size_t run_start = 0u;
    while (run_start < uniq) {
        size_t run_end = run_start + 1u;
        while (run_end < uniq && entry_same_fp80(entries[run_start], entries[run_end])) {
            run_end++;
        }
        if (run_end - run_start > 1u) {
            uint64_t r_newest = entries[run_end - 1u].key_hi_rec & 0x0000ffffffffffffULL;
            if (r_newest >= min_new_rec_id) {
                uint64_t r_anchor = entries[run_start].key_hi_rec & 0x0000ffffffffffffULL;
                for (size_t b = run_start + 1u; b < run_end; b++) {
                    uint64_t r_b = entries[b].key_hi_rec & 0x0000ffffffffffffULL;
                    if (r_anchor != r_b) {
                        if (found < max_pairs) {
                            out_pairs[found].rec_id_a = r_anchor;
                            out_pairs[found].rec_id_b = r_b;
                        }
                        found++;
                    }
                }
            }
        }
        run_start = run_end;
    }
    return (int64_t)found;
}

/* Sort tail entries[sorted_prefix..n), merge with already-sorted entries[0..sorted_prefix),
 * deduplicate exact duplicate (key_lo, key_hi_rec) entries in-place, and emit all equal-fp80
 * equivalence-class pairs containing at least one newly appended record.
 * Writes the computed min_new_rec_id to *out_min_new_rec_id so an overflow rescan can
 * preserve the exact delta filter without resetting min_new_rec_id to 0. */
ECCP131_API int64_t eccp131_sort_and_scan_shard(
    RadixEntry131 *entries,
    size_t n,
    size_t sorted_prefix,
    size_t *out_unique_count,
    uint64_t *out_min_new_rec_id,
    CollisionPair131 *out_pairs,
    size_t max_pairs
) {
    if (!out_unique_count || !out_min_new_rec_id) return -1;
    *out_unique_count = 0u;
    *out_min_new_rec_id = 0ULL;
    if (n == 0u) return 0;
    if (!entries || sorted_prefix > n || (max_pairs > 0u && !out_pairs)) return -1;
    if (n > SIZE_MAX / sizeof(RadixEntry131)) return -1;

    /* Verify sorted_prefix invariant defensively; fall back to full sort if violated */
    for (size_t i = 1u; i < sorted_prefix; i++) {
        if (entry_lt(entries[i], entries[i - 1u])) {
            sorted_prefix = 0u;
            break;
        }
    }

    uint64_t min_new_rec_id = 0ULL;
    if (sorted_prefix > 0u && sorted_prefix < n) {
        uint64_t max_old_rec_id = 0ULL;
        for (size_t i = 0u; i < sorted_prefix; i++) {
            uint64_t r = entries[i].key_hi_rec & 0x0000ffffffffffffULL;
            if (r > max_old_rec_id) max_old_rec_id = r;
        }
        uint64_t min_tail = UINT64_MAX;
        for (size_t i = sorted_prefix; i < n; i++) {
            uint64_t r = entries[i].key_hi_rec & 0x0000ffffffffffffULL;
            if (r < min_tail) min_tail = r;
        }
        if (min_tail > max_old_rec_id) {
            min_new_rec_id = min_tail;
        }
    }
    *out_min_new_rec_id = min_new_rec_id;

    size_t tail_n = n - sorted_prefix;
    RadixEntry131 *scratch = (RadixEntry131 *)malloc(n * sizeof(RadixEntry131));
    if (!scratch) return -1;

    if (tail_n > 1u) {
        radix_sort_entries(entries + sorted_prefix, tail_n, scratch);
    }

    if (sorted_prefix > 0u && tail_n > 0u) {
        size_t i = 0u;
        size_t j = sorted_prefix;
        size_t k = 0u;
        while (i < sorted_prefix && j < n) {
            if (!entry_lt(entries[j], entries[i])) {
                scratch[k++] = entries[i++];
            } else {
                scratch[k++] = entries[j++];
            }
        }
        while (i < sorted_prefix) scratch[k++] = entries[i++];
        while (j < n) scratch[k++] = entries[j++];
        memcpy(entries, scratch, n * sizeof(RadixEntry131));
    }
    free(scratch);

    /* Deduplicate exact (key_lo, key_hi_rec) entries in-place */
    size_t uniq = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (uniq == 0u || !entry_eq(entries[i], entries[uniq - 1u])) {
            entries[uniq++] = entries[i];
        }
    }
    *out_unique_count = uniq;

    return eccp131_rescan_sorted_shard(entries, uniq, min_new_rec_id, out_pairs, max_pairs);
}

static inline bool u64_sorted_contains(const uint64_t *arr, size_t n, uint64_t target) {
    size_t lo = 0u;
    size_t hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1u);
        uint64_t v = arr[mid];
        if (v == target) return true;
        if (v < target) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

/* Filter tombstoned 48-bit record IDs out of entries[0..n) in-place in O(n log m) C11,
 * writing the updated kept count to *out_kept, the updated sorted_prefix to
 * *out_new_sorted_prefix, and removed record IDs to out_removed_rids (up to max_removed).
 * Returns total number of removed entries (>= 0), or -1 on invalid arguments. */
ECCP131_API int64_t eccp131_filter_pruned_entries(
    RadixEntry131 *entries,
    size_t n,
    size_t sorted_prefix,
    const uint64_t *sorted_pruned_rids,
    size_t n_pruned,
    size_t *out_kept,
    size_t *out_new_sorted_prefix,
    uint64_t *out_removed_rids,
    size_t max_removed
) {
    if (!out_kept || !out_new_sorted_prefix) return -1;
    *out_kept = 0u;
    *out_new_sorted_prefix = 0u;
    if (sorted_prefix > n) return -1;
    if (n == 0u) return 0;
    if (!entries) return -1;
    if (n_pruned == 0u) {
        *out_kept = n;
        *out_new_sorted_prefix = sorted_prefix;
        return 0;
    }
    if (!sorted_pruned_rids || (max_removed > 0u && !out_removed_rids)) return -1;
    for (size_t i = 1u; i < n_pruned; i++) {
        if (sorted_pruned_rids[i] < sorted_pruned_rids[i - 1u]) return -1;
    }

    size_t kept = 0u;
    size_t new_sp = 0u;
    size_t removed = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint64_t rid = entries[i].key_hi_rec & 0x0000ffffffffffffULL;
        if (u64_sorted_contains(sorted_pruned_rids, n_pruned, rid)) {
            if (removed < max_removed) {
                out_removed_rids[removed] = rid;
            }
            removed++;
        } else {
            if (kept != i) {
                entries[kept] = entries[i];
            }
            kept++;
            if (i < sorted_prefix) {
                new_sp = kept;
            }
        }
    }
    *out_kept = kept;
    *out_new_sorted_prefix = new_sp;
    return (int64_t)removed;
}
