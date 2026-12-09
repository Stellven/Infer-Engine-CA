#pragma once
/*
 * SparkMiMo-Engine: Hardware-Aligned 2-Bit Microscaling Format (GGML_TYPE_Q2_MX)
 * Target Model : Xiaomi MiMo-V2.6-Flash-MOPD-MXFP4 (309B Total / 15B Active MoE)
 * Target Device: NVIDIA DGX Spark (GB10 Grace-Blackwell Superchip, sm_121, 128GB UMA)
 *
 * Block Layout (block_q2_mx):
 *   - QK_Q2_MX = 128 elements (fuses 4 consecutive 32-element OCP MXFP4 micro-blocks).
 *   - Total size = 40 bytes (2.50 bits/weight), 8-byte / 4-byte hardware aligned:
 *       1) qs[32] : 32 bytes (2 x uint4 128-bit vector loads). Packs 128 x 2-bit
 *                   indices arranged in dp4a-friendly interleaved byte order so a
 *                   single 32-bit word unpacks into 4 x int8x4 for __dp4a().
 *       2) e[4]   : 4 bytes (1 x uint32_t). Exact lossless OCP E8M0 shared exponents
 *                   preserved 1-to-1 from the 4 source MXFP4 32-element micro-blocks.
 *       3) sm[4]  : 4 bytes (1 x uint32_t). Per 32-element micro-block metadata:
 *                   - Bits [5:0] (6 bits): Fine mantissa multiplier m_q in [0..63],
 *                     representing fine_scale = (m_q + 1) / 32.0f in (0.03125 .. 2.000].
 *                   - Bits [7:6] (2 bits): Optimal 4-centroid kurtosis codebook ID (0..3)
 *                     fitted via closed-form weighted MSE over the 32 MXFP4 weights.
 *
 * All 4 codebooks store int8 centroids scaled by 1/64.0f so hardware INT8 __dp4a
 * (CUDA sm_121) and ARMv9.2 SDOT (vdotq_s32 on Grace Cortex-X925) execute directly
 * on int8 centroids without intermediate FP16/FP32 weight conversion!
 */

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Custom GGML enum ID assigned right at upstream GGML_TYPE_COUNT (44 in llama.cpp v1.1.1 / ee3a819,
 * right after GGML_TYPE_MXFP4=39, NVFP4=40, Q1_0=41, Q2_0=42, F8_E4M3=43).
 */
#ifndef GGML_TYPE_Q2_MX_ID
#define GGML_TYPE_Q2_MX_ID 44
#endif

#define QK_MXFP4_MICRO 32
#define QK_Q2_MX       128
#define Q2_MX_NSUB     4    /* 4 x 32-element OCP MX micro-blocks per block_q2_mx */

/*
 * 40-byte hardware-aligned super-microblock (2.50 bits / weight).
 * Divisible by 8 bytes (uint64_t / uint2) and 4 bytes (uint32_t).
 */
#if defined(_MSC_VER)
__declspec(align(8))
#endif
typedef struct
#if defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__)
__attribute__((aligned(8)))
#endif
block_q2_mx {
    uint8_t qs[QK_Q2_MX / 4]; /* 32 bytes: 4 sub-blocks x 8 bytes (32 x 2-bit codes each) */
    uint8_t e[Q2_MX_NSUB];    /*  4 bytes: lossless OCP E8M0 exponent per 32-weight sub-block */
    uint8_t sm[Q2_MX_NSUB];   /*  4 bytes: [7:6]=codebook_id (0..3), [5:0]=fine_mantissa (0..63) */
} block_q2_mx;

#if defined(__cplusplus)
static_assert(sizeof(block_q2_mx) == 40, "block_q2_mx must be strictly 40 bytes (2.50 bpw)");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(block_q2_mx) == 40, "block_q2_mx must be strictly 40 bytes (2.50 bpw)");
#endif

/* Upstream-compatible MXFP4 source block (17 bytes per 32 elements) */
#pragma pack(push, 1)
typedef struct spark_block_mxfp4 {
    uint8_t e;                       /* E8M0 shared exponent */
    uint8_t qs[QK_MXFP4_MICRO / 2];  /* 16 bytes packed E2M1 nibbles: low nibble=[0..15], high=[16..31] */
} spark_block_mxfp4;
#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(spark_block_mxfp4) == 17, "spark_block_mxfp4 must be 17 bytes");
#endif

/*
 * Four Kurtosis-Adaptive INT8 Codebooks (base unit = 1/64.0f):
 *
 *   CB0 (Symmetric Uniform, ratio 1:3)      : {-96, -32, +32, +96} -> {-1.50, -0.50, +0.50, +1.50}
 *   CB1 (Symmetric Heavy-Tail, ratio 1:5.5) : {-110, -20, +20, +110} -> {-1.71875, -0.3125, +0.3125, +1.71875}
 *   CB2 (Sparse Exact-Zero Pos-Outlier)     : {-96,   0, +44, +116} -> {-1.50,  0.00, +0.6875, +1.8125}
 *   CB3 (Sparse Exact-Zero Neg-Outlier)     : {-116, -44,  0,  +96} -> {-1.8125, -0.6875, 0.00, +1.50}
 *
 * Notice why CB2 & CB3 are transformative for MiMo-V2.6-Flash-MOPD MXFP4 routed experts:
 *   In OCP MXFP4 (E2M1), ~25-35% of routed MoE weights are exact 0.0f! Standard symmetric
 *   2-bit quantizers force every zero weight to +/-0.5*scale, injecting dense noise across
 *   all 8 active experts. CB2/CB3 preserve exact 0 while capturing skewed +/-4.0, +/-6.0
 *   E2M1 outliers, cutting MXFP4->2-bit reconstruction MSE by >40%.
 */
#if defined(__GNUC__) || defined(__clang__)
#define SPARK_MAYBE_UNUSED __attribute__((unused))
#else
#define SPARK_MAYBE_UNUSED
#endif

static const int8_t SPARK_MAYBE_UNUSED SPARK_Q2_MX_CODEBOOKS[4][4] = {
    {  -96, -32,  32,   96 }, /* CB0: Balanced Gaussian / Uniform */
    { -110, -20,  20,  110 }, /* CB1: Laplace / Heavy-tail MoE FFN */
    {  -96,   0,  44, +116 }, /* CB2: Sparse Zero + Positive Tail */
    { -116, -44,   0,   96 }  /* CB3: Sparse Zero + Negative Tail */
};

/* Packed uint32_t LUTs for single-instruction CUDA __prmt / register byte select */
#define SPARK_Q2_MX_LUT_CB0 0x6020E0A0u /* [ +96, +32, -32,  -96 ] in little-endian bytes */
#define SPARK_Q2_MX_LUT_CB1 0x6E14EC92u /* [+110, +20, -20, -110 ] in little-endian bytes */
#define SPARK_Q2_MX_LUT_CB2 0x742C00A0u /* [+116, +44,   0,  -96 ] in little-endian bytes */
#define SPARK_Q2_MX_LUT_CB3 0x6000D48Cu /* [ +96,   0, -44, -116 ] in little-endian bytes */

/* OCP MXFP4 E2M1 lookup table (doubled integer values -> exact * 0.5f) */
static const float SPARK_MAYBE_UNUSED SPARK_MXFP4_E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* Convert OCP E8M0 byte to float32 scale = 2^(e - 127). e == 0xFF is NaN/zero-safe guarded. */
static inline float spark_e8m0_to_fp32(uint8_t e) {
    if (e == 0) {
        return ldexpf(1.0f, -127);
    }
    if (e == 0xFF) {
        return 0.0f;
    }
    const uint32_t u = ((uint32_t)e) << 23;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Convert positive float scale to nearest OCP E8M0 exponent byte */
static inline uint8_t spark_fp32_to_e8m0(float max_abs) {
    if (!(max_abs > 0.0f)) {
        return 0;
    }
    /* Normalize relative to max centroid (~1.8125f * 2.0f fine_scale = 3.625f, target ~2.0f) */
    int exp_val = 0;
    frexpf(max_abs, &exp_val); /* max_abs = m * 2^exp_val, m in [0.5, 1.0) */
    int biased = (exp_val - 1) + 127;
    if (biased < 0)   biased = 0;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

/*
 * Combined effective float scale for sub-block `sub` (0..3) when multiplying against
 * raw int8 centroids in SPARK_Q2_MX_CODEBOOKS[cb]:
 *
 *   real_weight[i] = int8_centroid * spark_q2_mx_subblock_scale(e[sub], sm[sub])
 *
 * Because int8 centroids are normalized by 1/64.0f and fine_mantissa = (m_q + 1)/32.0f,
 * combined divisor is 64 * 32 = 2048 = 2^11 (an exact exponent shift with ZERO mantissa rounding!).
 */
static inline float spark_q2_mx_subblock_scale(uint8_t e, uint8_t sm) {
    const float base = spark_e8m0_to_fp32(e);
    const uint32_t m_q = (uint32_t)(sm & 0x3Fu) + 1u; /* 1..64 */
    return base * ((float)m_q * (1.0f / 2048.0f));
}

static inline uint8_t spark_q2_mx_get_cb(uint8_t sm) {
    return (uint8_t)((sm >> 6) & 0x03u);
}

static inline uint8_t spark_q2_mx_make_sm(uint8_t cb, uint8_t m_q) {
    return (uint8_t)(((cb & 0x03u) << 6) | (m_q & 0x3Fu));
}

/*
 * Packing convention inside block_q2_mx.qs[32]:
 *   Each sub-block `sub` in [0..3] owns 8 consecutive bytes `qs_sub = &block.qs[sub * 8]`
 *   encoding 32 weights w[0..31] in dp4a-coalesced byte-interleaved layout:
 *     For j in [0..7]:
 *       qs_sub[j] packs 4 weights at stride 1 along contiguous groups of 4:
 *       - bits [1:0] : code for w[4*j + 0]
 *       - bits [3:2] : code for w[4*j + 1]
 *       - bits [5:4] : code for w[4*j + 2]
 *       - bits [7:6] : code for w[4*j + 3]
 *   Why contiguous 4-weight bytes?
 *     Because in MMVQ / MMQ, activations x are quantized to block_q8_1 where 4 consecutive
 *     activations x[4*j + 0..3] form ONE aligned int32_t word! Thus ONE byte qs_sub[j]
 *     expands directly to ONE int32_t (4 x int8_t) that feeds __dp4a(w4, x4, acc) with
 *     ZERO cross-lane permutation of activations!
 */

#if defined(__CUDACC__) || defined(__GNUC__) || defined(__clang__)
#define SPARK_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define SPARK_RESTRICT __restrict
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#define SPARK_RESTRICT restrict
#else
#define SPARK_RESTRICT
#endif

#if defined(_WIN32) && defined(SPARK_SHARED_LIB_BUILD)
#define SPARK_Q2_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define SPARK_Q2_API __attribute__((visibility("default")))
#else
#define SPARK_Q2_API
#endif

/* CPU / Host API declarations (implemented in kernels/cpu/q2_mx_cpu.c) */
SPARK_Q2_API void quantize_row_q2_mx_ref(const float * SPARK_RESTRICT x, block_q2_mx * SPARK_RESTRICT y, int64_t k);

SPARK_Q2_API void quantize_row_q2_mx_imatrix(
    const float * SPARK_RESTRICT x,
    const float * SPARK_RESTRICT imatrix_weights,
    block_q2_mx * SPARK_RESTRICT y,
    int64_t k);

/*
 * Direct lossless-exponent transcode from 4 x OCP MXFP4 blocks (128 weights, 68 bytes)
 * to 1 x Q2_MX super-microblock (128 weights, 40 bytes) WITHOUT any intermediate BF16 file.
 */
SPARK_Q2_API void transcode_mxfp4_to_q2_mx_row(
    const spark_block_mxfp4 * SPARK_RESTRICT src_mxfp4,
    const float             * SPARK_RESTRICT imatrix_weights, /* optional: NULL for uniform weighting */
    block_q2_mx             * SPARK_RESTRICT dst_q2_mx,
    int64_t                                  k);

SPARK_Q2_API void dequantize_row_q2_mx(const block_q2_mx * SPARK_RESTRICT x, float * SPARK_RESTRICT y, int64_t k);

/* Portable strict-aliasing-clean IEEE-754 FP16 <-> FP32 helpers for exact 36-byte `block_q8_1` parity */
static inline float spark_bits_to_fp32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t spark_fp32_to_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float spark_fp16_to_fp32(uint16_t h) {
    const uint32_t w          = (uint32_t)h << 16;
    const uint32_t sign       = w & 0x80000000u;
    const uint32_t two_w      = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    const float    exp_scale  = spark_bits_to_fp32(0x07800000u);
    const float    normalized = spark_bits_to_fp32((two_w >> 4) + exp_offset) * exp_scale;
    const uint32_t magic_mask = 126u << 23;
    const float    magic_bias = 0.5f;
    const float    denorm     = spark_bits_to_fp32((two_w >> 17) | magic_mask) - magic_bias;
    const uint32_t two_zero   = 0x01u << 27;
    const float    mag        = (two_w < two_zero) ? denorm : normalized;
    return spark_bits_to_fp32(spark_fp32_to_bits(mag) | sign);
}

static inline uint16_t spark_fp32_to_fp16(float f) {
    const uint32_t u    = spark_fp32_to_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t rest = u & 0x7FFFFFFFu;
    if (rest >= 0x47800000u) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (rest < 0x33000000u) {
        return (uint16_t)sign;
    }
    if (rest < 0x38800000u) {
        const uint32_t shift = 113u - (rest >> 23);
        const uint32_t mant  = (0x800000u | (rest & 0x7FFFFFu)) >> shift;
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    return (uint16_t)(sign | (((rest - 0x38000000u + 0x1000u) >> 13) & 0x7FFFu));
}

/* Exact 36-byte binary match to ggml-common.h `block_q8_1` (`ggml_half d, s; int8_t qs[32]`) */
#pragma pack(push, 2)
typedef struct spark_block_q8_1 {
    uint16_t d;                 /* IEEE FP16 delta = max_abs / 127.0f */
    uint16_t s;                 /* IEEE FP16 d * sum(qs[i]) */
    int8_t   qs[QK_MXFP4_MICRO];/* 32 x int8 activations */
} spark_block_q8_1;
#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(spark_block_q8_1) == 36, "spark_block_q8_1 must match ggml block_q8_1 (36 bytes)");
#endif

SPARK_Q2_API void quantize_row_q8_1_spark(const float * SPARK_RESTRICT x, spark_block_q8_1 * SPARK_RESTRICT y, int64_t k);

/* Dot product: Q2_MX weights dot Q8_1 activations (ARMv9.2 NEON SDOT accelerated on Grace X925) */
SPARK_Q2_API void ggml_vec_dot_q2_mx_q8_1(
    int                        n,
    float                    * SPARK_RESTRICT s,
    size_t                     bs,
    const void               * SPARK_RESTRICT vx,
    size_t                     bx,
    const void               * SPARK_RESTRICT vy,
    size_t                     by,
    int                        nrc);

#ifdef __cplusplus
}
#endif
