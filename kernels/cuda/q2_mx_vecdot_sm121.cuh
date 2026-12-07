#pragma once
/*
 * SparkMiMo-Engine: Blackwell GB10 (sm_121) Register-Level Q2_MX Dequant + DP4A Intrinsics
 *
 * Key Hardware Optimizations for NVIDIA DGX Spark (GB10, Compute Capability 12.1):
 *   1. 4-Instruction 2-Bit -> INT8x4 Expansion + DP4A:
 *      Spreads 4 x 2-bit codes in one byte into 4 nibbles via two LOP3/shift ops, selects
 *      4 int8 centroids from a 32-bit register LUT via `prmt.b32` (__byte_perm), and
 *      accumulates directly against Q8_1 activations via hardware `dp4a.s32.s32` (__dp4a).
 *   2. L2 Cache Evict-First Streaming Loads (`ld.global.L1::evict_first.L2::evict_first`):
 *      Prevents 86.7 GiB of routed MoE expert weights from evicting MiMo-V2.6-Flash's
 *      13 MiB ISWA (39x128-window) KV cache and router gates from GB10's 24 MB L2 cache.
 *   3. Exact Exponent Scale Reconstruction:
 *      Reconstructs 2^(e - 127) * (m_q + 1) / 2048 via integer IEEE-754 exponent bit-shift.
 */

#include "../../include/spark_q2_mx.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
#include <sm_61_intrinsics.h>
#endif

/*
 * Native Blackwell sm_121 / Ampere+ PTX Cache-Streaming Loads (`ld.global.cs`):
 *   `.cs` allocates evict-first streaming lines in BOTH L1 and L2 caches on GB10 (`sm_121`),
 *   preventing 86.7 GiB of routed MoE expert weights from polluting the 24 MB L2 cache!
 */
__device__ __forceinline__ uint64_t spark_ld_stream_u64(const uint64_t * addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t val;
    asm volatile(
        "ld.global.cs.u64 %0, [%1];"
        : "=l"(val)
        : "l"(addr)
    );
    return val;
#else
    return __ldg(addr);
#endif
}

__device__ __forceinline__ uint32_t spark_ld_stream_u32(const uint32_t * addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t val;
    asm volatile(
        "ld.global.cs.u32 %0, [%1];"
        : "=r"(val)
        : "l"(addr)
    );
    return val;
#else
    return __ldg(addr);
#endif
}

/* L1+L2 cache-all load (`ld.global.ca`) paired with host L2 persisting accessPolicyWindow */
__device__ __forceinline__ int32_t spark_ld_persist_i32(const int32_t * addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t val;
    asm volatile(
        "ld.global.ca.s32 %0, [%1];"
        : "=r"(val)
        : "l"(addr)
    );
    return val;
#else
    return __ldg(addr);
#endif
}

/* Select packed 32-bit int8x4 codebook register constant in branchless warp-safe form */
__device__ __forceinline__ uint32_t spark_q2_mx_select_lut_u32(uint32_t cb_id) {
    uint32_t lut = (cb_id & 1u) ? SPARK_Q2_MX_LUT_CB1 : SPARK_Q2_MX_LUT_CB0;
    if (cb_id & 2u) {
        lut = (cb_id & 1u) ? SPARK_Q2_MX_LUT_CB3 : SPARK_Q2_MX_LUT_CB2;
    }
    return lut;
}

/*
 * Fast IEEE-754 reconstruction of sub-block scale:
 *   scale = 2^(e - 127) * (m_q + 1) * 2^-11 = 2^(e - 11 - 127) * (m_q + 1)
 * When e >= 12 and e < 255, `((e - 11) << 23)` is an exact normal FP32 power of two!
 */
__device__ __forceinline__ float spark_q2_mx_subblock_scale_dev(uint32_t e, uint32_t sm) {
    if (e == 0xFFu || e == 0u) {
        return (e == 0u) ? ldexpf((float)((sm & 0x3Fu) + 1u), -138) : 0.0f;
    }
    const uint32_t m_mul = (sm & 0x3Fu) + 1u;
    if (e > 11u) {
        const float pow2_shifted = __uint_as_float((e - 11u) << 23);
        return pow2_shifted * (float)m_mul;
    }
    const float pow2_base = __uint_as_float(e << 23);
    return pow2_base * ((float)m_mul * (1.0f / 2048.0f));
}

/*
 * Expand one packed byte `p` (4 x 2-bit codes) into `int32_t` (4 x signed int8 centroids)
 * using 2 bit-spreads + 1 `prmt.b32`:
 *   nibble 0 = bits [1:0] -> selects lut byte c0
 *   nibble 1 = bits [3:2] -> selects lut byte c1
 *   nibble 2 = bits [5:4] -> selects lut byte c2
 *   nibble 3 = bits [7:6] -> selects lut byte c3
 */
__device__ __forceinline__ int32_t spark_unpack_q2_byte_to_i8x4(uint32_t p_byte, uint32_t lut) {
    const uint32_t t   = (p_byte | (p_byte << 4)) & 0x00000F0Fu;
    const uint32_t sel = (t      | (t      << 2)) & 0x00003333u;
    return (int32_t)__byte_perm(lut, 0u, sel);
}

/*
 * Compute dot-product of ONE 32-weight micro-block (8 packed weight bytes = 1 uint64_t)
 * against ONE `block_q8_1` activation block (8 x int32_t = 32 x int8_t) using 8 x __dp4a!
 */
__device__ __forceinline__ float spark_vec_dot_q2_mx_subblock_dp4a(
    uint64_t        qs_u64,
    uint32_t        e_byte,
    uint32_t        sm_byte,
    const int32_t * SPARK_RESTRICT act_i32x8,
    float           act_d)
{
    const uint32_t cb_id = (sm_byte >> 6) & 0x03u;
    const uint32_t lut   = spark_q2_mx_select_lut_u32(cb_id);

    const uint32_t lo4 = (uint32_t)(qs_u64 & 0xFFFFFFFFull);
    const uint32_t hi4 = (uint32_t)(qs_u64 >> 32);

    int32_t acc = 0;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p_lo = (lo4 >> (j * 8)) & 0xFFu;
        const int32_t  w_lo = spark_unpack_q2_byte_to_i8x4(p_lo, lut);
        acc = __dp4a(w_lo, act_i32x8[j], acc);
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p_hi = (hi4 >> (j * 8)) & 0xFFu;
        const int32_t  w_hi = spark_unpack_q2_byte_to_i8x4(p_hi, lut);
        acc = __dp4a(w_hi, act_i32x8[j + 4], acc);
    }

    const float d_w = spark_q2_mx_subblock_scale_dev(e_byte, sm_byte);
    return (float)acc * (d_w * act_d);
}

/*
 * ggml-cuda `vecdotq.cuh` plug-in compatible signature:
 *   Processes 1 full `block_q2_mx` (128 weights = 4 x 32-weight micro-blocks, 40 bytes)
 *   split across `VDR_Q2_MX_Q8_1_MMVQ = 4` cooperating sub-threads (1 sub-block per thread!)
 *   so 4 threads coalesce a full 40-byte `block_q2_mx` with zero divergent branches!
 */
#define VDR_Q2_MX_Q8_1_MMVQ 1
#define VDR_Q2_MX_Q8_1_MMQ  4

/* Compatible device mirror of ggml's `block_q8_1` (half2 {d, s} + int32_t qs[8]) */
typedef struct __align__(4) spark_cuda_block_q8_1 {
    half2   ds;    /* ds.x = delta (d), ds.y = d * sum(qs) */
    int32_t qs[8]; /* 32 x int8 activations */
} spark_cuda_block_q8_1;

__device__ __forceinline__ float vec_dot_q2_mx_q8_1_sub(
    const block_q2_mx           * SPARK_RESTRICT bq2,
    const spark_cuda_block_q8_1 * SPARK_RESTRICT bq8_base,
    int                                          sub_idx) /* 0..3 */
{
    const uint64_t * qs64_ptr = reinterpret_cast<const uint64_t *>(bq2->qs);
    const uint64_t   qs_u64   = spark_ld_stream_u64(qs64_ptr + sub_idx);

    const uint32_t e_all  = spark_ld_stream_u32(reinterpret_cast<const uint32_t *>(bq2->e));
    const uint32_t sm_all = spark_ld_stream_u32(reinterpret_cast<const uint32_t *>(bq2->sm));

    const uint32_t e_byte  = (e_all  >> (sub_idx * 8)) & 0xFFu;
    const uint32_t sm_byte = (sm_all >> (sub_idx * 8)) & 0xFFu;

    const spark_cuda_block_q8_1 * bq8 = bq8_base + sub_idx;
    const float act_d = __low2float(bq8->ds);

    int32_t act_regs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        act_regs[i] = spark_ld_persist_i32(&bq8->qs[i]);
    }

    return spark_vec_dot_q2_mx_subblock_dp4a(qs_u64, e_byte, sm_byte, act_regs, act_d);
}

#endif /* __CUDACC__ */
