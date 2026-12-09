/*
 * SparkMiMo-Engine: Blackwell GB10 (sm_121) Fused MoE `mul_mat_id` MMVQ, Prefill MMQ & Tensor-Core Dequant Kernels
 *
 * Tailored specifically for:
 *   - Xiaomi MiMo-V2.6-Flash-MOPD (256 routed experts, top-8 active per token, Q2_MX weights)
 *   - NVIDIA DGX Spark (GB10 sm_121a, 6144 CUDA cores, 24 MB L2 cache, 273 GB/s 128GB UMA)
 *
 * Three Complete Execution Paths:
 *   1. `spark_q2_mx_mul_mat_id_mmvq_sm121_kernel` (Decode & DFlash/MTP Verification, n_tokens = 1..16):
 *      - CUDA-Graph safe (`needs_sync == false`, zero host-device synchronization!).
 *      - Dynamically coalesces multiple speculative/concurrent tokens routed to the SAME expert
 *        so each `block_q2_mx` streamed via `ld.global.cs` (L1+L2 evict-first) is unpacked ONCE
 *        in registers and multiplied against all matching tokens via hardware `__dp4a`.
 *   2. `spark_q2_mx_mul_mat_mmq_prefill_sm121_kernel` (Dense / Shared `mul_mat` Prefill):
 *      - Shared-memory tiled 16x16 multi-token `__dp4a` matrix multiplication.
 *   3. `spark_dequantize_row_q2_mx_{fp16,bf16,fp32}_cuda` (Plugged into `ggml-cuda/convert.cu`):
 *      - Enables `ggml_cuda_mul_mat_cublas` and expert-sorted large-batch (`ubatch = 512..2048`)
 *        cold-prompt prefill to leverage Blackwell 5th-Gen FP16/BF16 Tensor Cores (`cuBLASLt`)!
 */

#include "q2_mx_vecdot_sm121.cuh"
#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_bf16.h>

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

__device__ __forceinline__ float spark_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset, WARP_SIZE);
    }
    return v;
}

#define SPARK_MMVQ_WARPS_PER_BLOCK 4
#define SPARK_MMVQ_MAX_GROUP_SLOTS 16

__global__ void __launch_bounds__(WARP_SIZE * SPARK_MMVQ_WARPS_PER_BLOCK, 4)
spark_q2_mx_mul_mat_id_mmvq_sm121_kernel(
    const uint8_t               * SPARK_RESTRICT experts_q2,
    size_t                                       expert_stride_b,
    size_t                                       row_stride_b,
    const spark_cuda_block_q8_1 * SPARK_RESTRICT acts_q8_1,
    size_t                                       act_tok_stride,
    size_t                                       act_exp_stride,
    const int32_t               * SPARK_RESTRICT selected_experts,
    int                                          ids_stride,      /* ids->nb[1] / sizeof(int32_t) */
    float                       * SPARK_RESTRICT dst,
    size_t                                       dst_exp_stride,  /* dst->nb[1] / sizeof(float) */
    size_t                                       dst_tok_stride,  /* dst->nb[2] / sizeof(float) */
    int                                          n_in,
    int                                          n_out,
    int                                          n_tokens,
    int                                          top_k)
{
    const int total_slots = n_tokens * top_k;
    const int slot_0      = (int)blockIdx.y;
    if (slot_0 >= total_slots) return;

    const int tok_0        = slot_0 / top_k;
    const int k_0          = slot_0 % top_k;
    const int target_expert = selected_experts[(size_t)tok_0 * (size_t)ids_stride + k_0];
    if (target_expert < 0) return;

    /* Dynamic same-expert coalescing: earlier slot claiming `target_expert` handles all matches */
    for (int prev = 0; prev < slot_0; ++prev) {
        const int p_tok = prev / top_k;
        const int p_k   = prev % top_k;
        if (selected_experts[(size_t)p_tok * (size_t)ids_stride + p_k] == target_expert) {
            return;
        }
    }

    __shared__ int s_matched_slots[SPARK_MMVQ_MAX_GROUP_SLOTS];
    __shared__ int s_num_matched;

    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int count = 0;
        for (int s = slot_0; s < total_slots && count < SPARK_MMVQ_MAX_GROUP_SLOTS; ++s) {
            const int s_tok = s / top_k;
            const int s_k   = s % top_k;
            if (selected_experts[(size_t)s_tok * (size_t)ids_stride + s_k] == target_expert) {
                s_matched_slots[count++] = s;
            }
        }
        s_num_matched = count;
    }
    __syncthreads();

    const int num_matched = s_num_matched;
    const int warp_id     = tid / WARP_SIZE;
    const int lane_id     = tid % WARP_SIZE;
    const int row         = (int)blockIdx.x * SPARK_MMVQ_WARPS_PER_BLOCK + warp_id;

    if (row >= n_out) return;

    const int nb_q2      = n_in / QK_Q2_MX;
    const int total_subs = nb_q2 * Q2_MX_NSUB;

    const block_q2_mx * row_weights = reinterpret_cast<const block_q2_mx *>(
        experts_q2 + (size_t)target_expert * expert_stride_b + (size_t)row * row_stride_b
    );

    float acc_slots[SPARK_MMVQ_MAX_GROUP_SLOTS];
    #pragma unroll
    for (int m = 0; m < SPARK_MMVQ_MAX_GROUP_SLOTS; ++m) {
        acc_slots[m] = 0.0f;
    }

    for (int sub_global = lane_id; sub_global < total_subs; sub_global += WARP_SIZE) {
        const int b_idx   = sub_global >> 2;
        const int sub_idx = sub_global & 3;

        const block_q2_mx * bq2 = &row_weights[b_idx];
        const uint64_t qs_u64 = spark_ld_stream_u64(
            reinterpret_cast<const uint64_t *>(bq2->qs) + sub_idx
        );
        const uint32_t e_all  = spark_ld_stream_u32(reinterpret_cast<const uint32_t *>(bq2->e));
        const uint32_t sm_all = spark_ld_stream_u32(reinterpret_cast<const uint32_t *>(bq2->sm));

        const uint32_t e_byte  = (e_all  >> (sub_idx * 8)) & 0xFFu;
        const uint32_t sm_byte = (sm_all >> (sub_idx * 8)) & 0xFFu;
        const uint32_t lut     = spark_q2_mx_select_lut_u32((sm_byte >> 6) & 0x03u);
        const float    d_w     = spark_q2_mx_subblock_scale_dev(e_byte, sm_byte);

        const uint32_t lo4 = (uint32_t)(qs_u64 & 0xFFFFFFFFull);
        const uint32_t hi4 = (uint32_t)(qs_u64 >> 32);
        int32_t w_i8x4[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_i8x4[j]     = spark_unpack_q2_byte_to_i8x4((lo4 >> (j * 8)) & 0xFFu, lut);
            w_i8x4[j + 4] = spark_unpack_q2_byte_to_i8x4((hi4 >> (j * 8)) & 0xFFu, lut);
        }

        for (int m = 0; m < num_matched; ++m) {
            const int s_flat = s_matched_slots[m];
            const int tok    = s_flat / top_k;
            const int k_slot = s_flat % top_k;

            const spark_cuda_block_q8_1 * bq8 = acts_q8_1
                + (size_t)tok    * act_tok_stride
                + (size_t)k_slot * act_exp_stride
                + sub_global;

            const float act_d = __low2float(bq8->ds);
            int32_t dot_i32 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t a4 = spark_ld_persist_i32(&bq8->qs[j]);
                dot_i32 = __dp4a(w_i8x4[j], a4, dot_i32);
            }
            acc_slots[m] += (float)dot_i32 * (d_w * act_d);
        }
    }

    for (int m = 0; m < num_matched; ++m) {
        const float sum_row = spark_warp_reduce_sum(acc_slots[m]);
        if (lane_id == 0) {
            const int s_flat = s_matched_slots[m];
            const int tok    = s_flat / top_k;
            const int k_slot = s_flat % top_k;
            dst[(size_t)tok * dst_tok_stride + (size_t)k_slot * dst_exp_stride + (size_t)row] = sum_row;
        }
    }
}

#define SPARK_MMQ_TILE_ROWS 16
#define SPARK_MMQ_TILE_TOKS 16

__global__ void __launch_bounds__(256, 2)
spark_q2_mx_mul_mat_mmq_prefill_sm121_kernel(
    const uint8_t               * SPARK_RESTRICT weights_q2_bytes,
    size_t                                       row_stride_b,
    const spark_cuda_block_q8_1 * SPARK_RESTRICT acts_q8_1,
    size_t                                       act_tok_stride,
    float                       * SPARK_RESTRICT dst,
    size_t                                       dst_col_stride,
    int                                          n_in,
    int                                          n_out,
    int                                          n_tokens)
{
    __shared__ int32_t s_act_qs[SPARK_MMQ_TILE_TOKS][32][8];
    __shared__ float   s_act_d [SPARK_MMQ_TILE_TOKS][32];

    const int tid      = (int)threadIdx.x;
    const int warp_id  = tid / WARP_SIZE;
    const int lane_id  = tid % WARP_SIZE;

    const int row_base = (int)blockIdx.x * SPARK_MMQ_TILE_ROWS;
    const int tok_base = (int)blockIdx.y * SPARK_MMQ_TILE_TOKS;

    const int nb_q2      = n_in / QK_Q2_MX;
    const int total_subs = nb_q2 * Q2_MX_NSUB;

    float acc[2][SPARK_MMQ_TILE_TOKS];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int t = 0; t < SPARK_MMQ_TILE_TOKS; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int k_sub_base = 0; k_sub_base < total_subs; k_sub_base += 32) {
        for (int idx = tid; idx < SPARK_MMQ_TILE_TOKS * 32; idx += 256) {
            const int t_local = idx / 32;
            const int s_local = idx % 32;
            const int tok_g   = tok_base + t_local;
            const int sub_g   = k_sub_base + s_local;

            if (tok_g < n_tokens && sub_g < total_subs) {
                const spark_cuda_block_q8_1 * bq8 = &acts_q8_1[(size_t)tok_g * act_tok_stride + (size_t)sub_g];
                s_act_d[t_local][s_local] = __low2float(bq8->ds);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_act_qs[t_local][s_local][j] = bq8->qs[j];
                }
            } else {
                s_act_d[t_local][s_local] = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_act_qs[t_local][s_local][j] = 0;
                }
            }
        }
        __syncthreads();

        const int sub_g = k_sub_base + lane_id;
        if (sub_g < total_subs) {
            const int b_idx   = sub_g >> 2;
            const int sub_idx = sub_g & 3;

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row_g = row_base + warp_id * 2 + r;
                if (row_g < n_out) {
                    const block_q2_mx * row_ptr = reinterpret_cast<const block_q2_mx *>(
                        weights_q2_bytes + (size_t)row_g * row_stride_b
                    );
                    const block_q2_mx * bq2 = &row_ptr[b_idx];
                    const uint64_t qs_u64 = spark_ld_stream_u64(
                        reinterpret_cast<const uint64_t *>(bq2->qs) + sub_idx
                    );
                    const uint32_t e_byte  = (spark_ld_stream_u32(reinterpret_cast<const uint32_t *>(bq2->e))  >> (sub_idx * 8)) & 0xFFu;
                    const uint32_t sm_byte = (spark_ld_stream_u32(reinterpret_cast<const uint32_t *>(bq2->sm)) >> (sub_idx * 8)) & 0xFFu;
                    const uint32_t lut     = spark_q2_mx_select_lut_u32((sm_byte >> 6) & 0x03u);
                    const float    d_w     = spark_q2_mx_subblock_scale_dev(e_byte, sm_byte);

                    const uint32_t lo4 = (uint32_t)(qs_u64 & 0xFFFFFFFFull);
                    const uint32_t hi4 = (uint32_t)(qs_u64 >> 32);
                    int32_t w_i8x4[8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w_i8x4[j]     = spark_unpack_q2_byte_to_i8x4((lo4 >> (j * 8)) & 0xFFu, lut);
                        w_i8x4[j + 4] = spark_unpack_q2_byte_to_i8x4((hi4 >> (j * 8)) & 0xFFu, lut);
                    }

                    #pragma unroll
                    for (int t = 0; t < SPARK_MMQ_TILE_TOKS; ++t) {
                        if (tok_base + t < n_tokens) {
                            int32_t dot_i32 = 0;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                dot_i32 = __dp4a(w_i8x4[j], s_act_qs[t][lane_id][j], dot_i32);
                            }
                            acc[r][t] += (float)dot_i32 * (d_w * s_act_d[t][lane_id]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_g = row_base + warp_id * 2 + r;
        if (row_g < n_out) {
            for (int t = 0; t < SPARK_MMQ_TILE_TOKS; ++t) {
                const int tok_g = tok_base + t;
                if (tok_g < n_tokens) {
                    const float sum_val = spark_warp_reduce_sum(acc[r][t]);
                    if (lane_id == 0) {
                        dst[(size_t)tok_g * dst_col_stride + (size_t)row_g] = sum_val;
                    }
                }
            }
        }
    }
}

/*
 * Path 3: Fast GPU Dequantize Kernel for `ggml-cuda/convert.cu` (`to_fp16_cuda_t` / `to_bf16_cuda_t` / `to_fp32_cuda_t`)
 *   1 warp (32 lanes) unpacks 1 `block_q2_mx` (128 weights = 4 elements per thread) directly
 *   into FP16 / BF16 / FP32 for Blackwell 5th-Gen Tensor Core `cuBLASLt` large-batch prefill!
 */
template <typename dst_t>
__device__ __forceinline__ dst_t spark_cast_val(float v);

template <>
__device__ __forceinline__ float spark_cast_val<float>(float v) { return v; }

template <>
__device__ __forceinline__ half spark_cast_val<half>(float v) { return __float2half(v); }

template <>
__device__ __forceinline__ __nv_bfloat16 spark_cast_val<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <typename dst_t>
__global__ void spark_dequantize_q2_mx_kernel(
    const block_q2_mx * SPARK_RESTRICT x,
    dst_t             * SPARK_RESTRICT y,
    int64_t                            nb_blocks)
{
    const int64_t b = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= nb_blocks) return;

    const int lane = (int)threadIdx.x; /* 0..31 -> 32 packed bytes in block_q2_mx.qs[32]! */
    const int sub  = lane >> 3;        /* 0..3 (each 8 bytes = 1 sub-block of 32 weights) */

    const uint8_t p_byte  = x[b].qs[lane];
    const uint8_t e_byte  = x[b].e[sub];
    const uint8_t sm_byte = x[b].sm[sub];

    const uint32_t lut = spark_q2_mx_select_lut_u32((sm_byte >> 6) & 0x03u);
    const float    d   = spark_q2_mx_subblock_scale_dev(e_byte, sm_byte);
    const int32_t  w4  = spark_unpack_q2_byte_to_i8x4((uint32_t)p_byte, lut);

    dst_t * out4 = y + b * QK_Q2_MX + (int64_t)lane * 4;
    out4[0] = spark_cast_val<dst_t>((float)((int8_t)((w4 >>  0) & 0xFF)) * d);
    out4[1] = spark_cast_val<dst_t>((float)((int8_t)((w4 >>  8) & 0xFF)) * d);
    out4[2] = spark_cast_val<dst_t>((float)((int8_t)((w4 >> 16) & 0xFF)) * d);
    out4[3] = spark_cast_val<dst_t>((float)((int8_t)((w4 >> 24) & 0xFF)) * d);
}

extern "C" void spark_dequantize_row_q2_mx_fp32_cuda(const void * vx, float * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_Q2_MX;
    const dim3 block(32, 8, 1);
    const dim3 grid((unsigned int)((nb + 7) / 8), 1, 1);
    spark_dequantize_q2_mx_kernel<float><<<grid, block, 0, stream>>>(
        static_cast<const block_q2_mx *>(vx), y, nb
    );
}

extern "C" void spark_dequantize_row_q2_mx_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_Q2_MX;
    const dim3 block(32, 8, 1);
    const dim3 grid((unsigned int)((nb + 7) / 8), 1, 1);
    spark_dequantize_q2_mx_kernel<half><<<grid, block, 0, stream>>>(
        static_cast<const block_q2_mx *>(vx), y, nb
    );
}

extern "C" void spark_dequantize_row_q2_mx_bf16_cuda(const void * vx, __nv_bfloat16 * y, int64_t k, cudaStream_t stream) {
    const int64_t nb = k / QK_Q2_MX;
    const dim3 block(32, 8, 1);
    const dim3 grid((unsigned int)((nb + 7) / 8), 1, 1);
    spark_dequantize_q2_mx_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
        static_cast<const block_q2_mx *>(vx), y, nb
    );
}

/* Host C-API launchers wired into ggml-cuda backend (`ggml_cuda_mul_mat` / `ggml_cuda_mul_mat_id`) */
extern "C" void spark_cuda_launch_q2_mx_mul_mat_id(
    const void    * experts_q2,
    size_t          expert_stride_b,
    size_t          row_stride_b,
    const void    * acts_q8_1,
    size_t          act_tok_stride,
    size_t          act_exp_stride,
    const int32_t * selected_experts,
    int             ids_stride,
    float         * dst,
    size_t          dst_exp_stride,
    size_t          dst_tok_stride,
    int             n_in,
    int             n_out,
    int             n_tokens,
    int             top_k,
    cudaStream_t    stream)
{
    const dim3 block(WARP_SIZE * SPARK_MMVQ_WARPS_PER_BLOCK, 1, 1);
    const dim3 grid(
        (unsigned int)((n_out + SPARK_MMVQ_WARPS_PER_BLOCK - 1) / SPARK_MMVQ_WARPS_PER_BLOCK),
        (unsigned int)(n_tokens * top_k),
        1
    );
    spark_q2_mx_mul_mat_id_mmvq_sm121_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t *>(experts_q2),
        expert_stride_b,
        row_stride_b,
        static_cast<const spark_cuda_block_q8_1 *>(acts_q8_1),
        act_tok_stride,
        act_exp_stride,
        selected_experts,
        ids_stride,
        dst,
        dst_exp_stride,
        dst_tok_stride,
        n_in,
        n_out,
        n_tokens,
        top_k
    );
}

extern "C" void spark_cuda_launch_q2_mx_mmq_prefill(
    const void * weights_q2,
    size_t       row_stride_b,
    const void * acts_q8_1,
    size_t       act_tok_stride,
    float      * dst,
    size_t       dst_col_stride,
    int          n_in,
    int          n_out,
    int          n_tokens,
    cudaStream_t stream)
{
    const size_t eff_act_stride = (act_tok_stride > 0) ? act_tok_stride : (size_t)(n_in / QK_MXFP4_MICRO);
    const dim3 block(256, 1, 1);
    const dim3 grid(
        (unsigned int)((n_out    + SPARK_MMQ_TILE_ROWS - 1) / SPARK_MMQ_TILE_ROWS),
        (unsigned int)((n_tokens + SPARK_MMQ_TILE_TOKS - 1) / SPARK_MMQ_TILE_TOKS),
        1
    );
    spark_q2_mx_mul_mat_mmq_prefill_sm121_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t *>(weights_q2),
        row_stride_b,
        static_cast<const spark_cuda_block_q8_1 *>(acts_q8_1),
        eff_act_stride,
        dst,
        dst_col_stride,
        n_in,
        n_out,
        n_tokens
    );
}

#endif /* __CUDACC__ */
