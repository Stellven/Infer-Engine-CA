/*
 * SparkMiMo-Engine: Blackwell GB10 (sm_121) Fused MoE `mul_mat_id` MMVQ & Prefill MMQ Kernels
 *
 * Tailored specifically for:
 *   - Xiaomi MiMo-V2.6-Flash-MOPD (256 routed experts, top-8 active per token, Q2_MX weights)
 *   - NVIDIA DGX Spark (GB10 sm_121, 6144 CUDA cores, 24 MB L2 cache, 273 GB/s 128GB UMA)
 *
 * Dual Execution Fast-Paths:
 *   1. `spark_q2_mx_mul_mat_id_mmvq_sm121` (Decode & DFlash/MTP Verification, n_tokens = 1..8):
 *      - Groups multiple speculative/concurrent tokens routed to the SAME expert (`expert_id`)
 *        on the fly so each `block_q2_mx` weight block streamed from LPDDR5x UMA is reused in
 *        registers across all matching tokens in the micro-batch!
 *      - Uses `L1::evict_first.L2::evict_first` streaming loads for `Q2_MX` expert weights
 *        and `L2::evict_last` persistent loads for `Q8_1` activations.
 *
 *   2. `spark_q2_mx_mul_mat_mmq_prefill_sm121` (Prompt Prefill / Ultra-Low TTFT, M > 8):
 *      - Tiled multi-token matrix multiplication unpacking `Q2_MX` into shared-memory INT8
 *        tiles once per `TILE_N = 32` prompt tokens and computing 32-token batched `__dp4a`
 *        dot products in parallel, slashing cold-prompt TTFT on long Agent contexts!
 */

#include "q2_mx_vecdot_sm121.cuh"
#include <stdint.h>

#ifdef __CUDACC__

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

/* Warp-level butterfly sum reduction */
__device__ __forceinline__ float spark_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset, WARP_SIZE);
    }
    return v;
}

/*
 * Fast-Path 1: Fused MoE `mul_mat_id` MMVQ Kernel for Decode & MTP Verification (1..8 tokens)
 *
 * Parameters:
 *   experts_q2       : Base pointer to [n_experts, n_out, n_in / 128] `block_q2_mx` tensor
 *   expert_stride_b  : Byte stride between consecutive experts (`ne02` stride in ggml)
 *   row_stride_b     : Byte stride between consecutive output rows (`ne01` stride in ggml)
 *   acts_q8_1        : Quantized activations [n_tokens, n_act_cols, n_in / 32] `spark_cuda_block_q8_1`
 *   act_tok_stride   : Stride (in blocks) between tokens in `acts_q8_1`
 *   act_exp_stride   : Stride (in blocks) between per-expert inputs (0 if shared input across top-k,
 *                      >0 for `ffn_down_exps` where each top-k slot has its own SwiGLU activation!)
 *   selected_experts : int32_t [n_tokens, top_k] router-selected expert indices (0..255)
 *   dst              : Output float [n_tokens, top_k, n_out]
 *   n_in             : Inner dimension K (divisible by 128)
 *   n_out            : Output rows per expert
 *   n_tokens         : Tokens in micro-batch (1 for pure decode, 6..8 for MTP verification!)
 *   top_k            : Active experts per token (8 for MiMo-V2.6-Flash)
 */
#define SPARK_MMVQ_WARPS_PER_BLOCK 4
#define SPARK_MMVQ_MAX_GROUP_SLOTS 16 /* Up to 16 (token, k_slot) pairs sharing one expert */

__global__ void __launch_bounds__(WARP_SIZE * SPARK_MMVQ_WARPS_PER_BLOCK, 4)
spark_q2_mx_mul_mat_id_mmvq_sm121_kernel(
    const uint8_t               * SPARK_RESTRICT experts_q2,
    size_t                                       expert_stride_b,
    size_t                                       row_stride_b,
    const spark_cuda_block_q8_1 * SPARK_RESTRICT acts_q8_1,
    size_t                                       act_tok_stride,
    size_t                                       act_exp_stride,
    const int32_t               * SPARK_RESTRICT selected_experts,
    float                       * SPARK_RESTRICT dst,
    int                                          n_in,
    int                                          n_out,
    int                                          n_tokens,
    int                                          top_k)
{
    /*
     * Grid mapping:
     *   blockIdx.x  : Output row tile (each warp handles 1 output row -> 4 rows / CTA)
     *   blockIdx.y  : Flattened dispatch slot `slot_0` in [0 .. n_tokens * top_k - 1]
     *
     * Dynamic Expert Coalescing for MTP / Multi-Stream Decode:
     *   If multiple `(tok, k_idx)` pairs in the micro-batch route to the SAME `expert_id`,
     *   only the FIRST occurrence (`slot_0`) executes; later duplicates exit immediately in O(1),
     *   while `slot_0` accumulates ALL matching `(tok, k_idx)` activations in registers using a
     *   SINGLE LPDDR5x memory stream of that expert's Q2_MX weights!
     */
    const int total_slots = n_tokens * top_k;
    const int slot_0      = (int)blockIdx.y;
    if (slot_0 >= total_slots) return;

    const int target_expert = selected_experts[slot_0];
    if (target_expert < 0) return;

    /* Check if an earlier slot in this micro-batch already claimed `target_expert` */
    for (int prev = 0; prev < slot_0; ++prev) {
        if (selected_experts[prev] == target_expert) {
            return; /* Already computed via register reuse by `prev` CTA! */
        }
    }

    /* Collect all (tok, k_slot) pairs sharing `target_expert` (up to SPARK_MMVQ_MAX_GROUP_SLOTS) */
    __shared__ int s_matched_slots[SPARK_MMVQ_MAX_GROUP_SLOTS];
    __shared__ int s_num_matched;

    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int count = 0;
        for (int s = slot_0; s < total_slots && count < SPARK_MMVQ_MAX_GROUP_SLOTS; ++s) {
            if (selected_experts[s] == target_expert) {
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

    const int nb_q2       = n_in / QK_Q2_MX;
    const int total_subs  = nb_q2 * Q2_MX_NSUB; /* Each sub-block = 32 weights */

    const block_q2_mx * row_weights = reinterpret_cast<const block_q2_mx *>(
        experts_q2 + (size_t)target_expert * expert_stride_b + (size_t)row * row_stride_b
    );

    float acc_slots[SPARK_MMVQ_MAX_GROUP_SLOTS];
    #pragma unroll
    for (int m = 0; m < SPARK_MMVQ_MAX_GROUP_SLOTS; ++m) {
        acc_slots[m] = 0.0f;
    }

    /*
     * 32 lanes per warp stride across 32-element sub-blocks:
     *   4 consecutive lanes (`lane_id & ~3 .. +3`) read the 4 sub-blocks of ONE 40-byte `block_q2_mx`
     *   completely coalesced in a single memory sector transaction!
     */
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

        /* Unpack 32 x 2-bit weights into 8 x int32_t (`int8x4`) ONCE in registers! */
        const uint32_t lo4 = (uint32_t)(qs_u64 & 0xFFFFFFFFull);
        const uint32_t hi4 = (uint32_t)(qs_u64 >> 32);
        int32_t w_i8x4[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            w_i8x4[j]     = spark_unpack_q2_byte_to_i8x4((lo4 >> (j * 8)) & 0xFFu, lut);
            w_i8x4[j + 4] = spark_unpack_q2_byte_to_i8x4((hi4 >> (j * 8)) & 0xFFu, lut);
        }

        /* Reuse unpacked `w_i8x4[8]` across ALL tokens routed to `target_expert`! */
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

    /* Warp reduction and writeback for each matched slot */
    for (int m = 0; m < num_matched; ++m) {
        const float sum_row = spark_warp_reduce_sum(acc_slots[m]);
        if (lane_id == 0) {
            const int s_flat = s_matched_slots[m];
            dst[(size_t)s_flat * (size_t)n_out + (size_t)row] = sum_row;
        }
    }
}

/*
 * Fast-Path 2: Prompt Prefill Tiled MMQ Kernel for Ultra-Low TTFT (`M` tokens x `N` rows)
 *
 * Used for dense / shared / grouped-expert prefill batches (`n_tokens >= 8`).
 * Tiles `TILE_M = 16` rows x `TILE_N = 16` tokens per CTA using shared memory for `Q8_1`
 * activations so each weight block is unpacked once and multiplied against 16 tokens!
 */
#define SPARK_MMQ_TILE_ROWS 16
#define SPARK_MMQ_TILE_TOKS 16

__global__ void __launch_bounds__(256, 2)
spark_q2_mx_mul_mat_mmq_prefill_sm121_kernel(
    const block_q2_mx           * SPARK_RESTRICT weights_q2, /* [n_out, n_in / 128] */
    const spark_cuda_block_q8_1 * SPARK_RESTRICT acts_q8_1,  /* [n_tokens, n_in / 32] */
    float                       * SPARK_RESTRICT dst,        /* [n_tokens, n_out] */
    int                                          n_in,
    int                                          n_out,
    int                                          n_tokens)
{
    __shared__ int32_t s_act_qs[SPARK_MMQ_TILE_TOKS][32][8]; /* 16 tokens x 32 sub-blocks x 8 int32 */
    __shared__ float   s_act_d [SPARK_MMQ_TILE_TOKS][32];

    const int tid      = (int)threadIdx.x; /* 0..255 (8 warps) */
    const int warp_id  = tid / WARP_SIZE;  /* 0..7 */
    const int lane_id  = tid % WARP_SIZE;  /* 0..31 (maps to 32 sub-blocks = 1024 K-elements/step!) */

    const int row_base = (int)blockIdx.x * SPARK_MMQ_TILE_ROWS;
    const int tok_base = (int)blockIdx.y * SPARK_MMQ_TILE_TOKS;

    const int nb_q2      = n_in / QK_Q2_MX;
    const int total_subs = nb_q2 * Q2_MX_NSUB;

    /* Each warp computes 2 output rows across up to 16 prompt tokens = 32 FP32 accumulators/thread */
    float acc[2][SPARK_MMQ_TILE_TOKS];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int t = 0; t < SPARK_MMQ_TILE_TOKS; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    for (int k_sub_base = 0; k_sub_base < total_subs; k_sub_base += 32) {
        /* Coalesced cooperative load of 16 tokens x 32 Q8_1 blocks into shared memory */
        for (int idx = tid; idx < SPARK_MMQ_TILE_TOKS * 32; idx += 256) {
            const int t_local = idx / 32;
            const int s_local = idx % 32;
            const int tok_g   = tok_base + t_local;
            const int sub_g   = k_sub_base + s_local;

            if (tok_g < n_tokens && sub_g < total_subs) {
                const spark_cuda_block_q8_1 * bq8 = &acts_q8_1[(size_t)tok_g * (size_t)total_subs + sub_g];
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
                    const block_q2_mx * bq2 = &weights_q2[(size_t)row_g * (size_t)nb_q2 + b_idx];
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

    /* Reduce across 32 lanes per warp and store output tile */
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_g = row_base + warp_id * 2 + r;
        if (row_g < n_out) {
            for (int t = 0; t < SPARK_MMQ_TILE_TOKS; ++t) {
                const int tok_g = tok_base + t;
                if (tok_g < n_tokens) {
                    const float sum_val = spark_warp_reduce_sum(acc[r][t]);
                    if (lane_id == 0) {
                        dst[(size_t)tok_g * (size_t)n_out + (size_t)row_g] = sum_val;
                    }
                }
            }
        }
    }
}

/* Host C-API launchers wired into ggml-cuda backend (`ggml_cuda_op_mul_mat` / `mul_mat_id`) */
extern "C" void spark_cuda_launch_q2_mx_mul_mat_id(
    const void  * experts_q2,
    size_t        expert_stride_b,
    size_t        row_stride_b,
    const void  * acts_q8_1,
    size_t        act_tok_stride,
    size_t        act_exp_stride,
    const int32_t * selected_experts,
    float       * dst,
    int           n_in,
    int           n_out,
    int           n_tokens,
    int           top_k,
    cudaStream_t  stream)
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
        dst,
        n_in,
        n_out,
        n_tokens,
        top_k
    );
}

extern "C" void spark_cuda_launch_q2_mx_mmq_prefill(
    const void * weights_q2,
    const void * acts_q8_1,
    float      * dst,
    int          n_in,
    int          n_out,
    int          n_tokens,
    cudaStream_t stream)
{
    const dim3 block(256, 1, 1);
    const dim3 grid(
        (unsigned int)((n_out    + SPARK_MMQ_TILE_ROWS - 1) / SPARK_MMQ_TILE_ROWS),
        (unsigned int)((n_tokens + SPARK_MMQ_TILE_TOKS - 1) / SPARK_MMQ_TILE_TOKS),
        1
    );
    spark_q2_mx_mul_mat_mmq_prefill_sm121_kernel<<<grid, block, 0, stream>>>(
        static_cast<const block_q2_mx *>(weights_q2),
        static_cast<const spark_cuda_block_q8_1 *>(acts_q8_1),
        dst,
        n_in,
        n_out,
        n_tokens
    );
}

#endif /* __CUDACC__ */
