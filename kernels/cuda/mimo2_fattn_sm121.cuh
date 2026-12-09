#pragma once
/*
 * SparkMiMo-Engine: MiMo-V2.6-Flash Asymmetric Vector FlashAttention (DK=192, DV=128) + Attention Sink
 * Target: NVIDIA DGX Spark (GB10 Blackwell sm_121a)
 *
 * Fills the exact upstream `ggml-cuda/fattn.cu` gap noted at `fattn.cu:788`:
 *   "192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path."
 * Without this dedicated vector decode/MTP kernel (`Q->ne[1] <= 8`), upstream `fattn.cu` forces
 * `DK=192, DV=128` onto `BEST_FATTN_KERNEL_MMA_F16`, which dequantizes the entire 128K `Q8_0`
 * KV cache into a temporary FP16 workspace buffer on EVERY single decoded token!
 *
 * Features:
 *   1. Direct in-place `FP16` and `Q8_0` KV cache execution (0 bytes of extra FP16 KV workspace!).
 *   2. Arbitrary `ggml` byte strides (`q_nb1, q_nb2, k_nb1, k_nb2, v_nb1, v_nb2`) supporting
 *      permuted multi-token DFlash verification batches (`Q->ne[1] = 1..8`).
 *   3. Exact `mask` (`half [n_kv, PAD(n_q)]`) handling for ISWA `SWA=128` ring buffers, causal
 *      masks, empty KV slots (`-INF`), and multi-slot Agent sequence isolation, plus standalone
 *      unmasked `swa_window` fallback when `mask == nullptr`.
 *   4. Exact learnable attention sink (`sinks[q_head]`) online-softmax denominator folding.
 */

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#define MIMO2_DK 192
#define MIMO2_DV 128
#define MIMO2_WARP_SIZE 32

#pragma pack(push, 2)
typedef struct mimo2_cuda_block_q8_0 {
    half   d;
    int8_t qs[32];
} mimo2_cuda_block_q8_0;
#pragma pack(pop)

__global__ void __launch_bounds__(128, 4)
spark_mimo2_fattn_192x128_fp16kv_sm121_kernel(
    const char  * __restrict__ Q_bytes,
    size_t                     q_nb1,
    size_t                     q_nb2,
    const char  * __restrict__ K_bytes,
    size_t                     k_nb1,
    size_t                     k_nb2,
    const char  * __restrict__ V_bytes,
    size_t                     v_nb1,
    size_t                     v_nb2,
    const half  * __restrict__ mask,
    size_t                     mask_s1,
    const float * __restrict__ sinks,
    float       * __restrict__ dst,
    int                        n_q_tokens,
    int                        n_kv_tokens,
    int                        q_pos_base,
    int                        n_head_q,
    int                        n_head_kv,
    int                        swa_window,
    float                      scale)
{
    const int warp_id = threadIdx.x / MIMO2_WARP_SIZE;
    const int lane_id = threadIdx.x % MIMO2_WARP_SIZE;

    const int q_head  = blockIdx.x * 4 + warp_id;
    const int q_tok   = blockIdx.y;

    if (q_head >= n_head_q || q_tok >= n_q_tokens) return;

    const int gqa_ratio = n_head_q / n_head_kv;
    const int kv_head   = q_head / gqa_ratio;

    const float * q_ptr = reinterpret_cast<const float *>(
        Q_bytes + (size_t)q_tok * q_nb1 + (size_t)q_head * q_nb2
    );
    float q_reg[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        q_reg[i] = q_ptr[lane_id + i * 32] * scale;
    }

    float v_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float m_max    = -FLT_MAX;
    float l_sum    = 0.0f;

    int kv_start = 0;
    int kv_end   = n_kv_tokens;
    if (mask == nullptr) {
        const int q_abs_pos = q_pos_base + q_tok;
        kv_end   = (q_abs_pos + 1 < n_kv_tokens) ? (q_abs_pos + 1) : n_kv_tokens;
        kv_start = (swa_window > 0 && (kv_end - swa_window) > 0) ? (kv_end - swa_window) : 0;
    }

    const half * mask_row = (mask != nullptr) ? (mask + (size_t)q_tok * mask_s1) : nullptr;
    const char * k_head_base = K_bytes + (size_t)kv_head * k_nb2;
    const char * v_head_base = V_bytes + (size_t)kv_head * v_nb2;

    for (int kv_idx = kv_start; kv_idx < kv_end; ++kv_idx) {
        float m_bias = 0.0f;
        int   kv_slot = kv_idx;
        if (mask_row != nullptr) {
            m_bias = __half2float(mask_row[kv_idx]);
            if (!isfinite(m_bias)) {
                continue;
            }
        } else if (swa_window > 0) {
            kv_slot = kv_idx % swa_window;
        }

        const half * k_ptr = reinterpret_cast<const half *>(k_head_base + (size_t)kv_slot * k_nb1);
        float qk_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            qk_part += q_reg[i] * __half2float(k_ptr[lane_id + i * 32]);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            qk_part += __shfl_xor_sync(0xFFFFFFFFu, qk_part, offset, 32);
        }
        qk_part += m_bias;

        const float m_new    = fmaxf(m_max, qk_part);
        const float alpha    = (m_max > -FLT_MAX * 0.5f) ? __expf(m_max - m_new) : 0.0f;
        const float p_weight = __expf(qk_part - m_new);

        l_sum = l_sum * alpha + p_weight;
        m_max = m_new;

        const half * v_ptr = reinterpret_cast<const half *>(v_head_base + (size_t)kv_slot * v_nb1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v_acc[j] = v_acc[j] * alpha + p_weight * __half2float(v_ptr[lane_id + j * 32]);
        }
    }

    if (sinks != nullptr) {
        const float sink_logit = sinks[q_head];
        if (m_max <= -FLT_MAX * 0.5f) {
            m_max = sink_logit;
            l_sum = 1.0f;
        } else if (sink_logit > m_max) {
            const float rescale = __expf(m_max - sink_logit);
            l_sum = l_sum * rescale + 1.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v_acc[j] *= rescale;
            }
            m_max = sink_logit;
        } else {
            l_sum += __expf(sink_logit - m_max);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float * out_ptr = dst + ((size_t)q_tok * (size_t)n_head_q + (size_t)q_head) * MIMO2_DV;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_ptr[lane_id + j * 32] = v_acc[j] * inv_l;
    }
}

__global__ void __launch_bounds__(128, 4)
spark_mimo2_fattn_192x128_q8kv_sm121_kernel(
    const char  * __restrict__ Q_bytes,
    size_t                     q_nb1,
    size_t                     q_nb2,
    const char  * __restrict__ K_bytes,
    size_t                     k_nb1,
    size_t                     k_nb2,
    const char  * __restrict__ V_bytes,
    size_t                     v_nb1,
    size_t                     v_nb2,
    const half  * __restrict__ mask,
    size_t                     mask_s1,
    const float * __restrict__ sinks,
    float       * __restrict__ dst,
    int                        n_q_tokens,
    int                        n_kv_tokens,
    int                        q_pos_base,
    int                        n_head_q,
    int                        n_head_kv,
    int                        swa_window,
    float                      scale)
{
    const int warp_id = threadIdx.x / MIMO2_WARP_SIZE;
    const int lane_id = threadIdx.x % MIMO2_WARP_SIZE;

    const int q_head  = blockIdx.x * 4 + warp_id;
    const int q_tok   = blockIdx.y;

    if (q_head >= n_head_q || q_tok >= n_q_tokens) return;

    const int gqa_ratio = n_head_q / n_head_kv;
    const int kv_head   = q_head / gqa_ratio;

    const float * q_ptr = reinterpret_cast<const float *>(
        Q_bytes + (size_t)q_tok * q_nb1 + (size_t)q_head * q_nb2
    );
    float q_reg[6];
    #pragma unroll
    for (int b = 0; b < 6; ++b) {
        q_reg[b] = q_ptr[b * 32 + lane_id] * scale;
    }

    float v_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float m_max    = -FLT_MAX;
    float l_sum    = 0.0f;

    int kv_start = 0;
    int kv_end   = n_kv_tokens;
    if (mask == nullptr) {
        const int q_abs_pos = q_pos_base + q_tok;
        kv_end   = (q_abs_pos + 1 < n_kv_tokens) ? (q_abs_pos + 1) : n_kv_tokens;
        kv_start = (swa_window > 0 && (kv_end - swa_window) > 0) ? (kv_end - swa_window) : 0;
    }

    const half * mask_row = (mask != nullptr) ? (mask + (size_t)q_tok * mask_s1) : nullptr;
    const char * k_head_base = K_bytes + (size_t)kv_head * k_nb2;
    const char * v_head_base = V_bytes + (size_t)kv_head * v_nb2;

    for (int kv_idx = kv_start; kv_idx < kv_end; ++kv_idx) {
        float m_bias = 0.0f;
        int   kv_slot = kv_idx;
        if (mask_row != nullptr) {
            m_bias = __half2float(mask_row[kv_idx]);
            if (!isfinite(m_bias)) {
                continue;
            }
        } else if (swa_window > 0) {
            kv_slot = kv_idx % swa_window;
        }

        const mimo2_cuda_block_q8_0 * kb = reinterpret_cast<const mimo2_cuda_block_q8_0 *>(
            k_head_base + (size_t)kv_slot * k_nb1
        );
        float qk_part = 0.0f;
        #pragma unroll
        for (int b = 0; b < 6; ++b) {
            const float kd = __half2float(kb[b].d);
            qk_part += q_reg[b] * ((float)kb[b].qs[lane_id] * kd);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            qk_part += __shfl_xor_sync(0xFFFFFFFFu, qk_part, offset, 32);
        }
        qk_part += m_bias;

        const float m_new    = fmaxf(m_max, qk_part);
        const float alpha    = (m_max > -FLT_MAX * 0.5f) ? __expf(m_max - m_new) : 0.0f;
        const float p_weight = __expf(qk_part - m_new);

        l_sum = l_sum * alpha + p_weight;
        m_max = m_new;

        const mimo2_cuda_block_q8_0 * vb = reinterpret_cast<const mimo2_cuda_block_q8_0 *>(
            v_head_base + (size_t)kv_slot * v_nb1
        );
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float vd = __half2float(vb[b].d);
            v_acc[b] = v_acc[b] * alpha + p_weight * ((float)vb[b].qs[lane_id] * vd);
        }
    }

    if (sinks != nullptr) {
        const float sink_logit = sinks[q_head];
        if (m_max <= -FLT_MAX * 0.5f) {
            m_max = sink_logit;
            l_sum = 1.0f;
        } else if (sink_logit > m_max) {
            const float rescale = __expf(m_max - sink_logit);
            l_sum = l_sum * rescale + 1.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                v_acc[b] *= rescale;
            }
            m_max = sink_logit;
        } else {
            l_sum += __expf(sink_logit - m_max);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float * out_ptr = dst + ((size_t)q_tok * (size_t)n_head_q + (size_t)q_head) * MIMO2_DV;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        out_ptr[b * 32 + lane_id] = v_acc[b] * inv_l;
    }
}

#endif /* __CUDACC__ */
