/*
 * SparkMiMo-Engine: Host Launch Wrappers for MiMo-V2.6 Asymmetric (192/128) + Sink FlashAttention
 */

#include "mimo2_fattn_sm121.cuh"

#ifdef __CUDACC__

extern "C" void spark_cuda_launch_mimo2_fattn_fp16kv(
    const float * Q,
    const void  * K_cache_fp16,
    const void  * V_cache_fp16,
    const float * sinks,
    float       * dst,
    int           n_q_tokens,
    int           n_kv_tokens,
    int           q_pos_base,
    int           n_head_q,
    int           n_head_kv,
    int           swa_window,
    float         scale,
    cudaStream_t  stream)
{
    const dim3 block(128, 1, 1); /* 4 warps = 4 GQA query heads per CTA */
    const dim3 grid(
        (unsigned int)((n_head_q + 3) / 4),
        (unsigned int)n_q_tokens,
        1
    );
    spark_mimo2_fattn_192x128_fp16kv_sm121_kernel<<<grid, block, 0, stream>>>(
        Q,
        static_cast<const half *>(K_cache_fp16),
        static_cast<const half *>(V_cache_fp16),
        sinks,
        dst,
        n_q_tokens,
        n_kv_tokens,
        q_pos_base,
        n_head_q,
        n_head_kv,
        swa_window,
        scale
    );
}

extern "C" void spark_cuda_launch_mimo2_fattn_q8kv(
    const float * Q,
    const void  * K_cache_q8_0,
    const void  * V_cache_q8_0,
    const float * sinks,
    float       * dst,
    int           n_q_tokens,
    int           n_kv_tokens,
    int           q_pos_base,
    int           n_head_q,
    int           n_head_kv,
    int           swa_window,
    float         scale,
    cudaStream_t  stream)
{
    const dim3 block(128, 1, 1);
    const dim3 grid(
        (unsigned int)((n_head_q + 3) / 4),
        (unsigned int)n_q_tokens,
        1
    );
    spark_mimo2_fattn_192x128_q8kv_sm121_kernel<<<grid, block, 0, stream>>>(
        Q,
        static_cast<const mimo2_cuda_block_q8_0 *>(K_cache_q8_0),
        static_cast<const mimo2_cuda_block_q8_0 *>(V_cache_q8_0),
        sinks,
        dst,
        n_q_tokens,
        n_kv_tokens,
        q_pos_base,
        n_head_q,
        n_head_kv,
        swa_window,
        scale
    );
}

#endif /* __CUDACC__ */
