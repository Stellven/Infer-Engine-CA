/*
 * SparkMiMo-Engine: Host Launch Wrappers for MiMo-V2.6 Asymmetric (192/128) + Sink FlashAttention
 *                   & CUDA-Graph-Safe GB10 24 MB L2 Persisting Cache Pinning
 */

#include "mimo2_fattn_sm121.cuh"
#include <string.h>

#ifdef __CUDACC__

#if defined(__GNUC__) || defined(__clang__)
#define SPARK_CUDA_EXPORT extern "C" __attribute__((visibility("default")))
#else
#define SPARK_CUDA_EXPORT extern "C"
#endif

/*
 * CUDA-Graph-Safe GB10 L2 Persisting Window Configuration:
 *   - Skips synchronous `cudaDeviceSetLimit` whenever `stream` is actively recording a CUDA Graph
 *     (preventing `cudaErrorStreamCaptureUnsupported`).
 *   - Deduplicates repeated calls on the same SWA KV buffer pointer so steady-state decode adds 0 ns!
 */
#if defined(SPARK_CUDA_L2_IMPL)
SPARK_CUDA_EXPORT int spark_gb10_pin_l2_window(
    void * device_ptr,
    size_t num_bytes,
    size_t persist_pool_bytes,
    void * opaque_stream)
{
    if (!device_ptr || num_bytes == 0) return -1;

    cudaStream_t stream = static_cast<cudaStream_t>(opaque_stream);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return 0; /* Never issue device-wide management ops during CUDA Graph capture */
    }

    static thread_local const void * s_last_pinned_ptr = nullptr;
    if (device_ptr == s_last_pinned_ptr) {
        return 1;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;

    static size_t s_configured_pool = 0;
    if (s_configured_pool == 0) {
        int max_persist = 0;
        if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess ||
            max_persist <= 0) {
            return 0;
        }
        size_t target_pool = (persist_pool_bytes > 0) ? persist_pool_bytes : (16ULL * 1024ULL * 1024ULL);
        if (target_pool > (size_t)max_persist) {
            target_pool = (size_t)max_persist;
        }
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target_pool) != cudaSuccess) {
            return -1;
        }
        s_configured_pool = target_pool;
    }

    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    const size_t win_bytes = (num_bytes <= s_configured_pool) ? num_bytes : s_configured_pool;
    attr.accessPolicyWindow.base_ptr  = device_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        return -1;
    }
    s_last_pinned_ptr = device_ptr;
    return 1;
}
#endif /* SPARK_CUDA_L2_IMPL */

/* Full strided + masked runtime launcher wired into `ggml-cuda/fattn.cu` */
SPARK_CUDA_EXPORT void spark_cuda_launch_mimo2_fattn_fp16kv_strided(
    const void  * Q,
    size_t        q_nb1,
    size_t        q_nb2,
    const void  * K_cache_fp16,
    size_t        k_nb1,
    size_t        k_nb2,
    const void  * V_cache_fp16,
    size_t        v_nb1,
    size_t        v_nb2,
    const void  * mask_fp16,
    size_t        mask_s1,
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
    const dim3 grid((unsigned int)((n_head_q + 3) / 4), (unsigned int)n_q_tokens, 1);
    spark_mimo2_fattn_192x128_fp16kv_sm121_kernel<<<grid, block, 0, stream>>>(
        static_cast<const char *>(Q), q_nb1, q_nb2,
        static_cast<const char *>(K_cache_fp16), k_nb1, k_nb2,
        static_cast<const char *>(V_cache_fp16), v_nb1, v_nb2,
        static_cast<const half *>(mask_fp16), mask_s1,
        sinks, dst, n_q_tokens, n_kv_tokens, q_pos_base,
        n_head_q, n_head_kv, swa_window, scale
    );
}

SPARK_CUDA_EXPORT void spark_cuda_launch_mimo2_fattn_q8kv_strided(
    const void  * Q,
    size_t        q_nb1,
    size_t        q_nb2,
    const void  * K_cache_q8_0,
    size_t        k_nb1,
    size_t        k_nb2,
    const void  * V_cache_q8_0,
    size_t        v_nb1,
    size_t        v_nb2,
    const void  * mask_fp16,
    size_t        mask_s1,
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
    const dim3 grid((unsigned int)((n_head_q + 3) / 4), (unsigned int)n_q_tokens, 1);
    spark_mimo2_fattn_192x128_q8kv_sm121_kernel<<<grid, block, 0, stream>>>(
        static_cast<const char *>(Q), q_nb1, q_nb2,
        static_cast<const char *>(K_cache_q8_0), k_nb1, k_nb2,
        static_cast<const char *>(V_cache_q8_0), v_nb1, v_nb2,
        static_cast<const half *>(mask_fp16), mask_s1,
        sinks, dst, n_q_tokens, n_kv_tokens, q_pos_base,
        n_head_q, n_head_kv, swa_window, scale
    );
}

/* Preserved contiguous 13-arg C ABI (compatible with standalone GB10 micro-benchmark harnesses) */
SPARK_CUDA_EXPORT void spark_cuda_launch_mimo2_fattn_fp16kv(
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
    const size_t q_nb2 = (size_t)MIMO2_DK * sizeof(float);
    const size_t q_nb1 = (size_t)n_head_q * q_nb2;
    const size_t k_nb2 = (size_t)MIMO2_DK * sizeof(half);
    const size_t k_nb1 = (size_t)n_head_kv * k_nb2;
    const size_t v_nb2 = (size_t)MIMO2_DV * sizeof(half);
    const size_t v_nb1 = (size_t)n_head_kv * v_nb2;
    spark_cuda_launch_mimo2_fattn_fp16kv_strided(
        Q, q_nb1, q_nb2, K_cache_fp16, k_nb1, k_nb2, V_cache_fp16, v_nb1, v_nb2,
        nullptr, 0, sinks, dst, n_q_tokens, n_kv_tokens, q_pos_base,
        n_head_q, n_head_kv, swa_window, scale, stream
    );
}

SPARK_CUDA_EXPORT void spark_cuda_launch_mimo2_fattn_q8kv(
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
    const size_t q_nb2 = (size_t)MIMO2_DK * sizeof(float);
    const size_t q_nb1 = (size_t)n_head_q * q_nb2;
    const size_t k_nb2 = 6ULL * sizeof(mimo2_cuda_block_q8_0);
    const size_t k_nb1 = (size_t)n_head_kv * k_nb2;
    const size_t v_nb2 = 4ULL * sizeof(mimo2_cuda_block_q8_0);
    const size_t v_nb1 = (size_t)n_head_kv * v_nb2;
    spark_cuda_launch_mimo2_fattn_q8kv_strided(
        Q, q_nb1, q_nb2, K_cache_q8_0, k_nb1, k_nb2, V_cache_q8_0, v_nb1, v_nb2,
        nullptr, 0, sinks, dst, n_q_tokens, n_kv_tokens, q_pos_base,
        n_head_q, n_head_kv, swa_window, scale, stream
    );
}

#endif /* __CUDACC__ */
