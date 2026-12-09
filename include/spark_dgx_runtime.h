#pragma once
/*
 * SparkMiMo-Engine: DGX Spark (GB10 Grace-Blackwell) UMA Memory, L2 Cache & Cortex-X925 Runtime
 *
 * Solves three DGX Spark hardware-specific bottlenecks on DGX OS (Ubuntu 24.04 ARM64):
 *   1. UMA Double-Allocation OOM Prevention (`spark_uma_read_evict_pagecache`):
 *      On DGX Spark, Linux OS and GB10 GPU share the same 128 GB LPDDR5x physical memory.
 *      Standard `--no-mmap` `fread()` caches the 94 GiB GGUF file in the Linux Page Cache while
 *      `cudaMalloc` allocates another 94 GiB in unified DRAM -> 188 GiB > 128 GB -> OOM!
 *      Our chunked reader immediately calls `posix_fadvise(..., POSIX_FADV_DONTNEED)` every
 *      64 MiB aligned window, capping Linux Page Cache overhead at <= 64 MiB during load!
 *
 *   2. GB10 24 MB L2 Persisting Cache Pinning (`spark_gb10_pin_l2_window`):
 *      Reserves up to 16 MB of GB10's 24 MB L2 cache to permanently pin MiMo-V2.6-Flash's
 *      39 SWA@128 KV caches (13 MiB total) + active MoE router gates in L2 SRAM.
 *
 *   3. Grace Heterogeneous CPU Topology Pinning (`spark_grace_pin_cortex_x925`):
 *      GB10 pairs 10 x Cortex-X925 P-cores (2 MB L2, high IPC) with 10 x Cortex-A725 E-cores
 *      (512 KB L2). Auto-detects MIDR_EL1 (`0xd85`) / max-freq topology and pins host control,
 *      CUDA Graph launch, and router/sampling threads exclusively to Cortex-X925 cores.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SPARK_RT_API __attribute__((visibility("default")))
#else
#define SPARK_RT_API
#endif

typedef struct spark_uma_mem_stats {
    uint64_t mem_total_bytes;
    uint64_t mem_available_bytes;
    uint64_t page_cache_bytes;
    uint64_t swap_free_bytes;
    int      is_dgx_spark_gb10;
    int      detected_x925_cores;
    int      detected_a725_cores;
    int      gb10_l2_cache_bytes;
} spark_uma_mem_stats;

/* Query DGX OS /proc/meminfo, Grace ARMv9 CPU topology, and GB10 sm_121 attributes */
SPARK_RT_API int spark_query_dgx_spark_system(spark_uma_mem_stats * out_stats);

/*
 * Read `size` bytes from `fd` at `offset` into `dst` (host or unified CUDA pointer) while
 * evicting clean file pages from Linux Page Cache every 64 MiB via `POSIX_FADV_DONTNEED`.
 * Returns 0 on success, <0 on I/O error.
 */
SPARK_RT_API int spark_uma_pread_evict_pagecache(int fd, void * dst, size_t size, uint64_t offset);

/* Evict entire file range `[offset, offset + size)` from Linux Page Cache on DGX OS */
SPARK_RT_API int spark_uma_evict_file_range(int fd, uint64_t offset, size_t size);

/*
 * Pin current process / worker thread pool strictly to the 10 x Arm Cortex-X925 P-cores
 * on NVIDIA Grace (GB10). Returns number of pinned P-cores (>0 on success, 0 if skipped).
 */
SPARK_RT_API int spark_grace_pin_cortex_x925(int verbose);

/*
 * Reserve `persist_bytes` (default 16 MiB out of GB10's 24 MiB L2) and attach a persisting
 * L2 access-policy window to `device_ptr` (e.g., ISWA 39x128 SWA KV cache buffer) on `stream`.
 * Safe during CUDA Graph capture (no-ops cleanly if stream is actively capturing).
 */
SPARK_RT_API int spark_gb10_pin_l2_window(
    void * device_ptr,
    size_t num_bytes,
    size_t persist_pool_bytes,
    void * opaque_stream);

/* One-call runtime initialization invoked at `llama-server` / `spark-mimo-server` startup */
SPARK_RT_API int spark_dgx_runtime_init(size_t expected_model_bytes, int verbose);

#ifdef __cplusplus
}
#endif
