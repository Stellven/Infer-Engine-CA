/*
 * SparkMiMo-Engine: DGX Spark UMA Zero-Page-Cache Loader, GB10 L2 Pinner & Grace X925 Affinity
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../../include/spark_dgx_runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <unistd.h>
#include <fcntl.h>
#include <sched.h>
#include <pthread.h>
#include <errno.h>
#endif

#if defined(SPARK_USE_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

/* 64 MiB streaming window: keeps Linux Page Cache overhead <= 64 MiB for a 95 GiB GGUF! */
#define SPARK_UMA_CHUNK_BYTES (64ULL * 1024ULL * 1024ULL)
#define SPARK_PAGE_ALIGN_MASK (~(4096ULL - 1ULL))

/* ARM MIDR_EL1 PartNum identifiers for NVIDIA GB10 Grace heterogeneous CPU */
#define ARM_PARTNUM_CORTEX_X925 0xD85
#define ARM_PARTNUM_CORTEX_A725 0xD87

#if defined(__linux__)
static int read_sysfs_u64(const char * path, uint64_t * out_val, int base) {
    FILE * f = fopen(path, "r");
    if (!f) return -1;
    char buf[128];
    if (!fgets(buf, sizeof(buf), f)) {
        fclose(f);
        return -1;
    }
    fclose(f);
    char * endp = NULL;
    errno = 0;
    unsigned long long v = strtoull(buf, &endp, base);
    if (errno != 0 || endp == buf) return -1;
    *out_val = (uint64_t)v;
    return 0;
}
#endif

int spark_query_dgx_spark_system(spark_uma_mem_stats * out_stats) {
    if (!out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));

#if defined(__linux__)
    /* 1. Parse /proc/meminfo for Unified LPDDR5x capacity, available budget & Page Cache */
    FILE * f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
                out_stats->mem_total_bytes = (uint64_t)kb * 1024ULL;
            } else if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                out_stats->mem_available_bytes = (uint64_t)kb * 1024ULL;
            } else if (sscanf(line, "Cached: %llu kB", &kb) == 1) {
                out_stats->page_cache_bytes = (uint64_t)kb * 1024ULL;
            } else if (sscanf(line, "SwapFree: %llu kB", &kb) == 1) {
                out_stats->swap_free_bytes = (uint64_t)kb * 1024ULL;
            }
        }
        fclose(f);
    }

    /* 2. Detect Cortex-X925 vs Cortex-A725 cores via ARMv9 MIDR_EL1 sysfs */
    const long n_cpus = sysconf(_SC_NPROCESSORS_CONF);
    for (long c = 0; c < n_cpus && c < 128; ++c) {
        char midr_path[256];
        snprintf(midr_path, sizeof(midr_path),
                 "/sys/devices/system/cpu/cpu%ld/regs/identification/midr_el1", c);
        uint64_t midr = 0;
        if (read_sysfs_u64(midr_path, &midr, 0) == 0) {
            const int partnum = (int)((midr >> 4) & 0xFFFULL);
            if (partnum == ARM_PARTNUM_CORTEX_X925) {
                out_stats->detected_x925_cores++;
            } else if (partnum == ARM_PARTNUM_CORTEX_A725) {
                out_stats->detected_a725_cores++;
            }
        }
    }
#endif

#if defined(SPARK_USE_CUDA) || defined(__CUDACC__)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            out_stats->gb10_l2_cache_bytes = prop.l2CacheSize;
            if ((prop.major == 12 && prop.minor == 1) ||
                strstr(prop.name, "GB10") != NULL ||
                strstr(prop.name, "Spark") != NULL) {
                out_stats->is_dgx_spark_gb10 = 1;
            }
        }
    }
#endif

    if (out_stats->detected_x925_cores >= 8) {
        out_stats->is_dgx_spark_gb10 = 1;
    }
    return 0;
}

int spark_uma_evict_file_range(int fd, uint64_t offset, size_t size) {
#if defined(__linux__)
    if (fd < 0 || size == 0) return -1;
    const uint64_t aligned_off = offset & SPARK_PAGE_ALIGN_MASK;
    const uint64_t end_off     = (offset + (uint64_t)size) & SPARK_PAGE_ALIGN_MASK;
    if (end_off > aligned_off) {
        /* POSIX_FADV_DONTNEED immediately drops clean GGUF pages from Linux Page Cache! */
        return posix_fadvise(fd, (off_t)aligned_off, (off_t)(end_off - aligned_off), POSIX_FADV_DONTNEED);
    }
    return 0;
#else
    (void)fd;
    (void)offset;
    (void)size;
    return 0;
#endif
}

int spark_uma_pread_evict_pagecache(int fd, void * dst, size_t size, uint64_t offset) {
#if defined(__linux__)
    if (fd < 0 || (!dst && size > 0)) return -1;

    /* Hint sequential read-ahead within the active 64 MiB window only */
    (void)posix_fadvise(fd, (off_t)offset, (off_t)size, POSIX_FADV_SEQUENTIAL);

    uint8_t * out_ptr = (uint8_t *)dst;
    size_t    rem     = size;
    uint64_t  cur_off = offset;

    while (rem > 0) {
        const size_t chunk = (rem > SPARK_UMA_CHUNK_BYTES) ? (size_t)SPARK_UMA_CHUNK_BYTES : rem;
        size_t chunk_done = 0;

        while (chunk_done < chunk) {
            const ssize_t r = pread(fd, out_ptr + chunk_done, chunk - chunk_done, (off_t)(cur_off + chunk_done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (r == 0) return -1; /* Unexpected EOF */
            chunk_done += (size_t)r;
        }

        /* Immediately evict the 64 MiB chunk just copied into unified GPU memory! */
        (void)spark_uma_evict_file_range(fd, cur_off, chunk_done);

        out_ptr += chunk_done;
        cur_off += chunk_done;
        rem     -= chunk_done;
    }
    return 0;
#else
    (void)fd;
    (void)dst;
    (void)size;
    (void)offset;
    return -1;
#endif
}

int spark_grace_pin_cortex_x925(int verbose) {
#if defined(__linux__)
    const char * env_pin = getenv("SPARK_PIN_X925");
    if (env_pin && strcmp(env_pin, "0") == 0) {
        return 0;
    }

    const long n_cpus = sysconf(_SC_NPROCESSORS_CONF);
    if (n_cpus <= 0) return 0;

    cpu_set_t pcore_set;
    CPU_ZERO(&pcore_set);
    int pinned_count = 0;

    /* Primary detection: exact ARMv9 Cortex-X925 MIDR_EL1 PartNum (0xD85) */
    for (long c = 0; c < n_cpus && c < CPU_SETSIZE; ++c) {
        char midr_path[256];
        snprintf(midr_path, sizeof(midr_path),
                 "/sys/devices/system/cpu/cpu%ld/regs/identification/midr_el1", c);
        uint64_t midr = 0;
        if (read_sysfs_u64(midr_path, &midr, 0) == 0) {
            if (((midr >> 4) & 0xFFFULL) == ARM_PARTNUM_CORTEX_X925) {
                CPU_SET((int)c, &pcore_set);
                pinned_count++;
            }
        }
    }

    /* Fallback detection: top frequency tier via cpufreq if MIDR_EL1 is masked inside container */
    if (pinned_count == 0) {
        uint64_t max_freq = 0;
        uint64_t freqs[128] = {0};
        const long lim = (n_cpus < 128) ? n_cpus : 128;
        for (long c = 0; c < lim; ++c) {
            char fpath[256];
            snprintf(fpath, sizeof(fpath),
                     "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", c);
            if (read_sysfs_u64(fpath, &freqs[c], 10) == 0 && freqs[c] > max_freq) {
                max_freq = freqs[c];
            }
        }
        if (max_freq > 0) {
            for (long c = 0; c < lim; ++c) {
                /* Select cores within 5% of peak P-core clock */
                if (freqs[c] * 100ULL >= max_freq * 95ULL) {
                    CPU_SET((int)c, &pcore_set);
                    pinned_count++;
                }
            }
        }
    }

    if (pinned_count > 0 && pinned_count < n_cpus) {
        if (sched_setaffinity(0, sizeof(cpu_set_t), &pcore_set) == 0) {
            if (verbose) {
                fprintf(stderr,
                        "[SparkMiMo-UMA] Pinned engine threads to %d high-IPC Grace Cortex-X925 P-cores "
                        "(isolated from %ld slower E-cores).\n",
                        pinned_count, n_cpus - pinned_count);
            }
            return pinned_count;
        }
    }
#else
    (void)verbose;
#endif
    return 0;
}

int spark_gb10_pin_l2_window(
    void * device_ptr,
    size_t num_bytes,
    size_t persist_pool_bytes,
    void * opaque_stream)
{
#if defined(SPARK_USE_CUDA) || defined(__CUDACC__)
    if (!device_ptr || num_bytes == 0) return -1;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;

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

    cudaStreamAttrValue attr;
    memset(&attr, 0, sizeof(attr));
    const size_t win_bytes = (num_bytes <= target_pool) ? num_bytes : target_pool;
    attr.accessPolicyWindow.base_ptr  = device_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    cudaStream_t stream = (cudaStream_t)opaque_stream;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        return -1;
    }
    return 1;
#else
    (void)device_ptr;
    (void)num_bytes;
    (void)persist_pool_bytes;
    (void)opaque_stream;
    return 0;
#endif
}

int spark_dgx_runtime_init(size_t expected_model_bytes, int verbose) {
    spark_uma_mem_stats st;
    spark_query_dgx_spark_system(&st);

    if (verbose) {
        fprintf(stderr,
                "[SparkMiMo-UMA] System Probe: DGX_Spark_GB10=%s | Total_UMA=%.2f GiB | "
                "Avail_UMA=%.2f GiB | Linux_PageCache=%.2f GiB | L2=%d MiB | X925=%d / A725=%d\n",
                st.is_dgx_spark_gb10 ? "YES" : "GENERIC",
                (double)st.mem_total_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)st.mem_available_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)st.page_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                st.gb10_l2_cache_bytes / (1024 * 1024),
                st.detected_x925_cores,
                st.detected_a725_cores);
    }

    if (expected_model_bytes > 0 && st.mem_available_bytes > 0 &&
        expected_model_bytes + (8ULL * 1024ULL * 1024ULL * 1024ULL) > st.mem_available_bytes) {
        fprintf(stderr,
                "[SparkMiMo-UMA] WARNING: Available UMA (%.2f GiB) is tight for model (%.2f GiB). "
                "Run `sudo ./scripts/tune_dgx_os.sh` to drop clean page caches before launch.\n",
                (double)st.mem_available_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)expected_model_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    spark_grace_pin_cortex_x925(verbose);
    return 0;
}
