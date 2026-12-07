#!/usr/bin/env bash
# ==============================================================================
# SparkMiMo-Engine: DGX OS Unified Memory (128 GB LPDDR5x) & GB10 Pre-Flight Tuner
#
# Why this script matters on NVIDIA DGX Spark:
#   On DGX Spark, the Grace CPU and Blackwell GB10 GPU share a single 128 GB
#   LPDDR5x physical pool over NVLink-C2C. Linux file caches compete directly
#   with CUDA unified tensor allocations. Running this script before launching
#   the 94.3 GiB MiMo-V2.6-Flash-MOPD Q2_MX engine maximizes clean UMA headroom
#   and locks Cortex-X925 + GB10 clocks for minimum TTFT jitter.
# ==============================================================================
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "[SparkMiMo-Tune] Please run with sudo: sudo $0"
    exit 1
fi

echo "[SparkMiMo-Tune] 1. Flushing dirty buffers & dropping clean Linux Page Cache..."
MEM_BEFORE="$(awk '/MemAvailable/ {printf "%.2f GiB", $2/1048576}' /proc/meminfo)"
sync
echo 3 > /proc/sys/vm/drop_caches
MEM_AFTER="$(awk '/MemAvailable/ {printf "%.2f GiB", $2/1048576}' /proc/meminfo)"
echo "                 MemAvailable: ${MEM_BEFORE} -> ${MEM_AFTER}"

echo "[SparkMiMo-Tune] 2. Configuring VM sysctls for 128 GB UMA LLM Serving..."
# Strongly discourage swap thrashing while preferring reclamation of clean VFS/page cache
sysctl -w vm.swappiness=1 >/dev/null
sysctl -w vm.vfs_cache_pressure=200 >/dev/null
sysctl -w vm.dirty_background_ratio=3 >/dev/null
sysctl -w vm.dirty_ratio=10 >/dev/null

# Enable madvise Transparent Huge Pages (reduces ARMv9 Stage-1/SMMU TLB misses across 94 GiB weights)
if [ -w /sys/kernel/mm/transparent_hugepage/enabled ]; then
    echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
    echo "                 Transparent Huge Pages set to [madvise]."
fi

echo "[SparkMiMo-Tune] 3. Setting Grace ARMv9 CPU frequency governor to [performance]..."
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [ -w "${gov}" ]; then
        echo performance > "${gov}" || true
    fi
done

echo "[SparkMiMo-Tune] 4. Enabling NVIDIA GB10 GPU Persistence Mode..."
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -pm 1 || true
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader || true
fi

echo "[SparkMiMo-Tune] DGX OS tuning complete! Ready to launch SparkMiMo-Engine."
