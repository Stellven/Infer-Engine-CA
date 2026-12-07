#!/usr/bin/env bash
# ==============================================================================
# SparkMiMo-Engine: Low-Latency Agent Inference Launcher for DGX Spark (GB10)
#
# Optimized Profile:
#   - Model        : Xiaomi MiMo-V2.6-Flash-MOPD (309B Total / 15B Active) @ Q2_MX (2.50 bpw)
#   - Workload     : 1..4 Concurrent Agent Interactive Sessions (Ultra-Low TTFT + Max tok/s)
#   - Speculative  : 5-Layer DFlash MTP (`draft-mtp`, K=6, p_min=0.72) with automatic
#                    fallback to 0-VRAM Agent Trajectory Suffix Lookup (`ngram-min=3`)
#   - KV Cache     : Hybrid ISWA (39x128-token rolling SWA pinned in GB10 L2 + 9x GA @ Q8_0)
#   - UMA Safety   : `--no-mmap` + `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` + `POSIX_FADV_DONTNEED`
#   - CPU Affinity : Pinned strictly to 10x Grace Arm Cortex-X925 P-cores (`SPARK_PIN_X925=1`)
# ==============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path-to-MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf> [optional-DFlash-MTP.gguf]"
    exit 1
fi

MODEL_GGUF="$1"
DFLASH_GGUF="${2:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVER_BIN="${SERVER_BIN:-${ENGINE_ROOT}/third_party/llama.cpp/build/bin/llama-server}"

if [ ! -x "${SERVER_BIN}" ]; then
    echo "[SparkMiMo-Serve] Error: '${SERVER_BIN}' not found. Run ./scripts/build_dgx_spark.sh first."
    exit 1
fi

if [ ! -f "${MODEL_GGUF}" ]; then
    echo "[SparkMiMo-Serve] Error: Model GGUF '${MODEL_GGUF}' does not exist."
    exit 1
fi

# Auto-discover companion DFlash 5-layer MTP sidecar if not explicitly passed
if [ -z "${DFLASH_GGUF}" ]; then
    CANDIDATE="${MODEL_GGUF%.gguf}-DFlash-MTP.gguf"
    if [ -f "${CANDIDATE}" ]; then
        DFLASH_GGUF="${CANDIDATE}"
    fi
fi

# Core DGX Spark GB10 Unified Memory & Cortex-X925 Runtime Environment
export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
export SPARK_PIN_X925="${SPARK_PIN_X925:-1}"
export SPARK_UMA_FADV_DONTNEED=1
# Single hardware work queue minimizes CUDA Graph launch latency at 1..4 Agent concurrency
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
# Default: 2 concurrent Agent slots x 131072 (128K) ctx = 262144 total KV tokens (~6.0 GiB KV in ISWA Q8_0!)
AGENT_SLOTS="${SPARK_AGENT_SLOTS:-2}"
TOTAL_CTX="${SPARK_TOTAL_CTX:-262144}"
BATCH_SIZE="${SPARK_BATCH_SIZE:-4096}"
UBATCH_SIZE="${SPARK_UBATCH_SIZE:-1024}"
THREADS="${SPARK_THREADS:-10}" # Exact count of Grace Cortex-X925 P-cores!

SPEC_ARGS=()
if [ -n "${DFLASH_GGUF}" ] && [ -f "${DFLASH_GGUF}" ]; then
    echo "[SparkMiMo-Serve] Activating 5-Layer DFlash MTP Speculative Decoding: ${DFLASH_GGUF}"
    SPEC_ARGS=(
        --model-draft "${DFLASH_GGUF}"
        --gpu-layers-draft 999
        --ctx-size-draft 4096
        --draft-max 6
        --draft-min 2
        --draft-p-min 0.72
    )
else
    echo "[SparkMiMo-Serve] Activating Zero-VRAM Agent Trajectory Suffix Speculation (draft-max=6, ngram=3)"
    SPEC_ARGS=(
        --lookup-ngram-min 3
        --draft-max 6
        --draft-min 2
    )
fi

echo "======================================================================"
echo " Launching SparkMiMo Agent Engine on ${HOST}:${PORT}"
echo "   Model       : ${MODEL_GGUF}"
echo "   Agent Slots : ${AGENT_SLOTS} (Total ISWA Context = ${TOTAL_CTX} tokens, KV = q8_0)"
echo "   Prefill     : batch=${BATCH_SIZE}, ubatch=${UBATCH_SIZE}, FlashAttn=ON, CacheReuse=256"
echo "   CPU Threads : ${THREADS} (Grace Cortex-X925 P-Core Affinity)"
echo "======================================================================"

exec "${SERVER_BIN}" \
    --model "${MODEL_GGUF}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --gpu-layers 999 \
    --no-mmap \
    --flash-attn on \
    --ctx-size "${TOTAL_CTX}" \
    --parallel "${AGENT_SLOTS}" \
    --batch-size "${BATCH_SIZE}" \
    --ubatch-size "${UBATCH_SIZE}" \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --cache-reuse 256 \
    --slot-prompt-similarity 0.85 \
    --threads "${THREADS}" \
    --threads-batch 16 \
    --cont-batching \
    --jinja \
    --metrics \
    "${SPEC_ARGS[@]}"
