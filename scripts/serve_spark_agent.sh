#!/usr/bin/env bash
# ==============================================================================
# SparkMiMo-Engine: Low-Latency Agent Inference Launcher for DGX Spark (GB10)
#
# Verified against `llama.cpp` v1.1.1+ (`ee3a819`):
#   - Model        : Xiaomi MiMo-V2.6-Flash-MOPD (309B Total / 15B Active) @ 2-Bit
#                    (Supports both custom `Q2_MX` 2.50-bpw & upstream `Q2_K_S` / `IQ2`)
#   - Speculative  : Native GPU Device-Buffer 5-Layer DFlash (`--spec-type draft-dflash,ngram-mod`
#                    with `LLAMA_DFLASH_DEV=1`, `--spec-draft-n-max 6`, `--spec-draft-p-min 0.72`),
#                    or zero-VRAM `--spec-type ngram-mod` fallback when no DFlash sidecar is given.
#   - KV Cache     : Hybrid ISWA (39x128-token rolling SWA pinned in GB10 L2 + 9x GA @ Q8_0)
#   - UMA Safety   : `--no-mmap` + `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` + `POSIX_FADV_DONTNEED`
#   - CPU Affinity : Pinned strictly to 10x Grace Arm Cortex-X925 P-cores (`SPARK_PIN_X925=1`)
# ==============================================================================
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path-to-MiMo-V2.6-Flash-MOPD-2bit.gguf> [optional-DFlash-Q8_0.gguf]"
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

# Auto-discover companion DFlash 5-layer speculative drafter sidecar in the same directory
if [ -z "${DFLASH_GGUF}" ]; then
    MODEL_DIR="$(dirname "${MODEL_GGUF}")"
    for cand in \
        "${MODEL_GGUF%.gguf}-DFlash-MTP.gguf" \
        "${MODEL_DIR}/MiMo-V2.6-Flash-MOPD-DFlash-Q8_0.gguf" \
        "${MODEL_DIR}/MiMo-V2.6-Flash-MOPD-DFlash-BF16.gguf"; do
        if [ -f "${cand}" ]; then
            DFLASH_GGUF="${cand}"
            break
        fi
    done
    # Wildcard search for any dflash*.gguf in MODEL_DIR if still empty
    if [ -z "${DFLASH_GGUF}" ]; then
        FOUND_DFLASH="$(find "${MODEL_DIR}" -maxdepth 1 -iname "*dflash*.gguf" 2>/dev/null | head -n 1 || true)"
        if [ -n "${FOUND_DFLASH}" ] && [ -f "${FOUND_DFLASH}" ]; then
            DFLASH_GGUF="${FOUND_DFLASH}"
        fi
    fi
fi

# Core DGX Spark GB10 Unified Memory, Device-Direct DFlash & Cortex-X925 Runtime Environment
export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1
export LLAMA_DFLASH_DEV=1
export SPARK_PIN_X925="${SPARK_PIN_X925:-1}"
export SPARK_UMA_FADV_DONTNEED=1
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
AGENT_SLOTS="${SPARK_AGENT_SLOTS:-2}"
TOTAL_CTX="${SPARK_TOTAL_CTX:-131072}"
BATCH_SIZE="${SPARK_BATCH_SIZE:-4096}"
UBATCH_SIZE="${SPARK_UBATCH_SIZE:-1024}"
THREADS="${SPARK_THREADS:-10}" # Exact count of Grace Cortex-X925 P-cores

SPEC_ARGS=()
if [ -n "${DFLASH_GGUF}" ] && [ -f "${DFLASH_GGUF}" ]; then
    echo "[SparkMiMo-Serve] Activating Cascaded 5-Layer DFlash + N-Gram Speculative Decoding: ${DFLASH_GGUF}"
    SPEC_ARGS=(
        --spec-type "draft-dflash,ngram-mod"
        --model-draft "${DFLASH_GGUF}"
        --gpu-layers-draft all
        --spec-draft-n-max 6
        --spec-draft-n-min 2
        --spec-draft-p-min 0.72
        --spec-ngram-mod-n-max 6
        --spec-ngram-mod-n-min 2
    )
else
    echo "[SparkMiMo-Serve] Activating Zero-VRAM Agent Trajectory N-Gram Speculation (ngram-mod, max=6)"
    SPEC_ARGS=(
        --spec-type "ngram-mod"
        --spec-ngram-mod-n-max 6
        --spec-ngram-mod-n-min 2
        --spec-ngram-mod-n-match 3
    )
fi

echo "======================================================================"
echo " Launching SparkMiMo Agent Engine on ${HOST}:${PORT}"
echo "   Model       : ${MODEL_GGUF}"
echo "   DFlash Side : ${DFLASH_GGUF:-<none: using ngram-mod>}"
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
