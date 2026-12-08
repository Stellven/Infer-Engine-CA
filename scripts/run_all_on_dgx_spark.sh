#!/usr/bin/env bash
# ==============================================================================
# SparkMiMo-Engine: True Single-Command End-to-End Runner for NVIDIA DGX Spark
#
# What this single command does automatically on a fresh DGX Spark (DGX OS):
#   1. Pulls verified `llama.cpp`, injects all `Q2_MX` + `sm_121a` + UMA + X925
#      optimizations (with automatic fallback to `native_2bit` if ever needed),
#      compiles all binaries across 20 Grace cores, and runs 1024-case self-tests.
#   2. Automatically downloads `MiMo-V2.6-Flash-MOPD` + `DFlash` (`Q8_0`) weights
#      from HuggingFace (auto-falling back to `hf-mirror.com` or `--source modelscope`),
#      merges shards if needed, and streams `MXFP4 -> Q2_MX` (2.50 bpw, ~94.3 GiB).
#   3. Tunes DGX OS 128 GB Unified Memory (flushes clean Linux Page Cache, locks
#      Cortex-X925 performance governor & GB10 persistence mode).
#   4. Launches the OpenAI-compatible Low-Latency Agent server on port 8080 with
#      Prefix Cache Reuse + 5-Layer DFlash GPU speculative decoding enabled!
#
# Usage:
#   ./scripts/run_all_on_dgx_spark.sh
#
# Optional Environment Overrides:
#   MODELS_DIR=/data/models              (Default: /models if writable, else ./models)
#   SPARK_QUANT_MODE=q2_mx|native_2bit   (Default: q2_mx)
#   SPARK_MODEL_SOURCE=gguf|modelscope   (Default: gguf)
#   PORT=8080 SPARK_AGENT_SLOTS=2
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Choose `/models` if writable (or creatable via root), otherwise `./models` inside workspace
if [ -z "${MODELS_DIR:-}" ]; then
    if [ -w "/models" ] || { [ "$(id -u)" -eq 0 ] && mkdir -p /models 2>/dev/null; }; then
        MODELS_DIR="/models"
    else
        MODELS_DIR="${ENGINE_ROOT}/models"
    fi
fi
mkdir -p "${MODELS_DIR}"

export SPARK_QUANT_MODE="${SPARK_QUANT_MODE:-q2_mx}"
SPARK_MODEL_SOURCE="${SPARK_MODEL_SOURCE:-gguf}"

echo "======================================================================"
echo " SparkMiMo-Engine: End-to-End Automated Setup & Launch on DGX Spark"
echo "   Models Directory : ${MODELS_DIR}"
echo "   Quant Mode       : ${SPARK_QUANT_MODE}"
echo "   Download Source  : ${SPARK_MODEL_SOURCE}"
echo "======================================================================"

# Step 1: Build Engine, Patch Verified llama.cpp & Run Bit-Exact Self-Tests
"${SCRIPT_DIR}/build_dgx_spark.sh"

# Read actual active build mode (in case auto-fallback switched to `native_2bit`)
ACTIVE_MODE="${SPARK_QUANT_MODE}"
if [ -f "${ENGINE_ROOT}/build_spark/ACTIVE_QUANT_MODE" ]; then
    ACTIVE_MODE="$(cat "${ENGINE_ROOT}/build_spark/ACTIVE_QUANT_MODE" | tr -d '[:space:]')"
fi

# Step 2: Download Weights (if not already present) & Stream-Transcode to 2-Bit
RESOLVED_ENV="${ENGINE_ROOT}/build_spark/resolved_models.env"
python3 "${SCRIPT_DIR}/download_and_prepare_models.py" \
    --models-dir "${MODELS_DIR}" \
    --mode "${ACTIVE_MODE}" \
    --source "${SPARK_MODEL_SOURCE}" \
    --write-env-file "${RESOLVED_ENV}"

# shellcheck disable=SC1090
source "${RESOLVED_ENV}"

# Step 3: DGX OS 128 GB UMA Pre-Flight Tuning (non-fatal if sudo requires password interactively)
if [ "$(id -u)" -eq 0 ]; then
    "${SCRIPT_DIR}/tune_dgx_os.sh" || true
elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo "${SCRIPT_DIR}/tune_dgx_os.sh" || true
else
    echo "[SparkMiMo] Tip: Run 'sudo ./scripts/tune_dgx_os.sh' (or run with sudo) to drop clean OS page cache before heavy 128K runs."
fi

# Step 4: Launch Low-Latency Agent Server with DFlash Speculative Decoding
exec "${SCRIPT_DIR}/serve_spark_agent.sh" "${RESOLVED_MODEL_GGUF}" "${RESOLVED_DFLASH_GGUF}"
