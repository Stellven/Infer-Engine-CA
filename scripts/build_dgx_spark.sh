#!/usr/bin/env bash
# ==============================================================================
# SparkMiMo-Engine: One-Click Pull, Patch & Build Suite for NVIDIA DGX Spark
# Target Hardware : NVIDIA DGX Spark (GB10 Grace-Blackwell Superchip, sm_121a)
# Target OS       : NVIDIA DGX OS (Ubuntu 24.04 ARM64, CUDA 12.8+ / 13.x)
#
# Modes (`SPARK_QUANT_MODE`):
#   - `q2_mx`       (Default): Full custom 2.50-bpw Q2_MX + sm_121 CUDA kernels
#   - `native_2bit` (Fallback): Zero-enum-patch runtime (UMA + X925) for upstream Q2_K_S / IQ2
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LLAMACPP_DIR="${LLAMACPP_DIR:-${ENGINE_ROOT}/third_party/llama.cpp}"
LLAMACPP_COMMIT="${LLAMACPP_COMMIT:-ee3a81919c06e80d264a0d5ce3b5df6e5f49d722}"
BUILD_SPARK_DIR="${BUILD_SPARK_DIR:-${ENGINE_ROOT}/build_spark}"
SPARK_QUANT_MODE="${SPARK_QUANT_MODE:-q2_mx}"
SPARK_AUTO_FALLBACK="${SPARK_AUTO_FALLBACK:-1}"
JOBS="${JOBS:-20}" # GB10 features 20 ARMv9 cores (10x Cortex-X925 + 10x Cortex-A725)

echo "======================================================================"
echo " SparkMiMo-Engine Builder for NVIDIA DGX Spark (GB10 sm_121a)"
echo "   Mode            : ${SPARK_QUANT_MODE} (Auto-Fallback=${SPARK_AUTO_FALLBACK})"
echo "   Verified Commit : ${LLAMACPP_COMMIT:0:12}"
echo "======================================================================"

# 1. Probe CUDA & Architecture (`121` -> auto-promoted to `121a` by llama.cpp CMake for Blackwell)
CUDA_ARCH="${CUDA_ARCH:-121}"
HAS_NVCC=0
if command -v nvcc >/dev/null 2>&1; then
    HAS_NVCC=1
elif [ -x "/usr/local/cuda/bin/nvcc" ]; then
    export PATH="/usr/local/cuda/bin:${PATH}"
    HAS_NVCC=1
fi

if [ "${HAS_NVCC}" -eq 1 ]; then
    NVCC_VER="$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || echo 'unknown')"
    echo "[1/5] Detected CUDA nvcc ${NVCC_VER} -> targeting -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
else
    echo "[1/5] WARNING: nvcc not found in PATH. Building CPU/Transcoder targets only."
fi

# 2. Probe ARMv9.2 Grace (GB10 Cortex-X925) Compiler Flags
ARCH_NAME="$(uname -m)"
EXTRA_CPU_FLAGS=""
if [ "${ARCH_NAME}" = "aarch64" ]; then
    if echo "int main(){return 0;}" | c++ -x c++ - -mcpu=cortex-x925 -o /dev/null 2>/dev/null; then
        EXTRA_CPU_FLAGS="-mcpu=cortex-x925"
    elif echo "int main(){return 0;}" | c++ -x c++ - -mcpu=gb10 -o /dev/null 2>/dev/null; then
        EXTRA_CPU_FLAGS="-mcpu=gb10"
    else
        EXTRA_CPU_FLAGS="-march=armv9-a+i8mm+dotprod"
    fi
    echo "[2/5] Detected ARM64 Grace Host (${ARCH_NAME}) -> CFLAGS/CXXFLAGS='${EXTRA_CPU_FLAGS}'"
else
    echo "[2/5] Host architecture is ${ARCH_NAME}."
fi

# 3. Build Standalone SparkMiMo Core, `spark-q2mx-transcode`, and Numerical Self-Test
echo "[3/5] Building SparkMiMo standalone Q2_MX transcoder & verification suite..."
CMAKE_CUDA_FLAG="OFF"
if [ "${HAS_NVCC}" -eq 1 ]; then
    CMAKE_CUDA_FLAG="ON"
fi

cmake -S "${ENGINE_ROOT}" -B "${BUILD_SPARK_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSPARK_ENABLE_CUDA="${CMAKE_CUDA_FLAG}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    -DSPARK_ENABLE_OPENMP=ON \
    -DSPARK_BUILD_TESTS=ON

cmake --build "${BUILD_SPARK_DIR}" -j "${JOBS}"

echo "      Running Q2_MX numerical SNR, 1024-case prmt.b32 & MiMo2 MTP self-test..."
"${BUILD_SPARK_DIR}/test-q2-mx-accuracy"

# Helper function to configure and build llama.cpp in a given mode (`q2_mx` or `native_2bit`)
build_patched_llamacpp() {
    local mode="$1"
    echo "[4/5] Integrating SparkMiMo overlays into llama.cpp (mode=${mode})..."
    python3 "${ENGINE_ROOT}/scripts/integrate_llamacpp.py" \
        --llamacpp-dir "${LLAMACPP_DIR}" \
        --mode "${mode}" \
        --commit "${LLAMACPP_COMMIT}" \
        --clone

    echo "[5/5] Compiling customized llama.cpp (mode=${mode}, sm_${CUDA_ARCH}, FA_ALL_QUANTS, CUDA Graphs)..."
    local cmake_args=(
        -B "${LLAMACPP_DIR}/build"
        -S "${LLAMACPP_DIR}"
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_NATIVE=ON
    )

    if [ -n "${EXTRA_CPU_FLAGS}" ]; then
        cmake_args+=(
            -DCMAKE_C_FLAGS="${EXTRA_CPU_FLAGS}"
            -DCMAKE_CXX_FLAGS="${EXTRA_CPU_FLAGS}"
        )
    fi

    if [ "${HAS_NVCC}" -eq 1 ]; then
        cmake_args+=(
            -DGGML_CUDA=ON
            -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
            -DGGML_CUDA_FA_ALL_QUANTS=ON
            -DGGML_CUDA_GRAPHS=ON
            -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128
        )
    fi

    cmake "${cmake_args[@]}"
    cmake --build "${LLAMACPP_DIR}/build" \
        --target llama-server llama-cli llama-quantize llama-imatrix llama-gguf-split llama-bench \
        -j "${JOBS}"
}

if ! build_patched_llamacpp "${SPARK_QUANT_MODE}"; then
    if [ "${SPARK_QUANT_MODE}" = "q2_mx" ] && [ "${SPARK_AUTO_FALLBACK}" -eq 1 ]; then
        echo "======================================================================"
        echo " [SparkMiMo-Fallback] Custom Q2_MX patch hit an upstream conflict;"
        echo " automatically switching to guaranteed 'native_2bit' insurance mode!"
        echo "======================================================================"
        git -C "${LLAMACPP_DIR}" checkout -- . || true
        git -C "${LLAMACPP_DIR}" clean -fd || true
        rm -rf "${LLAMACPP_DIR}/build"
        SPARK_QUANT_MODE="native_2bit"
        build_patched_llamacpp "native_2bit"
    else
        exit 1
    fi
fi

# Record active build mode for `run_all_on_dgx_spark.sh`
echo "${SPARK_QUANT_MODE}" > "${BUILD_SPARK_DIR}/ACTIVE_QUANT_MODE"

echo "======================================================================"
echo " Build Complete! (Active Mode: ${SPARK_QUANT_MODE})"
echo "   - One-Command Download & Run : ./scripts/run_all_on_dgx_spark.sh"
echo "   - MXFP4->Q2_MX Transcoder    : ${BUILD_SPARK_DIR}/spark-q2mx-transcode"
echo "   - Customized llama-server    : ${LLAMACPP_DIR}/build/bin/llama-server"
echo "======================================================================"
