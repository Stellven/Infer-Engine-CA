#!/usr/bin/env bash
# ==============================================================================
# SparkMiMo-Engine: One-Click Pull, Patch & Build Suite for NVIDIA DGX Spark
# Target Hardware : NVIDIA DGX Spark (GB10 Grace-Blackwell Superchip, sm_121)
# Target OS       : NVIDIA DGX OS (Ubuntu 24.04 ARM64, CUDA 12.8+ / 13.x)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
LLAMACPP_DIR="${LLAMACPP_DIR:-${ENGINE_ROOT}/third_party/llama.cpp}"
BUILD_SPARK_DIR="${BUILD_SPARK_DIR:-${ENGINE_ROOT}/build_spark}"
JOBS="${JOBS:-20}" # GB10 features 20 ARMv9 cores (10x Cortex-X925 + 10x Cortex-A725)

echo "======================================================================"
echo " SparkMiMo-Engine Builder for NVIDIA DGX Spark (GB10 sm_121)"
echo "======================================================================"

# 1. Probe CUDA & Architecture (`sm_121` for GB10)
CUDA_ARCH="${CUDA_ARCH:-121}"
HAS_NVCC=0
if command -v nvcc >/dev/null 2>&1; then
    HAS_NVCC=1
    NVCC_VER="$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || echo 'unknown')"
    echo "[1/5] Detected CUDA nvcc ${NVCC_VER} -> targeting -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
else
    echo "[1/5] WARNING: nvcc not found in PATH (/usr/local/cuda/bin). Building CPU/Transcoder targets only."
    if [ -x "/usr/local/cuda/bin/nvcc" ]; then
        export PATH="/usr/local/cuda/bin:${PATH}"
        HAS_NVCC=1
        echo "      Found /usr/local/cuda/bin/nvcc and added to PATH."
    fi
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
    echo "[2/5] Host architecture is ${ARCH_NAME} (cross/workstation mode)."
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

echo "      Running Q2_MX numerical SNR, DP4A parity & MiMo2 MTP self-test..."
"${BUILD_SPARK_DIR}/test-q2-mx-accuracy"

# 4. Clone & Patch Upstream `llama.cpp` with SparkMiMo Q2_MX / sm_121 / UMA / MTP Overlays
echo "[4/5] Integrating SparkMiMo overlays into llama.cpp (${LLAMACPP_DIR})..."
python3 "${ENGINE_ROOT}/scripts/integrate_llamacpp.py" \
    --llamacpp-dir "${LLAMACPP_DIR}" \
    --clone

# 5. Build Patched `llama.cpp` (`llama-server`, `llama-cli`, `llama-quantize`, `llama-imatrix`, `llama-bench`)
echo "[5/5] Compiling customized llama.cpp for DGX Spark (sm_${CUDA_ARCH}, FA_ALL_QUANTS, CUDA Graphs)..."
LLAMA_CMAKE_ARGS=(
    -B "${LLAMACPP_DIR}/build"
    -S "${LLAMACPP_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_NATIVE=ON
)

if [ -n "${EXTRA_CPU_FLAGS}" ]; then
    LLAMA_CMAKE_ARGS+=(
        -DCMAKE_C_FLAGS="${EXTRA_CPU_FLAGS}"
        -DCMAKE_CXX_FLAGS="${EXTRA_CPU_FLAGS}"
    )
fi

if [ "${HAS_NVCC}" -eq 1 ]; then
    LLAMA_CMAKE_ARGS+=(
        -DGGML_CUDA=ON
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
        -DGGML_CUDA_FA_ALL_QUANTS=ON
        -DGGML_CUDA_GRAPHS=ON
        -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128
    )
fi

cmake "${LLAMA_CMAKE_ARGS[@]}"
cmake --build "${LLAMACPP_DIR}/build" \
    --target llama-server llama-cli llama-quantize llama-imatrix llama-bench \
    -j "${JOBS}"

echo "======================================================================"
echo " Build Complete!"
echo "   - MXFP4->Q2_MX Transcoder : ${BUILD_SPARK_DIR}/spark-q2mx-transcode"
echo "   - Customized llama-server : ${LLAMACPP_DIR}/build/bin/llama-server"
echo "   - Next Step (OS Tuning)   : sudo ./scripts/tune_dgx_os.sh"
echo "   - Next Step (Quantize)    : python3 tools/mxfp4_to_q2mx/convert_hf_mimo26_mxfp4_to_q2mx.py --help"
echo "   - Next Step (Agent Serve) : ./scripts/serve_spark_agent.sh /path/to/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf"
echo "======================================================================"
