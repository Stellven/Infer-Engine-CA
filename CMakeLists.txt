cmake_minimum_required(VERSION 3.22)
project(SparkMiMoEngine LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(SPARK_ENABLE_CUDA   "Build Blackwell sm_121 (GB10) Q2_MX & MiMo2 FlashAttention CUDA kernels" OFF)
option(SPARK_ENABLE_OPENMP "Enable multi-threaded OpenMP acceleration for MXFP4->Q2_MX transcoder"   ON)
option(SPARK_BUILD_TESTS   "Build numerical accuracy & MTP speculative verification self-tests"      ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Detect ARM64 NVIDIA Grace (GB10: Cortex-X925 + Cortex-A725) optimization flags
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mcpu=cortex-x925" COMPILER_SUPPORTS_X925)
    check_cxx_compiler_flag("-mcpu=gb10"        COMPILER_SUPPORTS_GB10)
    check_cxx_compiler_flag("-march=armv9-a+i8mm+dotprod" COMPILER_SUPPORTS_ARMV9)

    if(COMPILER_SUPPORTS_X925)
        add_compile_options(-mcpu=cortex-x925)
        message(STATUS "[SparkMiMo] Enabled native Arm Cortex-X925 (-mcpu=cortex-x925) tuning")
    elseif(COMPILER_SUPPORTS_GB10)
        add_compile_options(-mcpu=gb10)
        message(STATUS "[SparkMiMo] Enabled native NVIDIA GB10 (-mcpu=gb10) tuning")
    elseif(COMPILER_SUPPORTS_ARMV9)
        add_compile_options(-march=armv9-a+i8mm+dotprod)
        message(STATUS "[SparkMiMo] Enabled ARMv9-A + I8MM + DotProd tuning")
    endif()
endif()

if(MSVC)
    add_compile_options(/O2 /W3)
else()
    add_compile_options(-O3 -Wall -Wextra -Wno-unused-function)
endif()

if(SPARK_ENABLE_OPENMP)
    find_package(OpenMP QUIET)
endif()

# 1. Core SparkMiMo CPU/UMA/MTP Engine Library (`spark_mimo_core`)
add_library(spark_mimo_core STATIC
    kernels/cpu/q2_mx_cpu.c
    engine/dgx_spark_uma/spark_dgx_runtime.cpp
    engine/mimo2_mtp/spark_mimo2_mtp.cpp
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(spark_mimo_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(spark_mimo_core PUBLIC pthread m)
endif()

# 2. Shared Library (`spark_q2mx_shared`) for Python HuggingFace Safetensors Fast Transcoding
add_library(spark_q2mx_shared SHARED
    kernels/cpu/q2_mx_cpu.c
    engine/dgx_spark_uma/spark_dgx_runtime.cpp
    tools/mxfp4_to_q2mx/spark_q2mx_transcode.cpp
)
target_compile_definitions(spark_q2mx_shared PRIVATE SPARK_SHARED_LIB_BUILD=1)
if(OpenMP_CXX_FOUND)
    target_link_libraries(spark_q2mx_shared PUBLIC OpenMP::OpenMP_CXX)
endif()

# 3. Optional Blackwell GB10 (`sm_121`) CUDA Kernel Library (`spark_mimo_cuda_sm121`)
if(SPARK_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "121" CACHE STRING "Target NVIDIA DGX Spark GB10 sm_121" FORCE)
    endif()
    message(STATUS "[SparkMiMo] Building CUDA kernels for architecture: sm_${CMAKE_CUDA_ARCHITECTURES}")

    add_library(spark_mimo_cuda_sm121 STATIC
        kernels/cuda/q2_mx_moe_sm121.cu
        kernels/cuda/mimo2_fattn_sm121.cu
    )
    set_target_properties(spark_mimo_cuda_sm121 PROPERTIES
        CUDA_STANDARD 17
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
    target_compile_options(spark_mimo_cuda_sm121 PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo -Xptxas=-v>
    )
    target_compile_definitions(spark_mimo_cuda_sm121 PUBLIC SPARK_CUDA_L2_IMPL=1)
    target_compile_definitions(spark_mimo_core PUBLIC SPARK_USE_CUDA=1 SPARK_CUDA_L2_IMPL=1)
    target_link_libraries(spark_mimo_core PUBLIC spark_mimo_cuda_sm121 CUDA::cudart)
endif()

# 4. Standalone Zero-Intermediate-File GGUF MXFP4 -> Q2_MX Transcoder CLI
add_executable(spark-q2mx-transcode
    tools/mxfp4_to_q2mx/spark_q2mx_transcode.cpp
)
target_link_libraries(spark-q2mx-transcode PRIVATE spark_mimo_core)

# 5. Numerical Precision, DP4A Parity & MTP Speculative Engine Self-Test
if(SPARK_BUILD_TESTS)
    enable_testing()
    add_executable(test-q2-mx-accuracy
        tests/test_q2_mx_accuracy.cpp
    )
    target_link_libraries(test-q2-mx-accuracy PRIVATE spark_mimo_core)
    add_test(NAME Q2MX_Accuracy_And_MTP_Suite COMMAND test-q2-mx-accuracy)
endif()
