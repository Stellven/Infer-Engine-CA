<div align="center">

# SparkMiMo-Engine

**Custom 2-Bit Microscaling (`Q2_MX`) Inference Engine for MiMo-V2.6-Flash-MOPD on NVIDIA DGX Spark (`GB10 sm_121a`)**

[![English](https://img.shields.io/badge/Language-English%20(Current)-2ea44f?style=for-the-badge)](README_EN.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-0969da?style=for-the-badge)](README.md)

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square)](README_EN.md)
[![Model](https://img.shields.io/badge/Model-MiMo--V2.6--Flash--MOPD%20(309B%2F15B)-ff6900?style=flat-square)](README_EN.md)
[![Quantization](https://img.shields.io/badge/Quant-Q2__MX%20(2.50%20bpw)%20%2B%20Native%202--Bit%20Fallback-purple?style=flat-square)](README_EN.md)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**🌐 Language / 语言选择**: **English** | [**简体中文**](README.md)

</div>

---

**SparkMiMo-Engine** is a deeply customized `llama.cpp`-based inference engine engineered specifically for **NVIDIA DGX Spark** (powered by the **GB10 Grace-Blackwell Superchip**, compute capability **`sm_121a`**, **128 GB LPDDR5x Unified Memory Architecture @ 273 GB/s**, running **NVIDIA DGX OS**). It is purpose-built to serve **Xiaomi MiMo-V2.6-Flash-MOPD-MXFP4** (309B total / 15B active sparse Mixture-of-Experts + Hybrid Interleaved Sliding Window Attention + 5-Layer DFlash speculative drafter) with **ultra-low TTFT** and **maximum single-stream / low-concurrency (1–4 slots) Agent token throughput**.

---

## 🚀 True Single-Command Turnkey Launch on DGX Spark

On a fresh **NVIDIA DGX Spark (DGX OS)**, clone this repository and run **one single command** to automatically: **fetch the verified `llama.cpp` baseline (`ee3a819`) → inject all 18 `Q2_MX` & `sm_121a` CUDA kernel hooks and compile across 20 Grace cores → download `MiMo-V2.6-Flash-MOPD` + `DFlash` weights (with automatic `hf-mirror.com` / ModelScope fallback) → stream-quantize to 2-bit → flush DGX OS page caches & pin `Cortex-X925` P-cores → launch the OpenAI-compatible server on port `8080`**:

```bash
git clone https://github.com/Stellven/Infer-Engine-CA.git
cd Infer-Engine-CA
./scripts/run_all_on_dgx_spark.sh
```

> **Dual-Insurance Execution Modes**:
> * **Primary Mode (`SPARK_QUANT_MODE=q2_mx`, Default)**: Builds and runs our hardware-aligned `GGML_TYPE_Q2_MX = 44` (`2.50 bpw`, **94.3 GiB** trunk) with custom Blackwell `sm_121a` MoE kernels and `cuBLASLt` Tensor Core prefill.
> * **ModelScope High-Speed Mirror**: `SPARK_MODEL_SOURCE=modelscope ./scripts/run_all_on_dgx_spark.sh` (HuggingFace mode also auto-falls back to `hf-mirror.com` if direct access is throttled).
> * **Zero-Enum-Patch Fallback Insurance (`SPARK_QUANT_MODE=native_2bit`)**: Leaves upstream `ggml_type` 100% untouched, directly pulls official pre-quantized 2-bit `Q2_K_S` (~106 GB) + `DFlash-Q8_0` (~2.89 GB) shards, and runs immediately with DGX Spark UMA page-cache eviction and `Cortex-X925` P-core pinning.

---

## 1. Why Standard `llama.cpp` Cannot Reach Peak Performance Out of the Box on DGX Spark

| Hardware / Model Bottleneck | Upstream `llama.cpp` Default Behavior | SparkMiMo-Engine Custom Architecture |
| :--- | :--- | :--- |
| **128 GB UMA Capacity Wall** | Native `MXFP4` weights consume **~167 GB**, exceeding a single DGX Spark's 128 GB unified memory; expanding to an intermediate `BF16` GGUF requires **618 GB** of NVMe storage. | Introduces hardware-aligned **`GGML_TYPE_Q2_MX` (`44`, 2.50 bpw)** microscaling blocks, losslessly preserving 32-element OCP **`E8M0`** exponents alongside 4 kurtosis-adaptive codebooks (with exact zeros). **Streaming direct transcode requires 0 bytes of BF16 staging**, shrinking the 309B trunk to **94.3 GiB**. |
| **UMA Double Page-Cache OOM** | Loading a 94 GiB GGUF with `--no-mmap` leaves a duplicate 94 GiB copy inside the Linux Page Cache while `cudaMalloc` allocates 94 GiB in the same shared 128 GB DRAM (`188 GiB > 128 GB`), triggering OOM mid-load. | Custom `spark_uma_pread_evict_pagecache` loader issues `POSIX_FADV_DONTNEED` after every **64 MiB** chunk, capping Linux Page Cache overhead at **≤ 64 MiB** throughout model initialization. |
| **GB10 24 MB L2 Cache Thrashing** | Streaming ~4.5 GB of active MoE expert weights per decode step flushes GB10's 24 MB L2 cache every layer, repeatedly evicting the 39-layer `SWA=128` KV caches. | Streams `Q2_MX` expert blocks with PTX `ld.global.cs` (L1+L2 Evict-First) while configuring `cudaLimitPersistingL2CacheSize` to **permanently pin all 39 `SWA=128` KV caches (13.0 MiB total) inside GB10's 24 MB L2 SRAM**. |
| **Balancing Decode Bandwidth & Prefill TTFT** | A single kernel cannot simultaneously optimize `M=1..8` memory-bound MoE decode and `M=1024` compute-bound prompt prefill. | **Dual-Path Hybrid Dispatch**: Decode & DFlash verification (`M ≤ 16`, **100% CUDA Graph captured**) run our **4-instruction PTX `prmt.b32 + __dp4a`** dynamic same-expert coalescing kernel; large cold-prompt prefill (`M > 16`) wires into `convert.cu` to leverage **Blackwell 5th-Gen FP16/BF16 Tensor Cores (`cuBLASLt`)** for minimum TTFT. |
| **Asymmetric `192/128` + Sink Attention** | MiMo-V2.6 uses asymmetric `DK=192, DV=128` head dimensions, learnable attention sinks, and a `39 SWA : 9 GA` hybrid layout. | Dedicated `sm_121` **`192×128` + Learnable Sink FlashAttention** CUDA kernels (supporting both `FP16` and `Q8_0` KV caches plus `SWA=128` modulo ring addressing), keeping 39/48 layers at strict $O(128)$ constant complexity. |
| **Device-Direct DFlash + N-Gram Speculation** | Standard single-token autoregressive decode is capped by the 273 GB/s LPDDR5x bus. | Enables `LLAMA_DFLASH_DEV=1` zero-host-copy **`draft-dflash,ngram-mod` cascaded speculation** alongside `SparkMimo2SpecEngine` (with an **MOPD Anti-Repetition Loop Guard**), verifying and accepting 4–6 tokens per target forward pass. |
| **Grace Heterogeneous CPU Jitter** | GB10 pairs 10 high-IPC `Cortex-X925` P-cores with 10 `Cortex-A725` E-cores; OS migration onto E-cores stalls CUDA Graph launches and router dispatch. | Parses ARMv9 `MIDR_EL1` (`0xD85`) via sysfs and binds control, CUDA Graph launch, and MoE routing threads **exclusively to the 10 `Cortex-X925` P-cores** via `sched_setaffinity`. |

---

## 2. Exact 128 GB Unified Memory (`119.2 GiB` Usable) Budget on DGX Spark

| Subsystem | Precision / Layout Specification | Physical UMA Footprint |
| :--- | :--- | :--- |
| **47 Layers × 256 Routed MoE Experts (~298B params)** | **`GGML_TYPE_Q2_MX`** (Block=128, 4×32 `E8M0` + 6-bit fine mantissa + 4 codebooks, `2.50 bpw`) | **86.7 GiB** |
| **Dense Layer 0 + 48 Hybrid Attention Layers + Vocab + `BF16/F32` Routers (~11B params)** | `Q6_K` Attention/Dense-FFN + **`F32` Router/Sink/Norm** (preserves MOPD routing stability) | **7.6 GiB** |
| **5-Layer `DFlash` Speculative Drafter Sidecar** | Official `Q8_0` (**2.89 GiB**) or locally converted sidecar (**4.8 GiB**) | **2.9 – 4.8 GiB** |
| **2 Concurrent Agent Slots × 64K–128K ISWA Hybrid KV Cache** | 39 SWA@128 layers take only **13.0 MiB** (pinned in L2) + 9 Global Attention layers @ `Q8_0` KV | **3.0 – 6.0 GiB** |
| **DGX OS Kernel + CUDA Context + CUDA Graphs Workspace** | After clean page-cache flush via `tune_dgx_os.sh` | **8.5 GiB** |
| **Grand Total / Safe Headroom** | **Zero Swap, Zero Duplicate Page-Cache Overhead** | **~109 – 113.6 GiB / Ample Headroom** |

---

## 3. Repository Structure

```text
.
├── CMakeLists.txt                                      # Build script for core library, Q2_MX transcoder, sm_121 kernels & self-tests
├── README.md                                           # Chinese Documentation (with top language selector)
├── README_EN.md                                        # English Documentation (with top language selector)
├── LICENSE                                             # MIT License
├── include/
│   ├── spark_q2_mx.h                                   # 40B 8-byte-aligned block_q2_mx, 36B Q8_1 parity struct & 4 zero-preserving codebooks
│   ├── spark_dgx_runtime.h                             # DGX Spark UMA zero-duplicate-cache loader, GB10 L2 pinning & X925 affinity API
│   └── spark_mimo2_mtp.h                               # MiMo-V2.6 two-tier cascaded DFlash/MTP + MOPD anti-loop speculative engine API
├── kernels/
│   ├── cpu/q2_mx_cpu.c                                 # Closed-form weighted-MSE quantizer, MXFP4 transcoder & ARMv9.2 NEON SDOT kernel
│   └── cuda/
│       ├── q2_mx_vecdot_sm121.cuh                      # sm_121 4-instruction prmt.b32+__dp4a unpack & L2 cs/ca cache-streaming primitives
│       ├── q2_mx_moe_sm121.cu                          # Same-expert coalescing mul_mat_id, tiled MMQ & convert.cu Tensor Core dequantizers
│       ├── mimo2_fattn_sm121.cuh                       # MiMo-V2.6 asymmetric 192x128 + Learnable Sink FlashAttention (FP16/Q8_0 KV)
│       └── mimo2_fattn_sm121.cu                        # FlashAttention CUDA host launchers
├── engine/
│   ├── dgx_spark_uma/spark_dgx_runtime.cpp             # POSIX_FADV_DONTNEED streaming reader, L2 AccessPolicyWindow & X925 P-core pinning
│   └── mimo2_mtp/spark_mimo2_mtp.cpp                   # Tier-1 O(1) Agent suffix lookup + Tier-2 5-layer DFlash sidecar coordinator
├── tools/mxfp4_to_q2mx/
│   ├── spark_q2mx_transcode.cpp                        # 20-core OpenMP streaming GGUF MXFP4 -> Q2_MX transcoder (< 512 MiB peak RAM)
│   └── convert_hf_mimo26_mxfp4_to_q2mx.py              # Direct HuggingFace/ModelScope XiaomiMiMo/MiMo-V2.6-Flash-MOPD conversion pipeline
├── patches/
│   └── 0001-spark-mimo-q2mx-sm121-mtp.md               # Verified 18-anchor integration specification against llama.cpp commit ee3a819
├── scripts/
│   ├── run_all_on_dgx_spark.sh                         # ★ Single-command turnkey build + weight download + 2-bit quantize + OS tune + serve
│   ├── download_and_prepare_models.py                  # Auto-mirror (HF/hf-mirror/ModelScope) downloader, shard merger & Q2_MX orchestrator
│   ├── integrate_llamacpp.py                           # Verified 18-anchor semantic patcher supporting `q2_mx` & `native_2bit` modes
│   ├── build_dgx_spark.sh                              # DGX Spark (sm_121a + Grace Cortex-X925) builder with automatic fallback insurance
│   ├── tune_dgx_os.sh                                  # DGX OS 128 GB UMA page-cache drop, VM sysctl, THP & performance governor tuner
│   └── serve_spark_agent.sh                            # Low-latency 1..4 concurrent Agent server launcher (`draft-dflash,ngram-mod`)
├── deploy/spark-mimo-agent.service                     # Production systemd service unit for NVIDIA DGX OS
├── benchmarks/bench_ttft_throughput.py                 # Cold TTFT, multi-turn prefix-cached TTFT & concurrent decode throughput benchmark
└── tests/test_q2_mx_accuracy.cpp                       # Exhaustive 1,024-case PTX prmt bit-exact proof, MXFP4->Q2_MX SNR & MTP unit tests
```

---

## 4. Manual Step-by-Step Workflow & Benchmarking (Optional)

If you already have offline weights or prefer running each phase individually:

```bash
# 1. Fetch verified llama.cpp, inject all 18 Q2_MX/CUDA hooks & compile (runs 1,024-case self-test)
./scripts/build_dgx_spark.sh

# 2. Download & stream-transcode 2-bit Q2_MX trunk + DFlash-Q8_0 sidecar (or use spark-q2mx-transcode offline)
python3 scripts/download_and_prepare_models.py --models-dir /models --mode q2_mx

# 3. Tune DGX OS 128 GB Unified Memory & lock clocks
sudo ./scripts/tune_dgx_os.sh

# 4. Launch the Low-Latency Agent Inference Server
SPARK_AGENT_SLOTS=2 ./scripts/serve_spark_agent.sh \
    /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf

# 5. Benchmark cold TTFT, prefix-cached multi-turn TTFT & concurrent token throughput
python3 benchmarks/bench_ttft_throughput.py --url http://127.0.0.1:8080 --concurrency 2
```
