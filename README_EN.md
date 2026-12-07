<div align="center">

# SparkMiMo-Engine

**Custom 2-Bit Microscaling (`Q2_MX`) Inference Engine for MiMo-V2.6-Flash-MOPD on NVIDIA DGX Spark (`GB10 sm_121`)**

[![English](https://img.shields.io/badge/Language-English%20(Current)-2ea44f?style=for-the-badge)](README_EN.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-0969da?style=for-the-badge)](README.md)

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121)-76b900?style=flat-square)](README_EN.md)
[![Model](https://img.shields.io/badge/Model-MiMo--V2.6--Flash--MOPD%20(309B%2F15B)-ff6900?style=flat-square)](README_EN.md)
[![Quantization](https://img.shields.io/badge/Quant-Q2__MX%20(2.50%20bpw)-purple?style=flat-square)](README_EN.md)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**🌐 Language / 语言选择**: **English** | [**简体中文**](README.md)

</div>

---

**SparkMiMo-Engine** is a deeply customized `llama.cpp`-based inference engine engineered specifically for **NVIDIA DGX Spark** (powered by the **GB10 Grace-Blackwell Superchip**, compute capability **`sm_121`**, **128 GB LPDDR5x Unified Memory Architecture @ 273 GB/s**, running **NVIDIA DGX OS**). It is purpose-built to serve **Xiaomi MiMo-V2.6-Flash-MOPD-MXFP4** (309B total / 15B active sparse Mixture-of-Experts + Hybrid Interleaved Sliding Window Attention + 5-Layer DFlash Multi-Token Prediction) with **ultra-low TTFT** and **maximum single-stream / low-concurrency (1–4 slots) Agent token throughput**.

---

## 1. Why Standard `llama.cpp` Cannot Efficiently Serve This Workload on a Single DGX Spark

| Hardware / Model Bottleneck | Upstream `llama.cpp` Default Behavior | SparkMiMo-Engine Custom Architecture |
| :--- | :--- | :--- |
| **128 GB UMA Capacity Wall** | Native `MXFP4` weights consume **~165 GB**, exceeding a single DGX Spark's 128 GB unified memory; expanding to an intermediate `BF16` GGUF requires **618 GB** of NVMe storage. | Introduces hardware-aligned **`GGML_TYPE_Q2_MX` (`41`, 2.50 bpw)** microscaling blocks, losslessly preserving 32-element OCP **`E8M0`** exponents alongside 4 kurtosis-adaptive codebooks (with exact zeros). **Streaming direct transcode requires 0 bytes of BF16 staging**, shrinking the 309B trunk to **94.3 GiB**. |
| **UMA Double Page-Cache OOM** | Loading a 94 GiB GGUF with `--no-mmap` leaves a duplicate 94 GiB copy inside the Linux Page Cache while `cudaMalloc` allocates 94 GiB in the same shared 128 GB DRAM (`188 GiB > 128 GB`), triggering OOM mid-load. | Custom `spark_uma_pread_evict_pagecache` loader issues `POSIX_FADV_DONTNEED` after every **64 MiB** chunk, capping Linux Page Cache overhead at **≤ 64 MiB** throughout model initialization. |
| **GB10 24 MB L2 Cache Thrashing** | Streaming ~4.5 GB of active MoE expert weights per decode step flushes GB10's 24 MB L2 cache every layer, repeatedly evicting the 39-layer `SWA=128` KV caches. | Streams `Q2_MX` expert blocks with PTX `ld.global.cs` (L1+L2 Evict-First) while configuring `cudaLimitPersistingL2CacheSize` to **permanently pin all 39 `SWA=128` KV caches (13.0 MiB total) inside GB10's 24 MB L2 SRAM**. |
| **2-Bit Dequantization Compute Overhead** | Traditional 2-bit table lookups rely on shared memory or FP16 up-conversion, incurring bank conflicts and instruction bloat. | **4-Instruction PTX Dequant + Dot-Product**: 2 bit-spreads + 1 `prmt.b32` (`__byte_perm`) register lookup expand 2-bit indices directly into `int8x4` for hardware **`__dp4a`**; `mul_mat_id` dynamically coalesces identical experts across speculative tokens in registers. |
| **Asymmetric `192/128` + Sink Attention** | MiMo-V2.6 uses asymmetric `DK=192, DV=128` head dimensions, learnable attention sinks, and a `39 SWA : 9 GA` hybrid layout, causing unfused attention fallbacks that inflate TTFT. | Dedicated `sm_121` **`192×128` + Learnable Sink FlashAttention** CUDA kernels (supporting both `FP16` and `Q8_0` KV caches plus `SWA=128` modulo ring addressing), keeping 39/48 layers at strict $O(128)$ constant complexity. |
| **Missing `mimo2` MTP Speculative Path** | Upstream `draft-mtp` aborts with `MTP not supported for trunk architecture 'mimo2'`, leaving single-stream decode bottlenecked by the 273 GB/s LPDDR5x bus. | Implements a **Two-Tier Cascaded Speculative Engine**: Tier-1 zero-bandwidth $O(1)$ Agent JSON/code trajectory suffix lookup (protected by an **MOPD Anti-Repetition Loop Guard**) + Tier-2 **5-layer `DFlash` (SWA-1024) MTP sidecar** with adaptive horizon $K \in [2,7]$, emitting 4–6 accepted tokens per target forward pass. |
| **Grace Heterogeneous CPU Jitter** | GB10 pairs 10 high-IPC `Cortex-X925` P-cores with 10 `Cortex-A725` E-cores; OS migration onto E-cores stalls CUDA Graph launches and router dispatch. | Parses ARMv9 `MIDR_EL1` (`0xD85`) via sysfs and binds control, CUDA Graph launch, and MoE routing threads **exclusively to the 10 `Cortex-X925` P-cores** via `sched_setaffinity`. |

---

## 2. Exact 128 GB Unified Memory (`119.2 GiB` Usable) Budget on DGX Spark

| Subsystem | Precision / Layout Specification | Physical UMA Footprint |
| :--- | :--- | :--- |
| **47 Layers × 256 Routed MoE Experts (~298B params)** | **`GGML_TYPE_Q2_MX`** (Block=128, 4×32 `E8M0` + 6-bit fine mantissa + 4 codebooks, `2.50 bpw`) | **86.7 GiB** |
| **Dense Layer 0 + 48 Hybrid Attention Layers + Vocab + `BF16/F32` Routers (~11B params)** | `Q6_K` Attention/Dense-FFN + **`F32` Router/Sink/Norm** (preserves MOPD routing stability) | **7.6 GiB** |
| **5-Layer `DFlash` MTP Speculative Drafter Sidecar** | `Q2_MX` Experts + `Q6_K` SWA-1024 Attention | **4.8 GiB** |
| **2 Concurrent Agent Slots × 128K Context (256K Total) ISWA Hybrid KV Cache** | 39 SWA@128 layers take only **13.0 MiB** (pinned in L2) + 9 Global Attention layers @ `Q8_0` KV | **6.0 GiB** |
| **DGX OS Kernel + CUDA Context + CUDA Graphs Workspace** | After clean page-cache flush via `tune_dgx_os.sh` | **8.5 GiB** |
| **Grand Total / Safe Headroom** | **Zero Swap, Zero Duplicate Page-Cache Overhead** | **113.6 GiB / ~5.6 GiB Safe Margin** |

---

## 3. Repository Structure

```text
.
├── CMakeLists.txt                                      # Build script for core library, Q2_MX transcoder, sm_121 kernels & self-tests
├── README.md                                           # Chinese Documentation (with top language selector)
├── README_EN.md                                        # English Documentation (with top language selector)
├── LICENSE                                             # MIT License
├── include/
│   ├── spark_q2_mx.h                                   # 40B 8-byte-aligned block_q2_mx struct, 4 zero-preserving codebooks & host API
│   ├── spark_dgx_runtime.h                             # DGX Spark UMA zero-duplicate-cache loader, GB10 L2 pinning & X925 affinity API
│   └── spark_mimo2_mtp.h                               # MiMo-V2.6 two-tier cascaded DFlash/MTP + MOPD anti-loop speculative engine API
├── kernels/
│   ├── cpu/
│   │   └── q2_mx_cpu.c                                 # Closed-form weighted-MSE quantizer, MXFP4 transcoder & ARMv9.2 NEON SDOT kernel
│   └── cuda/
│       ├── q2_mx_vecdot_sm121.cuh                      # sm_121 4-instruction prmt.b32+__dp4a unpack & L2 cs/ca cache-streaming primitives
│       ├── q2_mx_moe_sm121.cu                          # Dynamic same-expert coalescing MoE mul_mat_id (MMVQ) & tiled Prefill (MMQ)
│       ├── mimo2_fattn_sm121.cuh                       # MiMo-V2.6 asymmetric 192x128 + Learnable Sink FlashAttention (FP16/Q8_0 KV)
│       └── mimo2_fattn_sm121.cu                        # FlashAttention CUDA host launchers
├── engine/
│   ├── dgx_spark_uma/spark_dgx_runtime.cpp             # POSIX_FADV_DONTNEED streaming reader, L2 AccessPolicyWindow & X925 P-core pinning
│   └── mimo2_mtp/spark_mimo2_mtp.cpp                   # Tier-1 O(1) Agent suffix lookup + Tier-2 5-layer DFlash MTP sidecar coordinator
├── tools/mxfp4_to_q2mx/
│   ├── spark_q2mx_transcode.cpp                        # 20-core OpenMP streaming GGUF MXFP4 -> Q2_MX transcoder (< 512 MiB peak RAM)
│   └── convert_hf_mimo26_mxfp4_to_q2mx.py              # Direct HuggingFace XiaomiMiMo/MiMo-V2.6-Flash-MOPD (+dflash/) conversion pipeline
├── patches/
│   └── 0001-spark-mimo-q2mx-sm121-mtp.md               # Exact llama.cpp type_traits, CUDA dispatch & ISWA/MTP integration specification
├── scripts/
│   ├── integrate_llamacpp.py                           # Idempotent semantic-anchor patcher injecting Q2_MX, sm_121 & UMA hooks into llama.cpp
│   ├── build_dgx_spark.sh                              # One-click DGX Spark (CUDA sm_121 + Grace Cortex-X925) pull, patch & build script
│   ├── tune_dgx_os.sh                                  # DGX OS 128 GB UMA page-cache drop, VM sysctl, THP & performance governor tuner
│   └── serve_spark_agent.sh                            # Low-latency 1..4 concurrent Agent server launcher (Prefix Cache Reuse + DFlash MTP)
├── deploy/
│   └── spark-mimo-agent.service                        # Production systemd service unit for NVIDIA DGX OS
├── benchmarks/
│   └── bench_ttft_throughput.py                        # Cold TTFT, multi-turn prefix-cached TTFT & concurrent decode throughput benchmark
└── tests/
    └── test_q2_mx_accuracy.cpp                         # Exhaustive 1,024-case PTX prmt bit-exact proof, MXFP4->Q2_MX SNR & MTP unit tests
```

---

## 4. Quick Start & Deployment on NVIDIA DGX Spark (DGX OS)

### Step 1: Clone, Auto-Patch `llama.cpp`, and Build for `sm_121` + `Cortex-X925`

On your DGX Spark terminal:

```bash
git clone https://github.com/Stellven/Infer-Engine-CA.git
cd Infer-Engine-CA
./scripts/build_dgx_spark.sh
```
> Automatically detects `nvcc` (targeting `-DCMAKE_CUDA_ARCHITECTURES="121"` and `-DGGML_CUDA_FA_ALL_QUANTS=ON`) and NVIDIA Grace ARMv9 flags (`-mcpu=cortex-x925`), builds `spark-q2mx-transcode`, runs `test-q2-mx-accuracy` to verify bit-level accuracy, clones upstream `llama.cpp`, injects all custom `Q2_MX`/`sm_121`/UMA/MTP hooks, and compiles `llama-server`.

### Step 2: Stream-Convert `MiMo-V2.6-Flash-MOPD-MXFP4` to `Q2_MX` (Zero 600 GB Staging File)

* **Option A — From an existing `MXFP4` GGUF file** ($O(1)$ streaming memory, `< 512 MiB` peak RAM):
  ```bash
  ./build_spark/spark-q2mx-transcode \
      --gguf-in /models/MiMo-V2.6-Flash-MOPD-MXFP4.gguf \
      --gguf-out /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf
  ```
  *(Optional: pass `--imatrix imatrix.dat` for importance-weighted centroid optimization.)*

* **Option B — From HuggingFace `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` directory** (converts both the 309B trunk and the `dflash/` 5-layer MTP drafter sidecar):
  ```bash
  python3 tools/mxfp4_to_q2mx/convert_hf_mimo26_mxfp4_to_q2mx.py \
      --hf-dir /models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD \
      -o /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf
  ```

### Step 3: Tune DGX OS Unified Memory & Lock Clocks

```bash
sudo ./scripts/tune_dgx_os.sh
```

### Step 4: Launch the Low-Latency Agent Inference Server

```bash
# Default: 2 concurrent Agent slots sharing 256K ISWA context with Prefix Cache Reuse & DFlash MTP enabled
SPARK_AGENT_SLOTS=2 ./scripts/serve_spark_agent.sh \
    /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf
```

### Step 5: Benchmark TTFT & Token Throughput

```bash
python3 benchmarks/bench_ttft_throughput.py \
    --url http://127.0.0.1:8080 \
    --prompt-tokens 4096 \
    --gen-tokens 256 \
    --concurrency 2
```
