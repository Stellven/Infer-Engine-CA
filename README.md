<div align="center">

# SparkMiMo-Engine

**面向 NVIDIA DGX Spark (`GB10 sm_121a`) 的 MiMo-V2.6-Flash-MOPD 定制 2-Bit (`Q2_MX`) 推理引擎**

[![简体中文](https://img.shields.io/badge/语言-简体中文%20(当前)-2ea44f?style=for-the-badge)](README.md)
[![English](https://img.shields.io/badge/Language-English-0969da?style=for-the-badge)](README_EN.md)

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square)](README.md)
[![Model](https://img.shields.io/badge/Model-MiMo--V2.6--Flash--MOPD%20(309B%2F15B)-ff6900?style=flat-square)](README.md)
[![Quantization](https://img.shields.io/badge/Quant-Q2__MX%20(2.50%20bpw)%20%2B%20Native%202--Bit%20Fallback-purple?style=flat-square)](README.md)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**🌐 语言选择 / Language**: **简体中文** | [**English**](README_EN.md)

</div>

---

**SparkMiMo-Engine** 是专为 **NVIDIA DGX Spark**（搭载 **GB10 Grace-Blackwell Superchip**，`sm_121a` 计算架构，**128 GB LPDDR5x 统一内存 UMA @ 273 GB/s**，运行 **DGX OS**）深度定制的 `llama.cpp` 衍生推理引擎，针对 **Xiaomi MiMo-V2.6-Flash-MOPD-MXFP4**（309B 总参数 / 15B 激活参数稀疏 MoE + 混合 SWA 注意力 + 5 层 DFlash 投机头）单路及 1~4 低并发 Agent 极致交互场景构建。

---

## 🚀 零配置一条命令直接运行（DGX Spark 开箱即用）

在全新 **DGX Spark（DGX OS）** 上克隆本仓库后，只需执行**一条命令**即可自动完成：**锁定拉取已验证的 `llama.cpp` 源码 → 自动注入全链路 `Q2_MX` / `sm_121a` CUDA 算子与编译 → 自动探测最快镜像拉取 `MiMo-V2.6-Flash-MOPD` + `DFlash` 权重 → 流式 2-bit 量化 → 清理 DGX OS 页缓存并锁定 `Cortex-X925` 大核 → 启动 8080 端口 OpenAI 兼容推理服务**：

```bash
git clone https://github.com/Stellven/Infer-Engine-CA.git
cd Infer-Engine-CA
./scripts/run_all_on_dgx_spark.sh
```

> **内置双保险运行模式**：
> * **默认模式（`SPARK_QUANT_MODE=q2_mx`）**：启用本项目定制的硬件对齐 `GGML_TYPE_Q2_MX = 44`（`2.50 bpw`，主模型仅 **94.3 GiB**）与专用 Blackwell `sm_121a` 融合算子。
> * **国内魔搭满速源**：`SPARK_MODEL_SOURCE=modelscope ./scripts/run_all_on_dgx_spark.sh`（脚本默认也会在 HuggingFace 直连受阻时自动切换 `hf-mirror.com`）。
> * **原生零枚举改动保底通道（`SPARK_QUANT_MODE=native_2bit`）**：不改动上游类型枚举、免本地转码，直接拉取官方预量化的 2-bit `Q2_K_S`（~106 GB）+ `DFlash-Q8_0`（~2.89 GB）配合 DGX Spark UMA 页缓存驱逐与 `Cortex-X925` 绑核即刻运行。

---

## 1. 为什么标准 `llama.cpp` 无法在单台 DGX Spark 上发挥极致性能？

| 核心瓶颈 | 标准 `llama.cpp` 默认行为 | SparkMiMo-Engine 定制优化方案 |
| :--- | :--- | :--- |
| **128 GB UMA 显存容量瓶颈** | 原生 `MXFP4` 权重约 **167 GB**，超出单台 DGX Spark 128 GB 物理内存；若转 `BF16` 中间文件需 **618 GB** 磁盘空间。 | 设计硬件对齐 **`GGML_TYPE_Q2_MX` (`44`, 2.50 bpw)** 微缩放格式，无损继承 `MXFP4` 的 32 元素 **`E8M0`** 指数并引入 4 组含精确零值峰度码本；**流式直转免 600 GB 中间文件**，主模型收敛至 **94.3 GiB**。 |
| **UMA 双页缓存 OOM 崩溃** | `--no-mmap` 读取 94 GiB GGUF 时，Linux Page Cache 与 CUDA 统一内存各占 94 GiB（合计 188 GiB > 128 GB），加载过半即触发 OOM。 | 定制 `spark_uma_pread_evict_pagecache` 加载器，每读取 **64 MiB** 立即调用 `POSIX_FADV_DONTNEED` 驱逐页缓存，加载期 OS 页缓存开销恒定 **≤ 64 MiB**。 |
| **GB10 24 MB L2 缓存冲刷** | 每步解码流式读取 ~4.5 GB MoE 专家权重，将 39 层 `SWA=128` KV Cache 反复踢出 GB10 的 24 MB L2 缓存。 | `Q2_MX` 专家权重采用 PTX `ld.global.cs`（L1+L2 Evict-First）流式绕过留存，同时调用 `cudaLimitPersistingL2CacheSize` 将 **13 MiB** 的 39 层 SWA KV Cache **永久钉在 GB10 L2 SRAM 内**。 |
| **Decode 带宽与 Prefill TTFT 兼顾** | 单一算子难以同时兼顾 `M=1..8` 低延迟解码与 `M=1024` 长上下文首字延迟（TTFT）。 | **双路径混合加速**：Decode 与 DFlash 验证（`M ≤ 16`，全程支持 **CUDA Graphs**）走 **4 条 PTX 指令 `prmt.b32 + __dp4a`** 同专家合并寄存器复用内核；大批量冷启动 Prefill（`M > 16`）接入 `convert.cu` 自动调用 **Blackwell 第五代 FP16/BF16 Tensor Cores (`cuBLASLt`)** 极速压低 TTFT。 |
| **非对称 `192/128` + Sink 注意力** | MiMo-V2.6 采用 `DK=192, DV=128` 非对称头维度 + 可学习 Attention Sink + `39 SWA : 9 GA` 混合层。 | 提供 `sm_121` **`192×128` + Learnable Sink FlashAttention** 内核（支持 `FP16` 与 `Q8_0` KV Cache 及 `SWA=128` 环形寻址），39/48 层注意力恒为 $O(128)$ 常数复杂度。 |
| **设备直连 DFlash + N-Gram 级联投机** | 传统单流自回归解码受限于 273 GB/s LPDDR5x 带宽，单步仅产 1 词元。 | 开启 `LLAMA_DFLASH_DEV=1` 设备显存零拷贝 **`draft-dflash,ngram-mod` 双级投机** + 内置 `SparkMimo2SpecEngine`（含 **MOPD 防工具调用死循环守卫**），单次主干验证并吐出 4~6 枚 Token。 |
| **Grace 异构大小核调度抖动** | GB10 CPU 含 10 颗 `Cortex-X925` 大核 + 10 颗 `Cortex-A725` 能效核，线程漂移至小核会拖慢 CUDA Graph 发射。 | 自动解析 ARMv9 `MIDR_EL1` (`0xD85`)，通过 `sched_setaffinity` 将主控与路由线程**严格绑定至 10 颗 `Cortex-X925` 超大核**。 |

---

## 2. DGX Spark 128 GB 统一内存（119.2 GiB 可用）精确分配预算

| 模块组件 | 量化 / 存储规格 | 物理内存占用 |
| :--- | :--- | :--- |
| **47 层 × 256 路由专家权重 (~298B 参数)** | **`GGML_TYPE_Q2_MX`** (Block=128, 4×32 `E8M0` + 6-bit 微调尾数 + 4 码本, `2.50 bpw`) | **86.7 GiB** |
| **稠密首层 + 48 层混合注意力 + 词表 + `BF16/F32` 路由门控 (~11B 参数)** | `Q6_K` 注意力/稠密首层 + **`F32` Router/Sink/Norm**（保护 MOPD 路由稳定性） | **7.6 GiB** |
| **5 层 `DFlash` 投机草稿侧车** | 官方 `Q8_0`（**2.89 GiB**）或定制转码版（**4.8 GiB**） | **2.9 ~ 4.8 GiB** |
| **2 路并发 × 64K~128K ISWA 混合 KV Cache** | 39 层 SWA@128 仅占 **13.0 MiB**（常驻 L2）+ 9 层 Global Attention `Q8_0` KV | **3.0 ~ 6.0 GiB** |
| **DGX OS 内核 + CUDA Context + CUDA Graphs 工作区** | 经 `tune_dgx_os.sh` 清理页缓存后 | **8.5 GiB** |
| **总计占用 / 安全余量** | **零 Swap、零双页缓存冗余** | **~109 ~ 113.6 GiB / 充裕安全缓冲** |

---

## 3. 工程目录结构

```text
.
├── CMakeLists.txt                                      # 独立核心库、Q2_MX 流式转换器、sm_121 内核与精度自测构建脚本
├── README.md                                           # 中文项目文档（顶部一键切换中/英文）
├── README_EN.md                                        # 英文项目文档（English Documentation）
├── LICENSE                                             # MIT 开源许可证
├── include/
│   ├── spark_q2_mx.h                                   # 40B 8字节对齐 block_q2_mx、36B Q8_1 兼容结构与4组含零值峰度码本
│   ├── spark_dgx_runtime.h                             # DGX Spark UMA 零双缓存读取、GB10 L2 驻留与 X925 绑核接口
│   └── spark_mimo2_mtp.h                               # MiMo-V2.6 双层级联 DFlash/MTP + MOPD 防循环投机引擎接口
├── kernels/
│   ├── cpu/q2_mx_cpu.c                                 # 闭式加权 MSE 最优量化器、MXFP4 直转算子、ARMv9.2 NEON SDOT 内核
│   └── cuda/
│       ├── q2_mx_vecdot_sm121.cuh                      # sm_121 4指令 prmt.b32+__dp4a 展开与 L2 cs/ca 缓存流控原语
│       ├── q2_mx_moe_sm121.cu                          # 同专家合并 mul_mat_id、分块 MMQ 与 convert.cu Tensor Core 反量化内核
│       ├── mimo2_fattn_sm121.cuh                       # MiMo-V2.6 非对称 192x128 + Learnable Sink FlashAttention (FP16/Q8_0 KV)
│       └── mimo2_fattn_sm121.cu                        # FlashAttention CUDA Host Launcher
├── engine/
│   ├── dgx_spark_uma/spark_dgx_runtime.cpp             # POSIX_FADV_DONTNEED 流式加载、L2 AccessPolicyWindow、X925 拓扑绑核
│   └── mimo2_mtp/spark_mimo2_mtp.cpp                   # Tier-1 O(1) Agent 后缀预测 + Tier-2 5层 DFlash 侧车协调器
├── tools/mxfp4_to_q2mx/
│   ├── spark_q2mx_transcode.cpp                        # 20核 OpenMP 流式 GGUF MXFP4 -> Q2_MX 直转器（峰值内存 < 512 MiB）
│   └── convert_hf_mimo26_mxfp4_to_q2mx.py              # HuggingFace/ModelScope XiaomiMiMo/MiMo-V2.6-Flash-MOPD 一键转换流水线
├── patches/
│   └── 0001-spark-mimo-q2mx-sm121-mtp.md               # 基于已验证提交 ee3a819 的 18 处全链路注入规范说明
├── scripts/
│   ├── run_all_on_dgx_spark.sh                         # ★ 一条命令全自动编译 + 下载权重 + 2-bit 量化 + OS 调优 + 启动服务
│   ├── download_and_prepare_models.py                  # 自动探测 HF/hf-mirror/ModelScope 拉取权重、合并分卷与流式转码编排器
│   ├── integrate_llamacpp.py                           # 全链路 18 锚点自动补丁器（支持 q2_mx 与 native_2bit 双模式）
│   ├── build_dgx_spark.sh                              # DGX Spark (sm_121a + Cortex-X925) 编译脚本（含自动回退保护）
│   ├── tune_dgx_os.sh                                  # DGX OS 128GB UMA 页缓存清理、sysctl、THP 与频率锁定脚本
│   └── serve_spark_agent.sh                            # 1~4 并发低延迟 Agent 服务启动器（draft-dflash,ngram-mod + Prefix Reuse）
├── deploy/spark-mimo-agent.service                     # DGX OS systemd 生产级自启动服务单元
├── benchmarks/bench_ttft_throughput.py                 # 冷启动 TTFT、多轮 Agent 缓存命中 TTFT 与并发解码吞吐压测工具
└── tests/test_q2_mx_accuracy.cpp                       # 1024例 PTX prmt 位级等价证明、MXFP4->Q2_MX 余弦相似度与 MTP 单元测试
```

---

## 4. 分步手动执行与基准压测指南（可选）

如果你已有离线权重或希望分步控制每个阶段：

```bash
# 1. 拉取已验证版本的 llama.cpp、注入全部 18 处 Q2_MX/CUDA 钩子并编译（自动跑通 1024 例位级自测）
./scripts/build_dgx_spark.sh

# 2. 自动下载并生成 2-bit Q2_MX 主模型与 DFlash-Q8_0 草稿权重（或直接用 spark-q2mx-transcode 转离线文件）
python3 scripts/download_and_prepare_models.py --models-dir /models --mode q2_mx

# 3. DGX OS 128 GB 统一内存预飞调优
sudo ./scripts/tune_dgx_os.sh

# 4. 启动低延迟 Agent 推理服务
SPARK_AGENT_SLOTS=2 ./scripts/serve_spark_agent.sh \
    /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf

# 5. 在另一终端运行 TTFT 与 Token Throughput 压测
python3 benchmarks/bench_ttft_throughput.py --url http://127.0.0.1:8080 --concurrency 2
```
