<div align="center">

# SparkMiMo-Engine

**面向 NVIDIA DGX Spark (`GB10 sm_121`) 的 MiMo-V2.6-Flash-MOPD 定制 2-Bit (`Q2_MX`) 推理引擎**

[![简体中文](https://img.shields.io/badge/语言-简体中文%20(当前)-2ea44f?style=for-the-badge)](README.md)
[![English](https://img.shields.io/badge/Language-English-0969da?style=for-the-badge)](README_EN.md)

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121)-76b900?style=flat-square)](README.md)
[![Model](https://img.shields.io/badge/Model-MiMo--V2.6--Flash--MOPD%20(309B%2F15B)-ff6900?style=flat-square)](README.md)
[![Quantization](https://img.shields.io/badge/Quant-Q2__MX%20(2.50%20bpw)-purple?style=flat-square)](README.md)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

**🌐 语言选择 / Language**: **简体中文** | [**English**](README_EN.md)

</div>

---

**SparkMiMo-Engine** 是专为 **NVIDIA DGX Spark**（搭载 **GB10 Grace-Blackwell Superchip**，`sm_121` 计算架构，**128 GB LPDDR5x 统一内存 UMA @ 273 GB/s**，运行 **DGX OS**）深度定制的 `llama.cpp` 衍生推理引擎，针对 **Xiaomi MiMo-V2.6-Flash-MOPD-MXFP4**（309B 总参数 / 15B 激活参数稀疏 MoE + 混合 SWA 注意力 + 5 层 DFlash MTP 投机头）单路及 1~4 低并发 Agent 极致交互场景构建。

---

## 1. 为什么标准 `llama.cpp` 无法在单台 DGX Spark 上高效运行该模型？

| 核心瓶颈 | 标准 `llama.cpp` 默认行为 | SparkMiMo-Engine 定制优化方案 |
| :--- | :--- | :--- |
| **128 GB UMA 显存容量瓶颈** | 原生 `MXFP4` 权重约 **165 GB**，超出单台 DGX Spark 128 GB 物理内存；若转 `BF16` 中间文件需 **618 GB** 磁盘空间。 | 设计硬件对齐 **`GGML_TYPE_Q2_MX` (`41`, 2.50 bpw)** 微缩放格式，无损继承 `MXFP4` 的 32 元素 **`E8M0`** 指数并引入 4 组含精确零值峰度码本；**流式直转免 600 GB 中间文件**，主模型收敛至 **94.3 GiB**。 |
| **UMA 双页缓存 OOM 崩溃** | `--no-mmap` 读取 94 GiB GGUF 时，Linux Page Cache 与 CUDA 统一内存各占 94 GiB（合计 188 GiB > 128 GB），加载过半即触发 OOM。 | 定制 `spark_uma_pread_evict_pagecache` 加载器，每读取 **64 MiB** 立即调用 `POSIX_FADV_DONTNEED` 驱逐页缓存，加载期 OS 页缓存开销恒定 **≤ 64 MiB**。 |
| **GB10 24 MB L2 缓存冲刷** | 每步解码流式读取 ~4.5 GB MoE 专家权重，将 39 层 `SWA=128` KV Cache 反复踢出 GB10 的 24 MB L2 缓存。 | `Q2_MX` 专家权重采用 PTX `ld.global.cs`（L1+L2 Evict-First）流式绕过留存，同时调用 `cudaLimitPersistingL2CacheSize` 将 **13 MiB** 的 39 层 SWA KV Cache **永久钉在 GB10 L2 SRAM 内**。 |
| **2-Bit 反量化算力开销** | 传统 2-bit 查表需共享内存或转 FP16，产生 Bank Conflict 与指令膨胀。 | **4 条 PTX 指令完成反量化 + 内积**：2 次位移掩码 + 单条 `prmt.b32` (`__byte_perm`) 寄存器展开 `int8x4` 码本 + 硬件 `__dp4a` 整数点积；`mul_mat_id` 动态合并同专家多投机 Token 实现寄存器级权重复用。 |
| **非对称 `192/128` + Sink 注意力** | MiMo-V2.6 采用 `DK=192, DV=128` 非对称头维度 + 可学习 Attention Sink + `39 SWA : 9 GA` 混合层，易回退慢速未融合算子拖慢 TTFT。 | 专写 `sm_121` **`192×128` + Learnable Sink FlashAttention** 内核（支持 `FP16` 与 `Q8_0` KV Cache 及 `SWA=128` 环形寻址），39/48 层注意力恒为 $O(128)$ 常数复杂度。 |
| **`mimo2` MTP 投机解码缺失** | 上游 `draft-mtp` 报错 `MTP not supported for trunk architecture 'mimo2'`，单流解码受限于 273 GB/s 内存带宽。 | 实现 **双层级联投机解码引擎**：Tier-1 零带宽 $O(1)$ Agent JSON/代码轨迹后缀匹配（带 **MOPD 防工具调用死循环守卫**）+ Tier-2 **5 层 `DFlash` (SWA-1024) MTP 侧车** + 自适应深度 $K \in [2,7]$，单步目标验证一次吐出 4~6 个 Token。 |
| **Grace 异构大小核调度抖动** | GB10 CPU 含 10 颗 `Cortex-X925` 大核 + 10 颗 `Cortex-A725` 能效核，线程漂移至小核会拖慢 CUDA Graph 发射。 | 自动解析 ARMv9 `MIDR_EL1` (`0xD85`)，通过 `sched_setaffinity` 将主控与路由线程**严格绑定至 10 颗 `Cortex-X925` 超大核**。 |

---

## 2. DGX Spark 128 GB 统一内存（119.2 GiB 可用）精确分配预算

| 模块组件 | 量化 / 存储规格 | 物理内存占用 |
| :--- | :--- | :--- |
| **47 层 × 256 路由专家权重 (~298B 参数)** | **`GGML_TYPE_Q2_MX`** (Block=128, 4×32 `E8M0` + 6-bit 微调尾数 + 4 码本, `2.50 bpw`) | **86.7 GiB** |
| **稠密首层 + 48 层混合注意力 + 词表 + `BF16/F32` 路由门控 (~11B 参数)** | `Q6_K` 注意力/稠密首层 + **`F32` Router/Sink/Norm**（保护 MOPD 路由稳定性） | **7.6 GiB** |
| **5 层 `DFlash` MTP 投机草稿侧车** | `Q2_MX` 专家 + `Q6_K` SWA-1024 注意力 | **4.8 GiB** |
| **2 路并发 × 128K 上下文 (合计 256K) ISWA 混合 KV Cache** | 39 层 SWA@128 仅占 **13.0 MiB**（常驻 L2）+ 9 层 Global Attention `Q8_0` KV | **6.0 GiB** |
| **DGX OS 内核 + CUDA Context + CUDA Graphs 工作区** | 经 `tune_dgx_os.sh` 清理页缓存后 | **8.5 GiB** |
| **总计占用 / 安全余量** | **零 Swap、零双页缓存冗余** | **113.6 GiB / 剩余 ~5.6 GiB 安全缓冲** |

---

## 3. 工程目录结构

```text
.
├── CMakeLists.txt                                      # 独立核心库、Q2_MX 流式转换器、sm_121 内核与精度自测构建脚本
├── README.md                                           # 中文项目文档（支持顶部一键切换中/英文）
├── README_EN.md                                        # 英文项目文档（English Documentation）
├── LICENSE                                             # MIT 开源许可证
├── include/
│   ├── spark_q2_mx.h                                   # 40B 8字节对齐 block_q2_mx 格式、4组含零值峰度码本与主机接口
│   ├── spark_dgx_runtime.h                             # DGX Spark UMA 零双缓存读取、GB10 L2 驻留与 X925 绑核接口
│   └── spark_mimo2_mtp.h                               # MiMo-V2.6 双层级联 DFlash/MTP + MOPD 防循环投机引擎接口
├── kernels/
│   ├── cpu/
│   │   └── q2_mx_cpu.c                                 # 闭式加权 MSE 最优量化器、MXFP4 直转算子、ARMv9.2 NEON SDOT 内核
│   └── cuda/
│       ├── q2_mx_vecdot_sm121.cuh                      # sm_121 4指令 prmt.b32+__dp4a 展开与 L2 cs/ca 缓存流控原语
│       ├── q2_mx_moe_sm121.cu                          # 动态同专家合并 MoE mul_mat_id (MMVQ) 与低 TTFT 分块 Prefill (MMQ)
│       ├── mimo2_fattn_sm121.cuh                       # MiMo-V2.6 非对称 192x128 + Learnable Sink FlashAttention (FP16/Q8_0 KV)
│       └── mimo2_fattn_sm121.cu                        # FlashAttention CUDA Host Launcher
├── engine/
│   ├── dgx_spark_uma/spark_dgx_runtime.cpp             # POSIX_FADV_DONTNEED 流式加载、L2 AccessPolicyWindow、X925 拓扑绑核
│   └── mimo2_mtp/spark_mimo2_mtp.cpp                   # Tier-1 O(1) Agent 后缀预测 + Tier-2 5层 DFlash MTP 侧车协调器
├── tools/mxfp4_to_q2mx/
│   ├── spark_q2mx_transcode.cpp                        # 20核 OpenMP 流式 GGUF MXFP4 -> Q2_MX 直转器（峰值内存 < 512 MiB）
│   └── convert_hf_mimo26_mxfp4_to_q2mx.py              # HuggingFace XiaomiMiMo/MiMo-V2.6-Flash-MOPD (+dflash/) 一键转换流水线
├── patches/
│   └── 0001-spark-mimo-q2mx-sm121-mtp.md               # llama.cpp 核心类型表、CUDA 分发与 ISWA/MTP 补丁规范说明
├── scripts/
│   ├── integrate_llamacpp.py                           # 幂等语义锚点补丁器（自动向 llama.cpp 注入 Q2_MX、sm_121 与 UMA 钩子）
│   ├── build_dgx_spark.sh                              # DGX Spark (CUDA sm_121 + Grace Cortex-X925) 一键拉取、打补丁与编译脚本
│   ├── tune_dgx_os.sh                                  # DGX OS 128GB UMA 页缓存清理、sysctl、THP 与频率锁定脚本
│   └── serve_spark_agent.sh                            # 1~4 并发低延迟 Agent 模式启动器（Prefix Cache Reuse + DFlash MTP）
├── deploy/
│   └── spark-mimo-agent.service                        # DGX OS systemd 生产级自启动服务单元
├── benchmarks/
│   └── bench_ttft_throughput.py                        # 冷启动 TTFT、多轮 Agent 缓存命中 TTFT 与并发解码吞吐压测工具
└── tests/
    └── test_q2_mx_accuracy.cpp                         # 1024例 PTX prmt 位级等价证明、MXFP4->Q2_MX 余弦相似度与 MTP 单元测试
```

---

## 4. 在 DGX Spark (DGX OS) 上的一键部署与运行指南

### 第一步：拉取 `llama.cpp`、植入定制内核并针对 `sm_121` + `Cortex-X925` 编译

在 DGX Spark 上克隆仓库并一键编译：

```bash
git clone https://github.com/Stellven/Infer-Engine-CA.git
cd Infer-Engine-CA
./scripts/build_dgx_spark.sh
```
> 该脚本会自动检测 `nvcc`（靶向 `-DCMAKE_CUDA_ARCHITECTURES="121"` 与 `-DGGML_CUDA_FA_ALL_QUANTS=ON`）与 Grace CPU（`-mcpu=cortex-x925`），编译 `spark-q2mx-transcode` 并自动运行 `test-q2-mx-accuracy` 校验位级精度，随后自动拉取并植入补丁编译定制版 `llama-server`。

### 第二步：将 `MiMo-V2.6-Flash-MOPD-MXFP4` 流式转换为 `Q2_MX`（免 600 GB 中间文件）

* **场景 A：输入为已有 `MXFP4` GGUF 模型文件**（O(1) 内存直接流式重编码，峰值内存 `< 512 MiB`）：
  ```bash
  ./build_spark/spark-q2mx-transcode \
      --gguf-in /models/MiMo-V2.6-Flash-MOPD-MXFP4.gguf \
      --gguf-out /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf
  ```
  *(可选：附加 `--imatrix imatrix.dat` 引入校准重要性权重进一步降低极低比特困惑度。)*

* **场景 B：输入为 HuggingFace `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` 原始目录**（同时转换主模型与 `dflash/` 5 层 MTP 投机侧车）：
  ```bash
  python3 tools/mxfp4_to_q2mx/convert_hf_mimo26_mxfp4_to_q2mx.py \
      --hf-dir /models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD \
      -o /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf
  ```

### 第三步：DGX OS 128 GB 统一内存预飞调优

```bash
sudo ./scripts/tune_dgx_os.sh
```

### 第四步：启动单路 / 低并发 Agent 极致性能推理服务

```bash
# 默认启动 2 个并发 Agent 槽位（共享 256K ISWA 上下文、开启 Prefix Cache Reuse 与 DFlash MTP 投机解码）
SPARK_AGENT_SLOTS=2 ./scripts/serve_spark_agent.sh \
    /models/MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf
```

### 第五步：运行 TTFT 与 Token Throughput 基准压测

```bash
python3 benchmarks/bench_ttft_throughput.py \
    --url http://127.0.0.1:8080 \
    --prompt-tokens 4096 \
    --gen-tokens 256 \
    --concurrency 2
```
