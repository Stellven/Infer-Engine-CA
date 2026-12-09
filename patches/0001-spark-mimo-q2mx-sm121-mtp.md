# SparkMiMo-Engine: `llama.cpp` Deep Customization Patch Specification (`0001-spark-mimo-q2mx-sm121-mtp`)

All **28 hooks** across all **4 runtime subsystems** below are **100% automated, idempotently applied, and verified** by [`scripts/integrate_llamacpp.py`](../scripts/integrate_llamacpp.py) against upstream `ggml-org/llama.cpp` (`ee3a819` / `3a4d304`).

---

## 1. Dynamic Non-Colliding GGUF Type Registration (`GGML_TYPE_Q2_MX = 44`)

- **`ggml/include/ggml.h`**: Dynamically parses `GGML_TYPE_COUNT = N` (`44`, after `Q1_0=41`, `Q2_0=42`, `F8_E4M3=43`), assigns `GGML_TYPE_Q2_MX = 44`, increments `GGML_TYPE_COUNT = 45`, and synchronizes `GGML_TYPE_Q2_MX_ID` in `spark_q2_mx.h`.
- **`ggml/src/ggml.c` & `ggml/src/ggml-cpu/ggml-cpu.c`**: Registers `type_traits[GGML_TYPE_Q2_MX]` (`blck_size = 128`, `type_size = 40`, `2.50 bpw`) and ARMv9.2 NEON SDOT `type_traits_cpu[GGML_TYPE_Q2_MX]` (`ggml_vec_dot_q2_mx_q8_1`, exact 36-byte `block_q8_1` layout).
- **`ggml/src/CMakeLists.txt`**: Appends `q2_mx_cpu.c` via `target_sources(ggml-base ...)` strictly **after** `add_library(ggml-base ... gguf.cpp)` closes.

---

## 2. Runtime Call Sites Wired Across All 4 Engine Subsystems

| Subsystem | Runtime Symbol(s) | Live Call Site(s) in Patched `llama.cpp` |
| :--- | :--- | :--- |
| **`Q2_MX` MoE & Prefill CUDA** | `spark_cuda_launch_q2_mx_mul_mat_id`, `spark_cuda_launch_q2_mx_mmq_prefill`, `spark_dequantize_row_q2_mx_{bf16,fp16,fp32}_cuda` | `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_id`, `ggml_cuda_mul_mat_id_needs_sync`, `ggml_cuda_mul_mat`, `supports_op`) & `ggml/src/ggml-cuda/convert.cu` |
| **`MiMo2` `192×128+Sink` FlashAttention & GB10 L2 Pinning** | `spark_cuda_launch_mimo2_fattn_fp16kv[_strided]`, `spark_cuda_launch_mimo2_fattn_q8kv[_strided]`, `spark_gb10_pin_l2_window` | `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_flash_attn_ext_get_alloc_size` returning `0` extra FP16 workspace + `ggml_cuda_flash_attn_ext` CUDA-Graph-safe L2 pinning & dispatch) |
| **DGX Spark 128 GB UMA Loader & `Cortex-X925` Affinity** | `spark_uma_pread_evict_pagecache`, `spark_dgx_runtime_init` | `src/llama-mmap.cpp` (`llama_file::impl::read_raw_unsafe` for reads `≥ 4 MiB`) & `src/llama-model-loader.cpp` |
| **Cascaded Speculative / MTP Engine & MOPD Anti-Loop Guard** | `spark_mimo::SparkMimo2SpecEngine` (`observe_committed_tokens`, `detect_periodic_repetition`, `propose_draft_tokens`, `commit_verification_result`) | `common/speculative.cpp` (`common_speculative_init`, `common_speculative_begin`, `common_speculative_draft`, `common_speculative_accept`) |
