# SparkMiMo-Engine: `llama.cpp` Deep Customization Patch Specification (`0001-spark-mimo-q2mx-sm121-mtp`)

This document specifies the exact `ggml` / `ggml-cuda` / `mimo2-iswa` integration hooks automated by [`scripts/integrate_llamacpp.py`](../scripts/integrate_llamacpp.py) and where to place the type-trait / CUDA dispatch entries when targeting custom `llama.cpp` forks.

---

## 1. Custom GGUF Quantization Type Registration (`GGML_TYPE_Q2_MX = 41`)

### A. `ggml/include/ggml.h`
```c
        GGML_TYPE_MXFP4   = 39,
        GGML_TYPE_NVFP4   = 40,
        /* === SPARK_MIMO_Q2_MX_BEGIN === */
        GGML_TYPE_Q2_MX   = 41, /* SparkMiMo 2-bit Microscaling (block=128, 40B, sm_121) */
        /* === SPARK_MIMO_Q2_MX_END === */
        GGML_TYPE_COUNT   = 42,
```

### B. `ggml/src/ggml.c` (`type_traits` Table)
```c
    [GGML_TYPE_Q2_MX] = {
        .type_name                = "q2_mx",
        .blck_size                = QK_Q2_MX,              /* 128 */
        .type_size                = sizeof(block_q2_mx),   /*  40 bytes (2.50 bpw, alignas(8)) */
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_mx,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_mx_ref,
    },
```
And in `ggml/src/ggml-cpu/ggml-cpu.c` (`type_traits_cpu`):
```c
    [GGML_TYPE_Q2_MX] = {
        .from_float               = (ggml_from_float_t) quantize_row_q2_mx_ref,
        .vec_dot                  = ggml_vec_dot_q2_mx_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
```

---

## 2. Blackwell GB10 (`sm_121`) `mul_mat_id` & `mul_mat` Fast-Path Dispatch

In `ggml/src/ggml-cuda/ggml-cuda.cu` inside `ggml_cuda_mul_mat` / `ggml_cuda_mul_mat_id`:

```cpp
if (src0->type == GGML_TYPE_Q2_MX) {
    // Decode & DFlash/MTP Verification fast-path (1..8 tokens -> dynamic same-expert coalescing + L2 evict_first)
    if (ids != nullptr && src1->ne[1] <= 8) {
        spark_cuda_launch_q2_mx_mul_mat_id(
            src0->data, src0->nb[2], src0->nb[1],
            src1_q8_1_dev, act_tok_stride, act_exp_stride,
            (const int32_t *) ids->data, (float *) dst->data,
            (int) src0->ne[0], (int) src0->ne[1],
            (int) ids->ne[1], (int) ids->ne[0], stream);
        return;
    }
    // Cold-prompt Prefill fast-path (M > 8 -> shared-memory tiled MMQ for minimum TTFT)
    if (ids == nullptr && src1->ne[1] > 8) {
        spark_cuda_launch_q2_mx_mmq_prefill(
            src0->data, src1_q8_1_dev, (float *) dst->data,
            (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1], stream);
        return;
    }
}
```

---

## 3. MiMo-V2.6-Flash Asymmetric `192/128` + Learnable Sink FlashAttention Hook

In `ggml/src/ggml-cuda/fattn.cu` inside `ggml_cuda_flash_attn_ext`:

```cpp
// Specialized GB10 sm_121 fast-path for MiMo-V2.6-Flash (DK=192, DV=128, GQA 64/8, SWA=128 + sinks)
if (Q->ne[0] == 192 && V->ne[0] == 128 && Q->ne[1] <= 8) {
    const float * sinks_ptr = (sinks != nullptr) ? (const float *) sinks->data : nullptr;
    if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        spark_cuda_launch_mimo2_fattn_fp16kv(
            (const float *) Q->data, K->data, V->data, sinks_ptr, (float *) dst->data,
            (int) Q->ne[1], (int) K->ne[1], q_pos_base,
            (int) Q->ne[2], (int) K->ne[2], swa_window, scale, stream);
        return;
    } else if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
        spark_cuda_launch_mimo2_fattn_q8kv(
            (const float *) Q->data, K->data, V->data, sinks_ptr, (float *) dst->data,
            (int) Q->ne[1], (int) K->ne[1], q_pos_base,
            (int) Q->ne[2], (int) K->ne[2], swa_window, scale, stream);
        return;
    }
}
```

---

## 4. DGX Spark UMA Zero-Duplicate-Page-Cache GGUF Reader Hook

In `src/llama-model-loader.cpp` when `--no-mmap` (`use_mmap == false`) is active on Linux UMA:
- Replace buffered `fread()` tensor loads with `spark_uma_pread_evict_pagecache(fd, dst_ptr, tensor_bytes, file_offset)` so Linux Page Cache never retains a duplicate 94.3 GiB copy of `MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf` in the shared 128 GB LPDDR5x memory pool.
- After allocating the ISWA 39-layer `SWA=128` KV cache buffer (`~13.0 MiB`), invoke `spark_gb10_pin_l2_window(swa_kv_dev_ptr, swa_kv_bytes, 16 * 1024 * 1024, main_cuda_stream)` to lock all 39 SWA KV caches inside GB10's 24 MB L2 SRAM.
