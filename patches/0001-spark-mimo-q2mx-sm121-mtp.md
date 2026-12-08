# SparkMiMo-Engine: `llama.cpp` Deep Customization Patch Specification (`0001-spark-mimo-q2mx-sm121-mtp`)

Verified line-by-line against upstream `ggml-org/llama.cpp` commit **`ee3a81919c06e80d264a0d5ce3b5df6e5f49d722`** (`v1.1.1+`). All 18 hooks below are **100% automated and idempotently installed** by [`scripts/integrate_llamacpp.py`](../scripts/integrate_llamacpp.py).

---

## 1. Dynamic GGUF Quantization Type Registration (`GGML_TYPE_Q2_MX = 44`)

### A. `ggml/include/ggml.h`
```c
        GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
        GGML_TYPE_Q1_0    = 41,
        GGML_TYPE_Q2_0    = 42,
        GGML_TYPE_F8_E4M3 = 43,
        /* === SPARK_MIMO_BEGIN:ggml_h_enum === */
        GGML_TYPE_Q2_MX   = 44, // SparkMiMo 2-bit Microscaling (block=128, 40B, sm_121)
        GGML_TYPE_COUNT   = 45,
        /* === SPARK_MIMO_END:ggml_h_enum === */
```

### B. `ggml/src/ggml.c` (`type_traits`) & `ggml/src/ggml-cpu/ggml-cpu.c` (`type_traits_cpu`)
- Registers `blck_size = 128`, `type_size = 40` (`2.50 bpw`, `alignas(8)`), `dequantize_row_q2_mx`, `quantize_row_q2_mx_ref`, and Grace ARMv9.2 NEON SDOT `ggml_vec_dot_q2_mx_q8_1` (`vec_dot_type = GGML_TYPE_Q8_1`, exact 36-byte `block_q8_1` parity).

---

## 2. Automated Blackwell GB10 (`sm_121a`) CUDA Full-Path Wiring

1. **`ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_buffer_type_supports_op`)**:
   - Adds `case GGML_TYPE_Q2_MX:` so `-ngl 999` offloads all 47 × 256 routed MoE expert tensors onto the Blackwell GB10 GPU.
2. **`ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_id_needs_sync` & `ggml_cuda_mul_mat_id`)**:
   - Returns `needs_sync = false` for `GGML_TYPE_Q2_MX` (`dst->ne[2] <= 16`), unlocking **full CUDA Graph capture and replay** across all 47 MoE layers during decode and 6-token DFlash verification!
   - Dispatches `M <= 16` directly to `spark_cuda_launch_q2_mx_mul_mat_id` (4-instruction `prmt.b32 + __dp4a` + `ld.global.cs` L1/L2 evict-first streaming + dynamic same-expert token coalescing).
3. **`ggml/src/ggml-cuda/convert.cu` (`ggml_get_to_bf16_cuda`, `ggml_get_to_fp16_cuda`, `ggml_get_to_fp32_cuda`)**:
   - Registers `spark_dequantize_row_q2_mx_{bf16,fp16,fp32}_cuda` so large cold-prompt prefill batches (`M > 16`, e.g., `ubatch = 1024`) automatically execute on **Blackwell 5th-Gen FP16/BF16 Tensor Cores (`cuBLASLt`)** for minimal TTFT!

---

## 3. Native Device-Buffer DFlash + N-Gram Cascaded Speculative Decoding

- Leverages upstream `LLM_ARCH_DFLASH` with `LLAMA_DFLASH_DEV=1` (zero host-copy hidden-state injection on GB10) via:
  ```bash
  --spec-type draft-dflash,ngram-mod \
  --model-draft MiMo-V2.6-Flash-MOPD-Q2_MX-Spark-DFlash-MTP.gguf \
  --gpu-layers-draft all \
  --spec-draft-n-max 6 --spec-draft-n-min 2 --spec-draft-p-min 0.72
  ```

---

## 4. Dual-Insurance Fallback Mode (`--mode native_2bit`)

- Passing `--mode native_2bit` to `scripts/integrate_llamacpp.py` (or `SPARK_QUANT_MODE=native_2bit ./scripts/run_all_on_dgx_spark.sh`) skips all `ggml_type` enum edits while keeping the DGX Spark UMA Zero-Page-Cache loader and Grace `Cortex-X925` P-core pinning active, allowing instant execution of pre-quantized upstream `Q2_K_S` / `IQ2` GGUFs on any future `llama.cpp` commit.
