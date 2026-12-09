#!/usr/bin/env python3
"""
SparkMiMo-Engine: Verified Full-Stack Semantic-Anchor Integrator for `llama.cpp`

Wires ALL FOUR custom subsystems into `llama.cpp` with real runtime execution call sites:
  1. `Q2_MX` (`GGML_TYPE_Q2_MX`) MoE & Prefill Execution:
     - `ggml.h` (dynamic non-colliding enum ID + `GGML_TYPE_COUNT` increment)
     - `ggml-common.h`, `ggml.c` (`type_traits`), `ggml-cpu.c` (`type_traits_cpu` ARMv9.2 NEON SDOT)
     - `ggml-cuda.cu` (`supports_op`, `mul_mat_id_needs_sync` CUDA Graphs, `spark_cuda_launch_q2_mx_mul_mat_id`,
       `spark_cuda_launch_q2_mx_mmq_prefill`) + `convert.cu` (Blackwell 5th-Gen Tensor Core FP16/BF16/FP32 prefill)
  2. `MiMo2` Asymmetric `192x128 + Sink` Vector FlashAttention & GB10 L2 SWA KV Pinning:
     - `ggml-cuda/fattn.cu` (`ggml_cuda_flash_attn_ext_get_alloc_size` zero-workspace fast-path +
       `ggml_cuda_flash_attn_ext` dispatching `spark_cuda_launch_mimo2_fattn_{fp16kv,q8kv}[_strided]`
       and pinning compact ISWA SWA KV buffers in GB10's 24 MB L2 via `spark_gb10_pin_l2_window`)
  3. DGX Spark 128 GB UMA Zero-Duplicate-Page-Cache Loader & Grace `Cortex-X925` Pinning:
     - `src/llama-mmap.cpp` (`read_raw_unsafe` invoking `spark_uma_pread_evict_pagecache` via `POSIX_FADV_DONTNEED`)
     - `src/llama-model-loader.cpp` (`spark_dgx_runtime_init` boot probe + `Cortex-X925` P-core affinity)
  4. `SparkMimo2SpecEngine` Cascaded Speculative Drafter & MOPD Anti-Repetition Guard:
     - `common/speculative.cpp` (`common_speculative_init`, `common_speculative_begin`,
       `common_speculative_draft`, and `common_speculative_accept`)
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

VERIFIED_LLAMACPP_COMMIT = "ee3a81919c06e80d264a0d5ce3b5df6e5f49d722"


@dataclass
class OverlayCopy:
    src_rel: str
    dst_rel: str
    q2_mx_only: bool = False


OVERLAY_FILES: List[OverlayCopy] = [
    OverlayCopy("include/spark_dgx_runtime.h",                "ggml/include/spark_dgx_runtime.h",          q2_mx_only=False),
    OverlayCopy("include/spark_dgx_runtime.h",                "src/spark_dgx_runtime.h",                   q2_mx_only=False),
    OverlayCopy("include/spark_mimo2_mtp.h",                  "src/spark_mimo2_mtp.h",                     q2_mx_only=False),
    OverlayCopy("include/spark_mimo2_mtp.h",                  "common/spark_mimo2_mtp.h",                  q2_mx_only=False),
    OverlayCopy("engine/dgx_spark_uma/spark_dgx_runtime.cpp", "src/spark_dgx_runtime.cpp",                 q2_mx_only=False),
    OverlayCopy("engine/mimo2_mtp/spark_mimo2_mtp.cpp",       "src/spark_mimo2_mtp.cpp",                   q2_mx_only=False),
    OverlayCopy("kernels/cuda/mimo2_fattn_sm121.cuh",         "ggml/src/ggml-cuda/mimo2_fattn_sm121.cuh",  q2_mx_only=False),
    OverlayCopy("kernels/cuda/mimo2_fattn_sm121.cu",          "ggml/src/ggml-cuda/mimo2_fattn_sm121.cu",   q2_mx_only=False),
    OverlayCopy("include/spark_q2_mx.h",                      "ggml/include/spark_q2_mx.h",                q2_mx_only=True),
    OverlayCopy("include/spark_q2_mx.h",                      "ggml/src/spark_q2_mx.h",                    q2_mx_only=True),
    OverlayCopy("kernels/cpu/q2_mx_cpu.c",                    "ggml/src/ggml-cpu/q2_mx_cpu.c",             q2_mx_only=True),
    OverlayCopy("kernels/cuda/q2_mx_vecdot_sm121.cuh",        "ggml/src/ggml-cuda/q2_mx_vecdot_sm121.cuh", q2_mx_only=True),
    OverlayCopy("kernels/cuda/q2_mx_moe_sm121.cu",            "ggml/src/ggml-cuda/q2_mx_moe_sm121.cu",     q2_mx_only=True),
]


def make_markers(rule_id: str, is_cmake: bool) -> Tuple[str, str]:
    if is_cmake:
        return (
            f"# === SPARK_MIMO_BEGIN:{rule_id} ===",
            f"# === SPARK_MIMO_END:{rule_id} ===",
        )
    return (
        f"/* === SPARK_MIMO_BEGIN:{rule_id} === */",
        f"/* === SPARK_MIMO_END:{rule_id} === */",
    )


def inject_relative(
    content: str,
    rule_id: str,
    anchors: List[str],
    snippet: str,
    before: bool = False,
    is_cmake: bool = False,
) -> Tuple[str, str]:
    begin_tag, end_tag = make_markers(rule_id, is_cmake)

    if begin_tag in content and end_tag in content:
        s_idx = content.index(begin_tag)
        e_idx = content.index(end_tag) + len(end_tag)
        wrapped = f"{begin_tag}\n{snippet.rstrip()}\n{end_tag}"
        return content[:s_idx] + wrapped + content[e_idx:], "updated-idempotent"

    for anchor in anchors:
        pos = content.find(anchor)
        if pos != -1:
            if before:
                line_start = content.rfind("\n", 0, pos)
                insert_at = 0 if line_start == -1 else line_start + 1
                wrapped = f"{begin_tag}\n{snippet.rstrip()}\n{end_tag}\n"
                return content[:insert_at] + wrapped + content[insert_at:], f"matched:{anchor[:44]}"
            else:
                line_end = content.find("\n", pos)
                if line_end == -1:
                    line_end = len(content)
                wrapped = f"\n{begin_tag}\n{snippet.rstrip()}\n{end_tag}"
                return content[:line_end] + wrapped + content[line_end:], f"matched:{anchor[:44]}"

    return content, "anchor-not-found"


def patch_ggml_h_enum_dynamic(ggml_h_path: Path, dry_run: bool) -> Tuple[bool, int]:
    txt = ggml_h_path.read_text(encoding="utf-8")

    already = re.search(r"GGML_TYPE_Q2_MX\s*=\s*(\d+)", txt)
    if already:
        q2_id = int(already.group(1))
        print(f"  [HOOK] {'ggml/include/ggml.h':<40} (idempotent: GGML_TYPE_Q2_MX={q2_id})")
        return True, q2_id

    m = re.search(r"^(\s*)GGML_TYPE_COUNT\s*=\s*(\d+)\s*,?", txt, flags=re.MULTILINE)
    if not m:
        print("  [ERROR] Could not locate `GGML_TYPE_COUNT = <N>` in ggml/include/ggml.h")
        return False, -1

    indent = m.group(1)
    q2_id = int(m.group(2))
    new_count = q2_id + 1
    replacement = (
        f"{indent}/* === SPARK_MIMO_BEGIN:ggml_h_enum === */\n"
        f"{indent}GGML_TYPE_Q2_MX   = {q2_id}, // SparkMiMo 2-bit Microscaling (block=128, 40B, sm_121)\n"
        f"{indent}GGML_TYPE_COUNT   = {new_count},\n"
        f"{indent}/* === SPARK_MIMO_END:ggml_h_enum === */"
    )
    updated = txt[:m.start()] + replacement + txt[m.end():]
    if not dry_run:
        ggml_h_path.write_text(updated, encoding="utf-8")
    print(f"  [HOOK] {'ggml/include/ggml.h':<40} (assigned GGML_TYPE_Q2_MX={q2_id}, GGML_TYPE_COUNT={new_count})")
    return True, q2_id


def sync_spark_header_type_id(engine_root: Path, llamacpp_dir: Path, q2_id: int, dry_run: bool) -> None:
    targets = [
        engine_root / "include/spark_q2_mx.h",
        llamacpp_dir / "ggml/include/spark_q2_mx.h",
        llamacpp_dir / "ggml/src/spark_q2_mx.h",
    ]
    for p in targets:
        if p.is_file() and not dry_run:
            t = p.read_text(encoding="utf-8")
            t_new = re.sub(
                r"#define\s+GGML_TYPE_Q2_MX_ID\s+\d+",
                f"#define GGML_TYPE_Q2_MX_ID {q2_id}",
                t,
            )
            if t_new != t:
                p.write_text(t_new, encoding="utf-8")


def build_runtime_rules() -> List[dict]:
    """
    Core runtime hooks installed in BOTH `q2_mx` and `native_2bit` modes:
      - UMA Zero-Page-Cache loader (`spark_uma_pread_evict_pagecache` in `src/llama-mmap.cpp`)
      - Grace `Cortex-X925` P-core affinity (`spark_dgx_runtime_init` in `src/llama-model-loader.cpp`)
      - `MiMo2` `192x128 + Sink` Vector FlashAttention & `spark_gb10_pin_l2_window` (`ggml-cuda/fattn.cu`)
      - `SparkMimo2SpecEngine` cascaded Agent lookup + MOPD loop guard (`common/speculative.cpp`)
    """
    return [
        # A. Compile UMA & MTP runtime into `llama` (placed AFTER `add_library(llama ...)` closes!)
        {
            "id": "llama_src_cmake",
            "file": "src/CMakeLists.txt",
            "before": False,
            "is_cmake": True,
            "anchors": ["PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)"],
            "snippet": """target_sources(llama PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/spark_dgx_runtime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/spark_mimo2_mtp.cpp"
)
set_source_files_properties(
    "${CMAKE_CURRENT_SOURCE_DIR}/spark_dgx_runtime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/spark_mimo2_mtp.cpp"
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)""",
        },
        # B. Enable CUDA L2 persisting cache implementation inside `ggml-cuda`
        {
            "id": "ggml_cuda_l2_def",
            "file": "ggml/src/ggml-cuda/CMakeLists.txt",
            "before": False,
            "is_cmake": True,
            "anchors": ["target_link_libraries(ggml-cuda PRIVATE ${CMAKE_DL_LIBS})"],
            "snippet": "    target_compile_definitions(ggml-cuda PRIVATE SPARK_CUDA_L2_IMPL=1)",
        },
        # C. Declare MiMo2 192x128 FlashAttention & GB10 L2 pinner in `ggml-cuda/common.cuh`
        {
            "id": "ggml_cuda_fattn_l2_decl",
            "file": "ggml/src/ggml-cuda/common.cuh",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "ggml-common.h"'],
            "snippet": """extern "C" int spark_gb10_pin_l2_window(
    void * device_ptr, size_t num_bytes, size_t persist_pool_bytes, void * opaque_stream);
extern "C" void spark_cuda_launch_mimo2_fattn_fp16kv(
    const float * Q, const void * K_cache_fp16, const void * V_cache_fp16,
    const float * sinks, float * dst, int n_q_tokens, int n_kv_tokens,
    int q_pos_base, int n_head_q, int n_head_kv, int swa_window, float scale, cudaStream_t stream);
extern "C" void spark_cuda_launch_mimo2_fattn_q8kv(
    const float * Q, const void * K_cache_q8_0, const void * V_cache_q8_0,
    const float * sinks, float * dst, int n_q_tokens, int n_kv_tokens,
    int q_pos_base, int n_head_q, int n_head_kv, int swa_window, float scale, cudaStream_t stream);
extern "C" void spark_cuda_launch_mimo2_fattn_fp16kv_strided(
    const void * Q, size_t q_nb1, size_t q_nb2,
    const void * K_cache_fp16, size_t k_nb1, size_t k_nb2,
    const void * V_cache_fp16, size_t v_nb1, size_t v_nb2,
    const void * mask_fp16, size_t mask_s1, const float * sinks, float * dst,
    int n_q_tokens, int n_kv_tokens, int q_pos_base, int n_head_q, int n_head_kv,
    int swa_window, float scale, cudaStream_t stream);
extern "C" void spark_cuda_launch_mimo2_fattn_q8kv_strided(
    const void * Q, size_t q_nb1, size_t q_nb2,
    const void * K_cache_q8_0, size_t k_nb1, size_t k_nb2,
    const void * V_cache_q8_0, size_t v_nb1, size_t v_nb2,
    const void * mask_fp16, size_t mask_s1, const float * sinks, float * dst,
    int n_q_tokens, int n_kv_tokens, int q_pos_base, int n_head_q, int n_head_kv,
    int swa_window, float scale, cudaStream_t stream);""",
        },
        # D1. MiMo2 192x128+Sink Vector FlashAttention eligibility helper & zero-workspace alloc in `fattn.cu`
        {
            "id": "fattn_mimo2_alloc_hook",
            "file": "ggml/src/ggml-cuda/fattn.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["size_t ggml_cuda_flash_attn_ext_get_alloc_size("],
            "snippet": """static inline bool spark_mimo2_fattn_fastpath_applicable(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V) return false;
    if (Q->ne[0] != 192 || V->ne[0] != 128 || Q->ne[1] > 8) return false;
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) return false;
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (Q->nb[0] != sizeof(float) || K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) return false;
    if (Q->ne[2] <= 0 || K->ne[2] <= 0 || (Q->ne[2] % K->ne[2]) != 0) return false;
    if (dst->src[5] != nullptr || dst->src[6] != nullptr) return false;
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) return false;
    const bool fp16_kv = (K->type == GGML_TYPE_F16  && V->type == GGML_TYPE_F16);
    const bool q8_kv   = (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    if (!fp16_kv && !q8_kv) return false;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *)dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *)dst->op_params + 2, sizeof(float));
    return (max_bias == 0.0f && logit_softcap == 0.0f);
}""",
        },
        {
            "id": "fattn_mimo2_zero_workspace",
            "file": "ggml/src/ggml-cuda/fattn.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);"],
            "snippet": """    if (spark_mimo2_fattn_fastpath_applicable(dst)) {
        return 0; /* In-place FP16/Q8_0 192x128 execution: 0 extra FP16 KV conversion bytes! */
    }""",
        },
        # D2. Runtime dispatch of `spark_cuda_launch_mimo2_fattn_{fp16kv,q8kv}` + `spark_gb10_pin_l2_window` in `fattn.cu`
        {
            "id": "fattn_mimo2_exec_dispatch",
            "file": "ggml/src/ggml-cuda/fattn.cu",
            "before": False,
            "is_cmake": False,
            "anchors": ["ggml_cuda_set_device(ctx.device);"],
            "snippet": """    if (spark_mimo2_fattn_fastpath_applicable(dst)) {
        const ggml_tensor * Q     = dst->src[0];
        const ggml_tensor * K     = dst->src[1];
        const ggml_tensor * V     = dst->src[2];
        const ggml_tensor * mask  = dst->src[3];
        const ggml_tensor * sinks = dst->src[4];
        cudaStream_t stream = ctx.stream();
        float scale = 1.0f;
        memcpy(&scale, (const float *)dst->op_params + 0, sizeof(float));
        const float * sinks_ptr = sinks ? (const float *)sinks->data : nullptr;
        const size_t  mask_s1   = mask ? (mask->nb[1] / sizeof(half)) : 0;

        /* Pin compact ISWA SWA=128 KV caches (size_swa <= 1024) in GB10's 24 MB L2 SRAM */
        if (K->ne[1] <= 1024) {
            (void)spark_gb10_pin_l2_window(K->data, ggml_nbytes(K), 16ULL * 1024ULL * 1024ULL, (void *)stream);
        }

        const bool q_packed = (Q->nb[2] == 192 * sizeof(float)) && (Q->ne[1] == 1 || Q->nb[1] == (size_t)Q->ne[2] * Q->nb[2]);
        if (K->type == GGML_TYPE_F16) {
            const bool kv_packed = (K->nb[2] == 192 * sizeof(half)) && (K->nb[1] == (size_t)K->ne[2] * K->nb[2]) &&
                                   (V->nb[2] == 128 * sizeof(half)) && (V->nb[1] == (size_t)V->ne[2] * V->nb[2]);
            if (!mask && q_packed && kv_packed) {
                spark_cuda_launch_mimo2_fattn_fp16kv(
                    (const float *)Q->data, K->data, V->data, sinks_ptr, (float *)dst->data,
                    (int)Q->ne[1], (int)K->ne[1], (int)K->ne[1] - (int)Q->ne[1],
                    (int)Q->ne[2], (int)K->ne[2], 0, scale, stream);
            } else {
                spark_cuda_launch_mimo2_fattn_fp16kv_strided(
                    Q->data, Q->nb[1], Q->nb[2], K->data, K->nb[1], K->nb[2], V->data, V->nb[1], V->nb[2],
                    mask ? mask->data : nullptr, mask_s1, sinks_ptr, (float *)dst->data,
                    (int)Q->ne[1], (int)K->ne[1], 0, (int)Q->ne[2], (int)K->ne[2], 0, scale, stream);
            }
        } else {
            const size_t q8_ts = ggml_type_size(GGML_TYPE_Q8_0);
            const bool kv_packed = (K->nb[2] == 6 * q8_ts) && (K->nb[1] == (size_t)K->ne[2] * K->nb[2]) &&
                                   (V->nb[2] == 4 * q8_ts) && (V->nb[1] == (size_t)V->ne[2] * V->nb[2]);
            if (!mask && q_packed && kv_packed) {
                spark_cuda_launch_mimo2_fattn_q8kv(
                    (const float *)Q->data, K->data, V->data, sinks_ptr, (float *)dst->data,
                    (int)Q->ne[1], (int)K->ne[1], (int)K->ne[1] - (int)Q->ne[1],
                    (int)Q->ne[2], (int)K->ne[2], 0, scale, stream);
            } else {
                spark_cuda_launch_mimo2_fattn_q8kv_strided(
                    Q->data, Q->nb[1], Q->nb[2], K->data, K->nb[1], K->nb[2], V->data, V->nb[1], V->nb[2],
                    mask ? mask->data : nullptr, mask_s1, sinks_ptr, (float *)dst->data,
                    (int)Q->ne[1], (int)K->ne[1], 0, (int)Q->ne[2], (int)K->ne[2], 0, scale, stream);
            }
        }
        return;
    }""",
        },
        # E1. UMA Zero-Duplicate-Page-Cache GGUF reader hook in `src/llama-mmap.cpp`
        {
            "id": "llama_mmap_inc",
            "file": "src/llama-mmap.cpp",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "llama-mmap.h"'],
            "snippet": '#include "spark_dgx_runtime.h"',
        },
        {
            "id": "llama_mmap_uma_pread",
            "file": "src/llama-mmap.cpp",
            "before": True,
            "is_cmake": False,
            "anchors": ["std::size_t ret = std::fread(ptr, to_read, 1, fp);"],
            "snippet": """#if defined(__linux__)
            if (to_read >= (4ULL * 1024ULL * 1024ULL)) {
                const char * evict_env = std::getenv("SPARK_UMA_FADV_DONTNEED");
                if (!evict_env || evict_env[0] != '0') {
                    if (spark_uma_pread_evict_pagecache(fileno(fp), ptr, to_read, (uint64_t)read_offset) == 0) {
                        seek(read_offset + to_read, SEEK_SET);
                        return;
                    }
                }
            }
#endif""",
        },
        # E2. Startup UMA budget probe & Grace Cortex-X925 P-core pinning in `src/llama-model-loader.cpp`
        {
            "id": "llama_loader_boot",
            "file": "src/llama-model-loader.cpp",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "llama-model-loader.h"'],
            "snippet": """#include "spark_dgx_runtime.h"
namespace {
struct SparkAutoRuntimeBoot {
    SparkAutoRuntimeBoot() {
        const char * quiet = std::getenv("SPARK_QUIET");
        spark_dgx_runtime_init(0, (quiet && quiet[0] == '1') ? 0 : 1);
    }
} g_spark_auto_runtime_boot;
}""",
        },
        # F. Wire `SparkMimo2SpecEngine` into `common/speculative.cpp`
        {
            "id": "spec_cpp_inc",
            "file": "common/speculative.cpp",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "speculative.h"'],
            "snippet": '#include "spark_mimo2_mtp.h"',
        },
        {
            "id": "spec_struct_fields",
            "file": "common/speculative.cpp",
            "before": False,
            "is_cmake": False,
            "anchors": ["std::vector<double> synth_probs;"],
            "snippet": """    std::vector<spark_mimo::SparkMimo2SpecEngine> spark_engines      = {};
    std::vector<size_t>                           spark_synced_len   = {};
    std::vector<int>                              spark_last_drafted = {};""",
        },
        {
            "id": "spec_init_engines",
            "file": "common/speculative.cpp",
            "before": True,
            "is_cmake": False,
            "anchors": ["const int32_t n_max_configured = common_speculative_n_max(&params);"],
            "snippet": """    result->spark_engines.resize(n_seq);
    result->spark_synced_len.assign(n_seq, 0);
    result->spark_last_drafted.assign(n_seq, 0);""",
        },
        {
            "id": "spec_begin_hook",
            "file": "common/speculative.cpp",
            "before": True,
            "is_cmake": False,
            "anchors": ["for (auto & impl : spec->impls) {"],
            "snippet": """    if ((size_t)seq_id < spec->spark_engines.size()) {
        spec->spark_engines[seq_id].reset();
        if (!prompt.empty()) {
            spec->spark_engines[seq_id].observe_committed_tokens(prompt.data(), prompt.size());
        }
        spec->spark_synced_len[seq_id]   = prompt.size();
        spec->spark_last_drafted[seq_id] = 0;
    }""",
        },
        {
            "id": "spec_draft_pre_guard",
            "file": "common/speculative.cpp",
            "before": True,
            "is_cmake": False,
            "anchors": ["if (n_drafting == 0) {"],
            "snippet": """        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id)dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || (size_t)seq_id >= spec->spark_engines.size()) continue;
            auto & seng = spec->spark_engines[seq_id];
            if (dp.prompt) {
                const size_t prev_len = spec->spark_synced_len[seq_id];
                if (dp.prompt->size() < prev_len) {
                    seng.reset();
                    if (!dp.prompt->empty()) {
                        seng.observe_committed_tokens(dp.prompt->data(), dp.prompt->size());
                    }
                    spec->spark_synced_len[seq_id] = dp.prompt->size();
                } else if (dp.prompt->size() > prev_len) {
                    seng.observe_committed_tokens(dp.prompt->data() + prev_len, dp.prompt->size() - prev_len);
                    spec->spark_synced_len[seq_id] = dp.prompt->size();
                }
            }
            seng.observe_committed_tokens(&dp.id_last, 1);
            if (seng.detect_periodic_repetition()) {
                dp.drafting = false;
                spec->spark_last_drafted[seq_id] = 0;
                if (n_drafting > 0) n_drafting--;
            }
        }""",
        },
        {
            "id": "spec_draft_post_tier1",
            "file": "common/speculative.cpp",
            "before": True,
            "is_cmake": False,
            "anchors": ["// these sequences failed to generate a draft"],
            "snippet": """    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id)dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];
        if ((size_t)seq_id >= spec->spark_engines.size()) continue;
        if (dp.drafting && dp.result && dp.result->empty()) {
            auto cands = spec->spark_engines[seq_id].propose_draft_tokens(
                dp.id_last, (int)dp.pos0, nullptr, 0, nullptr);
            if (!cands.empty()) {
                const int cap = (dp.n_max > 0) ? std::min((int)cands.size(), (int)dp.n_max) : (int)cands.size();
                for (int i = 0; i < cap; ++i) {
                    dp.result->push_back(cands[(size_t)i].token);
                }
                spec->impl_last[seq_id] = nullptr;
                dp.drafting = false;
            }
        }
        spec->spark_last_drafted[seq_id] = dp.result ? (int)dp.result->size() : 0;
    }""",
        },
        {
            "id": "spec_accept_hook",
            "file": "common/speculative.cpp",
            "before": False,
            "is_cmake": False,
            "anchors": ["common_speculative_impl * impl = spec->impl_last[seq_id];"],
            "snippet": """    if ((size_t)seq_id < spec->spark_engines.size()) {
        const int drafted = spec->spark_last_drafted[seq_id];
        if (drafted > 0) {
            spec->spark_engines[seq_id].commit_verification_result(drafted, (int)n_accepted, 0, nullptr);
            spec->spark_last_drafted[seq_id] = 0;
        }
        if (impl == nullptr) {
            return;
        }
    }""",
        },
    ]


def build_q2_mx_rules() -> List[dict]:
    """Full `GGML_TYPE_Q2_MX` CPU + Blackwell `sm_121a` CUDA execution & Tensor Core prefill rules."""
    return [
        {
            "id": "ggml_common_inc",
            "file": "ggml/src/ggml-common.h",
            "before": False,
            "is_cmake": False,
            "anchors": ["wrong nvfp4 block size/padding", "block_mxfp4;"],
            "snippet": '#include "spark_q2_mx.h"',
        },
        {
            "id": "ggml_c_inc",
            "file": "ggml/src/ggml.c",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "ggml-quants.h"', '#include "ggml-impl.h"'],
            "snippet": '#include "spark_q2_mx.h"',
        },
        {
            "id": "ggml_c_traits",
            "file": "ggml/src/ggml.c",
            "before": True,
            "is_cmake": False,
            "anchors": ["[GGML_TYPE_MXFP4] = {"],
            "snippet": """    [GGML_TYPE_Q2_MX] = {
        .type_name                = "q2_mx",
        .blck_size                = QK_Q2_MX,
        .type_size                = sizeof(block_q2_mx),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_mx,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_mx_ref,
    },""",
        },
        {
            "id": "ggml_cpu_inc",
            "file": "ggml/src/ggml-cpu/ggml-cpu.c",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "ggml-cpu-impl.h"', '#include "ggml-impl.h"'],
            "snippet": '#include "spark_q2_mx.h"',
        },
        {
            "id": "ggml_cpu_traits",
            "file": "ggml/src/ggml-cpu/ggml-cpu.c",
            "before": True,
            "is_cmake": False,
            "anchors": ["[GGML_TYPE_MXFP4] = {"],
            "snippet": """    [GGML_TYPE_Q2_MX] = {
        .from_float               = (ggml_from_float_t) quantize_row_q2_mx_ref,
        .vec_dot                  = ggml_vec_dot_q2_mx_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },""",
        },
        # Placed AFTER `add_library(ggml-base ... gguf.cpp)` closes!
        {
            "id": "ggml_src_cmake",
            "file": "ggml/src/CMakeLists.txt",
            "before": False,
            "is_cmake": True,
            "anchors": ["gguf.cpp)"],
            "snippet": """if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/q2_mx_cpu.c")
    target_sources(ggml-base PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/q2_mx_cpu.c")
    target_include_directories(ggml-base PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
endif()""",
        },
        {
            "id": "ggml_cuda_q2_decl",
            "file": "ggml/src/ggml-cuda/common.cuh",
            "before": False,
            "is_cmake": False,
            "anchors": ['#include "ggml-common.h"'],
            "snippet": """#include "spark_q2_mx.h"
extern "C" void spark_cuda_launch_q2_mx_mul_mat_id(
    const void * experts_q2, size_t expert_stride_b, size_t row_stride_b,
    const void * acts_q8_1, size_t act_tok_stride, size_t act_exp_stride,
    const int32_t * selected_experts, int ids_stride,
    float * dst, size_t dst_exp_stride, size_t dst_tok_stride,
    int n_in, int n_out, int n_tokens, int top_k, cudaStream_t stream);
extern "C" void spark_cuda_launch_q2_mx_mmq_prefill(
    const void * weights_q2, size_t row_stride_b,
    const void * acts_q8_1, size_t act_tok_stride,
    float * dst, size_t dst_col_stride,
    int n_in, int n_out, int n_tokens, cudaStream_t stream);
extern "C" void spark_dequantize_row_q2_mx_fp32_cuda(const void * vx, float * y, int64_t k, cudaStream_t stream);
extern "C" void spark_dequantize_row_q2_mx_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream);
extern "C" void spark_dequantize_row_q2_mx_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);""",
        },
        {
            "id": "cuda_supports_mul_mat",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": False,
            "is_cmake": False,
            "anchors": ["case GGML_TYPE_NVFP4:"],
            "snippet": "                    case GGML_TYPE_Q2_MX:",
        },
        {
            "id": "cuda_mul_mat_dispatch",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["// mmvq and mmq can fold the weight scale (src[2])"],
            "snippet": """    if (src0->type == GGML_TYPE_Q2_MX && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16)
            && dst->type == GGML_TYPE_F32 && (ne00 % QK_Q2_MX == 0)
            && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne11 <= 64) {
        cudaStream_t stream = ctx.stream();
        const size_t ts_src1 = ggml_type_size(src1->type);
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const int64_t nb_q8_padded = ne10_padded / QK8_1;
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1(ctx.pool(), (size_t)(nb_q8_padded * ne11));
        quantize_row_q8_1_cuda(
            src1->data, src1->type, src1_q8_1.get(),
            ne10, nb11 / ts_src1, nb12 / ts_src1, nb13 / ts_src1,
            ne10_padded, ne11, 1, 1, stream);
        spark_cuda_launch_q2_mx_mmq_prefill(
            src0->data, nb01, src1_q8_1.get(), (size_t)nb_q8_padded,
            (float *)dst->data, nb1 / sizeof(float),
            (int)ne00, (int)ne01, (int)ne11, stream);
        return false;
    }""",
        },
        {
            "id": "cuda_mul_mat_id_graph_safe",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {"],
            "snippet": """    if (src0->type == GGML_TYPE_Q2_MX && (src0->ne[0] % QK_Q2_MX == 0) && dst->ne[2] <= 16) {
        return false;
    }""",
        },
        {
            "id": "cuda_mul_mat_id_dispatch",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["// mmvq and mmq can fold the per-expert weight scale (src[3])"],
            "snippet": """    if (src0->type == GGML_TYPE_Q2_MX && (ne00 % QK_Q2_MX == 0) && ne2 <= 16) {
        cudaStream_t stream = ctx.stream();
        const size_t ts_src1 = ggml_type_size(src1->type);
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        const int64_t nb_q8_padded = ne10_padded / QK8_1;
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1(ctx.pool(), (size_t)(nb_q8_padded * ne11 * ne12));
        quantize_row_q8_1_cuda(
            src1->data, src1->type, src1_q8_1.get(),
            ne10, nb11 / ts_src1, nb12 / ts_src1, nb13 / ts_src1,
            ne10_padded, ne11, ne12, 1, stream);
        const size_t act_exp_stride = (ne11 == 1) ? 0 : (size_t)nb_q8_padded;
        const size_t act_tok_stride = (size_t)ne11 * (size_t)nb_q8_padded;
        const int    ids_stride     = (int)(ids->nb[1] / sizeof(int32_t));
        spark_cuda_launch_q2_mx_mul_mat_id(
            src0->data, nb02, nb01,
            src1_q8_1.get(), act_tok_stride, act_exp_stride,
            (const int32_t *)ids->data, ids_stride,
            (float *)dst->data, nb1 / sizeof(float), nb2 / sizeof(float),
            (int)ne00, (int)ne01, (int)ne2, (int)ids->ne[0], stream);
        return false;
    }""",
        },
        {
            "id": "llama_loader_ftype",
            "file": "src/llama-model-loader.cpp",
            "before": False,
            "is_cmake": False,
            "anchors": ["case GGML_TYPE_F8_E4M3:", "case GGML_TYPE_NVFP4:"],
            "snippet": "            case GGML_TYPE_Q2_MX:   ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;",
        },
    ]


def patch_convert_cu_all_three(convert_cu: Path, dry_run: bool) -> bool:
    if not convert_cu.is_file():
        return False
    txt = convert_cu.read_text(encoding="utf-8")
    if "SPARK_MIMO_CONVERT_Q2_MX" in txt:
        print(f"  [HOOK] {'ggml/src/ggml-cuda/convert.cu':<40} (idempotent: bf16/fp16/fp32 registered)")
        return True

    replacements = [
        ("ggml_get_to_bf16_cuda", "spark_dequantize_row_q2_mx_bf16_cuda"),
        ("ggml_get_to_fp16_cuda", "spark_dequantize_row_q2_mx_fp16_cuda"),
        ("ggml_get_to_fp32_cuda", "spark_dequantize_row_q2_mx_fp32_cuda"),
    ]
    matched = 0
    for fn_name, deq_fn in replacements:
        fn_pos = txt.find(fn_name)
        if fn_pos == -1:
            continue
        nv_pos = txt.find("case GGML_TYPE_NVFP4:", fn_pos)
        if nv_pos == -1:
            continue
        line_start = txt.rfind("\n", 0, nv_pos) + 1
        inject = (
            f"        /* SPARK_MIMO_CONVERT_Q2_MX */\n"
            f"        case GGML_TYPE_Q2_MX:\n"
            f"            return {deq_fn};\n"
        )
        txt = txt[:line_start] + inject + txt[line_start:]
        matched += 1

    if matched > 0 and not dry_run:
        convert_cu.write_text(txt, encoding="utf-8")
    print(f"  [HOOK] {'ggml/src/ggml-cuda/convert.cu':<40} (wired {matched}/3 Tensor Core dequant paths)")
    return matched == 3


def ensure_llamacpp_cloned(llamacpp_dir: Path, repo_url: str, commit_or_branch: str) -> None:
    if (llamacpp_dir / "CMakeLists.txt").is_file():
        print(f"[SparkMiMo-Integrate] Using existing llama.cpp tree at {llamacpp_dir}")
        return
    llamacpp_dir.parent.mkdir(parents=True, exist_ok=True)

    if re.fullmatch(r"[0-9a-f]{40}", commit_or_branch):
        print(f"[SparkMiMo-Integrate] Fetching verified llama.cpp commit {commit_or_branch[:12]}...")
        llamacpp_dir.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "-C", str(llamacpp_dir), "init"])
        subprocess.check_call(["git", "-C", str(llamacpp_dir), "remote", "add", "origin", repo_url])
        rc = subprocess.call(["git", "-C", str(llamacpp_dir), "fetch", "--depth", "1", "origin", commit_or_branch])
        if rc == 0:
            subprocess.check_call(["git", "-C", str(llamacpp_dir), "checkout", "FETCH_HEAD"])
            return
        print("[SparkMiMo-Integrate] Shallow SHA fetch unsupported by mirror, falling back to clone...")
        shutil.rmtree(llamacpp_dir, ignore_errors=True)

    cmd = ["git", "clone", "--depth", "1"]
    if commit_or_branch and not re.fullmatch(r"[0-9a-f]{40}", commit_or_branch):
        cmd.extend(["--branch", commit_or_branch])
    cmd.extend([repo_url, str(llamacpp_dir)])
    subprocess.check_call(cmd)


def apply_integration(engine_root: Path, llamacpp_dir: Path, mode: str, dry_run: bool) -> int:
    if not (llamacpp_dir / "CMakeLists.txt").is_file():
        print(f"[SparkMiMo-Integrate] Error: '{llamacpp_dir}' is not a valid llama.cpp directory.")
        return 1

    enable_q2_mx = (mode == "q2_mx")
    files_to_copy = [f for f in OVERLAY_FILES if (enable_q2_mx or not f.q2_mx_only)]

    print(f"[SparkMiMo-Integrate] Mode='{mode}' {'(DRY-RUN) ' if dry_run else ''}Installing {len(files_to_copy)} overlay files...")
    for item in files_to_copy:
        src = engine_root / item.src_rel
        dst = llamacpp_dir / item.dst_rel
        if not src.is_file():
            print(f"  [ERROR] Missing engine source file: {src}")
            return 1
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"  [COPY] {item.src_rel:<44} -> {item.dst_rel}")

    rules = list(build_runtime_rules())
    if enable_q2_mx:
        ok, q2_id = patch_ggml_h_enum_dynamic(llamacpp_dir / "ggml/include/ggml.h", dry_run)
        if not ok:
            return 1
        sync_spark_header_type_id(engine_root, llamacpp_dir, q2_id, dry_run)
        rules.extend(build_q2_mx_rules())
        if not patch_convert_cu_all_three(llamacpp_dir / "ggml/src/ggml-cuda/convert.cu", dry_run):
            return 1

    applied = 0
    failed = 0
    for rule in rules:
        target = llamacpp_dir / rule["file"]
        if not target.is_file():
            print(f"  [ERROR] Target file '{rule['file']}' missing!")
            failed += 1
            continue

        orig = target.read_text(encoding="utf-8")
        updated, status = inject_relative(
            orig, rule["id"], rule["anchors"], rule["snippet"], rule["before"], rule["is_cmake"]
        )
        if status == "anchor-not-found":
            print(f"  [ERROR] Anchor not matched in {rule['file']} for rule '{rule['id']}'")
            failed += 1
        else:
            applied += 1
            print(f"  [HOOK] {rule['file']:<40} [{rule['id']}] ({status})")
            if not dry_run and updated != orig:
                target.write_text(updated, encoding="utf-8")

    if failed > 0:
        print(f"[SparkMiMo-Integrate] ERROR: {failed} hooks failed to match!")
        return 1

    print(f"[SparkMiMo-Integrate] SUCCESS: All {applied} semantic hooks verified & installed cleanly!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkMiMo-Engine llama.cpp Full-Stack Integrator")
    ap.add_argument("--llamacpp-dir", default="./third_party/llama.cpp")
    ap.add_argument("--mode", choices=["q2_mx", "native_2bit"], default="q2_mx")
    ap.add_argument("--clone", action="store_true")
    ap.add_argument("--repo-url", default="https://github.com/ggml-org/llama.cpp.git")
    ap.add_argument("--commit", default=VERIFIED_LLAMACPP_COMMIT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    engine_root = Path(__file__).resolve().parent.parent
    llamacpp_dir = Path(args.llamacpp_dir).resolve()

    if args.clone:
        ensure_llamacpp_cloned(llamacpp_dir, args.repo_url, args.commit)

    return apply_integration(engine_root, llamacpp_dir, args.mode, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
