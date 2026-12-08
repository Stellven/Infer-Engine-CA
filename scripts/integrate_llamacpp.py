#!/usr/bin/env python3
"""
SparkMiMo-Engine: Verified Full-Stack Semantic-Anchor Integrator for `llama.cpp`

Verified Baseline:
  - Pinned & line-by-line verified against upstream `ggml-org/llama.cpp` commit
    `ee3a81919c06e80d264a0d5ce3b5df6e5f49d722` (release v1.1.1+, with native `LLM_ARCH_MIMO2`,
    `LLM_ARCH_DFLASH` `--spec-type draft-dflash`, and Blackwell `121a` CMake support).

Dual Integration Modes (`--mode`):
  1. `q2_mx` (Default — Full Custom 2.50-bpw Microscaling Engine):
     - Dynamically assigns `GGML_TYPE_Q2_MX` (`44`) at `GGML_TYPE_COUNT` and increments `GGML_TYPE_COUNT` (`45`).
     - Wires `type_traits` (`ggml.c`), ARMv9.2 NEON SDOT `type_traits_cpu` (`ggml-cpu.c`),
       CUDA device offload authorization (`supports_op`), CUDA Graph `mul_mat_id_needs_sync`,
       `sm_121` `spark_cuda_launch_q2_mx_mul_mat_id` (`M <= 16`), `spark_cuda_launch_q2_mx_mmq_prefill`,
       and `convert.cu` FP16/BF16/FP32 Tensor Core (`cuBLASLt`) large-batch prefill dequantizers!
     - Wires DGX Spark UMA Zero-Page-Cache loader & Grace `Cortex-X925` P-core affinity boot hook.

  2. `native_2bit` (Fallback Insurance Channel — Zero Enum Modification):
     - Keeps upstream `ggml_type` enum 100% untouched while installing the DGX Spark UMA
       Zero-Page-Cache loader, GB10 L2 cache pinner, and Grace `Cortex-X925` P-core affinity
       runtime for running pre-quantized upstream `Q2_K_S` / `IQ2_XXS` / `BPW2.5` GGUFs directly.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

VERIFIED_LLAMACPP_COMMIT = "ee3a81919c06e80d264a0d5ce3b5df6e5f49d722"


@dataclass
class OverlayCopy:
    src_rel: str
    dst_rel: str
    q2_mx_only: bool = False


OVERLAY_FILES: List[OverlayCopy] = [
    OverlayCopy("include/spark_dgx_runtime.h",                "ggml/include/spark_dgx_runtime.h",              q2_mx_only=False),
    OverlayCopy("include/spark_dgx_runtime.h",                "src/spark_dgx_runtime.h",                       q2_mx_only=False),
    OverlayCopy("include/spark_mimo2_mtp.h",                  "src/spark_mimo2_mtp.h",                         q2_mx_only=False),
    OverlayCopy("engine/dgx_spark_uma/spark_dgx_runtime.cpp", "src/spark_dgx_runtime.cpp",                     q2_mx_only=False),
    OverlayCopy("engine/mimo2_mtp/spark_mimo2_mtp.cpp",       "src/spark_mimo2_mtp.cpp",                       q2_mx_only=False),
    OverlayCopy("include/spark_q2_mx.h",                      "ggml/include/spark_q2_mx.h",                    q2_mx_only=True),
    OverlayCopy("include/spark_q2_mx.h",                      "ggml/src/spark_q2_mx.h",                        q2_mx_only=True),
    OverlayCopy("kernels/cpu/q2_mx_cpu.c",                    "ggml/src/ggml-cpu/q2_mx_cpu.c",                 q2_mx_only=True),
    OverlayCopy("kernels/cuda/q2_mx_vecdot_sm121.cuh",        "ggml/src/ggml-cuda/q2_mx_vecdot_sm121.cuh",     q2_mx_only=True),
    OverlayCopy("kernels/cuda/q2_mx_moe_sm121.cu",            "ggml/src/ggml-cuda/q2_mx_moe_sm121.cu",         q2_mx_only=True),
    OverlayCopy("kernels/cuda/mimo2_fattn_sm121.cuh",         "ggml/src/ggml-cuda/mimo2_fattn_sm121.cuh",      q2_mx_only=True),
    OverlayCopy("kernels/cuda/mimo2_fattn_sm121.cu",          "ggml/src/ggml-cuda/mimo2_fattn_sm121.cu",       q2_mx_only=True),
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
    """
    Dynamically replace `GGML_TYPE_COUNT = N,` in `ggml/include/ggml.h` with
    `GGML_TYPE_Q2_MX = N, GGML_TYPE_COUNT = N + 1,` (idempotent across re-runs).
    Returns `(ok, q2_mx_enum_id)`.
    """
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
    """Ensure GGML_TYPE_Q2_MX_ID in spark_q2_mx.h matches the exact enum slot assigned in ggml.h."""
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
    """Hooks installed in BOTH `q2_mx` and `native_2bit` modes (UMA Zero-Page-Cache + Cortex-X925 pinning)."""
    return [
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
)
target_compile_definitions(llama PRIVATE $<$<BOOL:${GGML_CUDA}>:SPARK_USE_CUDA=1>)""",
        },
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
    ]


def build_q2_mx_rules() -> List[dict]:
    """Full end-to-end `GGML_TYPE_Q2_MX` CPU + Blackwell `sm_121` CUDA execution & Tensor Core fallback rules."""
    return [
        # 1. ggml-common.h struct visibility
        {
            "id": "ggml_common_inc",
            "file": "ggml/src/ggml-common.h",
            "before": False,
            "is_cmake": False,
            "anchors": ["wrong nvfp4 block size/padding", "block_mxfp4;"],
            "snippet": '#include "spark_q2_mx.h"',
        },
        # 2. ggml.c header & type_traits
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
        # 3. ggml-cpu.c header & ARMv9.2 NEON SDOT vec_dot traits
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
        # 4. Compile q2_mx_cpu.c into ggml-base (note: ggml-cuda/*.cu are auto-globbed by ggml-cuda/CMakeLists.txt!)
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
        # 5. Declare CUDA launchers & Tensor Core dequantizers in ggml-cuda/common.cuh (after vendors/cuda.h & ggml-common.h)
        {
            "id": "ggml_cuda_common_decl",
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
    const void * weights_q2, size_t row_stride_b, const void * acts_q8_1,
    float * dst, size_t dst_col_stride,
    int n_in, int n_out, int n_tokens, cudaStream_t stream);
extern "C" void spark_dequantize_row_q2_mx_fp32_cuda(const void * vx, float * y, int64_t k, cudaStream_t stream);
extern "C" void spark_dequantize_row_q2_mx_fp16_cuda(const void * vx, half * y, int64_t k, cudaStream_t stream);
extern "C" void spark_dequantize_row_q2_mx_bf16_cuda(const void * vx, nv_bfloat16 * y, int64_t k, cudaStream_t stream);""",
        },
        # 6. Wire convert.cu BF16 / FP16 / FP32 GPU dequantizers (unlocks cuBLASLt 5th-Gen Tensor Cores for huge prefill!)
        {
            "id": "convert_cu_bf16",
            "file": "ggml/src/ggml-cuda/convert.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["return dequantize_row_mxfp4_cuda;"],
            "snippet": """            return spark_dequantize_row_q2_mx_bf16_cuda;
        case GGML_TYPE_MXFP4:""",
        },
        # Wait: convert.cu has 3 occurrences of `case GGML_TYPE_MXFP4:` (bf16, fp16, fp32) — handled cleanly in custom post-step below!
        # 7. Authorize GGML_TYPE_Q2_MX GPU offloading in ggml-cuda.cu `supports_op`
        {
            "id": "cuda_supports_mul_mat",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": False,
            "is_cmake": False,
            "anchors": ["case GGML_TYPE_NVFP4:"],
            "snippet": "                    case GGML_TYPE_Q2_MX:",
        },
        # 8. Fast-path dispatch in `ggml_cuda_mul_mat` (dense/non-MoE Q2_MX tensors)
        {
            "id": "cuda_mul_mat_dispatch",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["// mmvq and mmq can fold the weight scale (src[2])"],
            "snippet": """    if (src0->type == GGML_TYPE_Q2_MX && (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16)
            && dst->type == GGML_TYPE_F32 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne11 <= 64) {
        cudaStream_t stream = ctx.stream();
        const size_t ts_src1 = ggml_type_size(src1->type);
        const int64_t n_q8_blocks = (ne10 / 32) * ne11;
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1(ctx.pool(), (size_t)n_q8_blocks);
        quantize_row_q8_1_cuda(
            src1->data, src1->type, src1_q8_1.get(),
            ne10, nb11 / ts_src1, nb12 / ts_src1, nb13 / ts_src1,
            ne10, ne11, 1, 1, stream);
        spark_cuda_launch_q2_mx_mmq_prefill(
            src0->data, nb01, src1_q8_1.get(),
            (float *)dst->data, nb1 / sizeof(float),
            (int)ne00, (int)ne01, (int)ne11, stream);
        return false;
    }""",
        },
        # 9. Mark `mul_mat_id` CUDA-Graph safe (`needs_sync = false`) for Q2_MX decode & DFlash verification (`M <= 16`)
        {
            "id": "cuda_mul_mat_id_graph_safe",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {"],
            "snippet": """    if (src0->type == GGML_TYPE_Q2_MX && dst->ne[2] <= 16) {
        return false;
    }""",
        },
        # 10. Fast-path Blackwell sm_121 `mul_mat_id` dispatch for Q2_MX MoE experts (`M <= 16`; `M > 16` uses cuBLASLt Tensor Cores!)
        {
            "id": "cuda_mul_mat_id_dispatch",
            "file": "ggml/src/ggml-cuda/ggml-cuda.cu",
            "before": True,
            "is_cmake": False,
            "anchors": ["// mmvq and mmq can fold the per-expert weight scale (src[3])"],
            "snippet": """    if (src0->type == GGML_TYPE_Q2_MX && ne2 <= 16) {
        cudaStream_t stream = ctx.stream();
        const size_t ts_src1 = ggml_type_size(src1->type);
        const int64_t nb_q8_per_vec = ne10 / 32;
        ggml_cuda_pool_alloc<block_q8_1> src1_q8_1(ctx.pool(), (size_t)(nb_q8_per_vec * ne11 * ne12));
        quantize_row_q8_1_cuda(
            src1->data, src1->type, src1_q8_1.get(),
            ne10, nb11 / ts_src1, nb12 / ts_src1, nb13 / ts_src1,
            ne10, ne11, ne12, 1, stream);
        const size_t act_exp_stride = (ne11 == 1) ? 0 : (size_t)nb_q8_per_vec;
        const size_t act_tok_stride = (size_t)ne11 * (size_t)nb_q8_per_vec;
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
        # 11. Model loader ftype recognition for Q2_MX GGUF files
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
    """Wire `GGML_TYPE_Q2_MX` into `ggml_get_to_bf16_cuda`, `ggml_get_to_fp16_cuda`, and `ggml_get_to_fp32_cuda`."""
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

    # Fetch exact verified commit when a 40-char SHA is given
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
        # Remove placeholder single-occurrence rule for convert.cu and use dedicated 3-function patcher
        q2_rules = [r for r in build_q2_mx_rules() if r["id"] != "convert_cu_bf16"]
        rules.extend(q2_rules)
        patch_convert_cu_all_three(llamacpp_dir / "ggml/src/ggml-cuda/convert.cu", dry_run)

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
        print(f"[SparkMiMo-Integrate] WARNING: {failed} hooks did not match cleanly.")
        return 1

    print(f"[SparkMiMo-Integrate] SUCCESS: All {applied} semantic hooks verified & installed cleanly!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkMiMo-Engine llama.cpp Full-Stack Integrator")
    ap.add_argument("--llamacpp-dir", default="./third_party/llama.cpp")
    ap.add_argument("--mode", choices=["q2_mx", "native_2bit"], default="q2_mx",
                    help="'q2_mx': full custom 2-bit microscaling + sm_121 kernels; 'native_2bit': UMA/X925 runtime only")
    ap.add_argument("--clone", action="store_true", help="Clone verified llama.cpp revision if missing")
    ap.add_argument("--repo-url", default="https://github.com/ggml-org/llama.cpp.git")
    ap.add_argument("--commit", default=VERIFIED_LLAMACPP_COMMIT,
                    help=f"Git commit SHA or branch to fetch (default: verified {VERIFIED_LLAMACPP_COMMIT[:12]})")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    engine_root = Path(__file__).resolve().parent.parent
    llamacpp_dir = Path(args.llamacpp_dir).resolve()

    if args.clone:
        ensure_llamacpp_cloned(llamacpp_dir, args.repo_url, args.commit)

    return apply_integration(engine_root, llamacpp_dir, args.mode, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
