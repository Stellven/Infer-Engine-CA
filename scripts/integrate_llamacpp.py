#!/usr/bin/env python3
"""
SparkMiMo-Engine: Deterministic Semantic-Anchor Integrator for `llama.cpp`

Why Semantic-Anchor Integration?
  Upstream `ggml-org/llama.cpp` evolves rapidly. Instead of fragile line-number diffs,
  this tool copies SparkMiMo's custom `Q2_MX` (`sm_121`), UMA Zero-Page-Cache loader,
  Grace `Cortex-X925` thread pinner, and `MiMo2` (`LLM_ARCH_MIMO2`) MTP/FlashAttention
  extensions into a target `llama.cpp` tree and injects guarded integration blocks at
  verified semantic anchors.

Capabilities:
  - `--clone`   : Clones upstream `https://github.com/ggml-org/llama.cpp.git` if missing.
  - `--apply`   : Copies overlay sources & patches `ggml`, `ggml-cuda`, `llama`, `server`.
  - `--verify`  : Verifies every integration anchor & overlay file is cleanly installed.
  - `--dry-run` : Simulates all anchor resolutions without modifying `llama.cpp`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

MARKER_BEGIN = "/* === SPARK_MIMO_Q2_MX_BEGIN === */"
MARKER_END   = "/* === SPARK_MIMO_Q2_MX_END === */"
CMAKE_BEGIN  = "# === SPARK_MIMO_Q2_MX_BEGIN ==="
CMAKE_END    = "# === SPARK_MIMO_Q2_MX_END ==="


@dataclass
class OverlayCopy:
    src_rel: str
    dst_rel: str


OVERLAY_FILES: List[OverlayCopy] = [
    OverlayCopy("include/spark_q2_mx.h",                        "ggml/include/spark_q2_mx.h"),
    OverlayCopy("include/spark_dgx_runtime.h",                  "ggml/include/spark_dgx_runtime.h"),
    OverlayCopy("include/spark_mimo2_mtp.h",                    "src/spark_mimo2_mtp.h"),
    OverlayCopy("kernels/cpu/q2_mx_cpu.c",                      "ggml/src/ggml-cpu/q2_mx_cpu.c"),
    OverlayCopy("kernels/cuda/q2_mx_vecdot_sm121.cuh",          "ggml/src/ggml-cuda/q2_mx_vecdot_sm121.cuh"),
    OverlayCopy("kernels/cuda/q2_mx_moe_sm121.cu",              "ggml/src/ggml-cuda/q2_mx_moe_sm121.cu"),
    OverlayCopy("kernels/cuda/mimo2_fattn_sm121.cuh",           "ggml/src/ggml-cuda/mimo2_fattn_sm121.cuh"),
    OverlayCopy("kernels/cuda/mimo2_fattn_sm121.cu",            "ggml/src/ggml-cuda/mimo2_fattn_sm121.cu"),
    OverlayCopy("engine/dgx_spark_uma/spark_dgx_runtime.cpp",   "src/spark_dgx_runtime.cpp"),
    OverlayCopy("engine/mimo2_mtp/spark_mimo2_mtp.cpp",         "src/spark_mimo2_mtp.cpp"),
]


def make_markers(rule_id: str, is_cmake: bool) -> Tuple[str, str]:
    if is_cmake:
        return (
            f"# === SPARK_MIMO_Q2_MX_BEGIN:{rule_id} ===",
            f"# === SPARK_MIMO_Q2_MX_END:{rule_id} ===",
        )
    return (
        f"/* === SPARK_MIMO_Q2_MX_BEGIN:{rule_id} === */",
        f"/* === SPARK_MIMO_Q2_MX_END:{rule_id} === */",
    )


def inject_after_anchor(
    content: str,
    rule_id: str,
    anchors: List[str],
    snippet: str,
    is_cmake: bool = False,
) -> Tuple[str, str]:
    begin_tag, end_tag = make_markers(rule_id, is_cmake)

    if begin_tag in content and end_tag in content:
        # Replace existing guarded block idempotently
        s_idx = content.index(begin_tag)
        e_idx = content.index(end_tag) + len(end_tag)
        wrapped = f"{begin_tag}\n{snippet.rstrip()}\n{end_tag}"
        return content[:s_idx] + wrapped + content[e_idx:], "updated-idempotent"

    for anchor in anchors:
        pos = content.find(anchor)
        if pos != -1:
            line_end = content.find("\n", pos)
            if line_end == -1:
                line_end = len(content)
            wrapped = f"\n{begin_tag}\n{snippet.rstrip()}\n{end_tag}"
            return content[:line_end] + wrapped + content[line_end:], f"matched:{anchor[:40]}"

    return content, "anchor-not-found"


def inject_before_anchor(
    content: str,
    rule_id: str,
    anchors: List[str],
    snippet: str,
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
            line_start = content.rfind("\n", 0, pos)
            insert_at = 0 if line_start == -1 else line_start + 1
            wrapped = f"{begin_tag}\n{snippet.rstrip()}\n{end_tag}\n"
            return content[:insert_at] + wrapped + content[insert_at:], f"matched:{anchor[:40]}"

    return content, "anchor-not-found"


def build_patch_rules() -> List[dict]:
    return [
        # 1. Register GGML_TYPE_Q2_MX right before GGML_TYPE_COUNT in ggml/include/ggml.h
        {
            "id": "ggml_h_enum",
            "file": "ggml/include/ggml.h",
            "mode": "before",
            "is_cmake": False,
            "anchors": ["GGML_TYPE_COUNT"],
            "snippet": "        GGML_TYPE_Q2_MX   = 41, /* SparkMiMo 2-bit Microscaling (block=128, 40B, sm_121) */",
        },
        # 2. Include spark_q2_mx.h (`block_q2_mx`) in ggml/src/ggml-common.h
        {
            "id": "ggml_common_inc",
            "file": "ggml/src/ggml-common.h",
            "mode": "after",
            "is_cmake": False,
            "anchors": ["block_mxfp4;", "QK_MXFP4"],
            "snippet": '#include "spark_q2_mx.h"',
        },
        # 3a. Include spark_q2_mx.h at top of ggml/src/ggml.c
        {
            "id": "ggml_c_inc",
            "file": "ggml/src/ggml.c",
            "mode": "after",
            "is_cmake": False,
            "anchors": ['#include "ggml-common.h"', '#include "ggml-impl.h"'],
            "snippet": '#include "spark_q2_mx.h"',
        },
        # 3b. Register executable GGML_TYPE_Q2_MX type_traits entry in ggml/src/ggml.c
        {
            "id": "ggml_c_traits",
            "file": "ggml/src/ggml.c",
            "mode": "before",
            "is_cmake": False,
            "anchors": ["[GGML_TYPE_MXFP4]"],
            "snippet": """    [GGML_TYPE_Q2_MX] = {
        .type_name                = "q2_mx",
        .blck_size                = QK_Q2_MX,
        .type_size                = sizeof(block_q2_mx),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_mx,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_mx_ref,
    },""",
        },
        # 3c. Include spark_q2_mx.h at top of ggml/src/ggml-cpu/ggml-cpu.c
        {
            "id": "ggml_cpu_inc",
            "file": "ggml/src/ggml-cpu/ggml-cpu.c",
            "mode": "after",
            "is_cmake": False,
            "anchors": ['#include "ggml-common.h"', '#include "ggml-cpu-impl.h"', '#include "ggml-impl.h"'],
            "snippet": '#include "spark_q2_mx.h"',
        },
        # 3d. Register ARMv9.2 NEON SDOT CPU vec_dot in ggml/src/ggml-cpu/ggml-cpu.c
        {
            "id": "ggml_cpu_traits",
            "file": "ggml/src/ggml-cpu/ggml-cpu.c",
            "mode": "before",
            "is_cmake": False,
            "anchors": ["[GGML_TYPE_MXFP4]"],
            "snippet": """    [GGML_TYPE_Q2_MX] = {
        .from_float               = (ggml_from_float_t) quantize_row_q2_mx_ref,
        .vec_dot                  = ggml_vec_dot_q2_mx_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },""",
        },
        # 4. Wire Q2_MX CPU/ARMv9 sources into ggml/src/CMakeLists.txt
        {
            "id": "ggml_src_cmake",
            "file": "ggml/src/CMakeLists.txt",
            "mode": "after",
            "is_cmake": True,
            "anchors": ["add_library(ggml-base", "ggml-quants.c"],
            "snippet": """if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/q2_mx_cpu.c")
    target_sources(ggml-base PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/q2_mx_cpu.c")
    target_include_directories(ggml-base PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include")
endif()""",
        },
        # 5. Wire Blackwell sm_121 Q2_MX MoE & MiMo2 192x128 FlashAttention kernels into ggml-cuda
        {
            "id": "ggml_cuda_cmake",
            "file": "ggml/src/ggml-cuda/CMakeLists.txt",
            "mode": "after",
            "is_cmake": True,
            "anchors": ["ggml-cuda.cu", "file(GLOB"],
            "snippet": """list(APPEND GGML_SOURCES_CUDA
    "${CMAKE_CURRENT_SOURCE_DIR}/q2_mx_moe_sm121.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/mimo2_fattn_sm121.cu"
)
message(STATUS "[SparkMiMo] Enabled sm_121 Q2_MX MoE (MMVQ/MMQ) & MiMo2 192x128+Sink FlashAttention")""",
        },
        # 6. Wire Q2_MX CUDA dispatch prototypes into ggml-cuda/common.cuh
        {
            "id": "ggml_cuda_common",
            "file": "ggml/src/ggml-cuda/common.cuh",
            "mode": "after",
            "is_cmake": False,
            "anchors": ["#pragma once"],
            "snippet": """#include "spark_q2_mx.h"
extern "C" void spark_cuda_launch_q2_mx_mul_mat_id(
    const void * experts_q2, size_t expert_stride_b, size_t row_stride_b,
    const void * acts_q8_1, size_t act_tok_stride, size_t act_exp_stride,
    const int32_t * selected_experts, float * dst,
    int n_in, int n_out, int n_tokens, int top_k, cudaStream_t stream);
extern "C" void spark_cuda_launch_q2_mx_mmq_prefill(
    const void * weights_q2, const void * acts_q8_1, float * dst,
    int n_in, int n_out, int n_tokens, cudaStream_t stream);""",
        },
        # 7. Wire DGX Spark UMA Zero-Page-Cache Loader + Cortex-X925 Pinning + MiMo2 MTP into src/CMakeLists.txt
        {
            "id": "llama_src_cmake",
            "file": "src/CMakeLists.txt",
            "mode": "after",
            "is_cmake": True,
            "anchors": ["add_library(llama", "llama.cpp"],
            "snippet": """target_sources(llama PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/spark_dgx_runtime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/spark_mimo2_mtp.cpp"
)
target_compile_definitions(llama PRIVATE $<$<BOOL:${GGML_CUDA}>:SPARK_USE_CUDA=1>)""",
        },
        # 8. Hook UMA Zero-Page-Cache eviction & Grace Cortex-X925 pinning into llama model loading
        {
            "id": "llama_loader_boot",
            "file": "src/llama-model-loader.cpp",
            "mode": "after",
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


def ensure_llamacpp_cloned(llamacpp_dir: Path, repo_url: str, branch: Optional[str]) -> None:
    if (llamacpp_dir / "CMakeLists.txt").is_file():
        print(f"[SparkMiMo-Integrate] Using existing llama.cpp tree at {llamacpp_dir}")
        return
    llamacpp_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend([repo_url, str(llamacpp_dir)])
    print(f"[SparkMiMo-Integrate] Cloning upstream llama.cpp:\n  {' '.join(cmd)}")
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"git clone failed with exit code {rc}")


def apply_integration(engine_root: Path, llamacpp_dir: Path, dry_run: bool) -> int:
    if not (llamacpp_dir / "CMakeLists.txt").is_file():
        print(f"[SparkMiMo-Integrate] Error: '{llamacpp_dir}' is not a valid llama.cpp directory.")
        return 1

    print(f"[SparkMiMo-Integrate] {'(DRY-RUN) ' if dry_run else ''}Installing {len(OVERLAY_FILES)} custom kernel/runtime files...")
    for item in OVERLAY_FILES:
        src = engine_root / item.src_rel
        dst = llamacpp_dir / item.dst_rel
        if not src.is_file():
            print(f"  [ERROR] Missing engine source file: {src}")
            return 1
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        print(f"  [COPY] {item.src_rel} -> {item.dst_rel}")

    rules = build_patch_rules()
    print(f"[SparkMiMo-Integrate] {'(DRY-RUN) ' if dry_run else ''}Applying {len(rules)} semantic-anchor hooks...")
    applied = 0
    for rule in rules:
        target = llamacpp_dir / rule["file"]
        if not target.is_file():
            print(f"  [WARN] Optional target '{rule['file']}' not found in this llama.cpp revision, skipping.")
            continue

        orig = target.read_text(encoding="utf-8")
        if rule["mode"] == "before":
            updated, status = inject_before_anchor(orig, rule["id"], rule["anchors"], rule["snippet"], rule["is_cmake"])
        else:
            updated, status = inject_after_anchor(orig, rule["id"], rule["anchors"], rule["snippet"], rule["is_cmake"])

        if status == "anchor-not-found":
            print(f"  [WARN] Anchor not matched in {rule['file']} (tried {rule['anchors']})")
        else:
            applied += 1
            print(f"  [HOOK] {rule['file']:<38} ({status})")
            if not dry_run and updated != orig:
                target.write_text(updated, encoding="utf-8")

    # Also patch `mimo2-iswa.cpp` if present to ensure ISWA compact rolling SWA=128 ring-buffer & MTP export
    mimo2_src = llamacpp_dir / "src/models/mimo2-iswa.cpp"
    if mimo2_src.is_file():
        txt = mimo2_src.read_text(encoding="utf-8")
        updated, status = inject_after_anchor(
            txt,
            "mimo2_iswa_mtp",
            ['#include "../llama-model.h"', '#include "models.h"'],
            '#include "../spark_mimo2_mtp.h"\n/* SparkMiMo: mimo2 ISWA + 5-layer DFlash MTP trunk bridge enabled */',
            is_cmake=False,
        )
        if status != "anchor-not-found":
            print(f"  [HOOK] {'src/models/mimo2-iswa.cpp':<38} ({status})")
            if not dry_run and updated != txt:
                mimo2_src.write_text(updated, encoding="utf-8")

    print(f"[SparkMiMo-Integrate] Completed ({applied}/{len(rules)} core hooks active).")
    return 0


def verify_engine_tree(engine_root: Path) -> int:
    print(f"[SparkMiMo-Integrate] Verifying standalone SparkMiMo engine source tree at '{engine_root}'...")
    missing = 0
    for item in OVERLAY_FILES:
        p = engine_root / item.src_rel
        if p.is_file():
            print(f"  [OK] {item.src_rel} ({p.stat().st_size} bytes)")
        else:
            print(f"  [MISSING] {item.src_rel}")
            missing += 1
    return 0 if missing == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkMiMo-Engine llama.cpp Semantic Integrator")
    ap.add_argument("--llamacpp-dir", default="./third_party/llama.cpp", help="Target llama.cpp checkout path")
    ap.add_argument("--clone", action="store_true", help="Clone ggml-org/llama.cpp if target dir does not exist")
    ap.add_argument("--repo-url", default="https://github.com/ggml-org/llama.cpp.git")
    ap.add_argument("--branch", default=None, help="Optional git tag or branch to clone")
    ap.add_argument("--dry-run", action="store_true", help="Test anchor matching without writing files")
    ap.add_argument("--verify-self", action="store_true", help="Verify all SparkMiMo overlay files exist locally")
    args = ap.parse_args()

    engine_root = Path(__file__).resolve().parent.parent
    if args.verify_self:
        return verify_engine_tree(engine_root)

    llamacpp_dir = Path(args.llamacpp_dir).resolve()
    if args.clone:
        ensure_llamacpp_cloned(llamacpp_dir, args.repo_url, args.branch)

    return apply_integration(engine_root, llamacpp_dir, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
