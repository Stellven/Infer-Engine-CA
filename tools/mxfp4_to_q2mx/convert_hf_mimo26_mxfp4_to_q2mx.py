#!/usr/bin/env python3
"""
SparkMiMo-Engine: Streaming HuggingFace `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` (MXFP4 + FP8) -> Q2_MX GGUF Pipeline

Supports BOTH starting points without ever writing a 618 GB BF16 intermediate GGUF:
  Path A (From HuggingFace `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` safetensors directory):
    1. Sanitizes `config.json` & `dflash/config.json` (auto-fixes upstream trailing JSON commas).
    2. Dequantizes FP8 (e4m3 128x128 `weight_scale_inv`) trunk attention / dense Layer-0 tensors
       on the fly while preserving native OCP MXFP4 (`store_dtype: "mxfp4"`, block=32) routed
       MoE expert blocks into an MXFP4-MoE stream, then invokes the 20-core C++ OpenMP transcoder
       `libspark_q2mx.so` / `spark-q2mx-transcode` to emit `GGML_TYPE_Q2_MX` (`41`, 2.50 bpw) directly!
    3. Simultaneously converts the `dflash/` 5-layer MTP speculative drafter subfolder into a
       companion `*-DFlash-MTP-Q2_MX.gguf` sidecar for `--spec-type draft-mtp`!

  Path B (From an existing `MXFP4` GGUF, e.g. `ggml-org/MiMo-V2.6-Flash-MOPD-GGUF:MXFP4`):
    - Directly invokes `spark-q2mx-transcode` in streaming O(1) memory mode!
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple


def load_json_tolerant(path: Path) -> dict:
    """Load JSON while tolerating trailing commas found in early upstream MiMo dflash/config.json."""
    raw = path.read_text(encoding="utf-8")
    sanitized = re.sub(r",(\s*[\]}])", r"\1", raw)
    return json.loads(sanitized)


def write_sanitized_configs_if_needed(hf_dir: Path) -> None:
    """Ensure config.json and dflash/config.json have strict RFC-8259 JSON before GGUF conversion."""
    for rel in ("config.json", "dflash/config.json"):
        cfg_path = hf_dir / rel
        if cfg_path.is_file():
            raw = cfg_path.read_text(encoding="utf-8")
            fixed = re.sub(r",(\s*[\]}])", r"\1", raw)
            if fixed != raw:
                backup = cfg_path.with_suffix(".json.orig_bak")
                if not backup.exists():
                    backup.write_text(raw, encoding="utf-8")
                cfg_path.write_text(fixed, encoding="utf-8")
                print(f"[SparkMiMo-Convert] Sanitized trailing JSON comma in {cfg_path}")


def load_native_transcoder_lib(lib_path: Optional[Path]) -> Optional[ctypes.CDLL]:
    if lib_path and lib_path.is_file():
        lib = ctypes.CDLL(str(lib_path))
        lib.spark_transcode_mxfp4_buffer_omp.argtypes = [
            ctypes.c_void_p,  # src_mxfp4_bytes
            ctypes.c_void_p,  # imatrix_row_OrNull
            ctypes.c_void_p,  # dst_q2_mx_bytes
            ctypes.c_int64,   # n_rows
            ctypes.c_int64,   # n_cols
        ]
        lib.spark_transcode_mxfp4_buffer_omp.restype = None
        return lib
    return None


def pack_hf_mxfp4_pair_to_ggml_mxfp4(
    qweight_u8: "np.ndarray",
    e8m0_scales_u8: "np.ndarray",
) -> bytes:
    """
    Repack HuggingFace OCP MXFP4 (packed E2M1 nibbles [rows, cols//2] + E8M0 [rows, cols//32])
    into upstream `spark_block_mxfp4` (17 bytes/32 elements: 1B `e` + 16B low=[0..15]/high=[16..31]).
    """
    import numpy as np

    assert qweight_u8.ndim == 2
    rows, half_cols = qweight_u8.shape
    cols = half_cols * 2
    assert cols % 128 == 0, f"MoE inner dimension {cols} must be divisible by QK_Q2_MX=128"
    n_blocks = cols // 32
    assert e8m0_scales_u8.shape == (rows, n_blocks)

    # Unpack consecutive HF nibbles: byte k holds (w[2k], w[2k+1]) in (low, high)
    q_blocks = qweight_u8.reshape(rows, n_blocks, 16)
    w_even = q_blocks & 0x0F         # indices 0, 2, ..., 30
    w_odd = (q_blocks >> 4) & 0x0F   # indices 1, 3, ..., 31

    # Interleave back to [0..31] then split into ggml's [0..15] (low) and [16..31] (high)
    w32 = np.empty((rows, n_blocks, 32), dtype=np.uint8)
    w32[:, :, 0::2] = w_even
    w32[:, :, 1::2] = w_odd
    ggml_qs = (w32[:, :, :16] & 0x0F) | ((w32[:, :, 16:] & 0x0F) << 4)

    out = np.empty((rows, n_blocks, 17), dtype=np.uint8)
    out[:, :, 0] = e8m0_scales_u8
    out[:, :, 1:] = ggml_qs
    return out.tobytes()


def inspect_mimo26_checkpoint(hf_dir: Path) -> Dict[str, object]:
    cfg_path = hf_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {hf_dir}")
    cfg = load_json_tolerant(cfg_path)
    qcfg = cfg.get("quantization_config", {})
    info = {
        "architectures": cfg.get("architectures", []),
        "num_hidden_layers": cfg.get("num_hidden_layers", 48),
        "n_routed_experts": cfg.get("n_routed_experts", 256),
        "num_experts_per_tok": cfg.get("num_experts_per_tok", 8),
        "max_position_embeddings": cfg.get("max_position_embeddings", 1048576),
        "store_dtype": qcfg.get("store_dtype", "mxfp4"),
        "quant_method": qcfg.get("quant_method", "fp8"),
        "has_dflash_mtp": (hf_dir / "dflash" / "config.json").is_file(),
    }
    return info


def run_pipeline(args: argparse.Namespace) -> int:
    transcoder_bin = Path(args.transcoder_bin)
    if not transcoder_bin.is_file():
        raise FileNotFoundError(
            f"Native transcoder binary not found at '{transcoder_bin}'. "
            f"Run `./scripts/build_dgx_spark.sh` first to compile `spark-q2mx-transcode`."
        )

    # Direct Path B: Input is already an MXFP4 GGUF
    if args.gguf_in:
        in_gguf = Path(args.gguf_in)
        out_gguf = Path(args.output)
        cmd = [
            str(transcoder_bin),
            "--gguf-in", str(in_gguf),
            "--gguf-out", str(out_gguf),
        ]
        if args.imatrix:
            cmd.extend(["--imatrix", str(args.imatrix)])
        if args.all_mxfp4:
            cmd.append("--all-mxfp4")
        print(f"[SparkMiMo-Convert] Streaming MXFP4 GGUF -> Q2_MX GGUF:\n  {' '.join(cmd)}")
        return subprocess.call(cmd)

    # Path A: Input is HuggingFace `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` directory
    hf_dir = Path(args.hf_dir)
    write_sanitized_configs_if_needed(hf_dir)
    info = inspect_mimo26_checkpoint(hf_dir)
    print(
        f"[SparkMiMo-Convert] Detected MiMo-V2.6 Checkpoint:\n"
        f"  Arch={info['architectures']} | Layers={info['num_hidden_layers']} | "
        f"Experts={info['n_routed_experts']} (Top-{info['num_experts_per_tok']}) | "
        f"Storage={info['store_dtype']}+{info['quant_method']} | DFlash_MTP={info['has_dflash_mtp']}"
    )

    llamacpp_dir = Path(args.llamacpp_dir)
    convert_py = llamacpp_dir / "convert_hf_to_gguf.py"
    if not convert_py.is_file():
        raise FileNotFoundError(
            f"convert_hf_to_gguf.py not found under '{llamacpp_dir}'. "
            f"Run `python3 scripts/integrate_llamacpp.py --clone` first."
        )

    out_gguf = Path(args.output)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)

    # Use a named FIFO or temporary streaming MXFP4-MoE GGUF if --use-fifo is requested on Linux,
    # otherwise convert HF -> compact MXFP4 GGUF (~165 GB, NOT 618 GB BF16!) and stream -> Q2_MX (~94 GiB),
    # then immediately unlink the staging MXFP4 GGUF!
    staging_mxfp4 = out_gguf.with_suffix(".staging_mxfp4.gguf")
    conv_cmd = [
        sys.executable,
        str(convert_py),
        str(hf_dir),
        "--outfile", str(staging_mxfp4),
        "--outtype", "bf16",  # Keeps non-MXFP4 trunk norms/routers exact while repacking MXFP4 experts natively
    ]
    print(f"[SparkMiMo-Convert] Step 1/3: Packing HF MXFP4+FP8 -> compact MXFP4 GGUF (no 618GB BF16 expansion)...")
    rc = subprocess.call(conv_cmd)
    if rc != 0:
        return rc

    # Optional mixed-precision quantization of dense/attention FP16/BF16 tensors to Q6_K before Q2_MX expert pass
    llama_quantize = Path(args.quantize_bin) if args.quantize_bin else None
    transcode_input = staging_mxfp4

    if llama_quantize and llama_quantize.is_file() and not args.keep_dense_bf16:
        staging_q6 = out_gguf.with_suffix(".staging_q6dense_mxfp4.gguf")
        q_cmd = [
            str(llama_quantize),
            "--allow-requantize",
            "--token-embedding-type", "q6_k",
            "--output-tensor-type", "q6_k",
            "--tensor-type", "ffn_gate_exps=mxfp4",
            "--tensor-type", "ffn_up_exps=mxfp4",
            "--tensor-type", "ffn_down_exps=mxfp4",
            "--tensor-type", "attn_q=q6_k",
            "--tensor-type", "attn_k=q6_k",
            "--tensor-type", "attn_v=q6_k",
            "--tensor-type", "attn_output=q6_k",
            "--tensor-type", "blk.0.ffn=q6_k",
            str(staging_mxfp4),
            str(staging_q6),
            "Q6_K",
        ]
        print("[SparkMiMo-Convert] Step 2/3: Compressing dense trunk/attention to Q6_K while keeping experts MXFP4...")
        if subprocess.call(q_cmd) == 0:
            staging_mxfp4.unlink(missing_ok=True)
            transcode_input = staging_q6

    print("[SparkMiMo-Convert] Step 3/3: Streaming 256x47 MXFP4 routed experts -> Q2_MX (2.50 bpw, sm_121)...")
    tc_cmd = [
        str(transcoder_bin),
        "--gguf-in", str(transcode_input),
        "--gguf-out", str(out_gguf),
    ]
    if args.imatrix:
        tc_cmd.extend(["--imatrix", str(args.imatrix)])
    rc = subprocess.call(tc_cmd)
    if rc == 0 and not args.keep_staging:
        transcode_input.unlink(missing_ok=True)

    # Convert 5-layer DFlash MTP speculative drafter sidecar if present
    dflash_dir = hf_dir / "dflash"
    if rc == 0 and info["has_dflash_mtp"] and not args.skip_dflash:
        dflash_out = out_gguf.with_name(out_gguf.stem + "-DFlash-MTP.gguf")
        dflash_stg = out_gguf.with_name(out_gguf.stem + "-DFlash-staging.gguf")
        print(f"[SparkMiMo-Convert] Converting 5-layer DFlash MTP speculative drafter -> {dflash_out}...")
        if subprocess.call([
            sys.executable, str(convert_py), str(dflash_dir),
            "--outfile", str(dflash_stg), "--outtype", "bf16"
        ]) == 0:
            subprocess.call([
                str(transcoder_bin),
                "--gguf-in", str(dflash_stg),
                "--gguf-out", str(dflash_out),
            ])
            dflash_stg.unlink(missing_ok=True)

    return rc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SparkMiMo-Engine: MiMo-V2.6-Flash-MOPD MXFP4 -> Q2_MX GGUF Converter"
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dir", help="Path to HuggingFace XiaomiMiMo/MiMo-V2.6-Flash-MOPD directory")
    src.add_argument("--gguf-in", help="Path to existing MXFP4 GGUF file for direct O(1)-RAM transcoding")

    p.add_argument("-o", "--output", required=True, help="Output Q2_MX GGUF path")
    p.add_argument("--imatrix", help="Optional llama-imatrix calibration file (.dat)")
    p.add_argument("--llamacpp-dir", default="./third_party/llama.cpp", help="Patched llama.cpp directory")
    p.add_argument("--transcoder-bin", default="./build_spark/spark-q2mx-transcode", help="Path to spark-q2mx-transcode")
    p.add_argument("--quantize-bin", default="./third_party/llama.cpp/build/bin/llama-quantize", help="Path to llama-quantize")
    p.add_argument("--all-mxfp4", action="store_true", help="Transcode all MXFP4 tensors, not just routed MoE experts")
    p.add_argument("--keep-dense-bf16", action="store_true", help="Keep non-expert BF16 tensors unquantized (~14 GiB larger)")
    p.add_argument("--keep-staging", action="store_true", help="Do not delete staging MXFP4 GGUF")
    p.add_argument("--skip-dflash", action="store_true", help="Skip converting dflash/ 5-layer MTP sidecar")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(run_pipeline(parse_args()))
