#!/usr/bin/env python3
"""
SparkMiMo-Engine: Automated Model Downloader, Shard Merger & 2-Bit Quantization Orchestrator

Automatically prepares runnable 2-bit `MiMo-V2.6-Flash-MOPD` + `DFlash` weights on DGX Spark:
  - Auto-probes connectivity to `https://huggingface.co` and automatically switches to
    `https://hf-mirror.com` (or ModelScope) when behind mainland China networks.
  - Mode `q2_mx` (Default):
      1) Downloads `MXFP4` GGUF shards + `DFlash` (`Q8_0`) sidecar from `ggml-org/MiMo-V2.6-Flash-MOPD-GGUF`
         (or converts from ModelScope `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` when `--source modelscope`).
      2) Merges multi-part `MXFP4` shards if needed via `llama-gguf-split --merge`.
      3) Streams `MXFP4 -> Q2_MX` (`2.50 bpw`, ~94.3 GiB) via `spark-q2mx-transcode` with < 512 MiB RAM,
         then deletes staging `MXFP4` files to reclaim NVMe space!
  - Mode `native_2bit` (Zero-Custom-Enum Fallback Insurance):
      1) Directly downloads pre-quantized 2-bit `Q2_K_S` (~106 GB) + `DFlash` (`Q8_0`, ~2.89 GB)
         shards from `ggml-org/MiMo-V2.6-Flash-MOPD-GGUF` — ready to load directly into `llama-server`!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

GGUF_REPO_PRIMARY = "ggml-org/MiMo-V2.6-Flash-MOPD-GGUF"
HF_SAFETENSORS_REPO = "XiaomiMiMo/MiMo-V2.6-Flash-MOPD"


def detect_hf_endpoint(explicit_endpoint: Optional[str]) -> str:
    if explicit_endpoint:
        return explicit_endpoint.rstrip("/")
    env_ep = os.environ.get("HF_ENDPOINT")
    if env_ep:
        return env_ep.rstrip("/")
    try:
        req = urllib.request.Request("https://huggingface.co/api/models/" + GGUF_REPO_PRIMARY, method="HEAD")
        with urllib.request.urlopen(req, timeout=5):
            return "https://huggingface.co"
    except Exception:
        print("[SparkMiMo-Download] Direct HuggingFace unreachable/slow; auto-switching to https://hf-mirror.com")
        return "https://hf-mirror.com"


def list_hf_repo_ggufs(repo_id: str, endpoint: str) -> List[str]:
    api_url = f"{endpoint}/api/models/{repo_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "SparkMiMo-Engine/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    siblings = data.get("siblings") or []
    files = [s["rfilename"] for s in siblings if s.get("rfilename", "").endswith(".gguf")]
    return sorted(files)


def select_dflash_sidecar(all_ggufs: List[str]) -> Optional[str]:
    dflash_files = [f for f in all_ggufs if "dflash" in f.lower()]
    if not dflash_files:
        return None
    # Prefer Q8_0 (~2.89 GB, fast & lossless draft accuracy) over BF16 (~5.44 GB)
    for f in dflash_files:
        if "q8_0" in f.lower():
            return f
    return dflash_files[0]


def select_trunk_shards(all_ggufs: List[str], pattern_priority: List[str]) -> List[str]:
    trunk_candidates = [
        f for f in all_ggufs
        if not any(tag in f.lower() for tag in ("dflash", "mmproj", "mtp-", "/mtp", "dspark", "eagle"))
    ]
    for pat in pattern_priority:
        rx = re.compile(pat, re.IGNORECASE)
        matched = sorted([f for f in trunk_candidates if rx.search(f)])
        if matched:
            # Group by prefix before `-00001-of-0000N.gguf` so we don't mix Q2_K and Q2_K_S
            first = matched[0]
            base = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", first)
            if base != first:
                return sorted([f for f in matched if f.startswith(base + "-")])
            return [first]
    return []


def ensure_hf_cli_and_download(repo_id: str, filenames: List[str], local_dir: Path, endpoint: str) -> List[Path]:
    local_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HF_ENDPOINT"] = endpoint
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    # Ensure `huggingface_hub` python package is available; fall back to resumable `curl -L -C -` if pip disabled
    has_hf_hub = (
        subprocess.call([sys.executable, "-c", "import huggingface_hub"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        == 0
    )
    if not has_hf_hub:
        print("[SparkMiMo-Download] Installing `huggingface_hub` Python package...")
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"])
        has_hf_hub = (
            subprocess.call([sys.executable, "-c", "import huggingface_hub"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            == 0
        )

    downloaded: List[Path] = []
    for fname in filenames:
        dst = local_dir / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[SparkMiMo-Download] Fetching {repo_id} :: {fname} -> {dst}")
        if has_hf_hub:
            code = (
                "import os; from huggingface_hub import hf_hub_download; "
                f"hf_hub_download(repo_id={repo_id!r}, filename={fname!r}, local_dir={str(local_dir)!r})"
            )
            rc = subprocess.call([sys.executable, "-c", code], env=env)
            if rc != 0:
                raise RuntimeError(f"hf_hub_download failed for {fname} (exit {rc})")
        else:
            url = f"{endpoint}/{repo_id}/resolve/main/{fname}"
            rc = subprocess.call(["curl", "-fL", "-C", "-", "-o", str(dst), url])
            if rc != 0:
                raise RuntimeError(f"curl download failed for {url} (exit {rc})")
        downloaded.append(dst)

    return downloaded


def prepare_models(args: argparse.Namespace) -> Tuple[Path, Optional[Path]]:
    models_dir = Path(args.models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    engine_root = Path(__file__).resolve().parent.parent

    target_q2_mx = models_dir / "MiMo-V2.6-Flash-MOPD-Q2_MX-Spark.gguf"
    dflash_target = models_dir / "MiMo-V2.6-Flash-MOPD-Q2_MX-Spark-DFlash-MTP.gguf"

    # ModelScope direct Safetensors -> Q2_MX path (ideal when HF mirrors are blocked in mainland China)
    if args.source == "modelscope":
        if not target_q2_mx.is_file():
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "modelscope"])
            raw_dir = models_dir / "XiaomiMiMo-MiMo-V2.6-Flash-MOPD"
            subprocess.check_call([
                "modelscope", "download",
                "--model", HF_SAFETENSORS_REPO,
                "--local_dir", str(raw_dir),
            ])
            conv_script = engine_root / "tools/mxfp4_to_q2mx/convert_hf_mimo26_mxfp4_to_q2mx.py"
            subprocess.check_call([
                sys.executable, str(conv_script),
                "--hf-dir", str(raw_dir),
                "-o", str(target_q2_mx),
                "--llamacpp-dir", str(engine_root / "third_party/llama.cpp"),
                "--transcoder-bin", str(engine_root / "build_spark/spark-q2mx-transcode"),
                "--quantize-bin", str(engine_root / "third_party/llama.cpp/build/bin/llama-quantize"),
            ])
            if not args.keep_staging:
                shutil.rmtree(raw_dir, ignore_errors=True)
        return target_q2_mx, (dflash_target if dflash_target.is_file() else None)

    endpoint = detect_hf_endpoint(args.hf_endpoint)
    print(f"[SparkMiMo-Download] Querying {GGUF_REPO_PRIMARY} via {endpoint}...")
    all_ggufs = list_hf_repo_ggufs(GGUF_REPO_PRIMARY, endpoint)

    # 1. Always fetch the compact ~2.89 GB Q8_0 DFlash speculative drafter sidecar if available
    dflash_rel = select_dflash_sidecar(all_ggufs)
    final_dflash: Optional[Path] = dflash_target if dflash_target.is_file() else None
    if dflash_rel and final_dflash is None:
        dl = ensure_hf_cli_and_download(GGUF_REPO_PRIMARY, [dflash_rel], models_dir, endpoint)[0]
        if dl != dflash_target:
            shutil.move(str(dl), str(dflash_target))
        final_dflash = dflash_target

    # 2. Mode `native_2bit`: directly download `Q2_K_S` (~106 GB, fits 128 GB UMA, zero local quantization!)
    if args.mode == "native_2bit":
        shards = select_trunk_shards(all_ggufs, [r"Q2_K_S", r"IQ2_XS", r"IQ2_XXS", r"Q2_K"])
        if not shards:
            raise RuntimeError(f"No 2-bit GGUF shards found in {GGUF_REPO_PRIMARY}: {all_ggufs}")
        local_shards = ensure_hf_cli_and_download(GGUF_REPO_PRIMARY, shards, models_dir, endpoint)
        # llama-server loads multi-part shards directly when pointed to `*-00001-of-0000N.gguf`!
        return local_shards[0], final_dflash

    # 3. Mode `q2_mx`: if already transcoded, return immediately!
    if target_q2_mx.is_file():
        print(f"[SparkMiMo-Download] Found ready Q2_MX model: {target_q2_mx}")
        return target_q2_mx, final_dflash

    mxfp4_shards = select_trunk_shards(all_ggufs, [r"MXFP4"])
    if not mxfp4_shards:
        print("[SparkMiMo-Download] MXFP4 GGUF not listed in GGUF mirror; falling back to pre-built Q2_K_S 2-bit shards...")
        shards = select_trunk_shards(all_ggufs, [r"Q2_K_S", r"Q2_K"])
        local_shards = ensure_hf_cli_and_download(GGUF_REPO_PRIMARY, shards, models_dir, endpoint)
        return local_shards[0], final_dflash

    staging_dir = models_dir / "_staging_mxfp4"
    local_mxfp4 = ensure_hf_cli_and_download(GGUF_REPO_PRIMARY, mxfp4_shards, staging_dir, endpoint)

    merged_mxfp4 = local_mxfp4[0]
    if len(local_mxfp4) > 1:
        split_bin = engine_root / "third_party/llama.cpp/build/bin/llama-gguf-split"
        merged_mxfp4 = staging_dir / "MiMo-V2.6-Flash-MOPD-MXFP4-merged.gguf"
        print(f"[SparkMiMo-Download] Merging {len(local_mxfp4)} MXFP4 shards -> {merged_mxfp4}...")
        subprocess.check_call([str(split_bin), "--merge", str(local_mxfp4[0]), str(merged_mxfp4)])
        if not args.keep_staging:
            for sh in local_mxfp4:
                sh.unlink(missing_ok=True)

    transcoder_bin = engine_root / "build_spark/spark-q2mx-transcode"
    print(f"[SparkMiMo-Download] Streaming MXFP4 -> Q2_MX (2.50 bpw, sm_121): {target_q2_mx}")
    subprocess.check_call([
        str(transcoder_bin),
        "--gguf-in", str(merged_mxfp4),
        "--gguf-out", str(target_q2_mx),
    ])

    if not args.keep_staging:
        shutil.rmtree(staging_dir, ignore_errors=True)

    return target_q2_mx, final_dflash


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkMiMo-Engine Automated Model Downloader & Quantizer")
    ap.add_argument("--models-dir", default="/models", help="Target directory for GGUF weights")
    ap.add_argument("--mode", choices=["q2_mx", "native_2bit"], default="q2_mx")
    ap.add_argument("--source", choices=["gguf", "modelscope"], default="gguf",
                    help="'gguf': pull from ggml-org/MiMo-V2.6-Flash-MOPD-GGUF; 'modelscope': pull XiaomiMiMo safetensors")
    ap.add_argument("--hf-endpoint", default=None, help="Optional HF mirror (e.g. https://hf-mirror.com)")
    ap.add_argument("--keep-staging", action="store_true", help="Retain intermediate MXFP4 download shards")
    ap.add_argument("--write-env-file", default=None, help="Write RESOLVED_MODEL_GGUF & RESOLVED_DFLASH_GGUF to file")
    args = ap.parse_args()

    trunk_path, dflash_path = prepare_models(args)
    print(f"[SparkMiMo-Download] Ready Trunk  : {trunk_path}")
    print(f"[SparkMiMo-Download] Ready DFlash : {dflash_path or '<none>'}")

    if args.write_env_file:
        env_lines = [
            f'RESOLVED_MODEL_GGUF="{trunk_path}"\n',
            f'RESOLVED_DFLASH_GGUF="{dflash_path or ""}"\n',
        ]
        Path(args.write_env_file).write_text("".join(env_lines), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
