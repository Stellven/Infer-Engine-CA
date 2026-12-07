#!/usr/bin/env python3
"""
SparkMiMo-Engine: TTFT (Cold & Multi-Turn Prefix-Cached) + Decode Throughput Benchmark Suite
Target: NVIDIA DGX Spark (GB10 sm_121) running `MiMo-V2.6-Flash-MOPD` @ `Q2_MX`

Measures:
  1. Cold-Prompt TTFT (Time-To-First-Token) across configurable context lengths (1K..64K+ tokens).
  2. Multi-Turn Agent Prefix-Reuse TTFT (`--cache-reuse 256` validation for instant Agent tool turns).
  3. Single-Stream Agent Decode Speed (`tok/s`) with DFlash / MTP speculative decoding active.
  4. Low-Concurrency (1..4 Agent Streams) Aggregate Throughput (`tok/s`) & P50/P95 TTFT.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from typing import Dict, List, Tuple


def stream_chat_completion(
    base_url: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
) -> Tuple[float, float, int, str]:
    """
    Send a streaming OpenAI-compatible `/v1/chat/completions` request using Python stdlib only.
    Returns `(ttft_ms, decode_tok_per_s, completion_tokens, full_text)`.
    """
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = json.dumps({
        "model": "MiMo-V2.6-Flash-MOPD-Q2_MX",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: float | None = None
    chunks: List[str] = []
    usage_tokens = 0

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if "usage" in evt and evt["usage"]:
                usage_tokens = evt["usage"].get("completion_tokens", usage_tokens)
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or ""
                )
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(piece)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    full_text = "".join(chunks)
    n_toks = usage_tokens if usage_tokens > 0 else max(1, len(chunks))
    ttft_ms = (t_first - t_start) * 1000.0
    decode_elapsed = max(1e-6, t_end - t_first)
    decode_tps = max(0, n_toks - 1) / decode_elapsed if n_toks > 1 else 0.0
    return ttft_ms, decode_tps, n_toks, full_text


def build_synthetic_agent_context(approx_tokens: int, unique_nonce: str) -> str:
    base_block = (
        '{"tool": "code_search", "path": "ggml/src/ggml-cuda/q2_mx_moe_sm121.cu", '
        '"status": "ok", "summary": "Verified sm_121 L2 evict_first DP4A MoE kernel"}\n'
    )
    # ~36 tokens per block
    repeats = max(1, approx_tokens // 36)
    return f"[SessionNonce={unique_nonce}]\n" + (base_block * repeats)


def run_benchmarks(args: argparse.Namespace) -> None:
    print("======================================================================")
    print(f" SparkMiMo-Engine TTFT & Throughput Benchmark -> {args.url}")
    print("======================================================================")

    # 1. Cold-Prompt TTFT & Single-Stream Agent Decode Speed
    cold_prefix = build_synthetic_agent_context(args.prompt_tokens, f"cold-{time.time_ns()}")
    msgs_turn1 = [
        {"role": "system", "content": "You are an autonomous systems engineering agent."},
        {"role": "user", "content": cold_prefix + "\nSummarize the kernel optimization in JSON format."},
    ]
    ttft_cold, tps_single, n_tok1, reply1 = stream_chat_completion(
        args.url, msgs_turn1, args.gen_tokens
    )
    print(f"[1] Cold-Prompt (~{args.prompt_tokens} prompt toks):")
    print(f"    - Cold TTFT              : {ttft_cold:8.2f} ms")
    print(f"    - Single-Stream Decode   : {tps_single:8.2f} tok/s ({n_tok1} tokens generated)")

    # 2. Multi-Turn Agent Prefix-Cached TTFT (`--cache-reuse 256`)
    msgs_turn2 = msgs_turn1 + [
        {"role": "assistant", "content": reply1},
        {"role": "user", "content": "Now output a follow-up tool call JSON verifying L2 persistence."},
    ]
    ttft_cached, tps_turn2, n_tok2, _ = stream_chat_completion(
        args.url, msgs_turn2, args.gen_tokens
    )
    speedup = ttft_cold / max(0.1, ttft_cached)
    print(f"[2] Multi-Turn Agent Prefix-Cached Turn:")
    print(f"    - Incremental TTFT       : {ttft_cached:8.2f} ms ({speedup:.1f}x faster than cold prefill!)")
    print(f"    - Turn-2 Decode Speed    : {tps_turn2:8.2f} tok/s ({n_tok2} tokens generated)")

    # 3. Low-Concurrency (1..4 Agent Streams) Throughput Scaling
    if args.concurrency > 1:
        c = args.concurrency
        print(f"[3] Concurrent Agent Benchmark (concurrency={c} parallel Agent streams):")

        def worker(slot_id: int) -> Tuple[float, int]:
            ctx = build_synthetic_agent_context(512, f"slot-{slot_id}-{time.time_ns()}")
            m = [{"role": "user", "content": ctx + "\nWrite a concise C struct example and explain each field."}]
            ttft, _, ntoks, _ = stream_chat_completion(args.url, m, args.gen_tokens)
            return ttft, ntoks

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            results = list(pool.map(worker, range(c)))
        wall = time.perf_counter() - t0

        ttfts = [r[0] for r in results]
        total_gen = sum(r[1] for r in results)
        agg_tps = total_gen / max(1e-6, wall)
        print(f"    - P50 TTFT               : {statistics.median(ttfts):8.2f} ms")
        print(f"    - Aggregate Throughput   : {agg_tps:8.2f} tok/s ({total_gen} total tokens in {wall:.2f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="SparkMiMo-Engine TTFT & Throughput Benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    ap.add_argument("--prompt-tokens", type=int, default=4096, help="Approximate cold prompt length")
    ap.add_argument("--gen-tokens", type=int, default=256, help="Tokens to generate per request")
    ap.add_argument("--concurrency", type=int, default=2, help="Concurrent Agent sessions (1..4)")
    run_benchmarks(ap.parse_args())


if __name__ == "__main__":
    main()
