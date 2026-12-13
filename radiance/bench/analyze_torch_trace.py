#!/usr/bin/env python3
"""Summarize a torch-profiler trace by GPU kernel.

  python radiance/bench/analyze_torch_trace.py <trace.json> [--top 25]

Prints total GPU kernel time, the share of each kernel, the execute_* step
spans, and a per-category rollup (all-reduce / MoE / attention / dense GEMM /
norms / cache-write / other). Traces from `--profiler-config
'{"profiler":"torch", ...}'` are one JSON per rank; read rank 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

# kernel-name substrings -> category, first match wins
CATEGORIES = [
    ("all-reduce/an", ("ncclDevKernel", "rccl", "allReduce", "reduce_", "AllReduce")),
    ("MoE", ("moe_gemm", "moe_op", "silu_and_mul", "moe_align", "topk", "routing",
             "scatter_grouped", "reduce_grouped", "fused_clamp_act_mul", "expt")),
    ("attention", ("unified_attention", "flash_attn", "attention_", "paged_attention",
                   "fmha", "mla_")),
    ("dense gemm", ("_scaled_mm", "block_scaled", "gemm", "matmul", "mm_kernel",
                    "wmma", "Cijk", "wvSplitK")),
    ("norm/quant", ("rms_norm", "layer_norm", "quant", "quantize", "fused_rms")),
    ("kv-cache", ("reshape_and_cache", "concat_and_cache", "copy_blocks", "kv_cache")),
    ("elementwise", ("elementwise_kernel", "vectorized_elementwise", "unrolled_elementwise",
                     "silu", "mul", "add", "cat_", "copy_")),
]


def categorize(name: str) -> str:
    low = name.lower()
    for cat, keys in CATEGORIES:
        for k in keys:
            if k.lower() in low:
                return cat
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    with open(args.trace) as f:
        data = json.load(f)
    events = data["traceEvents"] if isinstance(data, dict) else data

    kernels: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    steps: list[tuple[str, float]] = []
    total = 0.0
    for e in events:
        cat = e.get("cat")
        dur = e.get("dur")
        if dur is None:
            continue
        if cat in ("kernel", "Kernel", "gpu_memcpy", "gpu_memset"):
            name = e.get("name", "?")
            k = kernels[name]
            k[0] += dur
            k[1] += 1
            total += dur
        elif e.get("ph") == "X" and cat in ("cpu_op", "user_annotation"):
            name = e.get("name", "")
            if name.startswith(("execute_", "EngineCore", "model_run")):
                steps.append((name, dur))

    print(f"total GPU kernel time: {total / 1e6:.3f} s over {sum(v[1] for v in kernels.values())} launches")
    for name, dur in sorted(steps, key=lambda x: -x[1])[:5]:
        print(f"  step {name[:70]:70s} {dur / 1e6:8.3f} s")

    by_cat: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for name, (t, n) in kernels.items():
        c = by_cat[categorize(name)]
        c[0] += t
        c[1] += n
    print("\ncategory            time(s)   share   launches   us/launch")
    for cat, (t, n) in sorted(by_cat.items(), key=lambda x: -x[1][0]):
        print(f"{cat:18s} {t / 1e6:8.3f}  {100 * t / total:5.1f}%  {n:10d}  {t / max(n, 1):9.1f}")

    print(f"\ntop {args.top} kernels")
    for name, (t, n) in sorted(kernels.items(), key=lambda x: -x[1][0])[: args.top]:
        print(f"{t / 1e6:8.3f} s {100 * t / total:5.1f}% {n:8d}x {t / max(n, 1):9.1f}us  {name[:78]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
