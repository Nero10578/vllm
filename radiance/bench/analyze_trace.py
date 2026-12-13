#!/usr/bin/env python3
"""Summarize a torch-profiler (chrome trace) file written by vLLM on ROCm.

Prints GPU time by category, the top GPU kernels with call counts, and the top
CPU ops, which is enough to attribute a prefill/decode step without rocprof.
Used by `radiance/serve/mimo-profile.sh`.

  python radiance/bench/analyze_trace.py <trace.json> [--top 25]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    with open(a.trace) as f:
        events = json.load(f)["traceEvents"]

    by_cat: collections.Counter = collections.Counter()
    gpu_kern: collections.Counter = collections.Counter()
    gpu_calls: collections.Counter = collections.Counter()
    cpu: collections.Counter = collections.Counter()

    for e in events:
        cat = e.get("cat")
        dur = e.get("dur") or 0
        name = e.get("name", "?")
        by_cat[cat] += dur
        if cat in GPU_CATS:
            gpu_kern[name] += dur
            gpu_calls[name] += 1
        elif cat not in (None, "gpu_user_annotation", "ac2g", "Trace"):
            cpu[name] += dur

    total_gpu = sum(v for k, v in by_cat.items() if k in GPU_CATS)
    print(f"events={len(events)} total_gpu={total_gpu / 1e6:.3f}s\n")

    print("--- time by category (s) ---")
    for k, v in by_cat.most_common(10):
        print(f"{str(k):24s} {v / 1e6:9.3f}")

    print(f"\n--- top {a.top} GPU kernels (s, pct of gpu, calls) ---")
    for name, dur in gpu_kern.most_common(a.top):
        pct = 100 * dur / total_gpu if total_gpu else 0.0
        print(f"{dur / 1e6:9.3f} {pct:5.1f}% {gpu_calls[name]:7d}  {name[:110]}")

    print(f"\n--- top {a.top} CPU ops (s) ---")
    for name, dur in cpu.most_common(a.top):
        print(f"{dur / 1e6:9.3f}  {name[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
