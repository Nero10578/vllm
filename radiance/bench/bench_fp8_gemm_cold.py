#!/usr/bin/env python3
"""HBM-cold FP8 block-scaled GEMM benchmark for gfx1201.

The warm-L2 microbenchmark hides the real cost: the model streams ~8 GB of
weights per decode step, so every read is cold. Capture a CUDA graph with G
distinct weight buffers (G * N*K > L2) and divide, which both removes Python
launch cost and keeps each read HBM-backed.
"""
import argparse
import sys

import torch

VARIANTS = ("aiter", "vllm", "preshuf")


def build(n, k, m, g, dev, shuffle):
    A = [(torch.randn(m, k, dtype=torch.bfloat16, device=dev)).to(torch.float8_e4m3fn) for _ in range(g)]
    B = [(torch.randn(n, k, dtype=torch.bfloat16, device=dev)).to(torch.float8_e4m3fn) for _ in range(g)]
    As = [torch.rand(m, k // 128, dtype=torch.float32, device=dev) + 1.0 for _ in range(g)]
    Bs = [torch.rand(n // 128, k // 128, dtype=torch.float32, device=dev) + 1.0 for _ in range(g)]
    Bsh = None
    if shuffle:
        from aiter.ops.shuffle import shuffle_weight
        Bsh = [shuffle_weight(b).reshape(n // 16, k * 16).contiguous() for b in B]
    return A, B, As, Bs, Bsh


def graph_time(fns, reps=30):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for fn in fns:
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(reps):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / (reps * len(fns)) * 1e3  # us per GEMM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default="1,8,16")
    ap.add_argument("--shapes", default="10752x5376,5376x5376,4096x5376,5120x5376,5376x2048,5376x4096")
    ap.add_argument("--group", type=int, default=6, help="distinct weight buffers per graph")
    ap.add_argument("--variants", default="vllm,preshuf,aiter")
    args = ap.parse_args()
    torch.cuda.set_device(0)
    from vllm import _aiter_ops  # noqa: F401
    import vllm.model_executor.kernels.linear.scaled_mm.triton  # noqa: F401
    import radiance_kernels  # noqa: F401
    dt = torch.bfloat16
    ops = {
        "aiter": torch.ops.vllm.rocm_aiter_triton_gemm_a8w8_blockscale,
        "vllm": torch.ops.vllm.w8a8_triton_block_scaled_mm_func,
        "preshuf": torch.ops.radiance.preshuffle_gemm,
    }
    variants = args.variants.split(",")
    shapes = [tuple(int(x) for x in s.split("x")) for s in args.shapes.split(",")]
    ms = [int(x) for x in args.m.split(",")]
    print(f"{'shape':>13} {'m':>3} {'var':>8} {'us':>8} {'GB/s':>7}  (cold, {args.group} weight buffers)")
    for (n, k) in shapes:
        wb = n * k
        for m in ms:
            A, B, As, Bs, Bsh = build(n, k, m, args.group, "cuda:0", "preshuf" in variants)
            for v in variants:
                if v == "preshuf":
                    fns = [lambda i=i: ops[v](A[i], Bsh[i], As[i], Bs[i], n, k) for i in range(args.group)]
                else:
                    fns = [lambda i=i: ops[v](A[i], B[i], As[i], Bs[i],
                                              *([dt] if v == "aiter" else [[128, 128], dt]))
                           for i in range(args.group)]
                try:
                    us = graph_time(fns)
                    print(f"{n}x{k:<6} {m:>3} {v:>8} {us:8.2f} {wb / (us * 1e-6) / 1e9:7.0f}")
                except Exception as exc:  # noqa: BLE001
                    print(f"{n}x{k:<6} {m:>3} {v:>8}  FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
            del A, B, As, Bs, Bsh
            torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
