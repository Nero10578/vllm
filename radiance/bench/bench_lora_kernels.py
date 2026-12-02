#!/usr/bin/env python3
"""Microbenchmark the Punica LoRA shrink/expand kernels for the Gemma4
TP=4 / rank=128 / hidden=5376 shapes at decode-sized M.

Times the production ops with the tuned configs (as the server uses them),
then reports per-module microseconds, which can be multiplied by the layer
count (60) and modules per layer to estimate the LoRA share of a decode step.
"""
import argparse
import os
import statistics
import sys

import torch

from vllm.lora.ops.triton_ops import lora_expand, lora_shrink
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta


def make_meta(max_loras, num_tokens, device, n_loras=1):
    meta = LoRAKernelMeta.make(max_loras, num_tokens, device)
    mapping = torch.zeros(num_tokens, device=device, dtype=torch.int32)
    if n_loras > 1:
        mapping = (torch.arange(num_tokens, device=device, dtype=torch.int32) % n_loras)
    meta.prepare_tensors(mapping)
    return meta


def time_fn(fn, warmup=20, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # us


def bench_shrink(hidden, rank, num_slices, m, max_loras, dtype, device):
    inputs = torch.randn(m, hidden, dtype=dtype, device=device)
    lora_a = [torch.randn(max_loras, rank, hidden, dtype=dtype, device=device)
              for _ in range(num_slices)]
    out = torch.empty(num_slices, m, rank, dtype=torch.float32, device=device)
    meta = make_meta(max_loras, m, device).meta_args(m, False)
    return time_fn(lambda: lora_shrink(inputs, lora_a, out, *meta, 1.0))


def bench_expand(hidden, rank, num_slices, m, max_loras, dtype, device, add_inputs):
    inputs = torch.randn(num_slices, m, rank, dtype=torch.float32, device=device)
    lora_b = [torch.randn(max_loras, hidden, rank, dtype=dtype, device=device)
              for _ in range(num_slices)]
    if add_inputs:
        out = torch.randn(m, hidden * num_slices, dtype=dtype, device=device)
    else:
        out = torch.empty(m, hidden * num_slices, dtype=dtype, device=device)
    meta = make_meta(max_loras, m, device).meta_args(m, False)
    return time_fn(lambda: lora_expand(inputs, lora_b, out, *meta, 0, add_inputs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-loras", type=int, default=4)
    ap.add_argument("--batch-sizes", default="1,2,4,8,16")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--rank", type=int, default=128)
    args = ap.parse_args()

    device = "cuda:0"
    dtype = getattr(torch, args.dtype)
    torch.cuda.set_device(0)

    # (label, hidden_in, hidden_out, num_slices)
    mods = [
        ("qkv  (5376->2048/1024/1024)", 5376, 2048, 3),
        ("o    (2048->5376)", 2048, 5376, 1),
        ("o_f  (4096->5376)", 4096, 5376, 1),
        ("gup  (5376->10752)", 5376, 10752, 2),
        ("down (5376->5376)", 5376, 5376, 1),
    ]
    # num layers: 50 sliding (head_dim 256, 4 kv heads) + 10 full (hd 512, 1 kv head)
    counts = {"qkv  (5376->2048/1024/1024)": 60, "o    (2048->5376)": 50,
              "o_f  (4096->5376)": 10, "gup  (5376->10752)": 60,
              "down (5376->5376)": 60}

    print(f"max_loras={args.max_loras} rank={args.rank} dtype={args.dtype} "
          f"tuned_folder={os.environ.get('VLLM_TUNED_CONFIG_FOLDER')}")
    for m in [int(x) for x in args.batch_sizes.split(",")]:
        print(f"\n--- m={m}")
        total = 0.0
        for label, hin, hout, ns in mods:
            sh = bench_shrink(hin, args.rank, ns, m, args.max_loras, dtype, device)
            ex = bench_expand(hout, args.rank, ns, m, args.max_loras, dtype, device, True)
            per_mod = sh + ex
            lay = per_mod * counts[label]
            total += lay
            print(f"  {label:<32} shrink={sh:7.2f}us expand={ex:7.2f}us "
                  f"-> {lay/1000:6.2f}ms over {counts[label]} layers")
        print(f"  TOTAL LoRA GPU time per decode step: {total/1000:.2f} ms")


if __name__ == "__main__":
    sys.exit(main())
