#!/usr/bin/env python3
"""Graph-timed config sweep for the Punica LoRA shrink/expand Triton kernels.

The shipped tuned configs were selected with eager event timing, which on this
box is CPU-launch-bound (~80-150 us/call) and therefore insensitive to the
kernel config. This tool captures each candidate inside a CUDA graph (Python
launch cost removed) and rotates several distinct lora weight buffers so the
reads are not served from L2, which is what the model actually sees.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

from vllm.lora.ops.triton_ops import lora_expand, lora_shrink
from vllm.lora.ops.triton_ops import lora_expand_op, lora_shrink_op
from vllm.lora.ops.triton_ops.lora_kernel_metadata import LoRAKernelMeta

NCOPY = 3


def make_meta(max_loras, num_tokens, device):
    meta = LoRAKernelMeta.make(max_loras, num_tokens, device)
    meta.prepare_tensors(torch.zeros(num_tokens, device=device, dtype=torch.int32))
    return meta


def graph_time(fns, reps=20):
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
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (reps * len(fns)) * 1e3


def sweep_shrink(hidden, rank, ns, m, max_loras, dtype, dev, space):
    inputs = [torch.randn(m, hidden, dtype=dtype, device=dev) for _ in range(NCOPY)]
    lora_a = [[torch.randn(max_loras, rank, hidden, dtype=dtype, device=dev) for _ in range(ns)]
              for _ in range(NCOPY)]
    out = [torch.empty(ns, m, rank, dtype=torch.float32, device=dev) for _ in range(NCOPY)]
    meta = make_meta(max_loras, m, dev).meta_args(m, False)
    orig = lora_shrink_op.get_lora_op_configs
    best, rows = None, []
    try:
        for cfg in space:
            lora_shrink_op.get_lora_op_configs = lambda *a, _c=cfg, **k: _c
            fns = [lambda i=i: lora_shrink(inputs[i], lora_a[i], out[i], *meta, 1.0)
                   for i in range(NCOPY)]
            try:
                us = graph_time(fns)
            except Exception:  # noqa: BLE001
                continue
            rows.append((us, cfg))
            if best is None or us < best[0]:
                best = (us, cfg)
    finally:
        lora_shrink_op.get_lora_op_configs = orig
    rows.sort(key=lambda r: r[0])
    return best, rows[:3]


def sweep_expand(hidden, rank, ns, m, max_loras, dtype, dev, space, add_inputs=True):
    inputs = [torch.randn(ns, m, rank, dtype=torch.float32, device=dev) for _ in range(NCOPY)]
    lora_b = [[torch.randn(max_loras, hidden, rank, dtype=dtype, device=dev) for _ in range(ns)]
              for _ in range(NCOPY)]
    if add_inputs:
        out = [torch.randn(m, hidden * ns, dtype=dtype, device=dev) for _ in range(NCOPY)]
    else:
        out = [torch.empty(m, hidden * ns, dtype=dtype, device=dev) for _ in range(NCOPY)]
    meta = make_meta(max_loras, m, dev).meta_args(m, False)
    orig = lora_expand_op.get_lora_op_configs
    best, rows = None, []
    try:
        for cfg in space:
            lora_expand_op.get_lora_op_configs = lambda *a, _c=cfg, **k: _c
            fns = [lambda i=i: lora_expand(inputs[i], lora_b[i], out[i], *meta, 0, add_inputs)
                   for i in range(NCOPY)]
            try:
                us = graph_time(fns)
            except Exception:  # noqa: BLE001
                continue
            rows.append((us, cfg))
            if best is None or us < best[0]:
                best = (us, cfg)
    finally:
        lora_expand_op.get_lora_op_configs = orig
    rows.sort(key=lambda r: r[0])
    return best, rows[:3]


def shrink_space(m):
    for bm in (16, 32):
        for bn in (16, 32, 64):
            for bk in (128, 256):
                for sk in (4, 8, 16):
                    for w in (4, 8):
                        yield {"block_m": bm, "block_n": bn, "block_k": bk, "split_k": sk,
                               "num_warps": w, "num_stages": 2, "num_ctas": 1, "group_size_m": 8}


def expand_space(m):
    for bm in (16, 32, 64):
        for bn in (64, 128, 256):
            for bk in (16, 32):
                for w in (4, 8):
                    for st in (2, 3):
                        yield {"block_m": bm, "block_n": bn, "block_k": bk, "num_warps": w,
                               "num_stages": st, "num_ctas": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["shrink", "expand"], required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--slices", type=int, default=1)
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--max-loras", type=int, default=4)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--json", default=str(Path(__file__).resolve().parent / "lora_tune.jsonl"))
    args = ap.parse_args()
    dev = "cuda:0"
    dt = torch.bfloat16
    space = list(shrink_space(args.m) if args.kind == "shrink" else expand_space(args.m))
    fn = sweep_shrink if args.kind == "shrink" else sweep_expand
    best, top = fn(args.hidden, args.rank, args.slices, args.m, args.max_loras, dt, dev, space)
    print(f"{args.kind} hidden={args.hidden} slices={args.slices} m={args.m} "
          f"-> best {best[0]:.2f}us {best[1]}")
    for us, cfg in top:
        print(f"   {us:7.2f}us {cfg}")
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({"kind": args.kind, "hidden": args.hidden, "slices": args.slices,
                                "m": args.m, "us": best[0], "cfg": best[1]}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
