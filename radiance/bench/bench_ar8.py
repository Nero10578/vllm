#!/usr/bin/env python3
"""RCCL all-reduce benchmark for the TP=8 MiMo prefill/decode shapes.

Sizes mirror what the served step produces on this model (hidden 4096):
  decode  [1..32, 4096], prefill chunks [1024/2048/4096/8192, 4096].
Env (NCCL_*) is inherited, so A/B runs are just different environments.

  python radiance/bench/bench_ar8.py                 # default sizes
  AR_SIZES=2048 NCCL_ALGO=Tree python radiance/bench/bench_ar8.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world, sizes, iters):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", os.environ.get("AR_PORT", "29581"))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.synchronize()
    out = []
    for tokens in sizes:
        x = torch.randn(tokens, 4096, dtype=torch.bfloat16, device="cuda")
        for _ in range(10):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(iters):
            dist.all_reduce(x)
        ev1.record()
        torch.cuda.synchronize()
        us = ev0.elapsed_time(ev1) / iters * 1e3
        nbytes = x.numel() * 2
        # ring AR moves 2*(N-1)/N * nbytes over each link
        wire = 2 * (world - 1) / world * nbytes
        out.append((tokens, us, nbytes, wire))
    if rank == 0:
        for tokens, us, nbytes, wire in out:
            print(f"  all_reduce [{tokens:>5}, 4096] {nbytes/1024:9.1f} KiB "
                  f"{us:9.2f} us  msg {nbytes/us/1e3:6.1f} GB/s  "
                  f"wire {wire/us/1e3:6.1f} GB/s")
    dist.destroy_process_group()


def main():
    world = int(os.environ.get("AR_WORLD", "8"))
    sizes = [int(x) for x in os.environ.get("AR_SIZES", "1,16,512,2048,4096,8192").split(",")]
    iters = int(os.environ.get("AR_ITERS", "50"))
    mp.set_start_method("spawn", force=True)
    procs = [
        mp.Process(target=worker, args=(r, world, sizes, iters)) for r in range(world)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            sys.exit(p.exitcode)


if __name__ == "__main__":
    main()
