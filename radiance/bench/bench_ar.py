#!/usr/bin/env python3
"""Measure RCCL all-reduce latency/bandwidth on this 4x R9700 PCIe box.

Spawns one process per GPU, times dist.all_reduce for the message sizes a
TP=4 decode step produces (one hidden vector per layer) and for a prefill
chunk, and prints per-call microseconds. Env differences (NCCL_* knobs) are
inherited, so this can be run under different settings for A/B comparison.
"""
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world, sizes, iters):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("AR_PORT", "29577")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.synchronize()
    out = []
    for (tokens, hidden) in sizes:
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        for _ in range(20):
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
        out.append((tokens, hidden, us, nbytes))
    if rank == 0:
        for tokens, hidden, us, nbytes in out:
            print(f"  all_reduce [{tokens:>5}, {hidden:>5}] {nbytes/1024:8.1f} KiB "
                  f"{us:8.2f} us  ({nbytes/us/1e3:6.1f} GB/s)")
    dist.destroy_process_group()


def main():
    world = 4
    sizes = [(1, 5376), (4, 5376), (16, 5376), (512, 5376), (2048, 5376)]
    iters = 200
    mp.set_start_method("spawn", force=True)
    procs = [mp.Process(target=worker, args=(r, world, sizes, iters)) for r in range(world)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            sys.exit(p.exitcode)


if __name__ == "__main__":
    main()
