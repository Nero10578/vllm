#!/usr/bin/env python3
"""4-process benchmark: radiance 4-rank pair all-reduce vs RCCL.

Checks correctness against dist.all_reduce and reports per-call latency for the
message sizes a TP=4 step produces.

  python bench_ar4.py --sizes 1x5376,16x5376,512x5376,2048x5376 --iters 200
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world, sizes, iters):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = os.environ.get("AR_PORT", "29581")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)

    from radiance_allreduce import RadianceAllreduce4

    pair = RadianceAllreduce4(dist.group.WORLD, rank)
    if pair.disabled:
        if rank == 0:
            print("pair all-reduce disabled")
        dist.destroy_process_group()
        return

    out = []
    for (tokens, hidden) in sizes:
        x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
        ref = x.clone()
        dist.all_reduce(ref)

        got = pair.custom_all_reduce(x)
        torch.cuda.synchronize()
        ok = got is not None
        maxdiff = (got.float() - ref.float()).abs().max().item() if ok else float("nan")

        # RCCL timing
        for _ in range(20):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            dist.all_reduce(x)
        e1.record()
        torch.cuda.synchronize()
        us_rccl = e0.elapsed_time(e1) / iters * 1e3

        # pair timing (graph-replayed to match the decode step's launch mode)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                pair.custom_all_reduce(x)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            pair.custom_all_reduce(x)
        torch.cuda.synchronize()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        us_pair = e0.elapsed_time(e1) / iters * 1e3

        out.append((tokens, hidden, us_rccl, us_pair, maxdiff))
        del x, ref, got
        torch.cuda.empty_cache()

    if rank == 0:
        print(f"{'message':>20} {'RCCL us':>9} {'pair us':>9} {'speedup':>8} {'max|diff|':>10}")
        for tokens, hidden, a, b, d in out:
            print(f"[{tokens:>5}, {hidden:>5}] {a:9.2f} {b:9.2f} {a / b:7.2f}x {d:10.2e}")
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1x5376,4x5376,16x5376,64x5376,512x5376,2048x5376")
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
    mp.set_start_method("spawn", force=True)
    procs = [mp.Process(target=worker, args=(r, 4, sizes, a.iters)) for r in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            sys.exit(p.exitcode)


if __name__ == "__main__":
    main()
