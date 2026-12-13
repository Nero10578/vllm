#!/usr/bin/env python3
"""Compare flat RCCL all-reduce with 2-level (socket-aware) all-reduce.

This box has 8 R9700 behind two PCIe root complexes (0000:c2/c5/c8/cb and
0000:82/85/88/8b), so ranks 0-3 and 4-7 sit on different roots. A flat ring
moves 1.75S through the cross-root link for every rank; a 2-level
reduce-scatter / all-reduce / all-gather keeps 1.5S intra-root and only 0.5S
cross-root.

  python radiance/bench/bench_ar_hier.py            # 2048x4096 messages
"""
from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES = [int(x) for x in os.environ.get("AR_SIZES", "512,2048,8192").split(",")]
HIDDEN = 4096


def bench(fn, iters=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters * 1e3  # us


def hier_all_reduce(x, g_intra, g_cross, world, intra):
    """Reduce-scatter intra / all-reduce cross / all-gather intra."""
    n = x.shape[0]
    assert n % intra == 0
    chunk = n // intra
    flat = x.view(intra, chunk, -1)
    part = torch.empty_like(flat[0])
    dist.reduce_scatter_tensor(part, flat, group=g_intra)
    # every rank now holds the intra-summed block `rank_in_intra`
    dist.all_reduce(part, group=g_cross)
    out = torch.empty_like(x)
    dist.all_gather_into_tensor(out.view(intra, chunk, -1), part, group=g_intra)
    return out


def worker(rank, world, sizes, intra):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29741")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.synchronize()

    # intra group: consecutive blocks of `intra` ranks; cross group: same
    # index within each block + the same intra offset across blocks.
    # every rank must create the same groups in the same order
    intra_groups = [list(range(i, i + intra)) for i in range(0, world, intra)]
    created_intra = [dist.new_group(g) for g in intra_groups]
    cross_groups = [
        [r for r in range(world) if r % intra == i] for i in range(intra)
    ]
    created_cross = [dist.new_group(g) for g in cross_groups]
    g_intra = created_intra[next(i for i, g in enumerate(intra_groups) if rank in g)]
    g_cross = created_cross[rank % intra]
    cross = cross_groups[rank % intra]

    print(f"[rank {rank}] intra={next(g for g in intra_groups if rank in g)} cross={cross}",
          flush=True)
    res = []
    for tok in sizes:
        x = torch.randn(tok, HIDDEN, dtype=torch.bfloat16, device="cuda")
        nbytes = x.numel() * 2
        t_flat = bench(lambda: dist.all_reduce(x))
        t_hier = bench(lambda: hier_all_reduce(x.clone(), g_intra, g_cross, world, intra))
        # correctness
        a = x.clone()
        dist.all_reduce(a)
        b = hier_all_reduce(x.clone(), g_intra, g_cross, world, intra)
        err = (a - b).abs().max().item()
        res.append((tok, nbytes, t_flat, t_hier, err))
    if rank == 0:
        print(f"\n{'tokens':>8} {'MB':>7} {'flat us':>10} {'hier us':>10} {'speedup':>8} "
              f"{'flat wire GB/s':>15} {'hier wire GB/s':>15} maxdiff")
        for tok, nbytes, tf, th, err in res:
            wf = 1.75 * nbytes / tf / 1e3
            wh = 1.75 * nbytes / th / 1e3
            print(f"{tok:>8} {nbytes/1e6:>7.1f} {tf:>10.1f} {th:>10.1f} {tf/th:>8.2f} "
                  f"{wf:>15.1f} {wh:>15.1f} {err:.2e}")
    dist.destroy_process_group()


def main():
    world = int(os.environ.get("AR_WORLD", "8"))
    intra = int(os.environ.get("AR_INTRA", "4"))
    mp.set_start_method("spawn", force=True)
    ps = [mp.Process(target=worker, args=(r, world, SIZES, intra)) for r in range(world)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
        if p.exitcode != 0:
            sys.exit(p.exitcode)


if __name__ == "__main__":
    main()
