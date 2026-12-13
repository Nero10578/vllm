#!/usr/bin/env python3
"""Standalone tuner for AITER's A16W4 (mxfp4 weights x bf16 activations) MoE.

The served MiMo-V2.6 MoE runs `aiter.ops.triton.moe.moe_op_gemm_a16w4` twice per
layer (fused gate_up+swiglu, then down) and picks its tile from
`get_kernel_config_triton`, keyed `bm<block_m>_n<N>_k<K>` in
`aiter/ops/triton/configs/<arch>/triton/moe/A16W4/DEFAULT.json`. That file does
not exist for gfx1201, so block_m>=64 runs the no-pipelining default
(block_n=512, block_k=256, num_stages=1, num_warps=8).

Shapes are the exact per-rank ones of this checkpoint (TP=8):
  gemm1 gate_up:  N = 2 * 2048/8 = 512, K = 4096
  gemm2 down:     N = 4096,           K = 2048/8 = 256

Routing is built balanced (each expert gets M*topk/E tokens), which is what the
model's e_score_correction_bias enforces in steady state; a random-topk routing
is far more skewed and inflates the tile count 2x.

  python radiance/bench/tune_moe_a16w4.py --tokens 2048
  python radiance/bench/tune_moe_a16w4.py --tokens 512,2048,8192 --json-out /tmp/moe.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys

import torch

E = 256          # n_routed_experts
TOPK = 8         # num_experts_per_tok
HIDDEN = 4096
INTER_PER_RANK = 256   # moe_intermediate_size (2048) / tp (8)


def balanced_logits(m, topk=TOPK, n_experts=E):
    """logits whose top-k selection hits every expert floor(m*topk/E) times."""
    n_slots = m * topk
    slot_expert = torch.arange(n_slots, device="cuda") % n_experts
    slot_expert = slot_expert[torch.randperm(n_slots, device="cuda")]
    logits = torch.full((m, n_experts), -20.0, dtype=torch.float32, device="cuda")
    idx = torch.arange(m, device="cuda").repeat_interleave(topk)
    jitter = torch.rand(n_slots, device="cuda") * 0.5
    logits[idx, slot_expert] = 1.0 + jitter
    return logits


def make_routing(routing, m, topk=TOPK, n_experts=E):
    # iid logits + no bias: every expert is in the top-k with probability
    # topk/n_experts, i.e. counts ~ multinomial (mean m*topk/E, sd ~8% of it),
    # which is what the model's e_score_correction_bias drives routing toward.
    logits = torch.randn(m, n_experts, dtype=torch.float32, device="cuda")
    bias = torch.zeros(n_experts, dtype=torch.float32, device="cuda")
    return routing(
        logits,
        topk,
        score_mode="sigmoid",
        bias=bias,
        renorm=True,
        routed_scaling_factor=1.0,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
    )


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
    return e0.elapsed_time(e1) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="2048")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--cands", default="512,256,8,1;256,256,8,1;512,128,8,1;512,128,8,2;256,128,8,2;128,256,8,1;512,512,8,1;64,256,4,1",
                    help="bn,bk,warps,stages;...")
    args = ap.parse_args()

    from aiter.ops.triton.moe import moe_op_gemm_a16w4 as moe16
    from aiter.ops.triton.moe.moe_routing import routing as routing_mod

    dev = "cuda"
    # weights are [E, N, K//2] with the N dim contiguous ("column-major")
    w1 = torch.randint(0, 256, (E, HIDDEN // 2, 2 * INTER_PER_RANK), dtype=torch.uint8, device=dev)
    w1 = w1.transpose(-1, -2)  # [E, 2*I, H/2]
    w1s = torch.randint(120, 135, (E, 2 * INTER_PER_RANK, HIDDEN // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, INTER_PER_RANK // 2, HIDDEN), dtype=torch.uint8, device=dev)
    w2 = w2.transpose(-1, -2)  # [E, H, I/2]
    w2s = torch.randint(120, 135, (E, HIDDEN, INTER_PER_RANK // 32), dtype=torch.uint8, device=dev)
    assert w1.stride(-2) == 1 and w2.stride(-2) == 1
    assert w1.shape == (E, 2 * INTER_PER_RANK, HIDDEN // 2), w1.shape
    assert w2.shape == (E, HIDDEN, INTER_PER_RANK // 2), w2.shape

    orig_get = moe16.get_kernel_config_triton
    out = {}

    cands = [tuple(int(x) for x in c.split(",")) for c in args.cands.split(";")]

    for m in [int(x) for x in args.tokens.split(",")]:
        x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=dev)
        routing_data, gather_idx, scatter_idx = make_routing(routing_mod.routing, m)
        block_m = routing_data.block_m
        counts = torch.bincount(routing_data.topk_ids.view(-1).long(), minlength=E)
        print(f"\n=== tokens={m} block_m={block_m} rows={gather_idx.shape[0]} "
              f"blocks={routing_data.n_blocks(gather_idx.shape[0], block_m)} "
              f"cnt[min/mean/max]={int(counts.min())}/{counts.float().mean():.0f}/{int(counts.max())} ===",
              flush=True)

        def run_g1():
            return moe16.moe_gemm_a16w4(
                x, w1, None, w1s, None, None, None, routing_data,
                gather_indx=gather_idx, apply_swiglu=True, alpha=1.0, limit=None,
                swiglu_add_residual=False, backend="triton",
            )

        def run_g2(inp):
            return moe16.moe_gemm_a16w4(
                inp, w2, None, w2s, None, None, None, routing_data,
                scatter_indx=scatter_idx, backend="triton",
            )

        key_g1 = f"bm{block_m}_n{2 * INTER_PER_RANK}_k{HIDDEN}"
        key_g2 = f"bm{block_m}_n{HIDDEN}_k{INTER_PER_RANK}"
        best = {key_g1: (1e9, None), key_g2: (1e9, None)}

        def patch(bn, bk, w, s):
            def get_cfg(m_, n_, k_, rd):
                return {"block_m": rd.block_m, "block_n": bn, "block_k": bk,
                        "num_warps": w, "num_stages": s, "group_m": 4,
                        "xcd_swizzle": 8, "w_cache_modifier": None, "split_k": 1,
                        "waves_per_eu": 0, "matrix_instr_nonkdim": 16, "kpack": 1}
            moe16.get_kernel_config_triton = get_cfg

        moe16.get_kernel_config_triton = orig_get
        base1 = bench(run_g1, args.iters)
        inter = run_g1()
        base2 = bench(lambda: run_g2(inter), args.iters)
        print(f"  heuristic(bn=512,bk=256,w=8,s=1): g1 {base1:8.3f} ms  g2 {base2:8.3f} ms  "
              f"sum {base1 + base2:8.3f} ms", flush=True)
        best[key_g1] = (base1, {"BLOCK_SIZE_N": 512, "BLOCK_SIZE_K": 256,
                                "num_warps": 8, "num_stages": 1})
        best[key_g2] = (base2, {"BLOCK_SIZE_N": 512, "BLOCK_SIZE_K": 256,
                                "num_warps": 8, "num_stages": 1})

        improved = 0
        for (bn, bk, w, s) in cands:
            patch(bn, bk, w, s)
            try:
                t1 = bench(run_g1, max(5, args.iters // 2))
                inter2 = run_g1()
                t2 = bench(lambda: run_g2(inter2), max(5, args.iters // 2))
            except Exception:  # noqa: BLE001
                continue
            cfg = {"BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
                   "num_warps": w, "num_stages": s}
            if t1 < best[key_g1][0]:
                best[key_g1] = (t1, dict(cfg))
                improved += 1
            if t2 < best[key_g2][0]:
                best[key_g2] = (t2, dict(cfg))
                improved += 1
            if t1 + t2 < (base1 + base2) * 0.75:
                print(f"  bn={bn:4d} bk={bk:3d} w={w} s={s}: g1 {t1:7.3f} g2 {t2:7.3f} "
                      f"sum {t1 + t2:7.3f} ms", flush=True)
        moe16.get_kernel_config_triton = orig_get
        for k, (t, cfg) in best.items():
            b = base1 if k == key_g1 else base2
            print(f"  BEST {k}: {t:7.3f} ms ({b / t:.2f}x)  {cfg}", flush=True)
            out.setdefault(k, {})[str(m)] = {"ms": t, "cfg": cfg, "base_ms": b}

    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=1)
        print("wrote", args.json_out)


if __name__ == "__main__":
    sys.exit(main())
