#!/usr/bin/env python3
"""A/B the served A16W4 (mxfp4 x bf16) MoE against the A8W4 (mxfp4 x fp8) path.

MiMo-V2.6 is trained natively with fp8 activations, so the fp8-activation kernel
is the "native" path and also halves the A-operand bytes. `_aiter_w4a16_silu_via_a8w4`
in vLLM is currently gated to gfx1250 only; this measures it on gfx1201.

Shapes are the served per-rank ones (TP=8):
  gemm1 gate_up:  N = 2 * 2048/8 = 512, K = 4096
  gemm2 down:     N = 4096,           K = 2048/8 = 256

Routing is iid-topk (counts ~ multinomial around m*topk/E), which is what the
model's e_score_correction_bias drives routing toward in steady state.

  python radiance/bench/bench_moe_a8w4.py --tokens 1024,2048
  python radiance/bench/bench_moe_a8w4.py --tokens 1024 --sweep
"""
from __future__ import annotations

import argparse
import sys

import torch

E = 256
TOPK = 8
HIDDEN = 4096
INTER = 256  # moe_intermediate_size (2048) / tp (8)


def make_routing(routing, m, topk=TOPK, n_experts=E):
    logits = torch.randn(m, n_experts, dtype=torch.float32, device="cuda")
    bias = torch.zeros(n_experts, dtype=torch.float32, device="cuda")
    return routing(
        logits, topk, score_mode="sigmoid", bias=bias, renorm=True,
        routed_scaling_factor=1.0, use_grouped_topk=False, num_expert_group=1,
        topk_group=1,
    )


def make_weights(dev="cuda"):
    w1 = torch.randint(0, 256, (E, 2 * INTER, HIDDEN // 2),
                       dtype=torch.uint8, device=dev).transpose(-2, -1)
    w2 = torch.randint(0, 256, (E, HIDDEN, INTER // 2),
                       dtype=torch.uint8, device=dev).transpose(-2, -1)
    w1s = torch.randint(120, 135, (E, 2 * INTER, HIDDEN // 32),
                        dtype=torch.uint8, device=dev)
    w2s = torch.randint(120, 135, (E, HIDDEN, INTER // 32),
                        dtype=torch.uint8, device=dev)
    assert w1.stride(-2) == 1 and w2.stride(-2) == 1
    return w1, w1s, w2, w2s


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


def rel_err(a, b):
    a, b = a.float(), b.float()
    denom = b.abs().max().item() or 1.0
    return (a - b).abs().max().item() / denom, (a - b).abs().mean().item() / denom


class TileHook:
    """Override aiter's tile dispatch for one kernel module (bn, bk, warps, stages)."""

    def __init__(self, mod):
        self.mod = mod
        self.orig = mod.get_kernel_config_triton

    def install(self, bn, bk, w, s):
        def get_cfg(m_, n_, k_, routing_data, *a, **kw):
            return {
                "block_m": routing_data.block_m,
                "block_n": min(bn, n_) if n_ < bn else bn,
                "block_k": min(bk, k_),
                "num_warps": w,
                "num_stages": s,
                "group_m": 4,
                "xcd_swizzle": 8,
                "w_cache_modifier": ".cg" if routing_data.block_m <= 32 else None,
                "split_k": 1,
                "waves_per_eu": 0,
                "matrix_instr_nonkdim": 16,
                "kpack": 1,
                "num_buffers": 1,
                "persistent_iters": 1,
            }

        self.mod.get_kernel_config_triton = get_cfg

    def restore(self):
        self.mod.get_kernel_config_triton = self.orig


CANDS = ("128,256,4,1;128,128,4,2;128,128,8,2;256,128,8,2;256,64,4,2;"
         "128,64,4,3;128,64,8,3;64,128,4,2;256,256,8,2;512,128,8,2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="1024")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--cands", default=CANDS)
    args = ap.parse_args()

    from aiter.ops.triton.moe import moe_op_gemm_a16w4 as moe16
    from aiter.ops.triton.moe import moe_op_gemm_a8w4 as moe8
    from aiter.ops.triton.moe.moe_routing import routing as routing_mod
    from aiter.ops.triton.quant import dynamic_mxfp8_quant

    dev, qd = "cuda", torch.float8_e4m3fn
    w1, w1s, w2, w2s = make_weights(dev)
    hooks = {"a16w4": TileHook(moe16), "a8w4": TileHook(moe8)}
    cands = [tuple(int(x) for x in c.split(",")) for c in args.cands.split(";")]

    for m in [int(x) for x in args.tokens.split(",")]:
        x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device=dev)
        routing_data, gather_idx, scatter_idx = make_routing(routing_mod.routing, m)
        gammas = routing_data.gate_scal
        bm = routing_data.block_m
        print(f"\n=== tokens={m} block_m={bm} ===", flush=True)

        # ---- reference: served A16W4 path (fused silu inside the GEMM) ----
        def a16w4():
            inter = moe16.moe_gemm_a16w4(
                x, w1, None, w1s, None, None, None, routing_data,
                gather_indx=gather_idx, apply_swiglu=True, alpha=1.0, limit=None,
                swiglu_add_residual=False, backend="triton",
            )
            return moe16.moe_gemm_a16w4(
                inter, w2, None, w2s, None, None, None, routing_data,
                scatter_indx=scatter_idx, gammas=gammas, backend="triton",
            )

        ref = a16w4()
        t16 = bench(a16w4, args.iters)

        # ---- A8W4: f32-free pipeline, silu fused in gemm1 ----
        def a8w4():
            xq, xs = dynamic_mxfp8_quant(x, quant_dtype=qd)
            inter = moe8.moe_gemm_a8w4(
                xq, w1, xs, w1s, None, None, None, routing_data,
                gather_indx=gather_idx, apply_swiglu=True, alpha=1.0, limit=None,
                swiglu_add_residual=False, backend="triton",
            )
            iq, is_ = dynamic_mxfp8_quant(inter, quant_dtype=qd)
            return moe8.moe_gemm_a8w4(
                iq, w2, is_, w2s, None, None, None, routing_data,
                scatter_indx=scatter_idx, gammas=gammas, backend="triton",
            )

        try:
            out = a8w4()
            mx, mean = rel_err(out, ref)
            t8 = bench(a8w4, args.iters)
            print(f"  A16W4 fused-silu  {t16:7.3f} ms  (default tile)")
            print(f"  A8W4  mxfp8       {t8:7.3f} ms  {t16 / t8:5.2f}x  "
                  f"rel_err max={mx:.3e} mean={mean:.3e}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  A8W4 FAILED: {type(e).__name__}: {str(e)[:200]}")
            return 1

        for name, fn, tile_mod, base in (
            ("A16W4", a16w4, "a16w4", t16),
            ("A8W4", a8w4, "a8w4", t8),
        ):
            best = (base, "default")
            for (bn, bk, w, s) in cands:
                hooks[tile_mod].install(bn, bk, w, s)
                try:
                    t = bench(fn, max(5, args.iters // 2))
                except Exception:  # noqa: BLE001
                    continue
                if t < best[0]:
                    best = (t, f"bn={bn} bk={bk} w={w} s={s}")
            hooks[tile_mod].restore()
            print(f"  BEST {name}: {best[0]:7.3f} ms ({base / best[0]:5.2f}x)  {best[1]}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
