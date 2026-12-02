#!/usr/bin/env python3
"""Tune the w8a8 block-FP8 Triton GEMM config for PREFILL-sized M.

The tuned-config JSONs in the repo only carry decode batch sizes (M<=64), so
prefill falls back to the generic default (64/128/128, GSM 32, warps 4, stages
2).  This sweeps the real kernel for the shapes this model uses at M=128..4096
and prints the best config plus the speedup over the default.

  python tune_fp8_prefill.py --m 128,256,512,1024,2048
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
import triton

from vllm.model_executor.layers.quantization.utils import fp8_utils as U

DEFAULT = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128,
           "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 2}

SHAPES = [  # (N, K) per rank, TP=4, gemma-4-31B
    (2048, 5376),   # sliding q_proj  (32 heads x 256 / 4)
    (1024, 5376),   # sliding k_proj  (16 kv heads x 256 / 4)
    (5376, 2048),   # sliding o_proj
    (4096, 5376),   # full-attn q_proj (32 heads x 512 / 4)
    (512, 5376),    # full-attn k_proj (4 kv heads x 512 / 4)
    (5376, 4096),   # full-attn o_proj
    (10752, 5376),  # gate_up (2 x 21504 / 4)
    (5376, 5376),   # down (21504 / 4 -> 5376)
]


def make(n, k, m, dev="cuda:0"):
    A = torch.randn(m, k, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
    B = torch.randn(n, k, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
    As = torch.rand(m, k // 128, dtype=torch.float32, device=dev) + 1.0
    Bs = torch.rand(n // 128, k // 128, dtype=torch.float32, device=dev) + 1.0
    return A, B, As, Bs


def fits(cfg, smem=163840):
    """Rough shared-memory filter (fp8 tiles, 64 KiB limit on gfx1201)."""
    bm, bn, bk = cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"]
    return cfg["num_stages"] * (bm + bn) * bk <= smem


def time_cfg(n, k, m, cfg, tensors, reps=30):
    A, B, As, Bs = tensors
    # Route the real dispatch through the config under test.
    U.get_w8a8_block_fp8_configs = lambda *_a, **_kw: {m: cfg}
    fn = lambda: U.w8a8_triton_block_scaled_mm(A, B, As, Bs, [128, 128], torch.bfloat16)
    fn()
    torch.cuda.synchronize()
    return triton.testing.do_bench(fn, warmup=10, rep=reps, return_mode="median")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", default="128,256,512,1024,2048")
    ap.add_argument("--shapes", default="")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    ms = [int(x) for x in a.m.split(",")]
    shapes = ([tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
              if a.shapes else SHAPES)

    grid = [dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                 GROUP_SIZE_M=8, num_warps=w, num_stages=st)
            for bm in (32, 64, 128, 256) for bn in (128, 256) for bk in (128, 256)
            for w in (4, 8) for st in (2, 3)]
    # refinement around the best block shape per shape is done below
    refine = [(g, w, s) for g in (1, 4, 8, 16) for w in (4, 8) for s in (2, 3, 4)]

    out = {}
    grid = [c for c in grid if fits(c)]
    refine = [(g, w, s) for (g, w, s) in [(1, 4, 2), (1, 8, 2), (1, 8, 3), (4, 4, 2),
                                          (4, 8, 2), (4, 8, 3), (8, 4, 2), (8, 8, 2),
                                          (8, 8, 3), (16, 8, 3)]]
    for (n, k) in shapes:
        best = None
        t_default = {}
        tensors = {m: make(n, k, m) for m in ms}
        try:
            t0 = time_cfg(n, k, ms[0], DEFAULT, tensors[ms[0]])
        except Exception as exc:  # noqa: BLE001
            print(f"  default cfg failed: {exc}", file=sys.stderr)
            t0 = float("nan")
        print(f"\n=== N={n} K={k}  (default cfg {t0*1e3:.0f} us @ M={ms[0]})", flush=True)
        for cfg in grid:
            ts = {}
            try:
                for m in ms:
                    ts[m] = time_cfg(n, k, m, cfg, tensors[m])
            except Exception as exc:  # noqa: BLE001
                print(f"  {cfg} FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            score = sum(ts[m] for m in ms)
            if best is None or score < best[0]:
                best = (score, cfg, ts)
        # refine warps/stages/group around the winning block shape
        if best is None:
            print("  no config fit; skipping shape", file=sys.stderr)
            del tensors
            continue
        base = dict(best[1])
        for (g, w, s) in refine:
            cfg = dict(base, GROUP_SIZE_M=g, num_warps=w, num_stages=s)
            try:
                ts = {m: time_cfg(n, k, m, cfg, tensors[m]) for m in ms}
            except Exception:  # noqa: BLE001
                continue
            score = sum(ts[m] for m in ms)
            if score < best[0]:
                best = (score, cfg, ts)

        for m in ms:
            t_def = time_cfg(n, k, m, DEFAULT, tensors[m])
            t_best = best[2][m]
            print(f"  M={m:<5} {t_def*1e3:8.1f} us -> {t_best*1e3:8.1f} us "
                  f"({t_def/t_best:5.2f}x)  {best[1]}")
        entry = {str(m): {k2: (int(v) if isinstance(v, int) else v)
                          for k2, v in best[1].items()} for m in ms}
        out[f"{n}x{k}"] = entry
        del tensors
        torch.cuda.empty_cache()

    print("\n=== JSON ===")
    print(json.dumps(out, indent=1))
    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
