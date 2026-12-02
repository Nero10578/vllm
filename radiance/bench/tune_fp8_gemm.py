#!/usr/bin/env python3
"""Per-M tuner for the w8a8 block-FP8 Triton GEMM (gfx1201).

Unlike tune_fp8_prefill.py (one config for a whole M range) this picks the best
config for *each* M, which is what the config table supports: every key carries
its own tile. Used to fill in shapes that have no table at all, so decode
(M<=64) and prefill (M>=128) both get tuned.

  python tune_fp8_gemm.py --shapes 2048x5376,1024x5376 --ms 1,8,64,512,2048
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
import triton

from vllm.model_executor.layers.quantization.utils import fp8_utils as U

DEFAULT = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=32, num_warps=4, num_stages=2)


def candidates():
    out = []
    for bm in (16, 32, 64, 128):
        for bn in (128, 256):
            for bk in (64, 128):   # block-scaled kernel needs BK <= group_k (128)
                for gsm, w, st in ((1, 4, 2), (8, 4, 2), (1, 8, 2), (8, 8, 2), (8, 8, 3)):
                    bm_eff = bm if bm >= 16 else 16
                    cfg = dict(BLOCK_SIZE_M=bm_eff, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                               GROUP_SIZE_M=gsm, num_warps=w, num_stages=st)
                    if st * (bm + bn) * bk > 163840:   # ~64 KiB LDS budget
                        continue
                    if cfg not in out:
                        out.append(cfg)
    return out


def make(n, k, m, dev="cuda:0"):
    A = torch.randn(m, k, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
    As = torch.rand(m, k // 128, dtype=torch.float32, device=dev) + 1.0
    return A, As


def time_cfg(n, k, tensors, cfg, m):
    A, B, As, Bs = tensors
    U.get_w8a8_block_fp8_configs = lambda *_a, **_kw: {m: cfg}
    fn = lambda: U.w8a8_triton_block_scaled_mm(A, B, As, Bs, [128, 128], torch.bfloat16)
    try:
        fn()
        torch.cuda.synchronize()
        return triton.testing.do_bench(fn, warmup=8, rep=25, return_mode="median") * 1e3
    except Exception:  # noqa: BLE001 - OOM/compile failure for this tile
        return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--ms", default="1,2,4,8,16,32,64,128,256,512,1024,2048")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    ms = [int(x) for x in a.ms.split(",")]
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    cands = candidates()
    print(f"{len(cands)} candidate configs, Ms {ms}", flush=True)

    out = {}
    for (n, k) in shapes:
        B = torch.randn(n, k, dtype=torch.float32, device="cuda:0").to(torch.float8_e4m3fn)
        Bs = torch.rand(n // 128, k // 128, dtype=torch.float32, device="cuda:0") + 1.0
        per_m = {}
        for m in ms:
            A, As = make(n, k, m)
            tensors = (A, B, As, Bs)
            t_def = time_cfg(n, k, tensors, DEFAULT, m)
            best = (t_def, dict(DEFAULT))
            for cfg in cands:
                t = time_cfg(n, k, tensors, cfg, m)
                if t < best[0]:
                    best = (t, cfg)
            per_m[str(m)] = {kk: int(vv) for kk, vv in best[1].items()}
            print(f"{n}x{k} M={m:<5} default {t_def:8.1f} us -> {best[0]:8.1f} us "
                  f"({t_def / best[0]:5.2f}x)  {best[1]}", flush=True)
            del A, As
            torch.cuda.empty_cache()
        out[f"{n}x{k}"] = per_m
        del B, Bs
        torch.cuda.empty_cache()

    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=1)
        print("wrote", a.json_out)


if __name__ == "__main__":
    sys.exit(main())
