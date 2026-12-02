#!/usr/bin/env python3
"""Prefill (input-side) benchmark for the local vLLM OpenAI server.

Measures TTFT for a given prompt length, which for a 1-token completion is
essentially prefill + one decode step, and reports prefill throughput
(prompt tokens / TTFT) at several context sizes and concurrency levels.

Usage:
  python bench_prefill.py --model Gemma-4-31B-it --prompt-lens 512,2048,8192
  python bench_prefill.py --model <lora> --prompt-lens 512,4096 --concurrency 1,2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import statistics
import sys
import time

import httpx

BASE = "http://127.0.0.1:8000"
FILLER = (
    "The old lighthouse keeper wrote in his journal every evening about the "
    "weather, the ships that passed, and the slow turning of the seasons. "
)


async def build_prompt(client: httpx.AsyncClient, target: int) -> tuple[str, int]:
    """Scale filler text until /tokenize reports ~target tokens."""
    text = FILLER * (target // 20 + 4)
    n = 0
    for _ in range(10):
        n = await n_tokens(client, text)
        if abs(n - target) <= max(4, int(target * 0.01)):
            break
        newlen = max(64, int(len(text) * target / n))
        if newlen >= len(text):
            text = (text + FILLER * (newlen // len(FILLER) + 2))[:newlen]
        else:
            text = text[:newlen]
    return text, n


async def n_tokens(client: httpx.AsyncClient, text: str) -> int:
    r = await client.post(f"{BASE}/tokenize", json={"prompt": text})
    r.raise_for_status()
    return len(r.json().get("tokens", []))


def nonce() -> str:
    """Unique ~16-token prefix so the prefix cache cannot serve this request."""
    return " ".join(secrets.token_hex(2) for _ in range(10)) + " "


async def prefill_once(client, model: str, prompt: str, extra: dict) -> dict:
    payload = {
        "model": model,
        "prompt": nonce() + prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    t0 = time.perf_counter()
    ttft = None
    usage = None
    async with client.stream("POST", f"{BASE}/v1/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data.strip() == "[DONE]":
                break
            evt = json.loads(data)
            if evt.get("choices") and evt["choices"][0].get("text") and ttft is None:
                ttft = time.perf_counter() - t0
            if evt.get("usage"):
                usage = evt["usage"]
    total = time.perf_counter() - t0
    ptok = (usage or {}).get("prompt_tokens")
    return {"ttft_ms": (ttft or total) * 1000.0, "total_ms": total * 1000.0,
            "ptok": ptok}


async def run(args):
    extra = json.loads(args.extra) if args.extra else {}
    out = {}
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=32)) as client:
        for plen in [int(x) for x in args.prompt_lens.split(",")]:
            prompt, ntok = await build_prompt(client, plen)
            for conc in [int(c) for c in args.concurrency.split(",")]:
                # warmup: two passes (triggers JIT/autotune/graph capture for this shape)
                for _ in range(2):
                    await prefill_once(client, args.model, prompt, extra)
                runs = []
                for _ in range(args.reps):
                    runs.extend(await asyncio.gather(*[
                        prefill_once(client, args.model, prompt, extra) for _ in range(conc)
                    ]))
                ttfts = sorted(r["ttft_ms"] for r in runs)
                real = runs[0]["ptok"] or ntok
                med = statistics.median(ttfts)
                out.setdefault(conc, []).append({
                    "prompt_tokens": real,
                    "ttft_ms_median": med,
                    "ttft_ms_min": ttfts[0],
                    "ttft_ms_max": ttfts[-1],
                    "prefill_tok_s": real / (med / 1000.0) if med > 0 else float("nan"),
                })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Gemma-4-31B-it")
    ap.add_argument("--prompt-lens", default="512,1024,2048,4096,8192,16384,32768")
    ap.add_argument("--concurrency", default="1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--extra", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    res = asyncio.run(run(a))
    label = a.label or a.model
    print(f"\n=== prefill | {label} ===")
    print(f"{'conc':>4} {'ptok':>7} {'ttft_ms':>9} {'min':>9} {'max':>9} {'tok/s':>9}")
    for conc, rows in res.items():
        for r in rows:
            print(f"{conc:>4} {r['prompt_tokens']:>7} {r['ttft_ms_median']:>9.1f} "
                  f"{r['ttft_ms_min']:>9.1f} {r['ttft_ms_max']:>9.1f} {r['prefill_tok_s']:>9.0f}")
    if a.json_out:
        json.dump({"label": label, "results": {str(k): v for k, v in res.items()}},
                  open(a.json_out, "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
