#!/usr/bin/env python3
"""Prefill/decode benchmark against a running vLLM OpenAI server.

Reports, per (prompt length, concurrency) cell:
  ttft_ms  - median time to first token (== prefill + 1 decode step)
  prefill  - prompt_tokens / ttft  (input tok/s for one request)
  agg_pre  - prefill tok/s summed over the concurrent requests
  itl_ms   - median inter-token latency over the decode part (if max-tokens>1)
  gen_tps  - aggregate generation tok/s

Every request gets a unique nonce prefix so the prefix cache cannot serve it.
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


async def n_tokens(client: httpx.AsyncClient, text: str) -> int:
    r = await client.post(f"{BASE}/tokenize", json={"prompt": text})
    r.raise_for_status()
    return len(r.json().get("tokens", []))


async def build_prompt(client: httpx.AsyncClient, target: int) -> tuple[str, int]:
    text = FILLER * (target // 20 + 8)
    n = 0
    for _ in range(12):
        n = await n_tokens(client, text)
        if abs(n - target) <= max(4, int(target * 0.005)):
            break
        newlen = max(64, int(len(text) * target / n))
        if newlen >= len(text):
            text = (text + FILLER * (newlen // len(FILLER) + 2))[:newlen]
        else:
            text = text[:newlen]
    return text, n


def nonce() -> str:
    return " ".join(secrets.token_hex(2) for _ in range(10)) + " "


async def one(client, model: str, prompt: str, max_tokens: int, extra: dict) -> dict:
    payload = {
        "model": model,
        "prompt": nonce() + prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    t0 = time.perf_counter()
    stamps: list[float] = []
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
            if evt.get("choices"):
                ch = evt["choices"][0]
                if ch.get("text"):
                    stamps.append(time.perf_counter() - t0)
            if evt.get("usage"):
                usage = evt["usage"]
    total = time.perf_counter() - t0
    ttft = stamps[0] if stamps else total
    itls = [b - a for a, b in zip(stamps, stamps[1:])]
    return {
        "ttft": ttft,
        "total": total,
        "stamps": stamps,
        "itl": statistics.median(itls) if itls else float("nan"),
        "ptok": (usage or {}).get("prompt_tokens"),
        "ctok": (usage or {}).get("completion_tokens"),
    }


async def run(args):
    extra = json.loads(args.extra) if args.extra else {}
    out = []
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        for plen in [int(x) for x in args.prompt_lens.split(",")]:
            prompt, ntok = await build_prompt(client, plen)
            for conc in [int(c) for c in args.concurrency.split(",")]:
                for _ in range(args.warmups):
                    await asyncio.gather(*[
                        one(client, args.model, prompt, args.max_tokens, extra)
                        for _ in range(conc)
                    ])
                runs = []
                for _ in range(args.reps):
                    runs.extend(await asyncio.gather(*[
                        one(client, args.model, prompt, args.max_tokens, extra)
                        for _ in range(conc)
                    ]))
                ttfts = sorted(r["ttft"] for r in runs)
                wall = max(r["total"] for r in runs)
                real = runs[0]["ptok"] or ntok
                tot_ptok = sum(r["ptok"] or ntok for r in runs)
                gen = sum(len(r["stamps"]) for r in runs)
                out.append({
                    "prompt_tokens": real,
                    "concurrency": conc,
                    "ttft_ms_median": statistics.median(ttfts) * 1e3,
                    "ttft_ms_min": ttfts[0] * 1e3,
                    "ttft_ms_max": ttfts[-1] * 1e3,
                    "prefill_tok_s": real / statistics.median(ttfts),
                    "agg_prefill_tok_s": tot_ptok / max(statistics.median(ttfts), 1e-9),
                    "itl_ms": statistics.median([r["itl"] for r in runs]) * 1e3,
                    "gen_tok_s": gen / wall,
                })
                r = out[-1]
                print(
                    f"ptok={r['prompt_tokens']:>7} conc={conc} "
                    f"ttft={r['ttft_ms_median']:>9.1f}ms "
                    f"({r['ttft_ms_min']:.0f}-{r['ttft_ms_max']:.0f}) "
                    f"prefill={r['prefill_tok_s']:>7.0f} tok/s "
                    f"agg={r['agg_prefill_tok_s']:>7.0f} tok/s "
                    f"itl={r['itl_ms']:.1f}ms gen={r['gen_tok_s']:.1f} tok/s",
                    flush=True,
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MiMo-V2.6-Flash-MOPD")
    ap.add_argument("--prompt-lens", default="8192")
    ap.add_argument("--concurrency", default="1")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--extra", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    t0 = time.time()
    res = asyncio.run(run(a))
    print(f"### {a.label or ''} done in {time.time() - t0:.0f}s", flush=True)
    if a.json_out:
        json.dump({"label": a.label, "results": res}, open(a.json_out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
