"""Decode-only throughput (tokens/s), independent of prefill.

bench_serve.py reports `gen` as *stream chunks* per second, which is the same as
tokens/s only without speculative decoding: with dflash a chunk carries up to
num_speculative_tokens+1 tokens, so it under-reports by ~7x. This measures
`usage.completion_tokens` per request and divides by that request's decode window
(first streamed chunk -> last), with a warm prefix cache so decode starts
immediately and prefill never pollutes the window.

  python radiance/bench/bench_decode.py                     # ~2k ctx
  PROMPT_N=100000 CONCS=1,4 python radiance/bench/bench_decode.py   # ~100k ctx
  CONCS=1,8,16 OUT_TOK=128 python radiance/bench/bench_decode.py
"""
import asyncio, json, os, sys, time, statistics, httpx

BASE = os.environ.get("BASE", "http://127.0.0.1:8000")
PN = int(os.environ.get("PROMPT_N", "1500"))
WORDS = "the " * PN   # ~1 token per repeat

PT = []
async def one(client, i, ntok, out):
    body = {"model": "MiMo-V2.6-Flash-MOPD",
            "prompt": f"Request {i}. Summarize the list below.\n{WORDS}",
            "max_tokens": ntok, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter(); first = None; last = None; n = 0
    async with client.stream("POST", f"{BASE}/v1/completions", json=body) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d.strip() == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                n = j["usage"]["completion_tokens"]
                PT.append(j["usage"]["prompt_tokens"])
            ch = (j.get("choices") or [None])[0]
            if ch and ch.get("text"):
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
    out.append((t0, first, last, n))

async def run(conc, ntok):
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=64)) as c:
        out = []
        t0 = time.perf_counter()
        await asyncio.gather(*[one(c, i, ntok, out) for i in range(conc)])
        wall = time.perf_counter() - t0
    # per-request decode windows: max over requests (steady-state contention)
    decs = [o[2] - o[1] for o in out]
    d_start = min(o[1] for o in out); d_end = max(o[2] for o in out)
    toks = sum(o[3] for o in out)
    ttfts = [o[1] - o[0] for o in out]
    return conc, toks, max(decs), wall, statistics.mean(ttfts), max(ttfts)

async def main():
    print("conc  out_tok  decode_s   dec_tps  agg_tps   ttft_mean  ttft_max")
    import os
    PT.clear()
    for conc in [int(x) for x in os.environ.get('CONCS', '1,2,4,8,16').split(',')]:
        await run(conc, 8)          # warm the prefix cache so decode starts immediately
        c, toks, dec, wall, ttm, ttx = await run(conc, int(os.environ.get("OUT_TOK", "128")))
        print(f"{c:4d} {toks:8d} {dec:9.2f} {toks/dec:9.1f} {toks/wall:8.1f} "
              f"{ttm*1000:9.0f}ms {ttx*1000:8.0f}ms", flush=True)

asyncio.run(main())
print("prompt tokens seen:", max(PT) if PT else None)
