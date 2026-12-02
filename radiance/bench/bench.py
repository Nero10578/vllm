#!/usr/bin/env python3
"""Decode/latency benchmark for the local vLLM OpenAI server.

Measures streaming inter-token latency and TTFT for a given model/LoRA,
prompt length, output length and concurrency. Reports per-request numbers
and aggregate throughput.

Usage:
  python bench.py --model Gemma-4-31B-it --prompt-len 512 --output-len 128 \
      --concurrency 1,4,8 --reps 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time

import httpx

BASE = "http://127.0.0.1:8000"

# Filler text is tokenized to roughly `prompt_len` tokens.  We calibrate at
# runtime by asking the server for /tokenize (Rust frontend accepts adapter
# names too on this fork).
FILLER = (
    "The old lighthouse keeper wrote in his journal every evening about the "
    "weather, the ships that passed, and the slow turning of the seasons. "
)


async def _build_prompt(client: httpx.AsyncClient, target_tokens: int) -> str:
    # Grow filler until the tokenizer says we are close enough.
    text = ""
    approx = 0
    while approx < target_tokens:
        text += FILLER
        # ~17 tokens per line of filler; refine later with the real tokenizer.
        approx += 24
    try:
        r = await client.post(f"{BASE}/tokenize", json={"prompt": text})
        r.raise_for_status()
        n = len(r.json().get("tokens", []))
        # scale to target
        while n > target_tokens + 32 and len(text) > 100:
            text = text[: int(len(text) * 0.92)]
            r = await client.post(f"{BASE}/tokenize", json={"prompt": text})
            n = len(r.json().get("tokens", []))
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] tokenize endpoint failed ({exc}); using approx length")
    return text


async def one_request(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    output_len: int,
    extra: dict,
) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    t0 = time.perf_counter()
    ttft = None
    token_times: list[float] = []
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
            now = time.perf_counter()
            choices = evt.get("choices") or []
            if choices:
                text = choices[0].get("text") or ""
                if text:
                    if ttft is None:
                        ttft = now - t0
                    token_times.append(now)
            if evt.get("usage"):
                usage = evt["usage"]
    t_end = time.perf_counter()
    # Inter-token intervals (exclude the first token which includes prefill).
    itls = [
        (b - a) * 1000.0 for a, b in zip(token_times, token_times[1:])
    ]
    n_out = (usage or {}).get("completion_tokens") or len(token_times)
    decode_time = (t_end - t0) - (ttft or 0.0)
    return {
        "ttft_ms": (ttft or 0.0) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
        "n_out": n_out,
        "itl_mean_ms": statistics.fmean(itls) if itls else float("nan"),
        "itl_p50_ms": statistics.median(itls) if itls else float("nan"),
        "itl_p90_ms": (statistics.quantiles(itls, n=10)[8] if len(itls) > 10 else float("nan")),
        "tps": n_out / decode_time if decode_time > 0 else float("nan"),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
    }


async def run(args):
    extra = {}
    if args.extra:
        extra = json.loads(args.extra)
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=64)) as client:
        prompt = await _build_prompt(client, args.prompt_len)
        # warmup (also loads the LoRA into GPU slots)
        for _ in range(args.warmup):
            await one_request(client, args.model, prompt, min(8, args.output_len), extra)

        results = {}
        for conc in [int(c) for c in args.concurrency.split(",")]:
            runs = []
            for _ in range(args.reps):
                rs = await asyncio.gather(
                    *[
                        one_request(client, args.model, prompt, args.output_len, extra)
                        for _ in range(conc)
                    ]
                )
                runs.extend(rs)
            tps = [r["tps"] for r in runs if r["tps"] == r["tps"]]
            itl = [r["itl_mean_ms"] for r in runs if r["itl_mean_ms"] == r["itl_mean_ms"]]
            ttft = [r["ttft_ms"] for r in runs]
            results[conc] = {
                "n": len(runs),
                "per_req_tps_mean": statistics.fmean(tps) if tps else float("nan"),
                "itl_mean_ms": statistics.fmean(itl) if itl else float("nan"),
                "ttft_mean_ms": statistics.fmean(ttft),
                "agg_tps": statistics.fmean(tps) * conc if tps else float("nan"),
                "prompt_tokens": runs[0]["prompt_tokens"],
            }
        return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Gemma-4-31B-it")
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--extra", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    results = asyncio.run(run(args))
    label = args.label or args.model
    print(f"\n=== {label} | prompt~{args.prompt_len} out={args.output_len} ===")
    print(f"{'conc':>4} {'req_tps':>8} {'agg_tps':>8} {'itl_ms':>8} {'ttft_ms':>8} {'ptok':>6}")
    for conc, r in results.items():
        print(
            f"{conc:>4} {r['per_req_tps_mean']:>8.2f} {r['agg_tps']:>8.2f} "
            f"{r['itl_mean_ms']:>8.2f} {r['ttft_mean_ms']:>8.1f} {str(r['prompt_tokens']):>6}"
        )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"label": label, "prompt_len": args.prompt_len,
                       "output_len": args.output_len, "results": results}, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
