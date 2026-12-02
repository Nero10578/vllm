# Prefill (input-side) investigation — 4x R9700 (gfx1201), TP=4

Model: `gemma-4-31B-it-FP8-block` (dense, 60 layers = 50 sliding + 10 full,
hidden 5376, inter 21504, 32 heads, bf16 KV cache, block-FP8 128x128 weights).
All numbers are cold-cache (unique nonce per request) with `max_tokens=1`, so
TTFT ≈ prefill + one decode step.

## Baseline

```
./bench/bench_prefill.py --model Gemma-4-31B-it --prompt-lens 512,2048,8192
```

| prompt tokens | TTFT before | TTFT after GEMM-config fix | prefill |
|---|---|---|---|
| 598   | 165.0 ms | **153.8 ms** | 3.62 -> 3.89 k tok/s (+7.4%) |
| 2131  | 636.4 ms | **599.3 ms** | 3.35 -> 3.56 k tok/s (+6.2%) |
| 8233  | 2448.4 ms | **2301.1 ms** | 3.36 -> 3.58 k tok/s (+6.4%) |

(The "after" column is the fix described under "Prefill GEMM configs" below.
Decode is unchanged: 35.39 tok/s / 28.93 ms ITL at 1 request, 574 tok/s
aggregate at 16.)

Throughput is flat with length → prefill is a steady-state per-token cost, not
a latency/setup artifact. `--max-num-batched-tokens` 2048 vs 4096 changes
nothing (3.35 vs 3.32 k tok/s), and the attention backend
(`TRITON_ATTN` sliding + `ROCM_AITER_UNIFIED_ATTN` full vs all-AITER) changes
nothing either — so chunking and attention are *not* where prefill time goes.

## Long prompts (the workload that matters: ~100K input)

TTFT / prefill throughput vs `--max-num-batched-tokens` (single request, cold
cache, model = base, kv-cache-memory 17.2 GB, max-model-len 262144):

| prompt | mbt=4096 | mbt=8192 | mbt=16384 | mbt=32768 |
|---|---|---|---|---|
| 16.4k | 4993 ms (3290) | 5013 (3276) | 5024 (3269) | - |
| 32.8k | 12322 (2663) | 12320 (2663) | 12296 (2668) | - |
| 65.6k | 34378 (1907) | 34043 (1926) | 33934 (1933) | - |
| 100.0k | 68050 (1470) | 67132 (1490) | 67106 (1491) | - |

So for long prompts the chunk size is worth ~1.4% (4096 -> 16384) and nothing
beyond that: at these sizes each chunk is already large enough to amortise the
per-chunk cost, and the run is attention/GEMM bound. mbt=32768 does not fit:
the profile run leaves less KV room than max-model-len needs
("17.71 GiB KV cache needed, larger than the available 16.02 GiB").

The 2-4k regime is where chunk size actually matters (a split prefill pays a
flat ~105 ms for the tail chunk, see the boundary sweep), but that regime is
not this workload - so 8192 is the shipped default (matches 16384 within noise,
leaves activation room).

Decode at long context, conc 1: 37.9 ms/step at 62k, 40.5 ms/step at 95k
(28 tok/s). Concurrency: 4 x 62k requests OOM the card - with 17.2 GB of KV
cache at ~90 KB/token per request, only ~1.9 concurrent 100k requests fit.

## Where the time goes (per 2048-token chunk, 636 ms)

| component | time | share | evidence |
|---|---|---|---|
| TP all-reduce (120 calls) | ~200 ms | 31% | `bench_ar.py`: [2048,5376] bf16 = 21 MiB → 1.67 ms @ 13.1 GB/s; 2 RowParallelLinear/layer x 60 layers |
| FP8 block GEMM | ~190 ms | 30% | `tune_fp8_prefill.py` at M=2048, summed over the 7 per-rank shapes x 60 layers |
| elementwise / RMSNorm / activation quant | ~50 ms | 8% | per-layer byte counts at ~640 GB/s |
| attention (50 sliding + 10 full) | < 20 ms | 3% | at *short* prompts only - see below |
| unattributed (launch gaps, cold clocks, dispatch) | ~165 ms | 26% | residual |

### All-reduce: RCCL is at its ceiling and a custom collective does not help

RCCL ring: 13.1 GB/s, and no knob moves it: `NCCL_MIN_NCHANNELS` 1..32 -> 13.0-13.3
GB/s, `NCCL_PROTO` Simple 13.0 / LL128 13.1 / LL 1.0, `NCCL_ALGO` Ring 13.0 /
Tree 9.3. P2P is direct (`isAllDirectP2p 1`, `via P2P/IPC`) and a raw peer copy
reaches 26 GB/s one-way, so the ring is at ~76% of the link.

A 4-rank recursive-doubling all-reduce was implemented (two rounds of the
shipped 2-rank one-shot kernel) and then removed again: it is 4.2x faster as an
isolated collective for [1,5376] (13 vs 56 us) but that never reaches the served
path. Instrumentation proved the served reduction is always a padded bucket
message - [16,5376] = 172 KiB at 512 ctx, [32,5376] = 344 KiB at long context -
never the 10.5 KiB case, and at those sizes the tree's 2x bytes cancel its saved
hops. A/B with the path provably active: LoRA decode 41.19 -> 41.25 tok/s
(conc 1), 491 -> 491 agg (conc 16), base 50.48 -> 50.56, 62k ctx 38.20 -> 38.20,
95k 33.68 -> 34.86, 2x62k agg 69.11 -> 69.22, 4x32k agg 157.07 -> 153.50 - all
inside noise. The standalone bench pays host launch overhead per call that a
graph-captured step does not, which is why it overstated RCCL's cost.

### Earlier dead ends that may not have been dead ends
`MAX_BATCHED_TOKENS` and `ATTN_CONFIG` were passed to `./watcher.sh --daemon` in
the belief that tmux forwards the caller's environment. It does not: tmux only
forwards its `update-environment` list, and the detached supervisor is itself a
new session. Those two experiments (chunk size 2048 vs 4096, all-AITER vs mixed
attention) therefore ran with unchanged settings and need re-measuring.
`watcher.sh` now forwards `RADIANCE_*`/`VLLM_*`/`NCCL_*`/`HIP_*`/... through both
sessions, and `gemma-4-31b.sh` reads `MAX_BATCHED_TOKENS` / `ATTN_CONFIG`.

### All-reduce is at the RCCL ceiling (prefill-sized messages)
13.1 GB/s, and no knob moves it: `NCCL_MIN_NCHANNELS` 1/2/4/8/16/32 → 13.0-13.3
GB/s; `NCCL_PROTO` Simple 13.0, LL128 13.1, LL 1.0; `NCCL_ALGO` Ring 13.0,
Tree 9.3. P2P is direct (`isAllDirectP2p 1`, `via P2P/IPC`, ring nChannels=1),
so this is the PCIe 4.0 link doing all-reduce at ~62% of raw x16 bandwidth.

### Prefill GEMM configs: the first ~6% was a config-selection bug
`get_w8a8_block_fp8_configs()` returns the tuned table and the caller picks
`min(keys, key=|x-M|)`. The tables only carried decode keys (16, 24, 32, 48,
64), so **every prefill GEMM ran with the M=64 decode tile** (e.g.
`BLOCK_SIZE_N=64` for `10752x5376`, `BLOCK_SIZE_M=32` for `5376x5376`).
Adding M=128..2048 entries is worth 1.25-1.40x on the two worst shapes and
6.2-6.4% end to end, and the outputs are bit-identical to the old configs
(0 differing elements over 52M values), so greedy output cannot shift.

### Trap: BLOCK_SIZE_K must stay <= the quantization group (128)
The block-scaled Triton kernel loads one scale per `BLOCK_SIZE_K` chunk with
`offs_ks = k * BLOCK_SIZE_K // group_k`, so any tile with `BLOCK_SIZE_K > 128`
silently reuses the first 128-block's scale for the rest of the tile. Timings
look great (1.5-1.9x) while the result is garbage: measured max|diff| 1.6-2.2e2
against the BK=128 result on identical inputs. Both tuners now exclude BK>128.
Every entry in the committed tables is BK<=128 and verified bit-identical.

### FP8 GEMM is already near matrix-core peak
`N=10752,K=5376,M=2048` runs at **167 TFLOPS** per GPU; 64 CU @ 2.35 GHz gives
~154 TFLOPS nominal FP8. So the default config is not leaving much on the
table at prefill-sized M; re-tuning buys 1.02-1.27x per shape (see below), i.e.
~6-9% of GEMM time = **2-3% of prefill**.

Tuned candidates at M=2048 (default → best, µs):

| shape | default | best | gain | config |
|---|---|---|---|---|
| 5376x5376 (down) | 808 | 758 | 1.07x | 64/256/128, GSM 8, warps 8, stages 2 |
| 2048x5376 (q) | 333 | 305 | 1.09x | 64/256/128, GSM 8, w8, s2 |
| 5376x2048 (o) | 307 | 300 | 1.02x | 64/256/128, GSM 8, w8, s2 |
| 4096x5376 (full q) | 635 | 595 | 1.07x | 64/256/128, GSM 8, w8, s2 |
| 5376x4096 (full o) | 790 | 623 | 1.27x | 64/128/128, GSM 8, w8, s2 |
| 1024x5376 (sliding k) | 183 | 149 | 1.23x | 64/128/128, GSM 1, w8, s2 |
| 512x5376 (full k) | 102 | 85 | 1.21x | 64/128/128, GSM 1, w8, s2 |

The repo's tuned tables only cover M ∈ {16,24,32,48,64}, so every prefill size
currently falls back to the in-code default (64/128/128, GSM 32, warps 4,
stages 2). `tune_fp8_prefill.py` generates the missing `M>=128` entries.

## ISA notes (rdna_v4_0.pdf vs what the kernels actually emit)

Checked the Triton cache (`TRITON_CACHE_DIR`) with the ISA reference:

* `v_wmma_f32_16x16x16_fp8_fp8` is emitted by `_w8a8_triton_block_scaled_mm` —
  the FP8 matrix cores are used, not a bf16/FMA fallback. Nothing to win here.
* `v_dual_*` (VOPD dual issue) appears in the RMSNorm/elementwise kernels.
* RDNA4 WMMA table is 16x16x16 only (F16/BF16/IU8/IU4/FP8/BF8); there is no
  16x16x32 FP8 form and no `v_mfma` (CDNA only) — nothing being missed.
* RDNA4 *does* have `v_dot4_f32_fp8_fp8` (4-way fp8 vector dot) and
  `v_dot2_f32_f16/bf16`. These only pay off for compute-bound small-M GEMMs;
  decode is HBM-bandwidth-bound here, so they do not help.
* Not present on RDNA4 (so no missed opportunity): `global_load_lds` (async
  copy to LDS) and `v_cvt_scalef32_pk_fp8_f32` (scale-fused fp8 convert) —
  both gfx950-only. Activation quant therefore has to scale in fp32 and then
  convert, which is what it does.

Conclusion: no instruction-level gap. The remaining prefill cost is
*structural* — a serialized TP all-reduce per layer over PCIe.

## Ranked opportunities

0. **Done**: prefill GEMM config table extended to M=128..2048 for
   `10752x5376`, `5376x5376`, `4096x5376`, `5376x2048` (+6.2-6.4% prefill,
   decode untouched).
1. **Overlap the all-reduce with compute** (31% of prefill, ~20% of decode
   step). Needs either a 4-rank one-shot all-reduce (`RadianceAllreduce` only
   implements 2 ranks) or DBO, which is currently rejected for LoRA. Expected:
   prefill +20-30%, decode +10-15%.
2. **Shapes still without a config file** (`2048x5376` sliding q, `1024x5376`
   sliding kv, `512x5376` full kv, `65536x5376` lm_head): measured at BK<=128
   the `1024x5376` decode tile alone is worth 61.5 -> 40.4 us at M=1 (~1 ms per
   decode step over 50 layers) and 81 -> 49 us at M=64. Tune with
   `tune_fp8_gemm.py` (per-M) and add files that carry *both* decode and
   prefill keys, then re-verify bit-identity.
3. **Remaining GEMM shapes without a config file** (`2048x5376` q, `1024x5376`
   k, `512x5376` full-k) still use the in-code default: worth another ~0.5% of
   prefill, but a new file would also change decode (M<=64) unless decode keys
   are tuned too.
3. **Explain the residual ~165 ms**: the most likely remaining causes are
   kernel-launch/dispatch gaps (~720 launches per chunk) and cold clock ramps;
   a `rocprofv3` attach would settle it, but `perf_event_paranoid=4` blocks it
   without root.

## Gotchas found while measuring

* Prefix caching is on by default: identical repeated prompts hit the cache
  (69-84% hit rate) and TTFT then reflects only the last-token forward pass.
  Always use a unique nonce per request (as `bench_prefill.py` does).
* Do not run GEMM/all-reduce microbenchmarks while the server is up: 30 GB of
  32 GB is already resident, and one sweep took the whole server down.

## Session log: what was tried after the attention switch (and what it means)

1. **split-KV softmax segments (gfx1201 gate, 64 default)** — swept 32 and 128:
   | segments | decode 62k | decode 100k |
   |---|---|---|
   | 32 | 40.80 tok/s (28.00 ms) | 37.78 (30.24) |
   | 64 (shipped) | 42.72 (26.74) | 40.76 (28.03) |
   | 128 | 42.42 (26.93) | 40.42 (28.26) |
   64 stays. (Short-context decode is unaffected by this knob.)

2. **Chunk size at 100k, current build**: mbt=8192 vs 16384 at 65.5k prompt:
   28645 vs 28704 ms (2289 vs 2285 tok/s); 100k with 16384: 54266 ms (1844).
   i.e. still ~1%, so mbt is a latency-vs-concurrency knob, not a throughput one.

3. **FP8 block-GEMM configs: only extend ABOVE the largest existing key.**
   The model only uses six GEMM shapes (they are fused):
   `4096x5376` sliding QKV, `5120x5376` full-attn QKV, `10752x5376` gate_up,
   `5376x5376` down, `5376x2048` sliding o, `5376x4096` full o.
   Tuning *decode-range* keys (M=1..8 for 4096/10752/5376, M=16..64 for 5376x2048)
   made the standalone kernel 1.05-1.58x faster but **regressed single-request
   decode by 20% (46.6 -> 37.2 tok/s)** in the server, and `5120x5376` prefill
   keys (M>=128) bought only +0.4-0.7%. Reverted. Rule: the shipped table plus
   the nearest-key fallback is already the right choice; microbench results for
   these bandwidth-bound tiles do not transfer to the served step.

4. **LoRA cost is context-independent**: decode overhead vs base is a flat
   4.5-4.9 ms/step at 512 ctx, 62k and 100k (24.6 vs 20.1 ms; 31.6 vs 26.7;
   32.9 vs 27.1), i.e. ~420 Punica shrink/expand launches per step, not KV work.
   LoRA prefill at 100k is 56.6 s vs 54.3 s base (+4%).

5. **Elementwise fusion (RMSNorm + per-token-group FP8 quant)**: the fused kernel
   in `vllm/models/qwen3_5/nvidia/ops/fused_norm_quant.py` has static-fp8,
   dynamic-per-*token* and NVFP4 epilogues; this model quantizes per 128-element
   *group*, so it needs a new epilogue. Ceiling: one saved pass over
   [tokens, hidden] per norm point ~= 0.3% of a prefill chunk, so not worth it.

6. **KV/concurrency at 100k, bf16 KV only** (fp8 KV excluded by policy): ~124 KB
   of KV per token, so `--kv-cache-memory 17e9` (the production max, image
   requests need the rest) holds ~137k tokens = 1 concurrent 100k request plus
   ~37k. Two concurrent 100k requests are not possible on 32 GB cards with bf16.
