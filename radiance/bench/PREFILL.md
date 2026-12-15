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

---

# MiMo-V2.6-Flash-MOPD prefill on 8x R9700 (gfx1201), TP=8

Second model on this box, and a very different shape: 48 layers, 47 of them MoE
(256 routed experts, top-8, moe_intermediate 2048 -> 256/rank), hidden 4096,
9 full-attention + 39 sliding-window (128) layers, head_dim 192 / v_head_dim 128.
Weights: routed experts are MXFP4 (`store_dtype: mxfp4`, 20.3 GiB/rank), everything
else block-FP8. Attention stays on `ROCM_AITER_UNIFIED_ATTN`; the MoE runs
`aiter.ops.triton.moe.moe_op_gemm_a16w4` twice per layer.

## Result

`bench_serve.py --concurrency 1`, unique nonce per request, `max_tokens=1`
(TTFT = prefill + 1 decode step):

| prompt | before (`mbt=2048`) | after (`mbt=1024`) | gain |
|---|---|---|---|
| 8.2k  | 3196 ms (2576 tok/s) | **2357 ms (3492 tok/s)** | TTFT -26% / +36% |
| 32.8k | 12926 ms (2538 tok/s) | **9348 ms (3509 tok/s)** | TTFT -28% / +38% |
| 100k  | ~39400 ms (2538 tok/s) | **31202 ms (3206 tok/s)** | TTFT -21% / +26% |

Decode (1k prompt, 32 greedy tokens): 42.1 tok/s / 13.6 ms ITL at conc 1,
84.7 tok/s aggregate at conc 8. Concurrency is throughput-neutral and additive,
as before: 4x32.8k = 3537 tok/s aggregate (was 2578), 2x100k = 3122 tok/s
aggregate. KV at `--kv-cache-memory 9663676415` is 1.64M tokens (~6.1 KB/token
per rank), so 16 concurrent 100k requests fit; a 17th queues.

## Where the time goes (rocprof-free: torch profiler, rank 0, 16k prompt)

| component | mbt=2048 | mbt=1024 |
|---|---|---|
| TP all-reduce (RCCL) | 0.212 ms/token (53%) | **0.209 ms/token (70%)** |
| MXFP4 MoE (2 GEMMs/layer) | 0.159 ms/token (40%) | **0.061 ms/token (20%)** |
| fp8 block GEMM + MoE combine + norms | 0.02 | 0.02 |
| attention (both kinds) | ~0.01 | ~0.01 |
| total | 0.40 ms/token | 0.30 ms/token |

So the whole win came from the MoE, and what is left is the all-reduce.

## 1. Chunk size is the MoE tile selector (the big one)

`--max-num-batched-tokens` does not just chunk; on this model it picks the MoE
tile. `aiter`'s routing derives `block_m` from tokens/expert = `mbt * topk / E`
(= mbt/32), and `block_m` is the dispatch key for the A16W4 config:

| mbt | tokens/expert | aiter block_m | prefill (16k) |
|---|---|---|---|
| 512  | 16 | 16 | 3137 tok/s |
| **1024** | **32** | **32** | **3492-3609 tok/s** |
| 1536 | 48 | 64 | 2669 |
| 2048 | 64 | 64 | 2667 |
| 4096 | 128 | 128 | 2081 |

`block_m=32` is ~1.35x faster per token than `block_m=64` here, which more than
pays for the extra steps. Rule of thumb: keep mbt so that mbt/32 lands exactly on
a power of two -- 1024.

## 2. The all-reduce is at the fabric ceiling, not at an RCCL setting

~104 RCCL calls per 1024-token chunk, 2.0 ms each for an 8.4 MB message
=> 7.1 GB/s on-wire, i.e. the same rate at every message size and every mbt.

Measured with `radiance/bench/bench_ar8.py` ([2048,4096] bf16, TP=8):

| knob | wire GB/s |
|---|---|
| default (`NCCL_MIN_NCHANNELS=112`) | 7.0 |
| `NCCL_MIN_NCHANNELS` 1/8/16, `GPU_MAX_HW_QUEUES=4` | 6.3-7.8 |
| `NCCL_ALGO` Ring / Tree / PAT | 6.9 / 5.4 / 6.8 |
| `NCCL_PROTO` Simple / LL128 / LL | 6.9 / 6.8 / 0.5 |
| `NCCL_P2P_LEVEL=SYS`, `NCCL_CROSS_NIC=1` | 6.9 |
| all_to_all_single (same bytes, ideal link usage) | 7.9 |
| all_gather | 8.1 |

Aggregate P2P fabric tops out at ~55-65 GB/s for 8 GPUs whatever the pattern
(a raw 2-rank copy is 16 GB/s per rank), so a different collective cannot reach
much further: a 2-level (2x4 socket-aware reduce-scatter / all-reduce /
all-gather, `bench_ar_hier.py`) gets 1.1-1.2x, and the ring already moves the
minimum 1.75x/rank. All-reduce traffic per 100k prefill is 1.1 TB, i.e. ~18 s of
the 31 s at a 60 GB/s fabric. Getting past it needs either comm/compute overlap
or an fp8 all-reduce kernel -- neither exists in this stack today.

## 3. Block-FP8 GEMM tables for this model's shapes

MiMo needs per-rank (TP=8) block-FP8 GEMMs for the fused qkv, o_proj and layer
0's dense MLP. Three of those shapes now carry R9700 tables (in
`radiance/configs/fp8/` and in the in-tree copy the loader reads), generated with
`radiance/bench/tune_fp8_gemm.py` and carrying prefill keys up to M=4096:

* `N=1856,K=4096` -- fused qkv of the 39 sliding-window layers
  (q 64*192/8 = 1536, k 8*192/8 = 192, v 8*128/8 = 128)
* `N=4096,K=4096` -- layer 0 `gate_up_proj`
* `N=4096,K=2048` -- layer 0 `down_proj`

Still on the in-code default tile, and worth a tune if the last ~1% matters:
`N=1696,K=4096` (fused qkv of the 9 full-attention layers: 1536 + 96 + 64) and
`N=4096,K=1024` (o_proj). The block-FP8 GEMMs total ~2% of a prefill step, so
this is housekeeping, not a headline win.

## 4. Things that did not work here

* **`--enable-dbo`** (2 ubatches, `dbo_schedule=all-reduce-overlap`): 11%
  *slower* at mbt=8192. Needs `VLLM_DBO_COMM_SMS < 64` to even start (the CU
  partitioning it relies on is only wired for DeepEP/DeepGEMM on CUDA), so the
  RCCL kernel just time-slices with compute instead of overlapping.
* **`--enable-expert-parallel`** (8 ranks x 32 experts, dp=1): accepted, MoE
  shapes go from N=512/K=4096 to N=4096/K=4096, and the MoE time per token does
  not move (0.155 vs 0.159 ms) while the extra combine costs 8% overall.
  Confirms the MoE was not tile-starved.
* **Large chunks** (mbt>=1536): the MoE goes to `block_m=64/128` and loses 25-40%.
* **`TRITON_ATTN_DIFFKV` for the 9 full-attention layers**
  (`--attention-config '{"backend": "ROCM_AITER_UNIFIED_ATTN",
  "backend_per_kind": {"full_attention": "TRITON_ATTN_DIFFKV"}}'`): 1.5x slower
  at 100k (47.4 s vs 31.2 s). AITER unified stays for both kinds.
* **A16W4 tile knobs** at `block_m=32`: block_n 64/128/256/512, block_k 128/256,
  warps 4/8, stages 1/2, group_m 1/4/8/16, waves_per_eu 1-8 -- all within +-2%
  of aiter's heuristic. `waves_per_eu=4` is worth +10% prefill / +6% decode at
  `block_m=64` only, which is why `radiance/configs/moe-a16w4/gfx1201.json`
  keys it per `bm*` and leaves bm32 alone. Any (block_n, block_k, num_stages)
  combination that needs more than 64 KB of LDS kills the engine at launch
  (`OutOfResources`), so keep num_stages=1 with block_k=256.

## Tooling added for this model

* `radiance_moe_a16w4.py` (+ `radiance_kernels.install_all`) -- hooks
  `get_kernel_config_triton`; `RADIANCE_MOE_CFG_FILE` re-reads its JSON on mtime
  change so a live server can be re-tiled without a restart,
  `RADIANCE_MOE_CFG="bn,bk,warps,stages"` is the one-liner form, and
  `RADIANCE_MOE_DEBUG=1` logs the served (block_m, N, K, rows) and final tile.
  `mimo.sh` points it at `radiance/configs/moe-a16w4/gfx1201.json`.
* `bench_serve.py` -- TTFT/prefill/ITL/aggregate per (prompt length, concurrency),
  nonce-prefixed prompts, `--max-tokens` for decode.
* `bench_ar8.py`, `bench_ar_hier.py` -- RCCL all-reduce at TP8 and the 2-level
  (per-PCIe-root) variant, with a correctness check.
* `tune_moe_a16w4.py`, `sweep_moe_cfg.sh` -- standalone and live tile sweeps.
* `analyze_trace.py` -- summarizes a torch-profiler trace file: GPU time by
  category, top kernels with call counts, top CPU ops. Run the server with the
  profiler enabled (`--profiler-config` below), hit `/start_profile`, run one
  request, `/stop_profile`, then analyze `dp0_pp0_tp0_*` for rank 0. The
  profiler config is
  `--profiler-config '{"profiler":"torch","torch_profiler_dir":"...","torch_profiler_use_gzip":false,"torch_profiler_with_stack":false}'`
  (stack tracing off: 20 GB of traces otherwise).

## Round 2: untying the MoE tile from the chunk size

The `mbt=1024` result in the table above was an accident of the coupling described
in section 1 -- the only value that lands on `block_m=32`. `RADIANCE_MOE_BLOCK_M`
now caps the routing tile independently, so the chunk size can be pushed for the
scheduler/attention and the MoE keeps the tile:

| mbt | MoE `block_m` | 8.2k | 32.8k | 100k | KV tokens |
|---|---|---|---|---|---|
| 1024 | 32 (heuristic) | 3492 | 3509 | 3206 | 1,642,606 |
| 2048 | 32 (capped) | 3610 | 3528 | 3261 | 1,611,784 |
| **4096** | **32 (capped)** | **3791** | **3690** | **3360** | **1,553,485** |
| 8192 | 32 (capped) | 3801 | 3725 | 3343 | 1,448,686 |
| 4096 | 128 (uncapped) | -- | -- | -- | 2081 @16k |

i.e. +8.6% / +5.2% / +4.8% over the shipped `mbt=1024` config, for 90k fewer KV
tokens. Verified bit-identical MoE output capped-vs-uncapped (the tile changes
only the block layout, never the arithmetic). `mbt=8192` is a wash with 4096 and
loses 100k KV, so 4096 ships; every expert then owns exactly 128 tokens = four
`block_m=32` blocks per chunk, and the per-token MoE cost is flat in `mbt`
(0.888 us/token at 2048, 0.869 at 4096, 0.878 at 8192).

## Round 2: A8W4 (fp8 activations) -- why the GPU's 2x fp8 does not help the MoE

MiMo-V2.6 is trained with fp8 activations, so `moe_gemm_a8w4` (mxfp4 weights x
mxfp8 activations) is the "native" precision and was expected to be faster (half
the activation bytes). It is not, and the reason is *not* that gfx1201 lacks fp8
throughput:

| dense GEMM, 8192^3, best tile | TFLOPS | % of spec peak |
|---|---|---|
| bf16, `tile 128x128x64, w8, s2` | 110.8 | 58% of 191.4 |
| fp8, `tile 128x128x128, w4, s2` | **227.3** | **59% of 382.7** |
| fp8 / bf16 | **2.05x** | |

So the 2x is real and Triton can express it (it emits `v_wmma_f32_16x16x16_fp8_fp8`
on this arch) -- but only with `BLOCK_K=128`; at `BLOCK_K=64` fp8 is *slower* than
bf16. Watch out for `torch._scaled_mm` as a reference: on gfx1201 it measures
138.6 TFLOPS (1.07x bf16) because there is no vendor fp8 kernel for this arch --
hipBLASLt ships no gfx1201 libraries at all and rocBLAS-Tensile has no fp8 type
for gfx1201, so only Triton (and aiter's Triton kernels) can reach fp8 rate.

In the MoE, two structural things eat that 2x:

1. **No fp8 x fp4 MMA exists.** The kernel has to upcast the 4-bit *weights* --
   the dominant operand -- before any fp8 MMA. The activation operand is the
   small one.
2. **`block_m=32` is weight-streaming bound.** Each expert block streams that
   expert's 1 MB of mxfp4 weights for 32 tokens: ~100 FLOP/byte against a
   ~200 FLOP/byte bf16 balance point. Halving the activation operand removes
   0.13 MB of ~1.3 MB per block, i.e. ~10% of the traffic.

Per-GEMM sweep, 36 tiles per GEMM, `(block_n, block_k, warps, stages)` from
{128,256,512}x{64,128,256}x{4,8}x{2,3}:

| | g1 (N=512 K=4096) | g2 (N=4096 K=256) | sum | end-to-end 32.8k |
|---|---|---|---|---|
| A16W4 best | 0.737 ms `128,128,4,2` | 0.555 ms `128,64,4,3` | **1.292 ms** | **3690 tok/s** |
| A8W4 best | 1.087 ms `256,64,4,2` | 0.709 ms `256,64,4,2` | 1.796 ms | 2282 tok/s |
| A16W4 @ block_m=128 | 2.102 | 1.691 | 3.793 | -- |
| A8W4 @ block_m=128 | 4.783 | 3.039 | 7.823 | -- |

`block_k=128` never wins for the fp8 MoE even where it fits in LDS, and the
achieved read bandwidth says why: 364 GB/s for A16W4 vs 276 GB/s for A8W4.
A16W4 also wins on precision (bf16 activations quantize away nothing, and
training used per-128-block fp8, not mxfp8's per-32 ue8m0), so A16W4 stays and
the A8W4 path is opt-in only (`RADIANCE_MXFP4_A8W4_SILU=1`) with the measured
tiles in `radiance/configs/moe-a8w4/gfx1201.json`.

One trap found on the way: doing gemm1 with `apply_swiglu=True` and then
`dynamic_mxfp8_quant` is *not* equivalent to the shipped helper -- the kernel's
swiglu takes the gate/up pair from interleaved columns
(`tl.split(reshape(N/2, 2))`, `_swiglu` in `activations.py`), so reading gemm1's
output as `[gate | up]` halves yields incoherent text. Only the
`fused_clamp_act_mul` path (`[::2]`/`[1::2]` de-interleave) is correct.

## Round 2: attention at long context (tuned, no gain)

A 268k-token prefill (the most context the KV cache allows in one request),
rank-0 torch profile, GPU busy 100.2 s of 100.5 s wall:

| component | time | share |
|---|---|---|
| TP all-reduce | 56.7 s | 56.6% |
| attention (9 full-attn layers) | 29.8 s | 29.9% |
| MXFP4 MoE | 9.6 s | 9.6% |
| block-FP8 dense GEMMs | 2.6 s | 2.6% |
| norms + quant | 1.1 s | 1.1% |
| KV cache write | 0.06 s | 0.1% |

So attention grows from ~3% of a 32k prefill to 30% at 268k, and it is entirely
the 9 full-attention layers: the 39 sliding-window(128) layers cost 0.17 s in
total (they do honour the window). The full layers run
`..._HEAD_SIZE_192_HEAD_SIZE_PADDED_256_..._BLOCK_M_64_BLOCK_Q_8_TILE_SIZE_16`
at ~56 TFLOPS, i.e. a third of the QK work is padding 192 up to 256.

Tile sweep, live on the running server at 128k (`sweep_attn_prefill.sh`, no
restarts needed -- the config file is re-read on mtime):

| BLOCK_M | num_warps | TILE_SIZE | waves | 128k prefill |
|---|---|---|---|---|
| **64** | **4** | **16** | **1** | **3223 tok/s** (aiter default) |
| 64 | 4 | 32 | 1 | 3238 |
| 64 | 4 | 16 | 2 | 3229 |
| 64 | 8 | 16 | 1 | 2889 |
| 32 | 4 | 16 | 1 | 2749 |
| 128 | 4 | 16 | 1 | 2529 |

The default is already at the optimum (the head-512 finding -- 8 query rows per
warp -- does not transfer: at head 192, 16 rows/warp is faster). Nothing is left
here short of restructuring the kernel (a 192-native head path) or halving the KV
bytes with an fp8 cache, so `_PREFILL_2D_BY_HEAD` gained no 192 entry; the sweep
knobs (`RADIANCE_ATTN_PREFILL_CFG`, `RADIANCE_ATTN_PREFILL_FILE`) are kept.

---

# MiMo-V2.6 decode: dflash speculative decoding (TP=8, gfx1201)

The checkpoint ships a dflash draft next to the target weights
(`$MODEL/dflash`, `DFlashDraftModel`, 5 layers, hidden 4096, block size 8,
`target_layer_ids [0,11,23,35,47]`, 2.9 GB bf16), so no extra download:

```
--speculative-config '{"method": "dflash", "model": "$MODEL/dflash", "num_speculative_tokens": 7}'
```

Decode-only throughput (`radiance/bench/bench_decode.py`, `usage.completion_tokens`
per request / that request's decode window, warm prefix cache, greedy):

| context | conc | without spec | with dflash n7 | speedup |
|---|---|---|---|---|
| 2k | 1 | 74 | **356** | 4.8x |
| 2k | 2 | 114 | **606** | 5.3x |
| 2k | 4 | 264 | **977** | 3.7x |
| 2k | 8 | 456 | **1442** | 3.2x |
| 2k | 16 | 799 | **1836** | 2.3x |
| 100k | 1 | 67 | **297** | 4.5x |
| 100k | 4 | 196 | **665** | 3.4x |

tok/s. Run-to-run spread at a fixed config is +-8% (clock state), the ordering is
stable. Single stream: 2.8 ms/token (was 13.6). Draft acceptance ~90% per draft
token (`vllm:spec_decode_num_accepted_tokens_total`), which is why 7 drafts pay:
a step costs ~1.65x a plain decode step and returns ~7.5 tokens.

Prefill is untouched by the extra hidden-state capture: 32.8k 3657 vs 3690 tok/s,
100k 3341 vs 3360 (-0.6%, inside noise).

## Costs and caveats

* **KV cache.** The draft plus its graphs come out of the same per-card budget,
  so `--kv-cache-memory 9663676415` (the pre-dflash value) OOMs at startup. 8 GB
  fits and gives 1,278,235 tokens = 2.44x a 524k request (was 1.55M = 2.96x).
* **Greedy output can drift at near-ties.** Speculative verification is exact, so
  the text matches the target's own greedy output *when the target's logits
  match* -- but the verify pass runs 8 tokens per sequence instead of 1, and the
  reduction order in the MoE/all-reduce kernels differs, which flips argmaxes
  whose top-2 gap is ~0.1 nats. Measured on three prompts: two byte-identical,
  one diverged at a token with a 0.125-nat gap (`rich` vs `iconic`); re-running
  the same config twice is byte-identical, so this is fp associativity, not a
  verification bug. If bitwise-stable greedy output matters, leave the draft off.
* **`bench_serve.py` cannot measure this.** Its `gen` column counts *stream
  chunks* per second, which equals tokens/s only at 1 token per chunk; with 7
  drafts a chunk carries up to 8 tokens and it under-reports ~7x. `bench_decode.py`
  uses `usage.completion_tokens` instead.
* num_speculative_tokens=7 was kept as the shipped value (8 and 9 measured within
  +4% of it single-stream and identical at conc 16).

---

# MiMo-V2.6 images: frontend + encoder-budget traps

Three separate things break image requests on this model; all three are
configuration, not the model:

1. **The Rust frontend had no multimodal processor spec for `model_type: mimo_v2`.**
   It logged `multimodal model spec is not registered; disabling image/video
   support` and rejected image parts with `unsupported multimodal content:
   image_url`. Fixed by adding `rust/src/chat/src/multimodal/models/mimo_v2.rs`
   (same path as the model's own `mimo_v2_omni.py` processor): ImageNet
   normalization on the 0..255 scale, bilinear resize, patch 16 / merge 2 /
   temporal 2, pixel budget from `processor_config.image_{min,max}_pixels`, and
   `pixel_values` (`[patches, 1536]`) + `image_grid_thw` + `patches_per_image`
   wire fields. `VLLM_USE_RUST_FRONTEND=0` (Python frontend) works too and was
   used to cross-check the answers, but the Rust frontend is the fast path.

2. **KV offload inflates the encoder budget 14x.** `kv_role: kv_both` makes the
   engine a KV consumer, and `vllm/config/vllm.py:3114` then force-enables
   `enable_mm_embeds`. A bare `"video": 0` in `--limit-mm-per-prompt` carries
   `allow_embeds: true` by default, so video becomes an *embedding-only
   modality* and `compute_mm_encoder_budget` sizes the encoder cache from video's
   max tokens (114688) instead of the image's 8192. Startup then profiles 14
   max-size image items through the vision tower (~1.09 GiB) and OOMs even with
   an 8 GB KV cache. Fix: `{"video": {"count": 0, "allow_embeds": false},
   "audio": {"count": 0, "allow_embeds": false}}`. `--encoder-cache-size` alone
   does not help: the budget is `max(requested, max_tokens_per_mm_item)`.

3. **Flat single-colour inputs read oddly** (a 256x256 pure red PNG was called
   "black"). Not a pipeline bug: the vision tower output matches the
   checkpoint's own HF `MiMoVisionTransformer` (absmean 0.2138 in bf16 vs 0.2175
   fp32) and real images are described accurately (the MiMo architecture diagram,
   a chart's title, "a white square is centered on a solid red background").
