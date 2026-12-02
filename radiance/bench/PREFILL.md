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

### All-reduce: RCCL is at its ceiling, but a 2-round tree beats it for decode
RCCL ring: 13.1 GB/s, and no knob moves it: `NCCL_MIN_NCHANNELS` 1..32 -> 13.0-13.3
GB/s, `NCCL_PROTO` Simple 13.0 / LL128 13.1 / LL 1.0, `NCCL_ALGO` Ring 13.0 /
Tree 9.3. P2P is direct (`isAllDirectP2p 1`, `via P2P/IPC`), and a raw peer copy
reaches 26 GB/s one-way, so the ring is at ~76% of the link.

Because a 4-rank ring needs 6 sequential hops, the *decode*-sized reduction is
pure latency: [1,5376] = 10.5 KiB costs 45-56 us in every configuration above.
Recursive doubling (pair (r, r^1) then (r, r^2), each a shipped 2-rank one-shot
kernel) needs 2 hops and 2x the per-rank bytes, so it wins small and loses large:

| message | RCCL | 2-round tree | |
|---|---|---|---|
| [1,5376] 10.5 KiB | 56 us | 13 us | 4.2x |
| [16,5376] 168 KiB | 60 us | 34 us | 1.9x |
| [32,5376] 336 KiB | 70 us | 54 us | 1.3x |
| [64,5376] 672 KiB | 93 us | 106 us | 0.9x |
| [2048,5376] 21 MiB | 1684 us | 3013 us | 0.56x |

End-to-end (512-token prompt, 128 out, same session, A/B):

| concurrency | RCCL | 2-round tree | |
|---|---|---|---|
| 1 | 35.36 tok/s | 35.93 | +1.6% |
| 2 | 33.96 | 35.27 | +3.9% |
| 8 | 31.30 | 31.73 | +1.4% |
| 16 | 35.66 (571 agg) | 37.84 (605 agg) | +6.1% |

Prefill is untouched (the 256 KiB gate keeps prefill chunks on RCCL). The catch:
the reduction order is a tree, not RCCL's ring, so results differ by <=1 bf16 ulp
- deterministic, but greedy text diverged on 1 of 3 chat prompts (one word).
Hence `RADIANCE_USE_R4D_AR4` defaults to 0; see the knob in
`radiance/radiance-env.sh`.

### Attention backend: AITER unified is a trap on gfx1201 (biggest single win)

The shipped per-kind config sent the 50 sliding-window layers to `TRITON_ATTN`
and the 10 full-attention layers to `ROCM_AITER_UNIFIED_ATTN`. At short prompts
that choice is invisible (attention is ~3% of the work), which is why it looked
like a no-op. At long prompts the full-attention layers dominate, and AITER's
unified kernel (32 heads, head_dim 512, 4 KV heads) is far slower than Triton:

| metric | mixed (AITER full) | all TRITON_ATTN | |
|---|---|---|---|
| prefill 65.6k | 34043 ms (1926 tok/s) | **28533 (2298)** | +19.3% |
| prefill 100.0k | 67132 ms (1490) | **54116 (1849)** | +24.1% |
| prefill 595 / 2137 | 152.6 / 513.5 ms | 153.1 / 513.6 | unchanged |
| decode 512 ctx, conc 1 | 36.31 tok/s (ITL 27.76) | **50.53 (20.10)** | +39.2% |
| decode 512 ctx, conc 16 | 606 tok/s agg | 622 agg | +2.6% |
| decode 62k ctx, conc 1 | 30.06 (ITL 38.00) | **38.20 (29.91)** | +27.1% |
| decode 95k ctx, conc 1 | 28.20 (ITL 40.52) | **33.68 (33.92)** | +19.4% |
| LoRA decode 512, conc 1 | - | 41.16 tok/s (ITL 24.68) | - |

`--attention-config '{"backend": "ROCM_AITER_UNIFIED_ATTN"}'` for *all* layers is
not even valid for this model: it fails at startup with
"partial multimodal token full attention not supported". Triton handles both
kinds, so the serve script now runs `{"backend": "TRITON_ATTN"}`.

Output is not bit-identical to the old config (different attention kernel);
2 of 3 chat prompts differed in wording, both coherent.

### `--fully-sharded-loras`: measured slower, keep it off

With TP=4 and rank 128 (so 32 rank columns per rank) the fully sharded path adds
a reduction per adapted layer, which this PCIe box cannot absorb. A/B, same
protocol, mbt=4096, TRITON_ATTN, adapter LuneLight r128:

| metric | sharded off | `--fully-sharded-loras` | |
|---|---|---|---|
| LoRA decode 512 ctx, conc 1 | 41.22 tok/s (ITL 24.65 ms) | 35.50 (28.39) | -13.9% |
| LoRA decode 512 ctx, conc 16 | 491 tok/s agg (ITL 37.08) | 421 (38.42) | -14.3% |
| LoRA prefill 556 tok | 169.1 ms (3288 tok/s) | 184.7 (2988) | -9.1% |
| LoRA prefill 4134 tok | 1245.2 ms (3320) | 1302.3 (3177) | -4.3% |
| base decode (no adapter) | 50.55 tok/s | 43.64 | -13.7% |

Baseline repeated twice (41.22/41.19 tok/s, 491/490 tok/s agg) so the delta is
not drift. Shipped config keeps the flag off.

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
