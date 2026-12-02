# Radiance on baremetal (uv)

> **Full from-zero runbook:** see [`BAREMETAL_SETUP.md`](BAREMETAL_SETUP.md) - prerequisites, clone,
> bootstrap, serve, and the issues hit along the way.

This directory turns the fork into the **vllm-radiance** distribution without Docker, so vLLM can
be built and installed on a bare-metal ROCm host with `uv` managing the Python environment.

## Current base

- vLLM **main** (`8c17e4692a`, 1130 commits past the v0.34.0 release), re-based from the
  vllm-radiance `1.2.0-rc1` line.
- Radiance overlays, runtime modules, tuned configs and patch archives synced from
  **vllm-radiance `main`** (`dcecd8e`, `1.2.0-rc1.vllm0.34.0`).
- Six overlays are re-anchored for main (`patch_skinny_gemm`, `patch_gdn_aiter_prefill`,
  `patch_mtp_loopbreak`, `patch_quark_mxfp4`, `patch_quark_bf16_mtp`, `patch_dynwidth`); the
  inlined result re-runs the full set as NOOP.
- Fork-only work retained: the gfx12 WMMA fused-MoE W4A16 kernel, the RDNA4 scalar-kernel
  improvements, PCIe custom all-reduce, the RDNA hybrid stale-qzeros fix, the Gemma4 vision
  `mm_prefix` gate, the AutoGPTQ negative-dynamic-override fix, and the fork's attention tune.

The fork source already carries the radiance vLLM changes (the `patch_*.py` overlays applied
in-tree). This directory supplies the rest of what the vllm-radiance image supplies at build time:

| Asset | Location | Installed by |
|---|---|---|
| Runtime modules (`radiance_kernels`, `radiance_gdn`, ...) | repo root, `radiance_*.py` | wheel (`py_modules` in `setup.py`) |
| `pth`-based amdsmi startup hook | `radiance_amdsmi.pth`, `radiance_amdsmi.py` | `bootstrap.sh` |
| General-plugin entry point (`radiance = radiance_kernels:install_all`) | `patches/install_radiance_hooks.py` | `bootstrap.sh` |
| Tuned FP8 / MoE / MXFP4 configs | `radiance/configs/{fp8,moe,mxfp4}` | `bootstrap.sh` |
| Rust frontend binary (`vllm/vllm-rs`) | `rust/` (gitignored artifact) | `bootstrap.sh` (`RADIANCE_SKIP_RUST=1` to skip) |
| Tuned Punica LoRA shrink/expand configs | `vllm/lora/ops/triton_ops/configs/` | shipped in the package (`package_data`); `radiance/install_tuned_configs.sh` only to rename them for a device whose name differs |
| `libr4d` gfx1201 kernel library (`r4d.so`) | pinned source + `patches/r4d_radiance_extras.patch` | `bootstrap.sh` |
| MXFP4/W4A8 HIP extension (`radiance_mxfp4_fp8.so`) | `radiance_mxfp4_fp8.hip` | `bootstrap.sh` |
| Out-of-tree patches (torch / transformers / aiter) | `radiance/patches/` | `bootstrap.sh` |
| Qualified runtime env defaults | `radiance/radiance-env.sh` | sourced by the operator |

## Quick start

The default stack mode mirrors the proven **ROCm 10.1 + AMD whl-next** flow for gfx1201
(`torch 2.14.0+rocm10.1.0`), which matches vLLM 0.34's `torch == 2.14.0` pin:

```bash
# Host: ROCm 10.1 + amdrocm-core-dev10.1, hipcc on PATH, uv on PATH.
RADIANCE_INSTALL_AITER=1 ./radiance/bootstrap.sh     # amd-wheel stack (default)

# ...or if you already built the env the manual way:
RADIANCE_STACK_MODE=skip ./radiance/bootstrap.sh

source radiance/radiance-env.sh
vllm serve <model> --tensor-parallel-size 8 ...
```

`bootstrap.sh` in `amd-wheel` mode performs the same Phase 1-4 steps as the manual guide
(sysbuild tools, `amd_smi`, `requirements/rocm.txt`, AMD whl-next torch/torchvision/torchaudio,
`amd-quark` removal, the LLVM library dedup symlinks, `--no-build-isolation` build), then layers on
the radiance extras: libr4d, the MXFP4/W4A8 HIP extension, tuned configs, the amdsmi `.pth`, the
general-plugin entry point, and the out-of-tree patches.

Useful knobs: `RADIANCE_VENV`, `RADIANCE_STACK_MODE=amd-wheel|auto|skip`,
`RADIANCE_ROCM_ROOT` (defaults to the newest `/opt/rocm/core-10.*`, i.e. `/opt/rocm/core-10.1` on
current hosts), `RADIANCE_ROCM_HOME` (root with `lib/cmake/hip-lang`, auto-detected),
`RADIANCE_ROCM_WHEEL_TAG` (default `rocm10.1.0`), `RADIANCE_TORCH_BACKEND`,
`RADIANCE_SKIP_RUST=1` (leave out the Rust frontend, then do not set
`VLLM_USE_RUST_FRONTEND=1`), `RADIANCE_INSTALL_MODE=editable|wheel`,
`RADIANCE_INSTALL_AITER=1` (+ `RADIANCE_AITER_VERSION`,
`RADIANCE_AITER_COMMIT`, `RADIANCE_AITER_SPEC`), `RADIANCE_R4D_DIR`,
`RADIANCE_SKIP_{DEPS,FORK,R4D,HIPEXT,PATCHES,CONFIGS,LLVM_LINK,SMOKE}=1`.

> `amd-wheel` mode uninstalls `amd-quark`, matching the manual guide. The radiance Quark paths
> (`RADIANCE_MXFP4*`, `RADIANCE_QUARK_BF16_MTP`) are default-off and guarded, so non-Quark
> checkpoints are unaffected.
>
> **AITER is not installed by default.** It is not a vLLM dependency (the fork guards its import),
> and the R4D path does not need it. Set `RADIANCE_INSTALL_AITER=1` to build AITER for gfx1201 - it
> provides the `ROCM_AITER_UNIFIED_ATTN` fallback backend, the preshuffle FP8 blockscale GEMM
> (`RADIANCE_PRESHUFFLE`), the GDN AITER knobs, and the targets of `patch_unified_attention_lds`
> plus `patch_radiance_dispatch`'s `SPLITK` hunk. No `amd-aiter` wheel is published (the AMD
> whl-next index and PyPI both lack it), so this is a source build. vllm-radiance 1.2.0-rc1 pins
> **AITER 0.1.26** (`84077b3c`) and **flydsl 0.4.0**, so those are the bootstrap defaults. Override
> with `RADIANCE_AITER_VERSION` / `RADIANCE_AITER_COMMIT` / `RADIANCE_AITER_SPEC`. Changing the
> AITER version changes the AITER-backed tuning paths, so treat it as a re-qualification. When
> AITER is absent, the aiter out-of-tree patches and the MXFP4 tile copy skip with a warning.
>
> The AITER unified-attention compatibility items from the 0.1.23 era still apply on 0.1.26:
> `patch_unified_attention_lds` clamps the staged K/V tile into the R9700's 64 KiB LDS at the
> `>= 0.1.21` `unified_attention_utils` layout, vLLM imports
> `aiter.ops.triton.attention.unified_attention` with a fallback to the old path, and aiter's
> `flydsl` dependency is installed explicitly. `R4D` remains the primary TP2 attention path.

## Patch split

The radiance patch archives are synced wholesale from vllm-radiance, but only the patches that
cannot live in a source tree are applied at bootstrap time. Everything that edits vLLM source is
already inlined in this fork.

### Applied in-tree

`patch_gfx1201`, `patch_radiance_dispatch` (vLLM hunk), `patch_skinny_gemm`, `patch_gdn_wmma`,
`patch_gdn_aiter_prefill`, `patch_preshuffle`, `patch_mtp_loopbreak`, `patch_qwen3_toolparse`,
`patch_conv1d_blockn`, `patch_r4d`, `patch_dflash_fused_kv_fp8`, `patch_dflash_quant_exclusions`,
`patch_dflash_w4`, `patch_dflash_selector_topk`, `patch_gdn_metadata`, `patch_topk_composite`,
`patch_quark_mxfp4`, `patch_nvfp4_mxfp4`, `patch_quark_bf16_mtp`, `patch_gdn_merge_inproj`,
`patch_dynwidth`, `patch_verify_head`, `patch_fp8_kv_sidecar`, `patch_qwen_open_object_schema`,
`patch_qwen_tool_grammar`.

The `patch_ar_maxbytes` / `patch_ar_geometry` knobs are pre-applied to the vendored
`radiance_allreduce.py`, because an editable install imports that module from the source tree, not
from site-packages.

### Applied at bootstrap (out-of-tree)

`patch_radiance_dispatch` (aiter `SPLITK` hunk), `patch_unified_attention_lds` (aiter),
`patch_from_json_filter` (transformers), `patch_dynamo_metrics` (torch), and
`install_radiance_hooks` (the `vllm.general_plugins` entry point). Each patch reports drift instead
of corrupting a file; treat a reported failure as "this optimization is off" and re-anchor against
the installed versions.

### Not applied on this base

- `patch_kv_group_size`, `patch_kv_offload_registration`, `patch_kv_offload_lifecycle`,
  `patch_kv_offload_restore` - main rewrote the KV cache planning and the KV-offload connector
  (1000+ lines across `kv_cache_planning.py` and `offloading/scheduler.py`, and the draft-cache
  identity contract this overlay checked no longer exists). Rather than re-derive them blind,
  this base ships upstream's KV-offload behavior. Revisit if a specific radiance KV feature is
  missing; the archives stay in `radiance/patches/`.
- `patch_gdn_shared_build` - the 0.34 `GDNAttentionMetadataBuilder.build` signature and internals
  changed, and the patch is not part of vllm-radiance's 0.34 image. It needs re-qualification on
  hardware before it can be carried; until then GDN metadata is built per KV-cache group as upstream.
- `patch_mtp_mm_mask` - the V1 multimodal MTP mask overlay was retired for vLLM 0.34.
- `patch_lfm3_backport` - applies to the vendored `upstream/vllm-lfm3` source, not this tree.

## Where the tuned configs are read from

- `radiance/configs/fp8/*.json` (and the `int4_w4a16` MoE entry that shares the directory)
  are installed into `vllm/model_executor/layers/quantization/utils/configs/`, which is the
  only place the block-FP8 GEMM loader looks (`get_w8a8_block_fp8_configs`). The in-tree copies
  of the Gemma-4 TP=4 shapes are what an editable install uses today; keep both in sync.
- `radiance/configs/moe/*.json` goes to `vllm/model_executor/layers/fused_moe/configs/`.
- `vllm/lora/ops/triton_ops/configs/*.json` hold the Punica LoRA shrink/expand tiles. Upstream
  reads them only from `$VLLM_TUNED_CONFIG_FOLDER`, so this fork also searches the package
  directory next to the kernel (`load_lora_op_config`), the same way the block-FP8 GEMM and
  fused-MoE loaders do: no env var and no install step are needed, and
  `VLLM_TUNED_CONFIG_FOLDER` (if set) still takes priority for local overrides. File names must
  match `torch.cuda.get_device_name()` with spaces **and dashes** underscored
  (`AMD_Radeon_AI_PRO_R9700_...` - note this differs from the block-FP8 stem). On a device with
  a different name they are simply not found and the default tiles are used; run
  `radiance/install_tuned_configs.sh` to rename the shipped files and point
  `VLLM_TUNED_CONFIG_FOLDER` at the result.

## Porting this branch to another host

The code changes need no new flags: the block-FP8 dispatch and the preshuffle gate live in
`radiance_kernels.py`, and the LoRA gains come from config files. What *is* host specific:

**Install time (`bootstrap.sh`)**

- `RADIANCE_INSTALL_AITER=1`: the preshuffle GEMM and the AITER unified-attention backend come
  from AITER. Without it the guards skip those paths (no crash, no gain).
- The Rust frontend `vllm/vllm-rs` is **gitignored** and produced by cargo (toolchain pinned in
  `rust-toolchain.toml`, 1.95) as an *optional* `setup.py` step, so a build without cargo silently
  ships without it. `bootstrap.sh` now builds it explicitly (`tools/build_rust.sh`, which installs
  the pinned toolchain through rustup) and fails the bootstrap if that fails; the smoke test
  reports `vllm-rs: present|MISSING`. Skip it with `RADIANCE_SKIP_RUST=1`, in which case drop
  `VLLM_USE_RUST_FRONTEND=1` from the serve script (it raises `FileNotFoundError:
  VLLM_RUST_FRONTEND_PATH=auto but the vllm-rs binary was not found` at startup).

**Tuned configs are device-name keyed**

- Block-FP8 GEMM configs embed the ROCm platform device name (`device_name=AMD_Radeon_R9700`).
  On another GPU model the loader logs `Using default W8A8 Block FP8 kernel config` and
  everything still runs, just on default tiles.
- Punica LoRA configs ship in the package (`vllm/lora/ops/triton_ops/configs/`) and are found
  without any env var, but they must be named `<$DEVICE>_SHRINK.json` / `<$DEVICE>_EXPAND_TRUE.json`
  where `$DEVICE` is torch's device name with spaces **and dashes** replaced by `_`. On the R9700
  that is `AMD_Radeon_AI_PRO_R9700`, i.e. *not* the same stem the FP8 configs use. For a device
  with a different name, `radiance/install_tuned_configs.sh` renames the shipped files into
  `$VLLM_TUNED_CONFIG_FOLDER` (which takes priority); it resolves both spellings from the live
  device, backs up anything it overwrites, and `--check` only reports.

**Serve-script values to edit** (`gemma-4-31b.sh` in the sibling folder)

| value | why |
|---|---|
| `TRITON_CACHE_DIR` | local path; never copy another host's cache |
| `VLLM_TUNED_CONFIG_FOLDER` | optional; only to override the shipped LoRA configs (or after `install_tuned_configs.sh` on a non-R9700 card) |
| `--kv-cache-memory` | per-GPU bytes; sized here for 32 GB cards |
| `HIP_VISIBLE_DEVICES`, `-tp N`, model + `--lora-modules` paths | host specific |

Keep the `RADIANCE_*` / `VLLM_ROCM_USE_AITER*` block (or just `source radiance/radiance-env.sh`),
the per-kind `--attention-config`, and `--enable-lora --max-loras … --max-lora-rank 128`: the LoRA
configs are rank-128 tiles, and any `--max-loras` value resolves to the same config bucket.

Caveat: the dispatch and preshuffle tables in `radiance_kernels.py` were measured on TP=4 Gemma-4
projection shapes. At a different TP size the shapes change (the committed block-FP8 configs cover
several other TP/model combinations), and `auto` simply uses the generic kernel for the rest.

## Compatibility note

vLLM 0.34 pins `torch == 2.14.0`; the host's proven **ROCm 10.1 + AMD whl-next** flow
(`torch 2.14.0+rocm10.1.0`, precompiled Triton) supplies exactly that, so build against that stack.
`amd-wheel` mode encodes it; `RADIANCE_STACK_MODE=skip` is for hosts that already have a matched
stack.

Radiance's tuned GEMM/attention kernels target its qualified deployments (FP8 / MXFP4 quantized
Qwen/DeepSeek-style models). The overlays are generic and do not break other quantization paths
(e.g. GPTQ), but their performance tuning may not engage for a checkpoint the image did not qualify.

Baremetal installs were not exercised on the hardware used to port these overlays; the in-tree
source changes are syntax-checked, but the native builds, the out-of-tree patches, and the new
RDNA4 kernels need a serving qualification on the target GPUs before this is treated as equivalent
to the published image.

## Performance notes: Gemma-4-31B-it-FP8-block, TP=4 + multi-LoRA (gfx1201)

Measured on 4x Radeon AI PRO R9700 (PCIe), `torch 2.14.0+rocm10.1.0`, `AITER 0.1.26`,
512-token prompt / 256-token greedy decode, 30.5 GB VRAM per rank (weights + 15.9 GB KV).
Three things dominate a decode step: the block-FP8 GEMMs (~13 ms), the 120 RCCL
tensor-parallel all-reduces (~5.6 ms at 47 us per 10.5 KiB message) and the Punica LoRA
shrink/expand pair per linear (~75 us per layer at rank 128).

What this tree does about it:

- **Block-FP8 GEMM dispatch** (`block_scaled_mm`, `RADIANCE_FP8_GEMM_MODE`): the previous
  fork policy sent every `M<=8` GEMM to AITER's split-K Triton blockscale kernel. Re-measured
  HBM-cold in CUDA-graph replay on the six TP=4 Gemma-4 projection shapes, that kernel loses to
  vLLM's generic block-scaled Triton kernel at every decode size (e.g. `10752x5376` at M=1:
  99 us vs 37 us when L2-warm, 99 us vs 93 us when HBM-cold) and only converges at M>=16.
  `auto` now uses the generic kernel and keeps a table for shapes where a re-measurement shows
  a win; `RADIANCE_FP8_GEMM_MODE=aiter` restores the old routing.
- **Preshuffle for `compressed-tensors`** block-FP8 weights: `install_load_hook()` used to wrap
  only `Fp8LinearMethod`, so `RADIANCE_PRESHUFFLE=1` was inert for compressed-tensors
  checkpoints (including this Gemma-4 one). It now also wraps
  `CompressedTensorsW8A8Fp8`, for the measured shape set only (`_PRESHUFFLE_SHAPES`), which is
  worth ~4% on the no-adapter decode step and is neutral-to-faster at prefill sizes. It is
  **skipped when LoRA is configured** (`RADIANCE_PRESHUFFLE_LORA=1` to force it): with adapters
  the preshuffled layout makes the decode step ~1.8x slower (69 ms vs 38 ms), which is still
  unexplained and needs a kernel-side follow-up.
- **LoRA kernel configs**: the shipped `{gpu}_SHRINK.json` / `_EXPAND_TRUE.json` were selected
  with eager event timing, which on this box is CPU-launch-bound (~80-150 us/call) and therefore
  blind to the config. `radiance/bench/tune_lora_graph.py` re-tunes inside CUDA-graph replay with rotated
  weight buffers (HBM-cold) and `radiance/bench/merge_lora_tune.py` merges the winners into the runtime
  JSONs. The shrink kernel goes from 17.9 us to 10.5 us at rank 128 / M=1, and the two shapes
  that had no tuned entry at all (`MAX_N` 2048/4096 expand for the fused QKV, `K` 2048/4096
  shrink for `o_proj`) gain configs too. The tuned files ship in
  `vllm/lora/ops/triton_ops/configs/`, so they apply with no env var or install step.

  The other `radiance/bench/` tools used for these numbers: `bench.py` (streaming
  TTFT/ITL sweep against a running server), `bench_fp8_gemm_cold.py` (HBM-cold, graph-replay
  block-FP8 GEMM comparison across the AITER split-K / generic / preshuffle paths),
  `bench_lora_kernels.py` (per-module LoRA cost at model shapes) and `bench_ar.py`
  (4-rank RCCL all-reduce latency, inherits `NCCL_*` for knob A/Bs).

Measured effect on the serving script in this repo (`gemma-4-31b.sh`):

| metric (512-token prompt, greedy) | before | after |
|---|---|---|
| base model, 1 request | 28.9 ms/token (34.6 tok/s) | 28.7 ms/token (34.8 tok/s) |
| LoRA adapter, 1 request | 38.3 ms/token (27.6 tok/s) | 33.5 ms/token (29.9 tok/s) |
| LoRA adapter, 16 requests | -- | 37.1 ms/token each, 460 tok/s aggregate |

Not used, and why: `--enable-dbo` cannot hide the all-reduce latency behind compute because
dual batch overlap rejects LoRA configs (`_get_dbo_unsupported_features`); the radiance one-shot
all-reduce (`RadianceAllreduce`) only implements 2 ranks so TP=4 stays on RCCL; and the
FlashInfer all-reduce+RMSNorm fusion pass needs the FlashInfer comm library, which has no ROCm
build. A 4-rank one-shot all-reduce is the largest remaining win (~5 ms/step).
