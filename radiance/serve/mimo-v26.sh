#!/usr/bin/env bash
# =============================================================================
# MiMo-V2.6-Flash-MOPD on 8x Radeon AI Pro R9700 (gfx1201), TP=8.
#
# Every value is fixed in this file on purpose: no environment overrides, so
# what you read is what runs. Start it under the supervisor:
#
#   ./watcher.sh -c ~/vllm-amd/mimo-v26.env --daemon
#   ./watcher.sh -c ~/vllm-amd/mimo-v26.env status
#
# or directly:
#
#   ./mimo-v26.sh
#
# Measurements behind the tuning choices: vllm/radiance/bench/PREFILL.md.
# =============================================================================
set -euo pipefail

cd "$HOME/vllm-amd/vllm"
source .venv/bin/activate
source radiance/radiance-env.sh

# ----------------------------------------------------------------- model files
MODEL="$HOME/models/MiMo-V2.6-Flash-MOPD"
DRAFT_MODEL="$MODEL/dflash"      # 5-layer DFlashDraftModel, blocks of 8, 2.9 GB
SERVED_NAME="MiMo-V2.6-Flash-MOPD"
CHAT_TEMPLATE="$MODEL/mimo_chat_template.jinja"
PORT=8000

# ------------------------------------------------------------- launch geometry
TP=8
MAX_NUM_SEQS=32
MAX_MODEL_LEN=524288

# Chunk size. On this model aiter derives the MoE expert-block tile from the
# token count (block_m = mbt * topk / experts = mbt/32), so the chunk size used
# to pick the kernel tile; RADIANCE_MOE_BLOCK_M (below) pins the tile at 32, so
# this only buys scheduler/attention granularity. Prefill 8k/32k/100k tok/s:
# 3610/3528/3261 at 2048, 3791/3690/3360 at 4096 (4096 needs ~40k more KV tokens
# of activation scratch, which does not fit next to the 7 GB cache + offload).
MAX_NUM_BATCHED_TOKENS=2048

# KV cache: 7 GiB. The dflash draft (2.9 GB, 0.36 GB per rank), its CUDA graphs
# and the SimpleCPUOffloadConnector's staging all come out of the same per-card
# budget; 9.66 GB OOMs at startup with speculation on. 7 GiB leaves 1,245,680
# KV tokens = 2.38x a 524k request.
KV_CACHE_MEMORY=7516192767

# Speculative decoding. 7 drafts measured (decode tokens/s, 2k context,
# 1 / 8 / 16 concurrent sequences): 356 / 1442 / 1836 vs 74 / 456 / 799 without,
# i.e. 4.8x single-stream and 2.3x at 16. At 100k context 297 vs 67 tok/s.
# Draft acceptance is ~90%; prefill is unchanged (-0.6%).
SPEC_NUM_TOKENS=7

# Multimodal limits. `video`/`audio` are turned off *for embeddings too*
# (allow_embeds:false), not just for the encoder tower, because kv_role below
# (kv_both = this instance is a KV consumer) force-enables --enable-mm-embeds; a
# bare `"video": 0` is then counted as an embedding-only modality and the encoder
# cache is sized from video's max tokens (114688). Startup would profile 14
# max-size image items (~1.09 GiB) and OOM even with an 8 GB KV cache. With
# allow_embeds:false the budget stays 8192 tokens / 1 profiled item.
MM_LIMITS='{"image": 32, "video": {"count": 0, "allow_embeds": false}, "audio": {"count": 0, "allow_embeds": false}}'


# ----------------------------------------------------------------- kernel env
# 8 MB all-reduce message size regime: 112 channels measured best (see PREFILL.md;
# every other RCCL knob was within noise -- this bus is at its ceiling).
export NCCL_MIN_NCHANNELS=112

export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_FORCE_DEV_KERNARG=1
export GPU_MAX_HW_QUEUES=1
export TRITON_CACHE_DIR="$HOME/vllm-amd/triton-cache"

# AITER kernels: unified attention (with the per-head-size tile tune below) and
# the Triton MXFP4 MoE; no MHA/MLA paths (unused by this model).
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=1
export VLLM_ROCM_USE_AITER_MOE=1
export VLLM_ROCM_USE_AITER_MHA=0
export VLLM_ROCM_USE_AITER_MLA=0
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE

# A16W4 MoE tile table for gfx1201 (aiter ships none for this arch) and the
# routing-tile cap that decouples it from the chunk size.
export RADIANCE_MOE_CFG_FILE="$HOME/vllm-amd/vllm/radiance/configs/moe-a16w4/gfx1201.json"
export RADIANCE_MOE_BLOCK_M=32

# Per-head-size decode/prefill attention tiles.
export RADIANCE_ATTN_TUNE=1
export RADIANCE_KV_CLAMP=0

# Long agentic prompts: keep stop strings and a large bad-words budget cheap.
export VLLM_MAX_STOP_STRINGS=16
export VLLM_MAX_BAD_WORDS_TOTAL_TOKENS=4096
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=300
# Rust frontend: it carries the mimo_v2 image spec (rust/src/chat/src/
# multimodal/models/mimo_v2.rs: ImageNet normalization, patch 16, bilinear
# resize, patches_per_image + image_grid_thw), matching vLLM's
# transformers_utils/processors/mimo_v2_omni.py. Needs a vllm-rs built from a
# tree with that file (tools/build_rust.sh; installed at vllm/vllm-rs).
export VLLM_USE_RUST_FRONTEND=1
export VLLM_SKIP_MODEL_NAME_VALIDATION=1

mkdir -p "$TRITON_CACHE_DIR"

# --------------------------------------------------------------- serve command
exec vllm serve "$MODEL" \
  --port "$PORT" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" \
  --trust-remote-code \
  --generation-config vllm \
  --scheduling-policy priority \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-model-len "$MAX_MODEL_LEN" \
  --kv-cache-memory "$KV_CACHE_MEMORY" \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --attention-backend ROCM_AITER_UNIFIED_ATTN \
  --speculative-config "{\"method\": \"dflash\", \"model\": \"$DRAFT_MODEL\", \"num_speculative_tokens\": $SPEC_NUM_TOKENS}" \
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use_per_rank":21474836479,"lazy_offload":true}}' \
  --enable-auto-tool-choice \
  --tool-call-parser mimo \
  --reasoning-parser mimo \
  --chat-template "$CHAT_TEMPLATE" \
  --limit-mm-per-prompt "$MM_LIMITS"
