#!/usr/bin/env bash
# =============================================================================
# Install the tuned Punica LoRA kernel configs for the GPU in *this* host.
#
# The LoRA configs ship inside the package and are read from
# vllm/lora/ops/triton_ops/configs/, but their filenames must match the device
# name as vLLM spells it (torch.cuda.get_device_name() with spaces and dashes
# replaced by '_').  The shipped files are named for the R9700, so a *different*
# card needs them renamed and pointed at with $VLLM_TUNED_CONFIG_FOLDER - which
# is what this script does.  On an R9700 host it is not needed at all.
#
# Both LoRA config files are keyed for:
#   * max_lora_rank 128 (get_lora_op_configs falls back to the nearest
#     max_loras bucket, so --max-loras 1..4 all resolve to the same entries)
#   * the hidden sizes / per-rank output widths of the models the configs were
#     tuned on; other shapes fall back to the nearest (k, n) entry.
#
# Usage (after bootstrap, with the venv activated or VLLM_PY set):
#   ./radiance/install_tuned_configs.sh            # -> $VLLM_TUNED_CONFIG_FOLDER
#   RADIANCE_TUNE_DIR=~/vllm-amd/tune ./radiance/install_tuned_configs.sh
#   ./radiance/install_tuned_configs.sh --check    # only report, copy nothing
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/vllm/lora/ops/triton_ops/configs"
DEST="${RADIANCE_TUNE_DIR:-${VLLM_TUNED_CONFIG_FOLDER:-}}"
PY="${VLLM_PY:-$ROOT/.venv/bin/python}"
CHECK=0
[ "${1:-}" = "--check" ] && CHECK=1

# Resolve the vLLM platform exactly as the serve path does: with
# VLLM_TARGET_DEVICE=rocm the ROCm platform reports its own device name, which is
# what the block-FP8 config filenames are keyed by.  Without it the platform is
# "unspecified" and torch's name (with the extra "AI PRO") is used instead.
# shellcheck source=/dev/null
[ -f "$ROOT/radiance/radiance-env.sh" ] && source "$ROOT/radiance/radiance-env.sh"

log()  { printf '\033[1;36m== %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m %s\n' "$*" >&2; }

if [ -z "$DEST" ]; then
  warn "neither RADIANCE_TUNE_DIR nor VLLM_TUNED_CONFIG_FOLDER is set; using \$HOME/vllm-amd/tune"
  DEST="$HOME/vllm-amd/tune"
fi

# ---- resolve the two device-name spellings vLLM uses for config filenames ----
read -r LORA_STEM FP8_STEM DEVICE <<<"$("$PY" - <<'PY'
import re

import torch

name = torch.cuda.get_device_name(0)
# vllm/lora/ops/triton_ops/utils.py::load_lora_op_config
lora = name.replace(" ", "_").replace("-", "_")
# vllm/utils/platform_utils.py::get_device_name_as_file_name (block-FP8 GEMM configs)
try:
    from vllm.utils.platform_utils import get_device_name_as_file_name

    fp8 = get_device_name_as_file_name(0)
except Exception:
    fp8 = re.sub(r"[\s/]+", "_", name)
print(lora, fp8, name.replace(" ", "_"))
PY
)" || { echo "failed to query the GPU (is torch importable by $PY?)" >&2; exit 1; }

log "device: ${DEVICE//_/ }  (lora stem: $LORA_STEM, fp8 gemm stem: $FP8_STEM)"

if [ "$FP8_STEM" != "AMD_Radeon_R9700" ]; then
  warn "radiance/configs/fp8 + moe were tuned on the R9700 (stem AMD_Radeon_R9700);"
  warn "the block-FP8 GEMM loader will not find them on this device and will use"
  warn "the default tiles (it logs 'Using default W8A8 Block FP8 kernel config')."
fi

if [ "$LORA_STEM" != "AMD_Radeon_AI_PRO_R9700" ]; then
  warn "the shipped LoRA configs were tuned on the R9700; installing them for"
  warn "'${DEVICE//_/ }' anyway - they are per-shape tile choices, so they are"
  warn "safe, but the numbers behind them do not transfer."
fi

if [ "$CHECK" = "1" ]; then
  log "would install into $DEST:"
  printf '   %s_SHRINK.json\n   %s_EXPAND_TRUE.json\n' "$LORA_STEM" "$LORA_STEM"
  exit 0
fi

mkdir -p "$DEST"
for kind in SHRINK EXPAND_TRUE; do
  src="$SRC/AMD_Radeon_AI_PRO_R9700_${kind}.json"
  dst="$DEST/${LORA_STEM}_${kind}.json"
  [ -f "$src" ] || { warn "missing $src"; exit 1; }
  [ -f "$dst" ] && cp -f "$dst" "$dst.bak"
  cp -f "$src" "$dst"
  printf 'installed %s\n' "$dst"
done

log "point VLLM_TUNED_CONFIG_FOLDER at $DEST when serving (radiance-env.sh does not set it)"
