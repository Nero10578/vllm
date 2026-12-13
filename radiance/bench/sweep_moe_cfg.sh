#!/usr/bin/env bash
# Live sweep of the A16W4 MoE tile on a running server (RADIANCE_MOE_CFG_FILE).
#   ./sweep_moe_cfg.sh 16384 "512,256,8,1" "128,256,4,2" ...
set -uo pipefail
cd "$HOME/vllm-amd/vllm"
LEN="${1:-16384}"
shift || true
CFG="${RADIANCE_MOE_CFG_FILE:-/tmp/moe_cfg.json}"
source .venv/bin/activate
for spec in "$@"; do
  IFS=',' read -r bn bk w s <<< "$spec"
  printf '{"*": {"BLOCK_SIZE_N": %s, "BLOCK_SIZE_K": %s, "num_warps": %s, "num_stages": %s}}\n' \
    "$bn" "$bk" "$w" "$s" > "$CFG"
  out=$(.venv/bin/python radiance/bench/bench_serve.py --prompt-lens "$LEN" \
        --concurrency 1 --reps 2 --warmups 1 --label "bn=$bn bk=$bk w=$w s=$s" 2>&1 | grep "prefill=")
  echo "cfg bn=$bn bk=$bk w=$w s=$s :: $out"
done
