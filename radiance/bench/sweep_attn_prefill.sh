#!/usr/bin/env bash
# Sweep the large-prefill 2D unified-attention tile on a LIVE server.
#
# The server must have been started with ATTN_PREFILL_FILE=/tmp/attn_cfg.json
# (radiance_kernels re-reads that file when its mtime changes), so a sweep needs
# no restart. Each candidate is a JSON object for head size 192:
#
#   ./sweep_attn_prefill.sh 131072 "BM,warps,TILE,waves" ...
#   ./sweep_attn_prefill.sh 131072 "64,4,16,1" "64,8,16,1" "32,4,16,1"
#
# Prints one bench line per candidate; a tile that fails to compile shows up as
# health=000 and the engine is left on the previous (working) config.
set -uo pipefail
cd "$(dirname "$0")/../.."

LEN="${1:?prompt length}"; shift
CFG="${ATTN_PREFILL_FILE:-/tmp/attn_cfg.json}"
HEALTH="http://127.0.0.1:8000/health"
PY="${PY:-.venv/bin/python}"
BENCH="radiance/bench/bench_serve.py"

for spec in "$@"; do
  IFS=',' read -r bm w tile waves <<<"$spec"
  printf '{"192": {"BLOCK_M": %s, "num_warps": %s, "TILE_SIZE": %s, "waves_per_eu": %s}}' \
    "$bm" "$w" "$tile" "$waves" > "$CFG"
  sleep 1
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$HEALTH" || true)
  if [[ "$code" != "200" ]]; then
    echo "### BM=$bm w=$w T=$tile waves=$waves: engine unhealthy ($code), skipping"
    continue
  fi
  echo "### BM=$bm w=$w T=$tile waves=$waves"
  timeout 900 "$PY" "$BENCH" --prompt-lens "$LEN" --concurrency 1 --reps 2 \
    --warmups 1 --label "attn $spec" 2>&1 | grep -E "^ptok|^###" | head -2
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$HEALTH" || true)
  [[ "$code" == "200" ]] || echo "### WARNING: engine unhealthy after run ($code)"
done
