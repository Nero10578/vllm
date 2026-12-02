#!/usr/bin/env bash
# Restart the server with a given --max-num-batched-tokens and measure prefill.
#   ./prefill_sweep.sh 4096 [prompt-lens]
set -uo pipefail
cd "$(dirname "$0")/.."
MBT="${1:-2048}"
LENS="${2:-555,2093,8191}"
source vllm/.venv/bin/activate

echo "### stopping, restarting with MAX_BATCHED_TOKENS=$MBT"
./watcher.sh stop >/dev/null 2>&1
sleep 3
MAX_BATCHED_TOKENS="$MBT" ./watcher.sh --daemon >/dev/null 2>&1
for _ in $(seq 1 90); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)" = "200" ] && break
  sleep 5
done
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)
echo "### health=$code (max_num_batched_tokens=$MBT)"
[ "$code" = "200" ] || { echo "### server did not come up"; exit 1; }
python3 bench/bench_prefill.py --model Gemma-4-31B-it --prompt-lens "$LENS" --reps 3 \
  --label "base mbt=$MBT"
