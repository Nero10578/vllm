#!/usr/bin/env bash
# Long-context decode protocol (used for the all-reduce A/B):
#   short ctx  : prompt 512,   out 128, conc 1,16   -> ITL where the AR share is large
#   long ctx   : prompt 65536, out 32,  conc 1,4
#   very long  : prompt 100000, out 32, conc 1
set -uo pipefail
cd "$(dirname "$0")/.."
LABEL="${1:-run}"
source vllm/.venv/bin/activate
for _ in $(seq 1 60); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)" = "200" ] && break
  sleep 6
done
python3 bench/bench.py --model Gemma-4-31B-it --prompt-len 512 --output-len 128 \
  --concurrency 1,16 --reps 2 --label "$LABEL short" 2>&1 | tail -n +3
# NOTE: conc>1 at 64k+ needs more KV than --kv-cache-memory 17.2 GB provides
# (4 x 62k OOMs the card), so long context is measured at concurrency 1.
python3 bench/bench.py --model Gemma-4-31B-it --prompt-len 65536 --output-len 32 \
  --concurrency 1 --reps 2 --warmup 1 --label "$LABEL 62k" 2>&1 | tail -n +3
python3 bench/bench.py --model Gemma-4-31B-it --prompt-len 100000 --output-len 32 \
  --concurrency 1 --reps 1 --warmup 1 --label "$LABEL 95k" 2>&1 | tail -n +3
