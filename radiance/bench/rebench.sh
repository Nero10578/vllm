#!/usr/bin/env bash
# Re-bench one server configuration (chunk size / attention backend).
#
#   MAX_BATCHED_TOKENS=4096 ./rebench.sh "mbt=4096"
#   ATTN_CONFIG='{"backend":"ROCM_AITER_UNIFIED_ATTN"}' ./rebench.sh "all-aiter"
#
# Restarts through watcher.sh (which forwards the env into the serve session),
# verifies the flags actually reached the vllm serve command line, then measures
# prefill TTFT at several lengths and decode ITL at a long context.
set -uo pipefail
cd "$(dirname "$0")/.."
LABEL="${1:-config}"
LENS="${2:-555,2093,8191}"
source vllm/.venv/bin/activate

./watcher.sh stop >/dev/null 2>&1
sleep 3
./watcher.sh --daemon >/dev/null 2>&1
for _ in $(seq 1 60); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)" = "200" ] && break
  sleep 6
done
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)
if [ "$code" != "200" ]; then echo "### $LABEL: server did not come up"; exit 1; fi

# Proof that the knob took effect: read it off the live command line.
args=$(ps -o args= -p "$(pgrep -f 'bin/vllm serve' | head -1)")
mbt=$(echo "$args" | grep -o -- '--max-num-batched-tokens [0-9]*' | awk '{print $2}')
attn=$(echo "$args" | grep -o -- '--attention-config .*' | head -1 | cut -c1-90)
echo "### $LABEL | max-num-batched-tokens=$mbt | $attn"

python3 bench/bench_prefill.py --model Gemma-4-31B-it --prompt-lens "$LENS" --reps 3 \
  --label "$LABEL prefill" 2>&1 | tail -n +3
python3 bench/bench.py --model Gemma-4-31B-it --prompt-len 4096 --output-len 64 \
  --concurrency 1 --reps 2 --label "$LABEL decode@4k" 2>&1 | tail -n +3
# long context: where the attention backend choice actually shows up
python3 bench/bench.py --model Gemma-4-31B-it --prompt-len 16384 --output-len 32 \
  --concurrency 1 --reps 2 --label "$LABEL decode@16k" 2>&1 | tail -n +3
