#!/usr/bin/env bash
# Long-prompt prefill sweep: set --max-num-batched-tokens in the serve script,
# restart, measure TTFT at long prompt lengths.
#   ./longprefill.sh 16384 16384,32768,65536,100000
set -uo pipefail
cd "$(dirname "$0")/.."
MBT="${1:?max-num-batched-tokens}"
LENS="${2:-16384,32768,65536,100000}"
REPS="${3:-1}"
source vllm/.venv/bin/activate

sed -i "s/^--max-num-batched-tokens [0-9]*/--max-num-batched-tokens $MBT/" gemma-4-31b.sh
echo "### serve script: $(grep -m1 '^--max-num-batched-tokens' gemma-4-31b.sh)"
./watcher.sh stop >/dev/null 2>&1
sleep 3
./watcher.sh --daemon >/dev/null 2>&1
for _ in $(seq 1 60); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)" = "200" ] && break
  sleep 6
done
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8000/health)
[ "$code" = "200" ] || { echo "### mbt=$MBT: server did not come up ($code)"; tail -5 logs/vllm_serve.log | sed 's/\x1b\[[0-9;]*m//g'; exit 1; }
python3 bench/bench_prefill.py --model Gemma-4-31B-it --prompt-lens "$LENS" \
  --reps "$REPS" --warmups 1 --label "mbt=$MBT" 2>&1 | tail -n +3
LD_LIBRARY_PATH=/opt/rocm/lib:$(ls -d /opt/rocm/core-*/lib | tail -1) \
  vllm/.venv/bin/amd-smi metric --mem-usage 2>/dev/null |
  awk '/^GPU: /{g=$2} /USED_VRAM:/{printf "  gpu %s VRAM %s MiB\n", g, $2}' | head -2
