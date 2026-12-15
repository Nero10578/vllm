#!/usr/bin/env bash
# Restart the MiMo server detached, wait for /health.
#
#   ./mimo-restart.sh                 # foreground-visible log, waits for health
#   MBT=4096 ./mimo-restart.sh        # any mimo.sh knob is forwarded
#   STOP=1 ./mimo-restart.sh          # tear down only
#
# Kills orphans and waits for VRAM to be released first: a kill that lands
# while a worker still owns a kernel image makes the next boot fail with
# "device kernel image is invalid".
set -uo pipefail
cd "$(dirname "$0")"

LOG_DIR="$HOME/vllm-amd/logs"
mkdir -p "$LOG_DIR"
LOG="${MIMO_LOG:-$LOG_DIR/mimo-serve.log}"
HEALTH="http://127.0.0.1:8000/health"
PAT="vllm serve .*MiMo-V2.6|VLLM::EngineCore|VLLM::Worker|vllm-rs frontend"

kill_all() {
  pkill -TERM -f "$PAT" 2>/dev/null
  for _ in $(seq 1 30); do
    pgrep -f "$PAT" >/dev/null || break
    sleep 1
  done
  pkill -KILL -f "$PAT" 2>/dev/null
  sleep 1
  # wait for the driver to hand the 20 GiB per card back
  for _ in $(seq 1 60); do
    used=$(amd-smi metric --mem-usage 2>/dev/null | awk '/USED/{u+=$3} END{print u+0}')
    [[ "${used:-0}" -lt 2000 ]] && break
    sleep 2
  done
}

kill_all
if [[ "${STOP:-0}" == "1" ]]; then
  echo "stopped"
  exit 0
fi

export MIMO_LOG="$LOG"
setsid nohup ./mimo.sh >>"$LOG" 2>&1 &
echo "launched pid $! -> $LOG"

gone=0
for i in $(seq 1 300); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$HEALTH" || true)
  if [[ "$code" == "200" ]]; then
    echo "healthy after ${i}s"
    grep -aE "GPU KV cache size|Using .* for attention" "$LOG" | tail -2
    exit 0
  fi
  # the launcher re-execs, so require a sustained absence before giving up
  if pgrep -f "vllm serve .*MiMo-V2.6" >/dev/null; then
    gone=0
  else
    gone=$((gone + 1))
    if [[ "$gone" -ge 20 ]]; then
      echo "server exited; last lines:"
      tail -25 "$LOG"
      exit 1
    fi
  fi
  sleep 1
done
echo "timeout waiting for /health"
tail -25 "$LOG"
exit 1
