#!/usr/bin/env bash
# =============================================================================
# watcher.sh - start, supervise and restart one or more vLLM serve sessions.
#
#   ./watcher.sh [-c FILE]              run the supervisor in the foreground
#   ./watcher.sh [-c FILE] --daemon     run in a detached tmux session
#   ./watcher.sh [-c FILE] start        start the server once, no supervision
#   ./watcher.sh [-c FILE] status       one-shot report (session, health, GPUs)
#   ./watcher.sh [-c FILE] stop         stop the supervisor and serve session
#
# Multi-instance usage
#   Pass a per-instance config file via -c/--config (or CONFIG_FILE=...):
#     ./watcher.sh -c ~/vllm-amd/inst1.env --daemon
#     ./watcher.sh -c ~/vllm-amd/inst2.env --daemon
#     ./watcher.sh -c ~/vllm-amd/inst2.env status
# =============================================================================
set -uo pipefail

# ------------------------------------------------------------------ arg parsing
CONFIG_FILE="${CONFIG_FILE:-}"
CMD=""
while [ $# -gt 0 ]; do
  case "$1" in
    -c|--config)
      [ $# -ge 2 ] || { printf 'ERROR: %s requires a file path\n' "$1" >&2; exit 1; }
      CONFIG_FILE="$2"
      shift 2
      ;;
    --config=*)
      CONFIG_FILE="${1#*=}"
      shift
      ;;
    *)
      if [ -z "$CMD" ]; then
        CMD="$1"
      else
        printf 'ERROR: unexpected argument: %s\n' "$1" >&2
        exit 1
      fi
      shift
      ;;
  esac
done

if [ -n "$CONFIG_FILE" ]; then
  [ -f "$CONFIG_FILE" ] || { printf 'ERROR: config file not found: %s\n' "$CONFIG_FILE" >&2; exit 1; }
  # shellcheck source=/dev/null
  source "$CONFIG_FILE"
fi

# ---------------------------------------------------------------- configuration
SERVE_SCRIPT="${SERVE_SCRIPT:-$HOME/vllm-amd/gemma-4-31b.sh}"
TMUX_SESSION="${TMUX_SESSION:-vllm}"
WATCHER_SESSION="${WATCHER_SESSION:-watcher}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8000/health}"
LOG_DIR="${LOG_DIR:-$HOME/vllm-amd/logs}"
ASSIGNED_GPUS="${ASSIGNED_GPUS:-${HIP_VISIBLE_DEVICES:-0,1,2,3}}"

CHECK_INTERVAL="${CHECK_INTERVAL:-30}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
FAILURE_SETTLE="${FAILURE_SETTLE:-20}"
BACKOFF_MIN="${BACKOFF_MIN:-10}"
BACKOFF_MAX="${BACKOFF_MAX:-300}"
FAST_CRASH_WINDOW="${FAST_CRASH_WINDOW:-180}"
SERVE_LOG_MAX_MB="${SERVE_LOG_MAX_MB:-200}"
KILL_GRACE="${KILL_GRACE:-5}"

DEEP_PROBE="${DEEP_PROBE:-0}"
DEEP_PROBE_TIMEOUT="${DEEP_PROBE_TIMEOUT:-60}"
DEEP_PROBE_MODEL="${DEEP_PROBE_MODEL:-Gemma-4-31B-it}"

# Set CLEANUP_GPUS=0 to skip amd-smi GPU scanning altogether and rely only on
# tmux pane + VLLM_WATCHER_SESSION process tagging.
CLEANUP_GPUS="${CLEANUP_GPUS:-1}"
KILL_EXCLUDE_RE="${KILL_EXCLUDE_RE:-lmcache|nvtop|amdgpu_top|radeontop}"

SERVE_LOG="${SERVE_LOG:-$LOG_DIR/${TMUX_SESSION}_serve.log}"
WATCHER_LOG="${WATCHER_LOG:-$LOG_DIR/${WATCHER_SESSION}.log}"
PIDFILE="${PIDFILE:-$LOG_DIR/${WATCHER_SESSION}.pid}"
mkdir -p "$LOG_DIR" "$(dirname "$SERVE_LOG")" "$(dirname "$WATCHER_LOG")" "$(dirname "$PIDFILE")"

_CONFIG_VARS=(
  SERVE_SCRIPT TMUX_SESSION WATCHER_SESSION HEALTH_URL LOG_DIR ASSIGNED_GPUS
  CHECK_INTERVAL STARTUP_TIMEOUT FAILURE_SETTLE BACKOFF_MIN BACKOFF_MAX
  FAST_CRASH_WINDOW SERVE_LOG_MAX_MB KILL_GRACE
  DEEP_PROBE DEEP_PROBE_TIMEOUT DEEP_PROBE_MODEL
  CLEANUP_GPUS KILL_EXCLUDE_RE
  SERVE_LOG WATCHER_LOG PIDFILE
)

ROCM_LIBS="/opt/rocm/lib"
for _d in /opt/rocm/core-*/lib; do [ -d "$_d" ] && ROCM_LIBS="$ROCM_LIBS:$_d"; done
unset _d

# ------------------------------------------------------------------- utilities
ts()   { date '+%Y-%m-%d %H:%M:%S'; }
log()  { printf '%s [%s] %s\n' "$(ts)" "$WATCHER_SESSION" "$*"; }
warn() { printf '%s [%s] WARN %s\n' "$(ts)" "$WATCHER_SESSION" "$*" >&2; }
die()  { printf '%s [%s] FATAL %s\n' "$(ts)" "$WATCHER_SESSION" "$*" >&2; exit 1; }

session_alive() { tmux has-session -t "=$TMUX_SESSION" 2>/dev/null; }

health_code() {
  curl --max-time 10 -s -o /dev/null -w '%{http_code}' "$HEALTH_URL" 2>/dev/null || true
}

deep_probe_ok() {
  [ "$DEEP_PROBE" = "1" ] || return 0
  local payload
  payload=$(printf '{"model":"%s","prompt":"ping","max_tokens":1,"temperature":0}' "$DEEP_PROBE_MODEL")
  curl --max-time "$DEEP_PROBE_TIMEOUT" -sf -o /dev/null \
    -H 'Content-Type: application/json' -d "$payload" \
    "${HEALTH_URL%/health}/v1/completions" 2>/dev/null
}

rotate_serve_log() {
  [ -f "$SERVE_LOG" ] || return 0
  local mb
  mb=$(du -m "$SERVE_LOG" 2>/dev/null | awk '{print $1}')
  if [ -n "${mb:-}" ] && [ "$mb" -ge "$SERVE_LOG_MAX_MB" ]; then
    mv -f "$SERVE_LOG" "${SERVE_LOG}.1"
    log "rotated $SERVE_LOG -> ${SERVE_LOG}.1 (${mb} MiB)"
  fi
}

# Read a single environment variable from /proc/<pid>/environ.
proc_env_val() {
  local pid=$1 key=$2
  [ -r "/proc/$pid/environ" ] || return 1
  { tr '\0' '\n' <"/proc/$pid/environ"; } 2>/dev/null |
    awk -F= -v k="$key" '$1 == k { sub(/^[^=]*=/, ""); print; exit }'
}

# Physical GPU list visible to a process (prefer ROCR_VISIBLE_DEVICES over HIP).
proc_gpu_env() {
  local p=$1 v
  v=$(proc_env_val "$p" ROCR_VISIBLE_DEVICES || true)
  [ -n "$v" ] || v=$(proc_env_val "$p" HIP_VISIBLE_DEVICES || true)
  [ -n "$v" ] && printf '%s\n' "$v"
}

# Return 0 if two comma-separated GPU lists share at least one GPU index.
gpus_overlap() {
  local b=",${2// /}," g
  for g in ${1//,/ }; do
    [ -n "$g" ] || continue
    case "$b" in *,"$g",*) return 0 ;; esac
  done
  return 1
}

# All PIDs tagged with VLLM_WATCHER_SESSION=$TMUX_SESSION (even orphans under PID 1).
tagged_pids() {
  local f p
  for f in /proc/[0-9]*/environ; do
    [ -r "$f" ] || continue
    if { tr '\0' '\n' <"$f"; } 2>/dev/null | grep -qxF "VLLM_WATCHER_SESSION=${TMUX_SESSION}"; then
      p=${f#/proc/}; p=${p%/environ}
      [ "$p" = "$$" ] || echo "$p"
    fi
  done
}

# All PIDs belonging to OTHER live tmux sessions (so we never kill sibling servers).
other_tmux_pids() {
  local sess pane
  while IFS=$'\t' read -r sess pane; do
    [ -n "${sess:-}" ] && [ -n "${pane:-}" ] || continue
    [ "$sess" = "$TMUX_SESSION" ] && continue
    echo "$pane"
    pstree -p "$pane" 2>/dev/null | grep -o -E '\([0-9]+\)' | tr -d '()' || true
  done < <(tmux list-panes -a -F $'#{session_name}\t#{pane_pid}' 2>/dev/null || true)
}

# Return 0 if PID belongs to another watcher, another tmux session, or other GPUs.
pid_is_foreign() {
  local p=$1 other_pids=$2 tag proc_gpus
  FOREIGN_REASON=""
  tag=$(proc_env_val "$p" VLLM_WATCHER_SESSION || true)
  if [ -n "$tag" ] && [ "$tag" != "$TMUX_SESSION" ]; then
    FOREIGN_REASON="tagged with session '$tag'"
    return 0
  fi
  if [ -n "$other_pids" ] && printf '%s\n' "$other_pids" | grep -qxF "$p"; then
    FOREIGN_REASON="inside another live tmux session"
    return 0
  fi
  proc_gpus=$(proc_gpu_env "$p" || true)
  if [ -n "$proc_gpus" ] && ! gpus_overlap "$proc_gpus" "$ASSIGNED_GPUS"; then
    FOREIGN_REASON="visible GPUs '$proc_gpus' outside '$ASSIGNED_GPUS'"
    return 0
  fi
  return 1
}

# PIDs reported by amd-smi/rocm-smi on ASSIGNED_GPUS with non-zero VRAM.
gpu_pids_raw() {
  local assigned=",${ASSIGNED_GPUS// /},"
  if command -v amd-smi >/dev/null 2>&1 || [ -x /opt/rocm/bin/amd-smi ]; then
    local amd_smi; amd_smi=$(command -v amd-smi || echo /opt/rocm/bin/amd-smi)
    LD_LIBRARY_PATH="$ROCM_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$amd_smi" process 2>/dev/null |
      awk -v gpus="$assigned" '
        /^GPU:[[:space:]]+/ { gpu = $2; pid = ""; next }
        /^[[:space:]]*PID:[[:space:]]+/ { pid = $2; next }
        /^[[:space:]]*VRAM_MEM:[[:space:]]+/ {
          if (pid != "" && ($2 + 0) > 0) {
            if (index(gpus, "," gpu ",")) on_assigned[pid] = 1
            else                          on_other[pid] = 1
          }
          pid = ""
        }
        END {
          for (p in on_assigned) {
            if (!(p in on_other)) print p
          }
        }'
  elif command -v rocm-smi >/dev/null 2>&1; then
    local out; out=$(rocm-smi --showpids 2>/dev/null)
    local g pids=""
    for g in ${ASSIGNED_GPUS//,/ }; do
      pids+=" $(echo "$out" | grep -F "GPU[$g]" | grep -o -E 'PID: [0-9]+' | awk '{print $2}')"
    done
    echo $pids | tr ' ' '\n' | grep -v '^$'
  fi
}

# Filtered GPU PIDs belonging only to this instance (never foreign sessions/GPUs).
gpu_pids() {
  local other_pids p
  other_pids=$(other_tmux_pids | sort -u || true)
  for p in $(gpu_pids_raw | sort -u); do
    [ -n "${p:-}" ] || continue
    case "$p" in ''|0|1|$$|$PPID) continue ;; esac
    pid_is_foreign "$p" "$other_pids" && continue
    echo "$p"
  done
}

# Descendant PIDs of the serve tmux session's pane.
pane_pids() {
  local pane
  pane=$(tmux list-panes -t "=$TMUX_SESSION" -F '#{pane_pid}' 2>/dev/null | head -1)
  [ -n "${pane:-}" ] || return 0
  echo "$pane"
  pstree -p "$pane" 2>/dev/null | grep -o -E '\([0-9]+\)' | tr -d '()' || true
}

stop_server() {
  local pids="" tagged="" all_pids="" p
  if session_alive; then
    local snap="$LOG_DIR/${TMUX_SESSION}_crash_$(date +%Y%m%d_%H%M%S).log"
    tmux capture-pane -pt "=${TMUX_SESSION}:0.0" -S -4000 >"$snap" 2>/dev/null \
      && log "pane snapshot: $snap"
    pids=$(pane_pids)
    tmux kill-session -t "=$TMUX_SESSION" 2>/dev/null && log "killed tmux session '$TMUX_SESSION'"
  fi
  # Also catch any detached/orphaned workers spawned by this serve session.
  tagged=$(tagged_pids)
  all_pids=$(printf '%s\n%s\n' "$pids" "$tagged" | grep -E '^[0-9]+$' | sort -u || true)
  for p in ${all_pids:-}; do
    [ "$p" = "$$" ] && continue
    kill -TERM "$p" 2>/dev/null || true
  done
  [ -n "${all_pids:-}" ] && sleep "$KILL_GRACE"
  for p in ${all_pids:-}; do
    [ "$p" = "$$" ] && continue
    kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null || true
  done
}

cleanup_gpus() {
  if [ "$CLEANUP_GPUS" != "1" ]; then
    log "skipping GPU-wide cleanup (CLEANUP_GPUS=$CLEANUP_GPUS)"
    return 0
  fi
  local other_pids p cmd
  local -a to_kill=()
  other_pids=$(other_tmux_pids | sort -u || true)

  for p in $(gpu_pids_raw | sort -u); do
    [ -n "${p:-}" ] || continue
    case "$p" in ''|0|1|$$|$PPID) continue ;; esac
    cmd=$(ps -p "$p" -o args= 2>/dev/null) || continue
    [ -n "$cmd" ] || continue
    if echo "$cmd" | grep -qiE "$KILL_EXCLUDE_RE"; then
      log "leaving excluded GPU process $p ($cmd)"
      continue
    fi
    if pid_is_foreign "$p" "$other_pids"; then
      log "leaving foreign GPU process $p ($FOREIGN_REASON): $cmd"
      continue
    fi
    log "killing leftover GPU process $p: $cmd"
    kill -TERM "$p" 2>/dev/null || true
    to_kill+=("$p")
  done

  if [ "${#to_kill[@]}" -gt 0 ]; then
    sleep "$KILL_GRACE"
    for p in "${to_kill[@]}"; do
      if kill -0 "$p" 2>/dev/null; then
        log "SIGKILL leftover GPU process $p"
        kill -9 "$p" 2>/dev/null || true
      fi
    done
  else
    log "no leftover GPU processes on GPUs $ASSIGNED_GPUS"
  fi
}

wait_healthy() {
  local deadline=$(( $(date +%s) + STARTUP_TIMEOUT )) code
  while :; do
    if ! session_alive; then
      warn "tmux session died before becoming healthy"
      return 1
    fi
    code=$(health_code)
    if [ "$code" = "200" ]; then
      log "healthy (HTTP 200) after $(( $(date +%s) - SERVER_STARTED_AT ))s"
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      warn "not healthy after ${STARTUP_TIMEOUT}s (last HTTP $code)"
      return 1
    fi
    sleep 5
  done
}

session_uptime() {
  local created
  created=$(tmux display-message -p -t "=$TMUX_SESSION" '#{session_created}' 2>/dev/null)
  if [ -n "${created:-}" ] && [ "$created" -gt 0 ] 2>/dev/null; then
    echo $(( $(date +%s) - created ))
  else
    echo ""
  fi
}

session_healthy() {
  session_alive || return 1
  [ "$(health_code)" = "200" ] || return 1
  deep_probe_ok || return 1
}

start_server() {
  if session_alive; then
    warn "tmux session '$TMUX_SESSION' already exists; refusing to start a second server"
    return 1
  fi
  [ -x "$SERVE_SCRIPT" ] || [ -f "$SERVE_SCRIPT" ] || { warn "serve script not found: $SERVE_SCRIPT"; return 1; }
  rotate_serve_log
  : >>"$SERVE_LOG"
  local cmd
  cmd="env VLLM_WATCHER_SESSION=$(printf '%q' "$TMUX_SESSION") bash $(printf '%q' "$SERVE_SCRIPT") 2>&1 | tee -a $(printf '%q' "$SERVE_LOG")"
  tmux new-session -d -s "$TMUX_SESSION" "$cmd" \
    || { warn "could not create tmux session '$TMUX_SESSION'"; return 1; }
  log "started '$TMUX_SESSION' -> $SERVE_SCRIPT (log: $SERVE_LOG)"
  SERVER_STARTED_AT=$(date +%s)
}

supervise() {
  local backoff=$BACKOFF_MIN code
  SERVER_STARTED_AT=0
  echo $$ >"$PIDFILE"
  trap 'log "signal received; stopping"; on_exit; exit 0' INT TERM
  log "supervising: session=$TMUX_SESSION health=$HEALTH_URL interval=${CHECK_INTERVAL}s"
  log "serve script: $SERVE_SCRIPT | GPUs: $ASSIGNED_GPUS | log: $SERVE_LOG"

  while :; do
    if session_alive; then
      if session_healthy; then
        local age
        age=$(session_uptime)
        SERVER_STARTED_AT=$(( $(date +%s) - ${age:-0} ))
        log "adopted running session '$TMUX_SESSION' (healthy, uptime ${age:-?}s); not restarting it"
      else
        warn "session '$TMUX_SESSION' exists but is unhealthy (HTTP $(health_code)); restarting it"
        stop_server
        cleanup_gpus
        sleep "$FAILURE_SETTLE"
      fi
    fi

    if ! session_alive; then
      if ! start_server; then
        warn "could not start the server; retrying in ${BACKOFF_MAX}s"
        sleep "$BACKOFF_MAX"
        continue
      fi
      if ! wait_healthy || ! deep_probe_ok; then
        stop_server
        cleanup_gpus
        backoff=$(next_backoff "$backoff")
        sleep "$backoff"
        continue
      fi
    fi

    while :; do
      sleep "$CHECK_INTERVAL"
      if ! session_alive; then
        warn "tmux session '$TMUX_SESSION' is gone"
        break
      fi
      code=$(health_code)
      if [ "$code" != "200" ]; then
        warn "health check failed (HTTP $code)"
        break
      fi
      if ! deep_probe_ok; then
        warn "deep probe (1-token completion) failed"
        break
      fi
    done
    backoff=$BACKOFF_MIN

    stop_server
    cleanup_gpus

    local up=$(( $(date +%s) - SERVER_STARTED_AT ))
    if [ "$up" -lt "$FAST_CRASH_WINDOW" ]; then
      local delay
      delay=$(next_backoff "$backoff")
      log "failed after ${up}s; backing off ${backoff}s before the next start"
      sleep "$backoff"
      backoff=$delay
    else
      log "restarting after ${up}s of uptime"
      sleep "$FAILURE_SETTLE"
    fi
  done
}

next_backoff() {
  local b=$1
  echo $(( b * 2 > BACKOFF_MAX ? BACKOFF_MAX : b * 2 ))
}

on_exit() {
  log "shutting down: stopping the serve session"
  stop_server
  rm -f "$PIDFILE"
}

cmd_start() {
  if session_alive; then
    if session_healthy; then
      log "session '$TMUX_SESSION' is already running and healthy; nothing to do"
      return 0
    fi
    warn "session '$TMUX_SESSION' exists but is unhealthy (HTTP $(health_code)); restarting it"
    stop_server
    cleanup_gpus
  fi
  SERVER_STARTED_AT=$(date +%s)
  start_server || return 1
  wait_healthy || exit 1
}

cmd_status() {
  printf 'serve script : %s\n' "$SERVE_SCRIPT"
  printf 'serve session: %s\n' "$(session_alive && echo "up (tmux attach -t $TMUX_SESSION)" || echo down)"
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    printf 'watcher      : running (pid %s, session %s)\n' "$(cat "$PIDFILE")" "$WATCHER_SESSION"
  else
    printf 'watcher      : not running (session %s)\n' "$WATCHER_SESSION"
  fi
  printf 'health       : %s (%s)\n' "$(health_code)" "$HEALTH_URL"
  printf 'assigned gpus: %s\n' "$ASSIGNED_GPUS"
  printf 'tagged pids  : %s\n' "$(tagged_pids | tr '\n' ' ' | sed 's/ $//')"
  printf 'gpu processes: %s\n' "$(gpu_pids | tr '\n' ' ' | sed 's/ $//')"
  if command -v amd-smi >/dev/null 2>&1 || [ -x /opt/rocm/bin/amd-smi ]; then
    LD_LIBRARY_PATH="$ROCM_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$(command -v amd-smi || echo /opt/rocm/bin/amd-smi)" metric --mem-usage 2>/dev/null |
      awk '/^GPU: /{g=$2} /USED_VRAM:/{printf "gpu %s: used %s MiB\n", g, $2}'
  fi
}

cmd_stop() {
  local pid
  if [ -f "$PIDFILE" ] && pid=$(cat "$PIDFILE" 2>/dev/null) && kill -0 "$pid" 2>/dev/null; then
    log "stopping watcher pid $pid"
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
  fi
  tmux has-session -t "=$WATCHER_SESSION" 2>/dev/null && tmux kill-session -t "=$WATCHER_SESSION"
  stop_server
  cleanup_gpus
  rm -f "$PIDFILE"
  log "stopped"
}

case "${CMD:-run}" in
  run|--run)      supervise ;;
  --daemon|-d)
    tmux has-session -t "=$WATCHER_SESSION" 2>/dev/null \
      && die "tmux session '$WATCHER_SESSION' already exists"
    self=$(readlink -f "$0")
    daemon_env="CONFIG_FILE='' "
    for _v in "${_CONFIG_VARS[@]}"; do
      daemon_env+="${_v}=$(printf '%q' "${!_v}") "
    done
    unset _v
    tmux new-session -d -s "$WATCHER_SESSION" \
      "${daemon_env}bash $(printf '%q' "$self") run 2>&1 | tee -a $(printf '%q' "$WATCHER_LOG")"
    sleep 1
    log "supervisor detached in tmux session '$WATCHER_SESSION' (log: $WATCHER_LOG)"
    log "attach with: tmux attach -t $WATCHER_SESSION"
    ;;
  start)          cmd_start ;;
  status)         cmd_status ;;
  stop)           cmd_stop ;;
  -h|--help|help) awk 'NR>1 { if (/^#/) { sub(/^# ?/, ""); print } else exit }' "$0" ;;
  *)              die "unknown command '$CMD' (run|--daemon|start|status|stop|--help)" ;;
esac