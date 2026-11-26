#!/usr/bin/env bash
# Start the explodinator dev stack: TRELLIS (:8101), parts/SAM (:8102) if their venvs exist, then Next dev (:3000).
# Ctrl-C stops everything this script started.
# Env: PORT (web, default 3000), SKIP_ML=1 (web only), EXPLODINATOR_* from the repo-root .env.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/.env" ]]; then
  set -a; source "$ROOT/.env"; set +a
fi
TRELLIS_URL="${EXPLODINATOR_TRELLIS_URL:-http://127.0.0.1:8101}"
PARTS_URL="${EXPLODINATOR_PARTS_URL:-http://127.0.0.1:8102}"
WEB_PORT="${PORT:-3000}"
LOG_DIR="$ROOT/data/logs"
mkdir -p "$LOG_DIR"

# bash 3.2 compatible (macOS /bin/bash): plain space-separated pid list.
PIDS=""
WEB_PID=""
CLEANED=0
cleanup() {
  [[ "$CLEANED" == "1" ]] && return
  CLEANED=1
  echo
  echo "[dev] stopping…"
  for pid in $PIDS; do
    # kill the whole process group of each child (uvicorn workers, next's children)
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  done
  sleep 1
  for pid in $PIDS; do
    kill -KILL -- "-$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  echo "[dev] stopped"
}
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap cleanup EXIT

# Run a command in its own process group so cleanup can kill its descendants.
start() {
  local name="$1"; shift
  local log="$LOG_DIR/$name.log"
  echo "[dev] starting $name → $log"
  set -m
  ( exec "$@" ) >>"$log" 2>&1 &
  set +m
  PIDS="$PIDS $!"
}

up() { curl -fsS --max-time 2 "$1/health" >/dev/null 2>&1; }

start_ml() {
  local name="$1" url="$2"
  local py="$ROOT/ml/$name/.venv/bin/python" server="$ROOT/ml/$name/server.py"
  if up "$url"; then
    echo "[dev] $name already running at $url (not starting another)"
  elif [[ -x "$py" && -f "$server" ]]; then
    start "$name" "$py" "$server"
  else
    echo "[dev] WARNING: skipping $name: missing $( [[ -x "$py" ]] || echo "$py " )$( [[ -f "$server" ]] || echo "$server")" >&2
  fi
}

if [[ ! -x "$ROOT/ml/isolate-swift/.build/release/fgmask" ]]; then
  echo "[dev] building fgmask (Swift)…"
  (cd "$ROOT/ml/isolate-swift" && swift build -c release) || echo "[dev] WARNING: fgmask build failed; Isolate step will not work" >&2
fi

if [[ "${SKIP_ML:-0}" == "1" ]]; then
  echo "[dev] SKIP_ML=1: not starting ML servers"
else
  start_ml trellis "$TRELLIS_URL"
  start_ml parts "$PARTS_URL"
fi

if [[ ! -d "$ROOT/web/node_modules" ]]; then
  echo "[dev] installing web deps…"
  npm --prefix "$ROOT/web" install
fi
echo "[dev] starting web on :$WEB_PORT (log also in terminal)"
set -m
( cd "$ROOT/web" && exec npm run dev -- --port "$WEB_PORT" ) &
set +m
WEB_PID=$!
PIDS="$PIDS $WEB_PID"

# Health-check loop: report when each service comes up / goes down.
check() {
  local name="$1" url="$2" s prev
  if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then s=up; else s=down; fi
  eval "prev=\${STATE_$name:-}"
  if [[ "$prev" != "$s" ]]; then
    eval "STATE_$name=$s"
    echo "[dev] $name is $s ($url)"
  fi
}
while true; do
  check web "http://127.0.0.1:$WEB_PORT/api/health"
  check trellis "$TRELLIS_URL/health"
  check parts "$PARTS_URL/health"
  # exit if the web server died
  if ! kill -0 "$WEB_PID" 2>/dev/null; then
    echo "[dev] web server exited" >&2
    exit 1
  fi
  sleep 5
done
