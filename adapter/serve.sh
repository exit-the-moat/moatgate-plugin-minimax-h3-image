#!/bin/bash
set -euo pipefail

# Container-aware HTTP launcher for MiniMax-H3-Image (1c, 2c, 4c).
# Resolves weights from MOATGATE_MODEL_PATHS / MOATGATE_CACHE_DIR and bridges
# /health, /v1/images/generations, /v1/images/edits via adapter/h3img_http.py.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
IN_CONTAINER=0
if [[ -f /run/.containerenv || -f /.dockerenv ]]; then
  IN_CONTAINER=1
fi

CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0}}"
PORT="${MOATGATE_BACKEND_PORT:-8093}"
PY_BIN=""
for cand in \
  "${H3IMG_PYTHON:-}" \
  "/home/container_app_user/tt-metal/python_env/bin/python3" \
  "/opt/venv/bin/python3" \
  "/opt/moatgate/venv/bin/python3" \
  "$(command -v python3 || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    PY_BIN="$cand"
    break
  fi
done
if [[ -z "$PY_BIN" ]]; then
  echo "No Python interpreter found for minimax-h3-image" >&2
  exit 3
fi

CHILD_PID=""
CHILD_RC=1
STOP_SIGNALLED=0
CLEANED=0
on_signal() {
  STOP_SIGNALLED=1
  cleanup 0
  exit "$CHILD_RC"
}
cleanup() {
  local exit_rc="${1:-$?}"
  if [[ "$CLEANED" -eq 1 ]]; then return; fi
  CLEANED=1
  trap - TERM INT EXIT
  local clean=0
  if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
    if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -TERM "$CHILD_PID" 2>/dev/null || true
      CHILD_RC=0
      wait "$CHILD_PID" 2>/dev/null || CHILD_RC=$?
      if [[ "$CHILD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$CHILD_RC" -eq 0 ]]; then
      clean=1
    fi
  elif [[ "$exit_rc" -eq 0 && "$CHILD_RC" -eq 0 ]]; then
    clean=1
  fi
  if [[ "$clean" -eq 1 ]]; then
    echo "MOATGATE_CLOSED"
  fi
}
trap on_signal TERM INT
trap 'cleanup $?' EXIT

export H3IMG_IN_CONTAINER="$IN_CONTAINER"
export H3IMG_CARDS="$CARDS"
export SERVE_HOST="127.0.0.1"
export SERVE_PORT="$PORT"
export H3IMG_ROOT="${H3IMG_ROOT:-${PLUGIN_DIR}/engine}"
export H3IMG_CACHE_DIR="${MOATGATE_CACHE_DIR:-${H3IMG_CACHE_DIR:-/data/cache/minimax-h3-image}}"

"$PY_BIN" -u "${SCRIPT_DIR}/h3img_http.py" &
CHILD_PID=$!
CHILD_RC=0
wait "$CHILD_PID" || CHILD_RC=$?
CHILD_PID=""
exit "$CHILD_RC"
