#!/bin/bash
set -euo pipefail

# Container-aware HTTP launcher for MiniMax-H3-Image (1c, 2c, 4c).
# Resolves weights from MOATGATE_MODEL_PATHS / MOATGATE_CACHE_DIR and bridges
# /health, /v1/images/generations, /v1/images/edits via adapter/h3img_http.py.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
CLEANED=0
cleanup() {
  if [[ "$CLEANED" -eq 1 ]]; then return; fi
  CLEANED=1
  trap - TERM INT EXIT
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  echo "MOATGATE_CLOSED"
}
trap cleanup TERM INT EXIT

export H3IMG_IN_CONTAINER="$IN_CONTAINER"
export H3IMG_CARDS="$CARDS"
export SERVE_HOST="127.0.0.1"
export SERVE_PORT="$PORT"
export H3IMG_ROOT="${H3IMG_ROOT:-/opt/h3img}"
export H3IMG_CACHE_DIR="${MOATGATE_CACHE_DIR:-/mnt/nvme/h3img/cache}"

"$PY_BIN" -u "${SCRIPT_DIR}/h3img_http.py" &
CHILD_PID=$!
wait "$CHILD_PID"
CHILD_PID=""
