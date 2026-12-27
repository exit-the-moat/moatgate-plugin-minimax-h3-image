#!/bin/bash
# Safe single-card container runner for MiniMax-H3-Image helper jobs (TE, ViT, Venc).
# Usage: run_card.sh <card_id> <script_path> <tag> [script args...]
set -euo pipefail

CARD="$1"
SCRIPT="$2"
TAG="$3"
shift 3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${H3IMG_WORK_DIR:-${H3IMG_CACHE_DIR:-/data/cache/minimax-h3-image}}"
LOCK_DIR="${MOATGATE_LOCK_DIR:-/var/run/moatgate}"
MODEL_DIR="${H3IMG_DIR:-${MOATGATE_WEIGHTS_DIR:-/data/models/hf/MiniMaxAI/MiniMax-H3-Image@main}}"

IMG="${H3IMG_IMAGE:-ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af}"
H="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"
MEM="${MEM:-40g}"

# Acquire lock only if caller hasn't already locked this card (H3IMG_LOCKED_CARDS)
OWN_LOCK=0
if [[ ",${H3IMG_LOCKED_CARDS:-}," != *",${CARD},"* ]]; then
  mkdir -p "$LOCK_DIR"
  LK="${LOCK_DIR}/card${CARD}.lock"
  if ! mkdir "$LK" 2>/dev/null; then
    echo "ERROR: card${CARD} is locked by $(cat "$LK/owner" 2>/dev/null || echo unknown)" >&2
    exit 1
  fi
  echo "h3img-${TAG} $(date +%H:%M:%S) pid=$$" > "$LK/owner"
  OWN_LOCK=1
  trap 'rm -rf "${LOCK_DIR}/card${CARD}.lock"' EXIT INT TERM
fi

mkdir -p "${WORK_DIR}/jit" "${WORK_DIR}/logs" "${WORK_DIR}/tmp"

ARGS_Q=""
for a in "$@"; do
  ARGS_Q+=" $(printf '%q' "$a")"
done

podman run --rm --name "h3img-${TAG}-$$-$(date +%s)" \
  --device /dev/tenstorrent \
  -e "TT_VISIBLE_DEVICES=${CARD}" \
  -e "TT_LOGGER_LEVEL=Error" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "TT_METAL_HOME=${H}" \
  -e "ARCH_NAME=blackhole" \
  -e "HF_HUB_OFFLINE=1" \
  -e "TRANSFORMERS_OFFLINE=1" \
  -e "TT_METAL_CACHE=/work/jit" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  -e "H3IMG_DIR=/models/minimax-h3-image" \
  --security-opt=label=disable --ipc=host \
  --memory="$MEM" --memory-swap="$MEM" \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v /dev/shm:/dev/shm \
  -v "${ENGINE_DIR}:/work/engine:ro" \
  -v "${WORK_DIR}/jit:/work/jit" \
  -v "${WORK_DIR}/logs:/home/container_app_user/logs" \
  -v "${WORK_DIR}/tmp:/tmp" \
  -v "${WORK_DIR}:${WORK_DIR}" \
  -v "${MODEL_DIR}:/models/minimax-h3-image:ro" \
  -w "${WORK_DIR}" --user root --entrypoint /bin/bash "$IMG" \
  -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=/work/engine:${H}:${H}/ttnn:/work/engine/pylib; python3 -u ${SCRIPT}${ARGS_Q}"
