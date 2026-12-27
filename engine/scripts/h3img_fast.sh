#!/bin/bash
# Safe multi-card launcher for MiniMax-H3-Image DiT + 2D ViT VAE on Blackhole p150a.
# Usage:
#   h3img_fast.sh --cards 0|0,1|0,1,2,3 --bundle b.pt --out out.png \
#                 [--mode loop|prof|pcc-blocks|pcc-step] [--ref-dump ref.pt] [--no-vae] \
#                 [--cache <cache_dir>/dit_bf8] [--vae-batch 16] [--steps 6]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${H3IMG_WORK_DIR:-${H3IMG_CACHE_DIR:-/data/cache/minimax-h3-image}}"
LOCK_DIR="${MOATGATE_LOCK_DIR:-/var/run/moatgate}"
MODEL_DIR="${H3IMG_DIR:-${MOATGATE_WEIGHTS_DIR:-/data/models/hf/MiniMaxAI/MiniMax-H3-Image@main}}"

IMG="${H3IMG_IMAGE:-ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af}"
H="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"
OWNER="${OWNER:-h3img}"
CARDS_REQ="0"
BUNDLE=""
OUT_PATH=""
MODE="loop"
REF_DUMP=""
DO_VAE=1
DIT_CACHE="${WORK_DIR}/dit_bf8"
VAE_CACHE="${WORK_DIR}/vae_bf8"
VAE_BATCH="${H3_VAE_BATCH:-16}"
VAE_FID="${H3_VAE_FID:-lofi}"
STEPS="6"
BLOCKS="50"
MEM="${MEM:-44g}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cards|-c)     CARDS_REQ="$2"; shift 2;;
    --bundle)       BUNDLE="$2"; shift 2;;
    --out|-o)       OUT_PATH="$2"; shift 2;;
    --mode|-m)      MODE="$2"; shift 2;;
    --ref-dump)     REF_DUMP="$2"; shift 2;;
    --no-vae)       DO_VAE=0; shift;;
    --cache)        DIT_CACHE="$2"; shift 2;;
    --vae-cache)    VAE_CACHE="$2"; shift 2;;
    --vae-batch)    VAE_BATCH="$2"; shift 2;;
    --steps)        STEPS="$2"; shift 2;;
    --blocks)       BLOCKS="$2"; shift 2;;
    --mem)          MEM="$2"; shift 2;;
    *) echo "Unknown arg: $1" >&2; exit 2;;
  esac
done

[[ -n "$BUNDLE" && -n "$OUT_PATH" ]] || { echo "ERROR: --bundle and --out required" >&2; exit 2; }

IFS=',' read -ra SEL_CARDS <<< "$CARDS_REQ"
NCARDS=${#SEL_CARDS[@]}
ACQUIRED=()
cleanup() {
  for c in "${ACQUIRED[@]}"; do
    rm -rf "${LOCK_DIR}/card${c}.lock"
  done
}
trap cleanup EXIT INT TERM

mkdir -p "$LOCK_DIR"
for c in "${SEL_CARDS[@]}"; do
  lk="${LOCK_DIR}/card${c}.lock"
  if mkdir "$lk" 2>/dev/null; then
    echo "${OWNER} $(date +%H:%M:%S) pid=$$" > "$lk/owner"
    ACQUIRED+=("$c")
  else
    echo "ERROR: card${c} locked by $(cat "$lk/owner" 2>/dev/null || echo unknown)" >&2
    exit 1
  fi
done

CARDS_CSV=$(IFS=','; echo "${SEL_CARDS[*]}")
SP=$NCARDS
MGD=""
SP_LINKS=1
SP_TOPO="linear"
if [[ "$NCARDS" == "2" ]]; then
  if [[ "${H3_2C_CABLES:-2}" == "2" ]]; then
    MGD="/work/engine/mgd/mgd_1x2_2cable.textproto"
    SP_LINKS=4
  else
    MGD="/work/engine/mgd/p150_x2_1cable_mesh_graph_descriptor.textproto"
    SP_LINKS=2
  fi
elif [[ "$NCARDS" == "4" ]]; then
  MGD="/work/engine/mgd/mgd_1x4_ring_relaxed.textproto"
  SP_LINKS=2
  SP_TOPO="${H3_SP_TOPOLOGY:-linear}"
elif [[ "$NCARDS" != "1" ]]; then
  echo "ERROR: Unsupported card count $NCARDS" >&2; exit 2
fi

mkdir -p "${WORK_DIR}/jit" "${WORK_DIR}/logs" "${WORK_DIR}/tmp" "$DIT_CACHE" "$VAE_CACHE" "$(dirname "$OUT_PATH")"

run_container() {
  local extra_env=("$@")
  local cmd="${extra_env[-1]}"
  unset 'extra_env[-1]'
  podman run --rm --name "h3img-$$-$(date +%s)" \
    --device /dev/tenstorrent \
    -e "TT_VISIBLE_DEVICES=${CARDS_CSV}" \
    -e "TT_LOGGER_LEVEL=Error" \
    -e "TT_METAL_INSPECTOR=0" \
    -e "TT_METAL_HOME=${H}" \
    -e "ARCH_NAME=blackhole" \
    -e "HF_HUB_OFFLINE=1" \
    -e "TRANSFORMERS_OFFLINE=1" \
    -e "TT_METAL_CACHE=/work/jit" \
    -e "PYTHONDONTWRITEBYTECODE=1" \
    -e "H3IMG_DIR=/models/minimax-h3-image" \
    "${extra_env[@]}" \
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
    -v "$(dirname "$BUNDLE"):$(dirname "$BUNDLE")" \
    -v "$(dirname "$OUT_PATH"):$(dirname "$OUT_PATH")" \
    -w "${WORK_DIR}" --user root --entrypoint /bin/bash "$IMG" \
    -c "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=/work/engine:${H}:${H}/ttnn:/work/engine/pylib; ${cmd}"
}

LAT_OUT="${OUT_PATH%.png}_latents.pt"
REF_ARG=""
[[ -n "$REF_DUMP" ]] && REF_ARG="--ref-dump ${REF_DUMP}"

DIT_ENV=(
  -e "H3_SP=${SP}"
  -e "H3_SP_LINKS=${SP_LINKS}"
  -e "H3_SP_TOPOLOGY=${SP_TOPO}"
  -e "H3_SP_ATTN=${H3_SP_ATTN:-ag}"
  -e "H3_SP_SHARD_J=${H3_SP_SHARD_J:-auto}"
  -e "H3_SP_FUSE_KV_AG=${H3_SP_FUSE_KV_AG:-0}"
  -e "H3_FAST_NONSDPA=${H3_FAST_NONSDPA:-1}"
  -e "H3_PRELOAD_MODS=${H3_PRELOAD_MODS:-1}"
  -e "H3_FUSE_FFN_RMS=${H3_FUSE_FFN_RMS:-0}"
  -e "H3_PACK_VJ=${H3_PACK_VJ:-1}"
  -e "H3_FF1_ACT_BF8=${H3_FF1_ACT_BF8:-1}"
  -e "H3_CUSTOM_FA=${H3_CUSTOM_FA:-1}"
  -e "H3_FA_MCAST=${H3_FA_MCAST:-auto}"
  -e "H3_FA_QT=${H3_FA_QT:-8}"
  -e "H3_FA_KT=${H3_FA_KT:-auto}"
  -e "H3_FA_EXP_APPROX=${H3_FA_EXP_APPROX:-1}"
  -e "H3_SDPA_SPARSE=${H3_SDPA_SPARSE:-0}"
  -e "H3_SDPA_SPARSE_MODE=${H3_SDPA_SPARSE_MODE:-col2}"
  -e "H3_SDPA_SPARSE_FIRST_BLK=${H3_SDPA_SPARSE_FIRST_BLK:-1}"
  -e "H3_SDPA_SPARSE_LAST_BLK=${H3_SDPA_SPARSE_LAST_BLK:-49}"
  -e "H3_MM_FID=${H3_MM_FID:-lofi}"
  -e "H3_SDPA_FID=${H3_SDPA_FID:-lofi}"
  -e "H3_QKV_BF8=${H3_QKV_BF8:-1}"
  -e "H3_KCHUNK=${H3_KCHUNK:-512}"
  -e "H3_WDTYPE=${H3_WDTYPE:-bf8}"
  -e "H3_FFN_WDTYPE=${H3_FFN_WDTYPE:-}"
  -e "H3_PROF=${H3_PROF:-0}"
  -e "H3_PROF_BLOCKS=${H3_PROF_BLOCKS:-4}"
  -e "H3_TRACE=${H3_TRACE:-0}"
  -e "H3_TRACE_MB=${H3_TRACE_MB:-0}"
  -e "H3_CACHE_RO=${H3_CACHE_RO:-}"
)
[[ -n "$MGD" ]] && DIT_ENV+=(-e "TT_MESH_GRAPH_DESC_PATH=${MGD}")

DIT_CMD="python3 -u /work/engine/pylib/h3img_run.py --mode ${MODE} --blocks ${BLOCKS} --steps ${STEPS} --bundle ${BUNDLE} --cache ${DIT_CACHE} --out ${LAT_OUT} ${REF_ARG}"
echo "[h3img_fast] cards=${CARDS_CSV} sp=${SP} mode=${MODE} cache=${DIT_CACHE}"

dit_rc=0
run_container "${DIT_ENV[@]}" "$DIT_CMD" || dit_rc=$?

if [[ "$SP" -gt 1 ]]; then
  echo "[h3img_fast] Post-ethernet teardown: resetting cards ${SEL_CARDS[*]}..."
  tt-smi -r "${SEL_CARDS[@]}"
  sleep 3
fi
[[ "$dit_rc" -eq 0 ]] || exit "$dit_rc"

if [[ "$MODE" == "loop" && "$DO_VAE" == "1" ]]; then
  VAE_CMD="python3 -u /work/engine/pylib/h3img_vae_tt.py --bundle ${BUNDLE} --latents ${LAT_OUT} --out ${OUT_PATH} --cache ${VAE_CACHE} --fast --fidelity ${VAE_FID} --batch ${VAE_BATCH} --cards ${CARDS_CSV}"
  run_container "$VAE_CMD"
fi
