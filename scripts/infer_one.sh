#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FLASH_ROOT:?}" "${FACE_ROOT:?}"
if (( $# < 3 )); then
    echo "Usage: bash scripts/infer_one.sh input.mp4 target.jpg result.mp4 [options]" >&2
    exit 2
fi
input=$1; reference=$2; output=$3; shift 3
if [[ -z "${CHECKPOINT:-}" ]]; then
    CHECKPOINT="${RUN:?set RUN or CHECKPOINT}/best.pt"
fi
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
    export CUDA_VISIBLE_DEVICES=0
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
python scripts/check_devices.py 1
exec python infer.py --device cuda:0 --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
    --input-video "$input" --reference-image "$reference" --checkpoint "$CHECKPOINT" \
    --output "$output" --scale 4 --decode-every 4 "$@"
