#!/usr/bin/env bash
# Complete small real-data run, all filesystem locations supplied through the environment.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CACHE:?}" "${RUN:?}" "${FVSR:?}" "${FLASH_ROOT:?}" "${FACE_ROOT:?}" "${LR_VIDEO:?}" "${REF_IMAGE:?}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
python scripts/check_devices.py 4
python check_setup.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" --load
DEVICE=cuda bash scripts/smoke_ddp.sh
python verify_gpu.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
    --input-video "$LR_VIDEO" --reference-image "$REF_IMAGE" --frames 17 --scale 4
for split in train val test; do
    bash scripts/four_gpu.sh prepare "$split" --limit "${LIMIT:-16}"
done
python oracle.py --cache "$CACHE" --limit 1 --steps 10 --out "${RUN}-oracle.json"
bash scripts/four_gpu.sh train --max-steps "${STEPS:-20}" --val-every 5 --save-every 5
python test.py --cache "$CACHE" --checkpoint "$RUN/best.pt" --out "$RUN/eval"
python test.py --cache "$CACHE" --checkpoint "$RUN/best.pt" --out "$RUN/off" --strength 0
python test.py --cache "$CACHE" --checkpoint "$RUN/best.pt" --out "$RUN/wrong" --wrong-reference
bash scripts/infer_one.sh "$LR_VIDEO" "$REF_IMAGE" "$RUN/guided.mp4" --png-dir "$RUN/guided_png"
