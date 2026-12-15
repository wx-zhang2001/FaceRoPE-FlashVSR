#!/usr/bin/env bash
# Four-GPU online training and validation without a feature cache.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FVSR:?set FVSR}" "${CSV:?set CSV to the corrected full manifest}"
: "${FLASH_ROOT:?set FLASH_ROOT}" "${FACE_ROOT:?set FACE_ROOT}"
: "${RUN:?set a fresh RUN directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
python scripts/check_devices.py 4
exec python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
  train_online.py --data-root "$FVSR" --csv "$CSV" \
  --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
  --out "$RUN" --device cuda \
  --max-steps 5000 --frames-per-step 3 --grad-accum 2 \
  --val-every 250 --save-every 250 --val-count 64 --skip-broken "$@"
