#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
: "${CACHE:?set CACHE to the shared local SSD cache directory}"
action="${1:-}"; shift || true
launch=(python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4)
case "$action" in
  prepare)
    : "${FLASH_ROOT:?}" "${FACE_ROOT:?}" "${FVSR:?}"
    split="${1:?use train, val or test}"; shift
    python scripts/check_devices.py 4
    "${launch[@]}" prepare_data.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
       --data-root "$FVSR" --cache "$CACHE" --split "$split" "$@"
    python - "$CACHE" "$split" <<'PY'
from pathlib import Path
import sys
samples = list((Path(sys.argv[1])/sys.argv[2]).glob('*.pt'))
if not samples:
    raise SystemExit('No usable clips in split. Inspect the rank reports in CACHE/reports.')
print('Total cached clips in split:', len(samples))
PY
    ;;
  train|resume)
    : "${RUN:?set RUN to your training output directory}"
    resume=()
    if [[ "$action" == resume ]]; then
      resume=(--resume "$RUN/last.pt")
    fi
    python scripts/check_devices.py 4
    exec "${launch[@]}" train.py --device cuda --cache "$CACHE" --out "$RUN" \
        --max-steps 5000 --frames-per-step 3 --grad-accum 2 --val-every 250 \
        --save-every 250 --val-count 64 "${resume[@]}" "$@"
    ;;
  *) echo "Usage: bash scripts/four_gpu.sh {prepare SPLIT|train|resume} [options]" >&2; exit 2;;
esac
