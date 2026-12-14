#!/usr/bin/env bash
# Exercise the real distributed trainer without model assets. Use DEVICE=cuda for NCCL.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
device="${DEVICE:-cpu}"
if [[ "$device" == "cuda" ]]; then python scripts/check_devices.py 4; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python make_smoke_cache.py --cache "$tmp/data"
launch=(python -m torch.distributed.run --standalone --nproc-per-node=4 train.py
    --cache "$tmp/data" --device "$device" --grad-accum 2 --save-every 1 --val-every 1
    --negative-prob 0.25)
"${launch[@]}" --max-steps 1 --out "$tmp/run"
"${launch[@]}" --max-steps 2 --out "$tmp/run" --resume "$tmp/run/last.pt"
python test.py --device "$device" --cache "$tmp/data" --checkpoint "$tmp/run/last.pt" --out "$tmp/off" --strength 0
python - "$tmp" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = [json.loads(line) for line in (root/'run/metrics.jsonl').read_text().splitlines()]
assert [r['step'] for r in rows] == [1, 2]
assert all(r['clips_per_step']==8 and r['valid_frames']==24 and r['val_clips']==1 for r in rows)
assert (root/'run/best.pt').is_file()
assert json.loads((root/'off/summary.json').read_text())['change']==0
print('Four-rank training, distributed validation, resume and single-device readback passed.')
PY
