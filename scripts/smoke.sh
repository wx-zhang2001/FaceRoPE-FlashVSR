#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c "import torch, torchvision; print('torch', torch.__version__)"
python -m unittest discover -s tests -v
root="$(mktemp -d)"
trap 'rm -rf "$root"' EXIT
echo "Temporary test directory: $root"
python make_smoke_cache.py --cache "$root/data"
python train.py --device cpu --cache "$root/data" --out "$root/run" --max-steps 2 --save-every 1 --val-every 1
python train.py --device cpu --cache "$root/data" --out "$root/run" --max-steps 3 --resume "$root/run/last.pt"
python test.py --device cpu --cache "$root/data" --checkpoint "$root/run/last.pt" --out "$root/eval"
python test.py --device cpu --cache "$root/data" --checkpoint "$root/run/last.pt" --out "$root/wrong" --wrong-reference
python test.py --device cpu --cache "$root/data" --checkpoint "$root/run/last.pt" --out "$root/off" --strength 0
python oracle.py --device cpu --cache "$root/data" --steps 2 --out "$root/oracle.json"
python - "$root/off/summary.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
assert s['change']==0 and s['checkpoint_step']==3
print('Passed smoke check on synthetic data. No production quality claim.')
PY
