#!/usr/bin/env bash
# Smoke the training chain with existing FVSR media. Never call make_smoke_cache.py.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FLASH_ROOT:?set FLASH_ROOT}" "${FACE_ROOT:?set FACE_ROOT}" \
  "${FVSR:?set FVSR to the existing dataset root}" \
  "${CACHE:?set a fresh CACHE directory}" "${RUN:?set a fresh RUN directory}"

DEVICE="${DEVICE:-cuda:0}"
CSV="${CSV:-$FVSR/face_ref_pairs_100k.csv}"
TRAIN_CLIPS="${TRAIN_CLIPS:-2}"
VAL_CLIPS="${VAL_CLIPS:-1}"
TEST_CLIPS="${TEST_CLIPS:-2}"
HEIGHT="${HEIGHT:-768}"
WIDTH="${WIDTH:-1344}"
FRAMES="${FRAMES:-9}"
SCALE="${SCALE:-4}"
MANIFEST="$RUN/existing_pairs.csv"

python scripts/select_existing_pairs.py --data-root "$FVSR" --csv "$CSV" \
  --output "$MANIFEST" --train "$TRAIN_CLIPS" --val "$VAL_CLIPS" --test "$TEST_CLIPS"
python check_setup.py --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
  --device "$DEVICE" --load

common=(--data-root "$FVSR" --csv "$MANIFEST" --cache "$CACHE"
  --height "$HEIGHT" --width "$WIDTH" --num-frames "$FRAMES" --scale "$SCALE")
# Diagnostic frames only: this does not create a replacement source dataset.
python prepare_data.py "${common[@]}" --split train --preflight --limit 0
for split in train val test; do
  python prepare_data.py "${common[@]}" --split "$split" --device "$DEVICE" --limit 0
done

python train.py --device "$DEVICE" --cache "$CACHE" --out "$RUN/train" \
  --max-steps 2 --save-every 1 --val-every 1 --val-count 1
python train.py --device "$DEVICE" --cache "$CACHE" --out "$RUN/train" \
  --max-steps 3 --save-every 1 --val-every 1 --val-count 1 --resume "$RUN/train/last.pt"
python test.py --device "$DEVICE" --cache "$CACHE" --checkpoint "$RUN/train/last.pt" --out "$RUN/eval"
python test.py --device "$DEVICE" --cache "$CACHE" --checkpoint "$RUN/train/last.pt" \
  --out "$RUN/wrong" --wrong-reference
python test.py --device "$DEVICE" --cache "$CACHE" --checkpoint "$RUN/train/last.pt" \
  --out "$RUN/off" --strength 0
python oracle.py --device "$DEVICE" --cache "$CACHE" --split val \
  --limit 1 --steps 2 --out "$RUN/oracle.json"

# End-to-end 4x inference. The LR probe is derived from an existing selected video;
# it is a diagnostic artifact, not a replacement or regenerated source dataset.
mapfile -t INFER_MEDIA < <(python - "$MANIFEST" "$FVSR" <<'PY'
import csv
from pathlib import Path
import sys
with Path(sys.argv[1]).open(encoding='utf-8', newline='') as handle:
    row = next(csv.DictReader(handle))
root = Path(sys.argv[2])
print((root / row['output_video']).resolve())
print((root / row['reference_images'].split(';')[0]).resolve())
PY
)
INFER_LR="$RUN/infer_input_lr.mp4"
ffmpeg -hide_banner -loglevel error -n -i "${INFER_MEDIA[0]}" \
  -frames:v "$FRAMES" -an -vf "scale=iw/$SCALE:ih/$SCALE:flags=bicubic" \
  -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p "$INFER_LR"
python infer.py --device "$DEVICE" --flash-root "$FLASH_ROOT" --face-root "$FACE_ROOT" \
  --checkpoint "$RUN/train/last.pt" --input-video "$INFER_LR" \
  --reference-image "${INFER_MEDIA[1]}" --output "$RUN/guided.mp4" \
  --scale "$SCALE" --limit "$FRAMES" --decode-every 4 --png-dir "$RUN/guided_png"

python - "$RUN" "$TEST_CLIPS" "$FRAMES" "$SCALE" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
expected = int(sys.argv[2])
frames = int(sys.argv[3])
scale = int(sys.argv[4])
off = json.loads((run / 'off/summary.json').read_text())
normal = json.loads((run / 'eval/summary.json').read_text())
wrong = json.loads((run / 'wrong/summary.json').read_text())
guided = json.loads((run / 'guided.mp4.json').read_text())
assert off['change'] == 0, f"zero-strength changed the baseline: {off['change']}"
assert off['checkpoint_step'] == 3, off['checkpoint_step']
assert normal['clips'] == expected and wrong['clips'] == expected
assert (run / 'train/best.pt').is_file() and (run / 'train/last.pt').is_file()
assert (run / 'oracle.json').is_file()
assert (run / 'guided.mp4').is_file() and guided['frames'] == frames
assert guided['reference_count'] == 1 and guided['faces_updated'] > 0
assert len(list((run / 'guided_png').glob('*.png'))) == frames
import cv2
probe = cv2.VideoCapture(str(run / 'infer_input_lr.mp4'))
lr_size = (int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT)))
probe.release()
assert (guided['width'], guided['height']) == (lr_size[0] * scale, lr_size[1] * scale)
print('Existing-media smoke passed: extraction, training, resume, controls, Oracle and 4x inference.')
print('This validates the pipeline only; it is not a restoration-quality claim.')
PY
