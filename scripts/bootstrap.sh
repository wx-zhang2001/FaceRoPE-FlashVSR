#!/usr/bin/env bash
# Run in a dedicated Linux Python 3.11 environment with FFmpeg and CUDA toolkit.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FLASH_ROOT:?set FLASH_ROOT to an external FlashVSR_Plus directory}"
for binary in ffmpeg ffprobe nvcc git; do
    command -v "$binary" >/dev/null || { echo "Missing $binary" >&2; exit 1; }
done
revision=b515ffc6dba57fdc9ad84c66cadd87d05f27590a
if [[ ! -e "$FLASH_ROOT" ]]; then
    git clone https://github.com/OpenImagingLab/FlashVSR_Plus.git "$FLASH_ROOT"
    git -C "$FLASH_ROOT" checkout --detach "$revision"
elif [[ "$(git -C "$FLASH_ROOT" rev-parse HEAD)" != "$revision" ]]; then
    echo "Choose a fresh FLASH_ROOT or use the pinned revision $revision" >&2; exit 1
fi
python -m pip install "setuptools<82" wheel ninja
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae
python -m pip check
python -c 'import torch, torchvision, cv2, nvdiffrast.torch, onnxruntime; print(torch.__version__,torch.version.cuda)'
