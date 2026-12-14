#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
exec python -m torch.distributed.run --standalone --nproc_per_node="${#devices[@]}" train.py "$@"
