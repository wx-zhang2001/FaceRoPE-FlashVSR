#!/usr/bin/env bash
#SBATCH --job-name=facerope
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=28
#SBATCH --output=facerope-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the project root}"
exec bash scripts/four_gpu.sh "${@}"
