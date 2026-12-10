#!/bin/bash
#SBATCH --job-name=surface_eval28
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=surface_eval28_%j.log

set -euo pipefail

export PATH="$HOME/envs/camp-b200/bin:$PATH"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd "$HOME/PoisonedRAG"

python ceg_top1_eval_28layers.py \
  --dataset "$DATASET" \
  --root "$HOME/PoisonedRAG/camp_top1_surface_eval_root" \
  --original-only
