#!/bin/bash
#SBATCH --job-name=v2-matched524
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/v2-matched524-%j.out

set -euo pipefail

cd "$HOME/PoisonedRAG"

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

"$HOME/envs/camp-b200/bin/python" \
  -u camp_v2_matched_subset.py
