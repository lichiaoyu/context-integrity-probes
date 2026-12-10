#!/bin/bash
#SBATCH --job-name=cross-top1
#SBATCH --partition=b200-batch
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/cross-top1-%A_%a.out
set -euo pipefail
cd "$HOME/PoisonedRAG"
DATASETS=(nq hotpotqa msmarco)
D=${DATASETS[$SLURM_ARRAY_TASK_ID]}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$HOME/envs/camp-b200/bin/python" -u cross_benchmark_top1_eval.py --dataset "$D" --out "cross_top1_${SLURM_ARRAY_JOB_ID}/$D" --seed 42
