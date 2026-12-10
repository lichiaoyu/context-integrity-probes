#!/bin/bash
#SBATCH --job-name=surface_cpu28
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-8%3
#SBATCH --output=surface_cpu28_%A_%a.log

set -euo pipefail
export PATH="$HOME/envs/camp-b200/bin:$PATH"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd "$HOME/PoisonedRAG"

DATASETS=(nq hotpotqa msmarco)
SPLITS=(train val test)

DATASET=${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]}
SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 3))]}

INPUT="$HOME/context-integrity-probes/experiments/controlled_top1_surface/${DATASET}_${SPLIT}.jsonl"
OUTDIR="camp_top1_cpu28_surface/${DATASET}/${SPLIT}"

echo "Running Surface: $DATASET $SPLIT"

python ceg_top1_extract_28layers_cpu.py \
  --input "$INPUT" \
  --outdir "$OUTDIR"

echo "COMPLETED: Surface $DATASET $SPLIT"
