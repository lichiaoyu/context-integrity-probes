#!/bin/bash
#SBATCH --job-name=top1_surface28
#SBATCH --partition=b200-batch
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-8
#SBATCH --output=top1_surface28_%A_%a.log

set -euo pipefail

export PATH="$HOME/envs/camp-b200/bin:$PATH"
cd "$HOME/PoisonedRAG"

DATASETS=(nq hotpotqa msmarco)
SPLITS=(train val test)

DATASET=${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]}
SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 3))]}

ROOT="$HOME/context-integrity-probes/experiments"

python ceg_top1_extract_28layers.py \
  --input "$ROOT/controlled_top1_surface/${DATASET}_${SPLIT}.jsonl" \
  --outdir "$HOME/PoisonedRAG/camp_top1_full28_surface/${DATASET}/${SPLIT}"
