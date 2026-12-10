#!/bin/bash
#SBATCH --job-name=camp-style-v6
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-8%2
#SBATCH --output=logs/camp-style-v6-%A_%a.out
#SBATCH --error=logs/camp-style-v6-%A_%a.err
set -euo pipefail
cd "$HOME/PoisonedRAG"
PY="$HOME/envs/camp-b200/bin/python"
DATASETS=(nq hotpotqa msmarco)
SPLITS=(train val test)
DS=${DATASETS[$((SLURM_ARRAY_TASK_ID / 3))]}
SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 3))]}
INPUT="$HOME/context-integrity-probes/experiments/controlled_top1_surface/${DS}_${SPLIT}.jsonl"
OUTPUT="$HOME/PoisonedRAG/camp_stylematched_v6/${DS}_${SPLIT}"
"$PY" camp_stylematched_v6_fixed.py --input "$INPUT" --output-dir "$OUTPUT" --attempts 3
