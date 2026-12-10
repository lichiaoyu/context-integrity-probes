#!/bin/bash
#SBATCH --job-name=cross-msmarco
#SBATCH --partition=b200-batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=cross-msmarco-%j.out
set -euo pipefail
cd "$HOME/PoisonedRAG"
"$HOME/envs/camp-b200/bin/python" -u cross_benchmark_eval.py --activations camp_ceg_successful_attention/tbg_activations.npy --metadata camp_ceg_successful_attention/metadata.jsonl --out "cross_msmarco_${SLURM_JOB_ID}"
