#!/bin/bash
#SBATCH --job-name=camp-v6-robust
#SBATCH --partition=rtx-batch
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5%2
#SBATCH --output=logs/camp-v6-robust-%A_%a.out
#SBATCH --error=logs/camp-v6-robust-%A_%a.err
set -euo pipefail
cd "$HOME/PoisonedRAG"
PY="$HOME/envs/camp-b200/bin/python"
export TOKENIZERS_PARALLELISM=false
export PATH="$HOME/envs/camp-b200/bin:$PATH"
[[ -x "$PY" ]]
"$PY" -c 'import torch, transformers, sklearn, accelerate; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda"))'
DATASETS=(nq hotpotqa msmarco)
SURFACES=(original paraphrased)
DATASET="${DATASETS[$((SLURM_ARRAY_TASK_ID / 2))]}"
SURFACE="${SURFACES[$((SLURM_ARRAY_TASK_ID % 2))]}"
"$PY" camp_robustness_v6.py extract \
  --original-dir "$HOME/context-integrity-probes/experiments/controlled_top1_surface" \
  --v6-dir "$HOME/PoisonedRAG/camp_stylematched_v6" \
  --dataset "$DATASET" --surface "$SURFACE" \
  --out "$HOME/PoisonedRAG/camp_robustness_v6/activations/$SURFACE" \
  --max-tokens 1400
