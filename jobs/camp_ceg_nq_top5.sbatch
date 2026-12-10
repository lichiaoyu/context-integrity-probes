#!/bin/bash
#SBATCH --job-name=ceg-nq-top5
#SBATCH --partition=b200-batch
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ceg-nq-top5-%j.out
#SBATCH --error=logs/ceg-nq-top5-%j.err
set -euo pipefail
cd "$HOME/PoisonedRAG"
export PATH="$HOME/envs/camp-b200/bin:$PATH"
export PYTHONUNBUFFERED=1
D="ceg_nq_top5_${SLURM_JOB_ID}"
mkdir "$D"
python -u ceg_nq_top5_retrieve.py --out "$D/matched.jsonl"
python -u ceg_extract_attention_samepass.py --input "$D/matched.jsonl" --outdir "$D/smoke" --model Qwen/Qwen2.5-1.5B-Instruct --passage-chars 650 --limit-pairs 20
python -u ceg_extract_attention_samepass.py --input "$D/matched.jsonl" --outdir "$D/activations" --model Qwen/Qwen2.5-1.5B-Instruct --passage-chars 650 --limit-pairs "$(( $(wc -l < "$D/matched.jsonl") / 2 ))"
python -u cross_benchmark_eval.py --activations "$D/activations/tbg_activations.npy" --metadata "$D/activations/metadata.jsonl" --out "$D/results" --validate-only
python -u cross_benchmark_eval.py --activations "$D/activations/tbg_activations.npy" --metadata "$D/activations/metadata.jsonl" --out "$D/results"
