# Reproduction notes

## Environment

The observed AICR environment uses Python 3.11.17. See `requirements-aicr.txt` for selected installed package versions. GPU builds and package indexes must be selected for the target platform. The snapshot is not a verified fresh-install specification.

From the repository root, make the original flat module imports available:

```bash
export PYTHONPATH="$(find "$PWD/scripts" -type d | paste -sd: -):${PYTHONPATH:-}"
```

Inspect each script's CLI and historical job before execution. Adapt hard-coded paths, input directories, Python interpreter and Slurm settings. Do not launch GPU training on a login node.

## Data mapping

Original Top-1 inputs: `experiments/controlled_top1_surface/`. Basic rewrites: `experiments/style_basic_v2/`. Strict rewrites: `experiments/style_strict_v6/<dataset>_<split>/accepted.all_pairs.jsonl`. These paths describe the local curated layout; scripts may expect the original AICR directory names. Dataset release is pending redistribution review.

| Dataset | V2 train/val/test pairs | V6 train/val/test pairs |
|---|---|---|
| NQ | 1346 / 288 / 290 | 237 / 55 / 58 |
| MS-MARCO | 560 / 120 / 120 | 75 / 13 / 29 |
| HotpotQA | 241 / 51 / 53 | 45 / 7 / 5 |

## Historical execution references

- V6 generation: `jobs/camp_stylematched_v6_all_fixed.sbatch` (three attempts).
- V6 activation extraction: `jobs/camp_robustness_v6_fixed.sbatch`.
- Matched V2 subset: `jobs/camp_v2_matched524.sbatch`. Uses existing V2/V6 activations and the V6 evaluator; verify pair IDs, labels, question disjointness and original passage hashes.
- Top-1 cross-benchmark: `jobs/run_cross_benchmark_top1.sbatch`, seed 42, job 1967455.
- MS-MARCO Top-5 cross-benchmark: job 1967415 (first complete run).
- NQ Top-5: retrieval job 1971695, successful extraction/evaluation retry 1971764. Retry used Qwen/Qwen2.5-1.5B-Instruct, passage cap 650 characters, max input 4096 tokens, 1924 pairs. The initial extraction did not complete.
- HotpotQA Top-5: Explorer job 12212532; original result files pending recovery.

For the 449-pair cross-version extraction, the historical job uses `ceg_extract_attention_samepass.py`, Qwen/Qwen2.5-1.5B-Instruct, passage cap 650 characters and max input 2048 tokens. Original and rewritten text files have 898 contexts each. Passage-level alignment was checked; a tensor-level checksum audit was not performed.

## Evaluation

Layer-wise evaluation uses 28 transformer blocks for Qwen2.5-1.5B-Instruct, zero-based layer indices, training-only standardization and logistic regression. Layer index 17 denotes the eighteenth transformer block. Validation thresholds are reused on test surfaces. Report ROC-AUC, TPR and actual test FPR.

Cross-benchmark evaluation uses a four-layer MLP and a RevPRAG-style ResNet-18 with a reserved support set. Preserve the saved split manifests. Top-1 uses existing splits with 15% of original training groups reserved for support. Top-5 uses grouped splits with approximately 56/14/10/20 percent train/validation/support/test. Both methods use the same training, validation and test groups. Do not treat different protocols or overlapping datasets as independent replications.

## Outstanding checks

Fresh-clone smoke tests, full dependency and checkpoint revisions, exact V2 generation command, core probe result curation, HotpotQA artifact recovery, rejection-audit release scope, secret scanning and dataset licensing remain pending. This is a reproduction guide for historical experiments, not a claim of verified end-to-end reproducibility.
