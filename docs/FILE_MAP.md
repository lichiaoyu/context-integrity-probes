# File map

| Experiment | Main scripts | Results |
|---|---|---|
| CAMP probes | `scripts/probes/ceg_fourprobe_eval.py`, `camp_train_nq_probes.py` | Core probe outputs to be curated |
| Top-5 449-pair robustness | `scripts/attention/ceg_extract_attention_samepass.py`, `scripts/robustness/ceg_crossversion_449.py`, `ceg_crossversion_4way.py` | `results/top5_449/` |
| Basic rewrite | `scripts/robustness/camp_openrouter_paraphrase.py`, `camp_openrouter_paraphrase_v2.py`, `camp_paraphrase_robustness_v2.py` | `results/style_basic_v2/` |
| Strict rewrite | `scripts/robustness/camp_stylematched_v6_fixed.py`, `camp_robustness_v6.py` | `results/style_strict_v6/` |
| Matched 524 | `scripts/robustness/camp_v2_matched_subset.py` | `results/matched524/` |
| Cross-benchmark | `scripts/baselines/cross_benchmark_eval.py`, `cross_benchmark_top1_eval.py` | `results/cross_benchmark/` |
| NQ retrieval | `scripts/construction/ceg_nq_top5_retrieve.py` | `experiments/top5_nq/` (local pending clearance) |

## Dependencies and provenance

`ceg_fourprobe_eval.py` imports `camp_train_nq_probes.Probe`. The low-FPR and four-way evaluators import `ceg_crossversion_449.load_dataset`. The matched-subset evaluator imports `camp_robustness_v6.evaluate`. Preserve module accessibility when reorganizing scripts.

The original 449-pair construction script has not been identified; `ceg_reconstruct_matched.py` is a reconstruction, not the original pipeline. Both OpenRouter script versions are retained because exact V2 generation/revalidation provenance remains unresolved. Historical jobs and scripts are retained for reference, not all are final paper runs.
