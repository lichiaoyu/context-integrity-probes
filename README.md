# CAMP: Context-and-Memory Probes for RAG Poisoning Detection

This repository (`context-integrity-probes`) contains research code, experimental datasets and evaluation outputs for detecting poisoned retrieval contexts using internal language-model representations before answer generation. This release focuses on the activation-probe experiments; other CAMP components are not fully covered here.

## Research questions

- Can pre-generation hidden states distinguish clean and poisoned contexts?
- How sensitive are detection signals to surface-form rewriting?
- How do CAMP and a RevPRAG-style detector compare under matched evaluation protocols?

## Experiments

| Experiment | Dataset | Size | Protocol |
|---|---|---:|---|
| Top-1 basic rewriting (V2) | NQ, MS-MARCO, HotpotQA | 3,069 pairs | Controlled single-passage contexts |
| Top-1 strict rewriting (V6) | Same datasets | 524 accepted pairs | Paired rewriting with acceptance rules |
| Matched-subset control | Same datasets | 524 pairs | Compare V2 and V6 on identical pair IDs and splits |
| Top-5 paraphrase robustness | MS-MARCO | 449 pairs | Controlled passage replacement, not live retrieval |
| Top-5 retrieval benchmark | NQ | 1,924 pairs | Contriever retrieval |
| Top-5 HotpotQA benchmark | HotpotQA | 3,000 contexts | Reconstructed, outcome-filtered contexts; benchmark results available locally |

Counts describe overlapping experimental sets, not independent samples to be summed.

## Repository layout

- `data/`: upstream-derived CEG-RAG datasets and provenance notes.
- `experiments/`: experimental inputs and split-specific files (distribution subject to source permissions).
- `scripts/`: extraction, construction, probes, controls, robustness and baseline implementations.
- `jobs/`: historical AICR Slurm commands.
- `results/`: evaluation summaries and split manifests.
- `docs/`: file map and reproduction notes.
- `requirements-aicr.txt`: observed AICR package versions, not a portable lockfile.

## Methods

Most experiments use Qwen2.5-1.5B-Instruct. The reconstructed HotpotQA Top-5 benchmark uses GPT2-XL. Layer-wise robustness experiments use individual transformer-block hidden states and logistic regression. The cross-benchmark CAMP detector uses a four-layer MLP over concatenated middle-layer, final-layer and mean-layer representations. The RevPRAG-style comparison uses a ResNet-18 triplet embedding and nearest-support distances; it is an adaptation rather than an exact reproduction of the published protocol.

Robustness evaluations distinguish original (O) and rewritten (Q) inputs: O→O, O→Q, Q→Q and Q→O. Basic rewriting uses Claude Sonnet 4.5; strict paired rewriting uses Qwen2.5-7B-Instruct. Thresholds in the layer-wise and cross-benchmark evaluations are selected on validation data at a target FPR of at most 5%, then applied to test data. Actual test FPR may differ.

## Reproduction

See [reproduction notes](docs/REPRODUCIBILITY.md) and [file map](docs/FILE_MAP.md). Scripts were originally executed from a flat AICR working directory. Historical jobs retain cluster-specific paths and require adaptation. Activations, model weights and credentials are not included. End-to-end execution from a fresh clone has not yet been verified.

## Limitations

Strict rewriting retained 524 of 3,069 pairs; selection effects and residual textual cues remain possible. The matched-subset control addresses pair selection but does not isolate rewrite strictness from differences between rewriting models. Acceptance rules do not establish semantic equivalence. Strict HotpotQA has only five test pairs. Controlled replacement is not equivalent to retrieval-based poisoning. Detection of poisoned context is distinct from prediction of attack success.

## Data and attribution

The experiments build on CEG-RAG, Natural Questions, MS MARCO, HotpotQA and prior poisoning-detection research. Redistribution of source-derived texts and generated variants must comply with applicable source licenses and permissions. Dataset files awaiting clearance should remain local. Full citation and licensing details are pending release review.

## Research Materials

- [Final Research Report (PDF)](docs/CAMP_Final_Report.pdf)
- [Research Showcase Poster (PDF)](docs/CAMP_Research_Poster.pdf)

Northeastern University — Research Capstone, Fall 2026.
