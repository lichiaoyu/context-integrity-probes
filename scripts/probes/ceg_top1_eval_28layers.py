#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SPLITS = ("train", "val", "test")
SETTINGS = {
    "OO": ("O", "O"),
    "OQ": ("O", "Q"),
    "QO": ("Q", "O"),
    "QQ": ("Q", "Q"),
}


def load_split(root, dataset, split, variant):
    folder = (
        root / "camp_top1_full28_original"
        if variant == "O"
        else root / "camp_top1_full28_paraphrased"
    )
    path = folder / dataset / split

    x = np.load(path / "activations.npy")
    with (path / "metadata.jsonl").open() as f:
        meta = [json.loads(line) for line in f if line.strip()]

    if x.ndim != 3 or x.shape[1:] != (28, 1536):
        raise ValueError(f"Unexpected activation shape: {path}: {x.shape}")
    if len(meta) != len(x):
        raise ValueError(f"Metadata mismatch: {path}")
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite activations: {path}")

    keys = [(str(m["pair_id"]), int(m["label"])) for m in meta]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate pair/label: {path}")

    if {label for _, label in keys} != {0, 1}:
        raise ValueError(f"Missing class: {path}")

    pairs = {}
    for pair_id, label in keys:
        pairs.setdefault(pair_id, set()).add(label)
    if any(labels != {0, 1} for labels in pairs.values()):
        raise ValueError(f"Incomplete matched pairs: {path}")

    return x.astype(np.float32), np.array([k[1] for k in keys]), keys


def align_variant(original, paraphrased, description):
    xo, yo, ko = original
    xq, yq, kq = paraphrased

    if set(ko) != set(kq):
        raise ValueError(f"O/Q pair mismatch: {description}")

    lookup = {key: i for i, key in enumerate(kq)}
    indices = [lookup[key] for key in ko]
    xq = xq[indices]
    yq = yq[indices]

    if not np.array_equal(yo, yq):
        raise ValueError(f"O/Q label mismatch: {description}")

    return xq, yq, ko


def roc_tpr_at_fpr(y, scores, target=0.05):
    fpr, tpr, _ = roc_curve(y, scores)
    return float(np.interp(target, fpr, tpr))


def metrics(y, scores):
    return {
        "auc": float(roc_auc_score(y, scores)),
        "tpr_at_5fpr": roc_tpr_at_fpr(y, scores),
    }


def threshold_at_5fpr(y_val, scores_val):
    # Conservative empirical threshold: no more than 5% of
    # validation clean examples score strictly above threshold.
    clean = np.sort(scores_val[y_val == 0])
    if not len(clean):
        raise ValueError("No validation clean samples")

    allowed_fp = int(np.floor(0.05 * len(clean)))
    index = len(clean) - allowed_fp - 1

    return float(clean[index])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   choices=["nq", "hotpotqa", "msmarco"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--original-only", action="store_true")
    args = p.parse_args()

    outdir = args.outdir or (
        args.root / "camp_top1_eval28" / args.dataset
    )
    outdir.mkdir(parents=True, exist_ok=True)

    data = {}

    for split in SPLITS:
        data[(split, "O")] = load_split(
            args.root, args.dataset, split, "O"
        )

        if not args.original_only:
            q = load_split(args.root, args.dataset, split, "Q")
            data[(split, "Q")] = align_variant(
                data[(split, "O")], q, f"{args.dataset}/{split}"
            )

    # Verify no question-pair leakage across splits.
    ids_by_split = {
        split: {key[0] for key in data[(split, "O")][2]}
        for split in SPLITS
    }

    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if ids_by_split[a] & ids_by_split[b]:
                raise ValueError(f"Pair leakage between {a} and {b}")

    settings = (
        {"OO": SETTINGS["OO"]}
        if args.original_only else SETTINGS
    )

    results = []
    predictions = []

    for setting, (train_variant, test_variant) in settings.items():
        x_train, y_train, train_keys = data[("train", train_variant)]
        x_val, y_val, val_keys = data[("val", test_variant)]
        x_test, y_test, test_keys = data[("test", test_variant)]

        print(f"Running {args.dataset} {setting}", flush=True)

        for layer in range(28):
            probe = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            )

            probe.fit(x_train[:, layer, :], y_train)

            val_scores = probe.predict_proba(
                x_val[:, layer, :]
            )[:, 1]
            test_scores = probe.predict_proba(
                x_test[:, layer, :]
            )[:, 1]

            vm = metrics(y_val, val_scores)
            tm = metrics(y_test, test_scores)

            threshold = threshold_at_5fpr(y_val, val_scores)

            calibrated_val = val_scores > threshold
            calibrated_test = test_scores > threshold

            row = {
                "dataset": args.dataset,
                "setting": setting,
                "layer": layer + 1,
                "val_auc": vm["auc"],
                "val_tpr_at_5fpr": vm["tpr_at_5fpr"],
                "test_auc": tm["auc"],
                "test_tpr_at_5fpr": tm["tpr_at_5fpr"],
                "threshold": threshold,
                "val_calibrated_fpr": float(
                    calibrated_val[y_val == 0].mean()
                ),
                "val_calibrated_tpr": float(
                    calibrated_val[y_val == 1].mean()
                ),
                "test_calibrated_fpr": float(
                    calibrated_test[y_test == 0].mean()
                ),
                "test_calibrated_tpr": float(
                    calibrated_test[y_test == 1].mean()
                ),
            }
            results.append(row)

            for (pair_id, label), score in zip(
                test_keys, test_scores
            ):
                predictions.append({
                    "dataset": args.dataset,
                    "setting": setting,
                    "layer": layer + 1,
                    "pair_id": pair_id,
                    "label": label,
                    "score": float(score),
                })

    def save_csv(path, rows):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    save_csv(outdir / "layer_metrics.csv", results)
    save_csv(outdir / "test_predictions.csv", predictions)

    best = []
    for setting in settings:
        candidates = [r for r in results if r["setting"] == setting]
        selected = max(candidates, key=lambda r: r["val_auc"])
        best.append(selected)

    save_csv(outdir / "best_layers.csv", best)

    print("\nBEST LAYERS (selected on validation AUC)")
    for row in best:
        print(
            f'{row["setting"]}: layer={row["layer"]}, '
            f'test AUC={row["test_auc"]:.4f}, '
            f'TPR@5%FPR={row["test_tpr_at_5fpr"]:.4f}, '
            f'calibrated test FPR={row["test_calibrated_fpr"]:.4f}',
            flush=True,
        )

    print(f"\nSAVED: {outdir}", flush=True)


if __name__ == "__main__":
    main()
