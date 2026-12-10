import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def load(root, dataset, split):
    path = root / dataset / split
    x = np.load(path / "activations.npy", mmap_mode="r")
    with open(path / "metadata.jsonl") as f:
        meta = [json.loads(line) for line in f if line.strip()]
    y = np.array([int(r["label"]) for r in meta])
    ids = [str(r["pair_id"]) for r in meta]
    assert len(x) == len(y)
    assert x.shape[1:] == (28, 1536)
    assert set(y) == {0, 1}
    return x, y, ids


def tpr_at_fpr(y, scores, target=0.05):
    fpr, tpr, _ = roc_curve(y, scores)
    return float(np.interp(target, fpr, tpr))


def evaluate(dataset, root, outdir):
    splits = {
        s: load(root, dataset, s)
        for s in ("train", "val", "test")
    }

    train_ids, val_ids, test_ids = [
        set(splits[s][2]) for s in ("train", "val", "test")
    ]
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    results = []

    for layer in range(28):
        scaler = StandardScaler()
        xtrain = scaler.fit_transform(
            np.asarray(splits["train"][0][:, layer, :], dtype=np.float32)
        )
        xval = scaler.transform(
            np.asarray(splits["val"][0][:, layer, :], dtype=np.float32)
        )
        xtest = scaler.transform(
            np.asarray(splits["test"][0][:, layer, :], dtype=np.float32)
        )

        ytrain = splits["train"][1]
        yval = splits["val"][1]
        ytest = splits["test"][1]

        models = {
            "linear": LogisticRegression(
                max_iter=2000, C=1.0, random_state=42
            ),
            "mlp4": MLPClassifier(
                hidden_layer_sizes=(256, 128, 64, 32),
                max_iter=200,
                early_stopping=False,
                random_state=42
            ),
        }

        for name, model in models.items():
            model.fit(xtrain, ytrain)
            val_scores = model.predict_proba(xval)[:, 1]
            test_scores = model.predict_proba(xtest)[:, 1]

            # Validation threshold: conservative empirical <=5% clean FPR.
            clean_scores = np.sort(val_scores[yval == 0])
            k = int(np.floor(0.05 * len(clean_scores)))
            threshold = (
                clean_scores[-k - 1] if k < len(clean_scores)
                else -np.inf
            )

            # Strict > threshold avoids counting tied boundary scores.
            predictions = test_scores > threshold

            results.append({
                "dataset": dataset,
                "layer": layer + 1,
                "probe": name,
                "val_auc": roc_auc_score(yval, val_scores),
                "val_tpr_at_5fpr": tpr_at_fpr(yval, val_scores),
                "test_auc": roc_auc_score(ytest, test_scores),
                "test_tpr_at_5fpr": tpr_at_fpr(ytest, test_scores),
                "test_fpr_calibrated": float(
                    predictions[ytest == 0].mean()
                ),
                "test_tpr_calibrated": float(
                    predictions[ytest == 1].mean()
                ),
                "val_threshold": float(threshold),
            })

        print(f"{dataset}: layer {layer + 1}/28", flush=True)

    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(outdir / f"{dataset}_layerwise.csv", index=False)

    # Choose best layer using validation, not test.
    best = (
        df.sort_values(
            ["probe", "val_auc", "val_tpr_at_5fpr"],
            ascending=[True, False, False]
        )
        .groupby("probe", sort=False)
        .head(1)
    )
    best.to_csv(outdir / f"{dataset}_best_layers.csv", index=False)
    print(best.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--root", default="camp_top1_full28_original")
    p.add_argument("--outdir", default="camp_top1_full28_results")
    args = p.parse_args()
    evaluate(args.dataset, Path(args.root), Path(args.outdir))
