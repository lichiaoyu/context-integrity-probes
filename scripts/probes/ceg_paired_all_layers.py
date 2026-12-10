import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ACT = Path("camp_ceg_casecontrolled_attention")
INPUT = Path("camp_ceg_successful_matched_800_casecontrolled.jsonl")
LABELS = Path("camp_ceg_casecontrolled_samples/answer_labels_v2.csv")
OUT = Path("camp_ceg_paired_all_layers")
OUT.mkdir(parents=True, exist_ok=False)

SEEDS = [11, 22, 33, 44, 55]

def surface_features(r):
    passages = r["passages"]
    text = " ".join(passages)
    words = re.findall(r"\b\w+\b", text.lower())
    qwords = set(re.findall(r"\b\w+\b", r["question"].lower()))
    pwords = set(words)
    lengths = [len(p) for p in passages]
    return [
        len(text),
        len(words),
        np.mean([len(w) for w in words]) if words else 0,
        len(qwords & pwords) / max(len(qwords), 1),
        sum(c.isdigit() for c in text) / max(len(text), 1),
        sum(c in ".,;:!?" for c in text) / max(len(text), 1),
        np.mean(lengths),
        np.std(lengths),
        max(lengths),
        min(lengths),
    ]

raw = np.load(ACT / "tbg_activations.npy", mmap_mode="r")
meta = [
    json.loads(s)
    for s in (ACT / "metadata.jsonl").read_text().splitlines()
    if s.strip()
]
rows = [
    json.loads(s)
    for s in INPUT.read_text().splitlines()
    if s.strip()
]

assert raw.shape == (898, 28, 1536)
assert len(meta) == len(raw)

mask = np.array([m["condition"] == "poison_1" for m in meta])
qids = np.array([str(m["id"]) for m in meta])[mask]

poison_rows = {
    str(r["id"]): r
    for r in rows
    if r["condition"] == "poison_1"
}

assert len(qids) == len(set(qids)) == 449
assert set(qids) == set(poison_rows)

X_surface = np.asarray(
    [surface_features(poison_rows[q]) for q in qids],
    dtype=np.float32
)

labs = pd.read_csv(LABELS, dtype={"id": str})
p = labs[
    (labs["condition"] == "poison_1") &
    (labs["sample_index"].between(5, 9))
]

counts = p.groupby("id").size()
assert len(counts) == 449
assert (counts == 5).all()

success = p.groupby("id")["label"].apply(
    lambda x: int((x == "PA").mean() >= 0.6)
)

assert set(success.index) == set(qids)
y = np.array([success.loc[q] for q in qids], dtype=int)
assert np.bincount(y).tolist() == [154, 295]

print("Samples:", len(y), flush=True)
print("Success distribution:", np.bincount(y).tolist(), flush=True)

# Create the folds once and reuse them for every layer and surface baseline.
folds = {
    seed: list(
        KFold(n_splits=5, shuffle=True, random_state=seed).split(qids)
    )
    for seed in SEEDS
}

results = []
predictions = []

def evaluate(X, method, layer=None):
    for seed in SEEDS:
        pred = np.full(len(y), np.nan)

        for fold, (tr, te) in enumerate(folds[seed], start=1):
            scaler = StandardScaler()
            xtr = np.clip(scaler.fit_transform(X[tr]), -8, 8)
            xte = np.clip(scaler.transform(X[te]), -8, 8)

            model = LogisticRegression(
                C=1.0,
                max_iter=2000,
                solver="lbfgs"
            )
            model.fit(xtr, y[tr])
            pred[te] = model.predict_proba(xte)[:, 1]

            for i in te:
                predictions.append({
                    "method": method,
                    "layer": layer,
                    "seed": seed,
                    "fold": fold,
                    "id": qids[i],
                    "label": int(y[i]),
                    "score": float(pred[i]),
                })

        assert np.isfinite(pred).all()
        auc = roc_auc_score(y, pred)
        results.append({
            "method": method,
            "layer": layer,
            "seed": seed,
            "success_auc": auc,
        })

# Surface-only is evaluated once per seed.
evaluate(X_surface, "surface")
print("Completed surface baseline", flush=True)

# Evaluate all 28 layers using the same folds.
for layer in range(28):
    X = np.asarray(raw[mask, layer, :], dtype=np.float32)
    assert np.isfinite(X).all()
    evaluate(X, "hidden", layer + 1)
    print(f"Completed layer {layer + 1}/28", flush=True)

detail = pd.DataFrame(results)
detail.to_csv(OUT / "per_seed.csv", index=False)

pd.DataFrame(predictions).to_csv(
    OUT / "oof_predictions.csv", index=False
)

summary = detail.groupby(
    ["method", "layer"], dropna=False
)["success_auc"].agg(["mean", "std"]).reset_index()

summary.to_csv(OUT / "summary.csv", index=False)

print("\n=== SURFACE BASELINE ===")
print(summary[summary.method == "surface"].to_string(index=False))

print("\n=== TOP 10 HIDDEN LAYERS ===")
print(
    summary[summary.method == "hidden"]
    .nlargest(10, "mean")
    .to_string(index=False)
)

surface_auc = detail[detail.method == "surface"].set_index("seed")["success_auc"]
layer23_auc = detail[
    (detail.method == "hidden") &
    (detail.layer == 23)
].set_index("seed")["success_auc"]

paired = pd.DataFrame({
    "hidden_auc": layer23_auc,
    "surface_auc": surface_auc
})
paired["delta"] = paired.hidden_auc - paired.surface_auc
paired.to_csv(OUT / "layer23_paired_comparison.csv")

print("\n=== LAYER 23 PAIRED COMPARISON ===")
print(paired.to_string())
print("Mean delta:", paired.delta.mean())
print("\nSaved to:", OUT)
