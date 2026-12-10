import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

INPUT = "camp_ceg_lowfpr/oof_predictions.csv"
OUTPUT = "camp_ceg_lowfpr/fixed5_roc_summary.csv"

df = pd.read_csv(INPUT)
df = df[
    (df["feature"] == "hidden_L17") &
    (df["setting"].isin(["OO", "OQ", "QQ", "QO"]))
].copy()

results = []

for (setting, seed, fold), g in df.groupby(["setting", "seed", "fold"]):
    if g["y"].nunique() != 2:
        continue

    fpr, tpr, _ = roc_curve(g["y"], g["score"])

    # ROC interpolation at exactly 5% FPR
    tpr5 = np.interp(0.05, fpr, tpr)

    results.append({
        "setting": setting,
        "seed": seed,
        "fold": fold,
        "tpr_at_5fpr": tpr5,
        "auc": roc_auc_score(g["y"], g["score"])
    })

per_fold = pd.DataFrame(results)

if per_fold.empty:
    raise RuntimeError("No matching Layer 17 predictions found.")

summary = (
    per_fold.groupby("setting")
    .agg(
        tpr_mean=("tpr_at_5fpr", "mean"),
        tpr_std=("tpr_at_5fpr", "std"),
        auc_mean=("auc", "mean"),
        n_folds=("fold", "count")
    )
    .reset_index()
)

summary.to_csv(OUTPUT, index=False)

print("\nLayer 17 — TPR @ 5% FPR")
print(summary.to_string(index=False))
print(f"\nSaved to: {OUTPUT}")
