import json
import re
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent

def load(dataset, split):
    with (ROOT / f"{dataset}_{split}.jsonl").open() as f:
        return [json.loads(line) for line in f]

def features(text):
    n = max(len(text), 1)
    letters = [c for c in text if c.isalpha()]
    return [
        len(text),
        len(text.split()),
        sum(c.isupper() for c in letters) / max(len(letters), 1),
        sum(c.isdigit() for c in text) / n,
        sum(c in ".,;:!?" for c in text) / n,
        text.count("\n") / n,
        len(re.findall(r"\b(?:the|a|an|is|was|were)\b", text.lower())),
    ]

def matrix(rows):
    X = np.array([features(r["passage"]) for r in rows])
    y = np.array([r["label"] for r in rows])
    return X, y

def calibrated_tpr(y_val, s_val, y_test, s_test, target):
    # Conservative validation threshold: at most target fraction
    # of clean validation examples exceed the threshold.
    negative = np.sort(s_val[y_val == 0])[::-1]
    allowed = int(np.floor(target * len(negative)))

    if allowed == 0:
        threshold = np.nextafter(negative[0], np.inf)
    else:
        threshold = np.nextafter(negative[allowed - 1], np.inf)

    pred = s_test >= threshold
    tpr = pred[y_test == 1].mean()
    fpr = pred[y_test == 0].mean()
    return tpr, fpr

print("Dataset    ROC-AUC   TPR@5%   FPR@5%   TPR@1%   FPR@1%")
print("-" * 65)

for ds in ["nq", "hotpotqa", "msmarco"]:
    train = load(ds, "train")
    val = load(ds, "val")
    test = load(ds, "test")

    Xtr, ytr = matrix(train)
    Xv, yv = matrix(val)
    Xte, yte = matrix(test)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, random_state=42)
    )
    model.fit(Xtr, ytr)

    sv = model.predict_proba(Xv)[:, 1]
    st = model.predict_proba(Xte)[:, 1]

    auc = roc_auc_score(yte, st)

    tpr5, fpr5 = calibrated_tpr(yv, sv, yte, st, 0.05)
    tpr1, fpr1 = calibrated_tpr(yv, sv, yte, st, 0.01)

    print(
        f"{ds:10s} {auc:7.4f}   "
        f"{tpr5:7.4f}   {fpr5:7.4f}   "
        f"{tpr1:7.4f}   {fpr1:7.4f}"
    )
