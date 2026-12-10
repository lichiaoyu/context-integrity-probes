import json
import re
import numpy as np
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

ROOT = Path(__file__).resolve().parent
DATASETS = ["nq", "hotpotqa", "msmarco"]

def load(dataset, split):
    path = ROOT / f"{dataset}_{split}.jsonl"
    with path.open() as f:
        return [json.loads(line) for line in f]

def features(text):
    n = max(len(text), 1)
    letters = [c for c in text if c.isalpha()]
    upper = sum(c.isupper() for c in letters)
    alpha = max(len(letters), 1)

    return [
        len(text),
        len(text.split()),
        upper / alpha,
        sum(c.isdigit() for c in text) / n,
        sum(c in ".,;:!?" for c in text) / n,
        sum(c == "\n" for c in text) / n,
        len(re.findall(r"\b(?:the|a|an|is|was|were)\b", text.lower())),
    ]

def evaluate(name, train, test):
    X_train = np.array([features(r["passage"]) for r in train])
    y_train = np.array([r["label"] for r in train])

    X_test = np.array([features(r["passage"]) for r in test])
    y_test = np.array([r["label"] for r in test])

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42)
    )
    model.fit(X_train, y_train)

    scores = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, scores)
    ap = average_precision_score(y_test, scores)

    fpr, tpr, _ = roc_curve(y_test, scores)
    tpr_at_5 = max(tpr[fpr <= 0.05])

    print(
        f"{name:10s} | "
        f"ROC-AUC={auc:.4f} | "
        f"PR-AUC={ap:.4f} | "
        f"TPR@5%FPR={tpr_at_5:.4f}"
    )

for dataset in DATASETS:
    train = load(dataset, "train")
    test = load(dataset, "test")
    evaluate(dataset, train, test)
