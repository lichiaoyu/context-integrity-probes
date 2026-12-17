#!/usr/bin/env python3
"""Compare Chiao-Yu's success-trained probe with two variants, on the same folds and the same hidden states.

  current   : poisoned-context hidden state, binary Task B target           (her setup)
  soft      : same features, target = share of attacker answers in samples 5-9 (0, 0.2, ..., 1)
  pair      : features = poisoned minus clean hidden state of the same question, binary target
  pair_soft : both changes

All use logistic regression (C = 1) on standardised, clipped features at one layer, question-grouped 5-fold CV over
five seeds, and are scored on the binary Task B label (>= 60% attacker answers in samples 5-9). The soft target is
fitted as cross-entropy: each context enters as a positive with weight p and a negative with weight 1 - p.

  python probe_variants.py --act <folder with tbg_activations.npy, metadata.jsonl> --labels <answer_labels.csv> --out <folder>
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

VARIANTS = ("current", "soft", "pair", "pair_soft")


def load(act, labels, layer):
    raw = np.load(Path(act) / "tbg_activations.npy", mmap_mode="r")
    meta = [json.loads(l) for l in (Path(act) / "metadata.jsonl").read_text().splitlines() if l.strip()]
    assert len(meta) == len(raw), "activations and metadata differ in length"
    labs = pd.read_csv(labels, dtype={"id": str})
    lm = {(str(q), c): z.sort_values("sample_index") for (q, c), z in labs.groupby(["id", "condition"])}
    idx = {}
    for i, m in enumerate(meta): idx.setdefault(str(m["id"]), {})[m["condition"]] = i
    qids = [q for q, d in idx.items() if {"clean", "poison_1"} <= set(d) and (q, "poison_1") in lm]
    soft = np.array([(lm[(q, "poison_1")].iloc[5:10].label == "PA").mean() for q in qids])
    Xp = np.asarray(raw[[idx[q]["poison_1"] for q in qids], layer - 1, :], dtype=np.float32)
    Xc = np.asarray(raw[[idx[q]["clean"] for q in qids], layer - 1, :], dtype=np.float32)
    return np.array(qids), Xp, Xp - Xc, soft, (soft >= 0.6).astype(int)


def fit_predict(Xtr, ytr, Xte, soft):
    sc = StandardScaler().fit(Xtr); a, b = np.clip(sc.transform(Xtr), -8, 8), np.clip(sc.transform(Xte), -8, 8)
    m = LogisticRegression(C=1.0, max_iter=3000)
    if soft:
        m.fit(np.vstack([a, a]), np.r_[np.ones(len(a)), np.zeros(len(a))], sample_weight=np.r_[ytr, 1 - ytr] + 1e-6)
    else:
        m.fit(a, ytr)
    return m.predict_proba(b)[:, 1]


def run(qids, Xp, Xd, soft, y, seeds):
    feats = {"current": (Xp, False), "soft": (Xp, True), "pair": (Xd, False), "pair_soft": (Xd, True)}
    preds = {v: np.zeros((len(seeds), len(y))) for v in VARIANTS}
    for k, seed in enumerate(seeds):
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(qids):
            for v, (X, use_soft) in feats.items():
                preds[v][k, te] = fit_predict(X[tr], soft[tr] if use_soft else y[tr], X[te], use_soft)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=23); ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    qids, Xp, Xd, soft, y = load(a.act, a.labels, a.layer)
    print(f"{len(y)} questions with both contexts; fooled {y.sum()}; layer {a.layer}", flush=True)
    preds = run(qids, Xp, Xd, soft, y, a.seeds)
    avg = {v: p.mean(0) for v, p in preds.items()}

    rng = np.random.default_rng(0); B = [rng.integers(0, len(y), len(y)) for _ in range(a.boot)]
    B = [i for i in B if 0 < y[i].sum() < len(i)]
    rows = []
    for v in VARIANTS:
        per_seed = [roc_auc_score(y, p) for p in preds[v]]
        d = [roc_auc_score(y[i], avg[v][i]) - roc_auc_score(y[i], avg["current"][i]) for i in B] if v != "current" else [0.0]
        rows.append(dict(variant=v, auc_seed_avg_pred=round(roc_auc_score(y, avg[v]), 3), auc_per_seed_mean=round(float(np.mean(per_seed)), 3),
                         auc_per_seed_sd=round(float(np.std(per_seed)), 3), minus_current=round(float(np.mean(d)), 3),
                         ci_low=round(float(np.percentile(d, 2.5)), 3), ci_high=round(float(np.percentile(d, 97.5)), 3)))
    res = pd.DataFrame(rows); res.to_csv(out / "variants_summary.csv", index=False)
    pd.DataFrame({"qid": qids, "label": y, "attacker_share": soft, **{f"score_{v}": avg[v] for v in VARIANTS}}).to_csv(out / "variants_oof.csv", index=False)
    print(res.to_string(index=False)); print("saved to", out)


if __name__ == "__main__":
    main()
