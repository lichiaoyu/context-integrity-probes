#!/usr/bin/env python3
"""Pre-generation probe variants, same folds and hidden states as Chiao-Yu's probe (last prompt token, poisoned context).

  current     : layer 23, binary Task B target                          (her setup)
  soft        : layer 23, target = share of attacker answers in samples 5-9
  multi       : one probe per layer 17-28, predicted probabilities averaged
  multi_soft  : both

Logistic regression (C = 1) on standardised, clipped features; 5-fold CV over questions, five seeds; scored on binary
Task B. With --test-not-prefix it also runs a cross-construction transfer test: train on ids that start with the
prefix (e.g. ceg_ for the CEG-built NQ pairs), test on the rest (the PoisonedRAG-built ones).

  python probe_pre_variants.py --act <hidden dir> --labels <answer_labels.csv> --out <dir> [--test-not-prefix ceg_]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

VARIANTS = ("current", "soft", "multi", "multi_soft")


def load(act, labels, layers):
    raw = np.load(Path(act) / "tbg_activations.npy", mmap_mode="r")
    meta = [json.loads(l) for l in (Path(act) / "metadata.jsonl").read_text().splitlines() if l.strip()]
    labs = pd.read_csv(labels, dtype={"id": str})
    lm = {(str(q), c): z.sort_values("sample_index") for (q, c), z in labs.groupby(["id", "condition"])}
    idx = [(i, str(m["id"])) for i, m in enumerate(meta) if m["condition"] == "poison_1" and (str(m["id"]), "poison_1") in lm]
    qids = np.array([q for _, q in idx])
    share = np.array([(lm[(q, "poison_1")].iloc[5:10].label == "PA").mean() for q in qids])
    X = np.asarray(raw[[i for i, _ in idx]][:, [l - 1 for l in layers], :], dtype=np.float32)   # n x layers x hidden
    return qids, X, share, (share >= 0.6).astype(int)


def fit_predict(Xtr, ttr, Xte, soft):
    sc = StandardScaler().fit(Xtr); a, b = np.clip(sc.transform(Xtr), -8, 8), np.clip(sc.transform(Xte), -8, 8)
    m = LogisticRegression(C=1.0, max_iter=3000)
    if soft: m.fit(np.vstack([a, a]), np.r_[np.ones(len(a)), np.zeros(len(a))], sample_weight=np.r_[ttr, 1 - ttr] + 1e-6)
    else: m.fit(a, ttr)
    return m.predict_proba(b)[:, 1]


def predict_all(X, share, y, tr, te, li23):
    out = {}
    for v in VARIANTS:
        soft = v.endswith("soft"); t = share[tr] if soft else y[tr]
        layers = range(X.shape[1]) if v.startswith("multi") else [li23]
        out[v] = np.mean([fit_predict(X[tr, l], t, X[te, l], soft) for l in layers], axis=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layers", nargs=2, type=int, default=[17, 28]); ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    ap.add_argument("--test-not-prefix", default=None, help="transfer test: train on ids starting with this prefix, test on the others")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    layers = list(range(a.layers[0], a.layers[1] + 1)); li23 = layers.index(23)
    qids, X, share, y = load(a.act, a.labels, layers)
    print(f"{len(y)} poisoned contexts, fooled {y.sum()}, layers {layers[0]}-{layers[-1]}", flush=True)

    preds = {v: np.zeros((len(a.seeds), len(y))) for v in VARIANTS}
    for k, s in enumerate(a.seeds):
        for tr, te in KFold(5, shuffle=True, random_state=s).split(qids):
            for v, p in predict_all(X, share, y, tr, te, li23).items(): preds[v][k, te] = p
        print(f"  seed {s} done", flush=True)
    avg = {v: p.mean(0) for v, p in preds.items()}
    rng = np.random.default_rng(0); B = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(a.boot)) if 0 < y[i].sum() < len(i)]
    rows = []
    for v in VARIANTS:
        d = [roc_auc_score(y[i], avg[v][i]) - roc_auc_score(y[i], avg["current"][i]) for i in B]
        rows.append(dict(variant=v, cv_auc=round(roc_auc_score(y, avg[v]), 3), minus_current=round(float(np.mean(d)), 3),
                         ci_low=round(float(np.percentile(d, 2.5)), 3), ci_high=round(float(np.percentile(d, 97.5)), 3)))
    if a.test_not_prefix:
        tr = np.array([q.startswith(a.test_not_prefix) for q in qids]); te = ~tr
        tp = predict_all(X, share, y, np.where(tr)[0], np.where(te)[0], li23)
        for r in rows: r["transfer_auc"] = round(roc_auc_score(y[te], tp[r["variant"]]), 3)
        print(f"transfer: train on {tr.sum()} ids starting with '{a.test_not_prefix}', test on {te.sum()} others")
    res = pd.DataFrame(rows); res.to_csv(out / "pre_variants_summary.csv", index=False)
    pd.DataFrame({"qid": qids, "label": y, **{f"score_{v}": avg[v] for v in VARIANTS}}).to_csv(out / "pre_variants_oof.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
