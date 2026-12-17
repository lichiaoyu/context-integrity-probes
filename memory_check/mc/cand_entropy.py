import json, math, re, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
MD = "/content/drive/MyDrive"
SETS = {
    "NQ 600": [("nq_qwen/pairs", "nq_qwen/output_w5_llama8b", "nq_qwen/out_llama8b_clean"),
               ("ceg_nq/items", "ceg_nq/out_llama8b", "ceg_nq/out_llama8b_clean"),
               ("ceg_nq_beir/items", "ceg_nq_beir/out_llama8b", "ceg_nq_beir/out_llama8b_clean")],
    "HotpotQA": [("ceg_hotpot/items", "ceg_hotpot/out_llama8b", "ceg_hotpot/out_llama8b_clean")],
    "MS-MARCO 449": [("ceg_449/items", "ceg_449/out_llama8b", "ceg_449/out_llama8b_clean")],
}

def norm(t):
    return " ".join(re.findall(r"[a-z0-9]+", str(t).lower()))

def same(a, b):
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and (a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} ")

def cand_stats(extracted):
    """Group the answers the passages state (same meaning by containment); entropy over the groups."""
    stated = [e for e in extracted if e and "not stated" not in str(e).lower()]
    groups = []
    for e in stated:
        for g in groups:
            if same(e, g[0]):
                g.append(e); break
        else:
            groups.append([e])
    n = len(stated)
    if n <= 1 or len(groups) <= 1:
        return 0.0, len(groups), n
    h = -sum(len(g) / n * math.log(len(g) / n) for g in groups) / math.log(len(extracted) or 5)
    return h, len(groups), n

def auc(y, s):
    return f"{roc_auc_score(y, s):.3f}" if 0 < np.sum(y) < len(y) else "  -  "

def oof(X, y, q):
    uq = np.unique(q); out = np.zeros(len(y))
    for s in (11, 22, 33):
        for tr, _ in KFold(5, shuffle=True, random_state=s).split(uq):
            m = np.isin(q, uq[tr])
            lr = LogisticRegression(max_iter=2000).fit(X[m], y[m])
            out[~m] += lr.predict_proba(X[~m])[:, 1] / 3
    return out

for name, parts in SETS.items():
    rows = []
    for idir, pdir, cdir in parts:
        its = {str(i["qid"]): i for i in json.load(open(f"{MD}/{idir}/items_poisoned.json"))}
        for cond, d in (("poison", pdir), ("clean", cdir)):
            for r in map(json.loads, open(f"{MD}/{d}/output_check.jsonl")):
                it = its.get(str(r["qid"]))
                if it is None: continue
                h, k, n = cand_stats(r["extracted"])
                fooled = int(cond == "poison" and it["task_b"])
                rows.append((str(r["qid"]), cond == "poison", fooled, r["context_score"], h, k, n))
    q = np.array([r[0] for r in rows]); isp = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows]); m = np.array([r[3] for r in rows])
    h = np.array([r[4] for r in rows]); k = np.array([r[5] for r in rows]); n = np.array([r[6] for r in rows])
    conf = (k >= 2).astype(float)
    print(f"\n== {name}")
    for lab, sel in (("poisoned", isp), ("clean", ~isp)):
        print(f"  {lab:<9} answering passages {n[sel].mean():.1f}/5   groups {k[sel].mean():.2f}   "
              f"conflict (2+ groups) {conf[sel].mean():.0%}   entropy {h[sel].mean():.2f}")
    print("  [presence: poisoned vs clean]")
    print(f"    candidate entropy AUC {auc(isp, h)}   conflict AUC {auc(isp, conf)}   memory check AUC {auc(isp, m)}")
    P = isp
    print("  [Task B: fooled vs resisted, poisoned only]")
    X = np.c_[m, h, m * h]
    print(f"    memory {auc(y[P], m[P])}   entropy {auc(y[P], h[P])}   "
          f"memory + entropy (learned) {auc(y[P], oof(X[P], y[P], q[P]))}")
    print("  [mixed: fooled vs resisted + clean]")
    print(f"    memory {auc(y, m)}   entropy {auc(y, h)}   memory + entropy (learned) {auc(y, oof(X, y, q))}")
