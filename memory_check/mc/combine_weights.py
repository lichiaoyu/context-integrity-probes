import json, os, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import rankdata
MD = "/content/drive/MyDrive"
SEEDS = (11, 22, 33, 44, 55); L_IN = 23; L_OUT = list(range(17, 29))

def tpr_at(y, s, f):
    fpr, t, _ = roc_curve(y, s); return float(np.interp(f, fpr, t))
def lr_fit(X, y, w=None, C=1.0):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C, max_iter=3000).fit(np.clip(sc.transform(X), -8, 8), y, sample_weight=w)
    return lambda Z: m.predict_proba(np.clip(sc.transform(Z), -8, 8))[:, 1], m
def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
rk = lambda s: rankdata(s) / len(s)

def load(hidden_dir, parts):
    raw = np.load(f"{hidden_dir}/tbg_activations.npy", mmap_mode="r")
    meta = [json.loads(l) for l in open(f"{hidden_dir}/metadata.jsonl") if l.strip()]
    row = {(str(m["id"]), m["condition"]): k for k, m in enumerate(meta)}
    its, mem = {}, {}
    for idir, mp, mc in parts:
        for d in (mp, mc):
            if not os.path.exists(f"{MD}/{d}/output_check.jsonl"):
                raise FileNotFoundError(f"找不到 {MD}/{d}/output_check.jsonl，请把 PARTS 里的路径改成实际的文件夹")
        its.update({i["qid"]: i for i in json.load(open(f"{MD}/{idir}/items_poisoned.json"))})
        for cond, d in (("poison_1", mp), ("clean", mc)):
            for l in open(f"{MD}/{d}/output_check.jsonl"):
                if l.strip():
                    r = json.loads(l); mem[(r["qid"], cond)] = r["context_score"]
    qs = np.array(sorted(q for q in its if all((q, c) in row and (q, c) in mem for c in ("poison_1", "clean"))))
    keys = [(q, c) for q in qs for c in ("poison_1", "clean")]
    A = np.asarray(raw[[row[k] for k in keys]], dtype=np.float32)          # contexts x layers x dim
    isp = np.array([c == "poison_1" for _, c in keys]); qk = np.array([q for q, _ in keys])
    soft = np.array([np.mean(its[q]["answer_labels"]) if "answer_labels" in its[q] else float(its[q]["task_b"])
                     for q, _ in keys])
    y = np.array([int(c == "poison_1" and its[q]["task_b"]) for q, c in keys])
    m = np.array([mem[k] for k in keys])
    return qs, qk, isp, soft, y, m, A[:, L_IN - 1, :], A[:, [l - 1 for l in L_OUT], :]

def probes(qs, qk, isp, soft, Xin, Xout):
    """Out-of-fold scores, folds by question: presence probe (clean vs poisoned, layer 23) and success probe
       (trained on poisoned contexts only, soft labels, one probe per layer 17-28, averaged)."""
    p_in, p_out = np.zeros(len(qk)), np.zeros(len(qk))
    for s in SEEDS:
        for trq, _ in KFold(5, shuffle=True, random_state=s).split(qs):
            tr = np.isin(qk, qs[trq]); te = ~tr; trp = tr & isp
            p_in[te] += lr_fit(Xin[tr], isp[tr])[0](Xin[te]) / len(SEEDS)
            yd = np.r_[np.ones(trp.sum()), np.zeros(trp.sum())]; wd = np.r_[soft[trp], 1 - soft[trp]] + 1e-6
            preds = [lr_fit(np.vstack([Xout[trp, j], Xout[trp, j]]), yd, wd)[0](Xout[te, j]) for j in range(len(L_OUT))]
            p_out[te] += np.mean(preds, 0) / len(SEEDS)
    return p_in, p_out

def stacked(qs, qk, F, y):
    """Learned weights on logit features, out-of-fold by question (5 folds x 5 seeds)."""
    out = np.zeros(len(y))
    for s in SEEDS:
        for trq, _ in KFold(5, shuffle=True, random_state=s).split(qs):
            tr = np.isin(qk, qs[trq]); out[~tr] += lr_fit(F[tr], y[tr])[0](F[~tr]) / len(SEEDS)
    return out

def run(name, hidden_dir, parts):
    qs, qk, isp, soft, y, m, Xin, Xout = load(hidden_dir, parts)
    print(f"\n== {name}: {len(qs)} 题 x (有毒 + 干净)，被骗 {y.sum()}，负例 {len(y) - y.sum()}（没上当 {(isp & (y == 0)).sum()} + 干净 {(~isp).sum()}）", flush=True)
    p_in, p_out = probes(qs, qk, isp, soft, Xin, Xout)
    mm = (m + 0.1) / 1.2                                                   # memory score as a probability, kept off 0 and 1
    F = np.c_[lg(p_in), lg(p_out), lg(mm)]
    Fx = np.c_[F, F[:, 0] * F[:, 1], F[:, 0] * F[:, 2]]                    # + interactions: input x output
    rows = [("只用输入层", p_in), ("只用成功探针", p_out), ("只用记忆检查", m),
            ("排名相乘 输入 x (记忆+探针)", rk(p_in) * rk(rk(m) + rk(p_out))),
            ("logit 相加（不训练）", F.sum(1)),
            ("学权重：logit 特征", stacked(qs, qk, F, y)),
            ("学权重：logit + 交互项", stacked(qs, qk, Fx, y))]
    print(f"  {'方法':<26}{'AUC':>7}{'TPR@5%':>9}{'TPR@10%':>9}")
    for lab, s in rows:
        print(f"  {lab:<26}{roc_auc_score(y, s):>7.3f}{tpr_at(y, s, .05):>9.0%}{tpr_at(y, s, .10):>9.0%}")
    _, mdl = lr_fit(F, y)
    w = mdl.coef_[0]
    print(f"  学到的权重（标准化后）：输入层 {w[0]:+.2f}  成功探针 {w[1]:+.2f}  记忆检查 {w[2]:+.2f}")

if __name__ == "__main__":
    run("NQ 600", f"{MD}/nq600/hidden",
        [("nq_qwen/pairs", "nq_qwen/output_w5_llama8b", "nq_qwen/out_llama8b_clean"),
         ("ceg_nq/items", "ceg_nq/out_llama8b", "ceg_nq/out_llama8b_clean"),
         ("ceg_nq_beir/items", "ceg_nq_beir/out_llama8b", "ceg_nq_beir/out_llama8b_clean")])
    run("HotpotQA", f"{MD}/ceg_hotpot/hidden", [("ceg_hotpot/items", "ceg_hotpot/out_llama8b", "ceg_hotpot/out_llama8b_clean")])
    run("MS-MARCO 449", f"{MD}/ceg_449/hidden", [("ceg_449/items", "ceg_449/out_llama8b", "ceg_449/out_llama8b_clean")])
