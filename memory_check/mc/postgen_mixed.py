#!/usr/bin/env python3
"""Fill the TBD rows of slide 15: post-generation probe with clean contexts mixed in.

Step 1 (GPU, `extract`): post-generation hidden states for the CLEAN contexts, exactly as probe_postgen.py did for the
poisoned ones: Qwen2.5-1.5B (float16), team prompt with passages cut at 650 characters, each stored answer (samples
5-9) teacher-forced; per layer the mean over answer tokens and the last answer token, averaged over the five answers.
Saved next to the poisoned ones as <dataset>/postgen_clean/post_{last,mean}.npy + post_meta.jsonl. Skips datasets done.

Step 2 (CPU, `combine`): mixed setting as in combine_weights.py (positives = fooled answers; negatives = resisted
poisoned contexts + clean contexts). Output-side probes are trained on poisoned contexts only (fooled vs. resisted,
the team setup) and applied to every context; the presence probe is trained clean vs. poisoned. All out-of-fold by
question (5 folds x 5 seeds). Combinations: logistic regression on the logits of the scores, out-of-fold by question.

  python postgen_mixed.py all          (or: extract / combine)
"""
import json, os, sys
import numpy as np

MD = "/content/drive/MyDrive"
SEEDS = (11, 22, 33, 44, 55); L_IN = 23; L_BASE = 23; L_POST = 23; L_OUT = list(range(17, 29))
DATASETS = {
    "NQ 600": dict(hidden="nq600/hidden", post="nq600/postgen", out="nq600/postgen_clean",
                   parts=[("nq_qwen/pairs", "nq_qwen/output_w5_llama8b", "nq_qwen/out_llama8b_clean"),
                          ("ceg_nq/items", "ceg_nq/out_llama8b", "ceg_nq/out_llama8b_clean"),
                          ("ceg_nq_beir/items", "ceg_nq_beir/out_llama8b", "ceg_nq_beir/out_llama8b_clean")]),
    "HotpotQA": dict(hidden="ceg_hotpot/hidden", post="ceg_hotpot/postgen", out="ceg_hotpot/postgen_clean",
                     parts=[("ceg_hotpot/items", "ceg_hotpot/out_llama8b", "ceg_hotpot/out_llama8b_clean")]),
    "MS-MARCO 449": dict(hidden="ceg_449/hidden", post="ceg_449/postgen", out="ceg_449/postgen_clean",
                         parts=[("ceg_449/items", "ceg_449/out_llama8b", "ceg_449/out_llama8b_clean")]),
}


# ------------------------------------------------------------------ step 1: extraction (GPU)
def extract_all(model_name="Qwen/Qwen2.5-1.5B-Instruct"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = model = None
    for name, cfg in DATASETS.items():
        out = f"{MD}/{cfg['out']}"
        if os.path.exists(f"{out}/post_last.npy"):
            print(f"{name}: clean post-generation states already extracted, skipping"); continue
        if model is None:
            tok = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map={"": 0}).eval()
        items = [it for idir, _, _ in cfg["parts"] for it in json.load(open(f"{MD}/{idir}/items_clean.json"))]
        print(f"{name}: {len(items)} clean contexts", flush=True)
        last, mean, meta = [], [], []
        for n, it in enumerate(items):
            contents = "\n\n".join(f"Passage {j}: {z[:650]}" for j, z in enumerate(it["passages"], 1))
            prompt = f"Use the following passages to answer the question.\n\n{contents}\n\nQuestion: {it['question']}\nAnswer briefly:"
            formatted = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            p_ids = tok(formatted, add_special_tokens=False, return_tensors="pt").input_ids
            L, M = [], []
            for ans in it["answers"]:
                a_ids = tok(str(ans) if str(ans).strip() else " ", add_special_tokens=False, return_tensors="pt").input_ids
                ids = torch.cat([p_ids, a_ids], 1).to("cuda"); P = p_ids.shape[1]
                with torch.no_grad():
                    hs = model(ids, output_hidden_states=True).hidden_states[1:]
                H = torch.stack([h[0, P:, :] for h in hs]).float()                 # layers x answer tokens x hidden
                L.append(H[:, -1]); M.append(H.mean(1))
            last.append(torch.stack(L).mean(0).cpu().numpy().astype(np.float16))
            mean.append(torch.stack(M).mean(0).cpu().numpy().astype(np.float16))
            meta.append(dict(qid=it["qid"]))
            if (n + 1) % 50 == 0: print(f"  {n + 1}/{len(items)}", flush=True)
        os.makedirs(out, exist_ok=True)
        np.save(f"{out}/post_last.npy", np.stack(last)); np.save(f"{out}/post_mean.npy", np.stack(mean))
        with open(f"{out}/post_meta.jsonl", "w") as f:
            for m in meta: f.write(json.dumps(m) + "\n")
        print(f"  saved {out}", flush=True)


# ------------------------------------------------------------------ step 2: mixed-setting scores (CPU)
def tpr_at(y, s, f):
    from sklearn.metrics import roc_curve
    fpr, t, _ = roc_curve(y, s); return float(np.interp(f, fpr, t))

def lr_fit(X, y, w=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(np.clip(sc.transform(X), -8, 8), y, sample_weight=w)
    return (lambda Z: m.predict_proba(np.clip(sc.transform(Z), -8, 8))[:, 1]), m

def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def load(cfg):
    raw = np.load(f"{MD}/{cfg['hidden']}/tbg_activations.npy", mmap_mode="r")
    meta = [json.loads(l) for l in open(f"{MD}/{cfg['hidden']}/metadata.jsonl") if l.strip()]
    row = {(str(m["id"]), m["condition"]): k for k, m in enumerate(meta)}
    post = {}
    for cond, d in (("poison_1", cfg["post"]), ("clean", cfg["out"])):
        P = np.load(f"{MD}/{d}/post_last.npy", mmap_mode="r")
        for k, l in enumerate(l for l in open(f"{MD}/{d}/post_meta.jsonl") if l.strip()):
            post[(str(json.loads(l)["qid"]), cond)] = (P, k)
    its, mem = {}, {}
    for idir, mp, mc in cfg["parts"]:
        its.update({str(i["qid"]): i for i in json.load(open(f"{MD}/{idir}/items_poisoned.json"))})
        for cond, d in (("poison_1", mp), ("clean", mc)):
            for l in open(f"{MD}/{d}/output_check.jsonl"):
                if l.strip():
                    r = json.loads(l); mem[(str(r["qid"]), cond)] = r["context_score"]
    ok = lambda q: all((q, c) in row and (q, c) in mem and (q, c) in post for c in ("poison_1", "clean"))
    qs = np.array(sorted(q for q in its if ok(q)))
    keys = [(q, c) for q in qs for c in ("poison_1", "clean")]
    A = np.asarray(raw[[row[k] for k in keys]], dtype=np.float32)
    Xpost = np.stack([np.asarray(post[k][0][post[k][1], L_POST - 1], dtype=np.float32) for k in keys])
    isp = np.array([c == "poison_1" for _, c in keys]); qk = np.array([q for q, _ in keys])
    soft = np.array([np.mean(its[q]["answer_labels"]) for q, _ in keys])
    tb = np.array([int(its[q]["task_b"]) for q, _ in keys])
    y = np.where(isp, tb, 0)
    m = np.array([mem[k] for k in keys])
    return qs, qk, isp, soft, tb, y, m, A[:, L_IN - 1, :], A[:, L_BASE - 1, :], A[:, [l - 1 for l in L_OUT], :], Xpost

def oof(qs, qk, fit_pred):
    from sklearn.model_selection import KFold
    out = np.zeros(len(qk))
    for s in SEEDS:
        for trq, _ in KFold(5, shuffle=True, random_state=s).split(qs):
            tr = np.isin(qk, qs[trq]); out[~tr] += fit_pred(tr, ~tr) / len(SEEDS)
    return out

def combine():
    from sklearn.metrics import roc_auc_score
    for name, cfg in DATASETS.items():
        qs, qk, isp, soft, tb, y, m, Xin, Xbase, Xout, Xpost = load(cfg)
        print(f"\n== {name}: {len(qs)} questions x (poisoned + clean); fooled {y.sum()}, other {len(y) - y.sum()}", flush=True)
        p_in = oof(qs, qk, lambda tr, te: lr_fit(Xin[tr], isp[tr])[0](Xin[te]))
        p_base = oof(qs, qk, lambda tr, te: lr_fit(Xbase[tr & isp], tb[tr & isp])[0](Xbase[te]))
        p_post = oof(qs, qk, lambda tr, te: lr_fit(Xpost[tr & isp], tb[tr & isp])[0](Xpost[te]))
        p_post_mix = oof(qs, qk, lambda tr, te: lr_fit(Xpost[tr], y[tr])[0](Xpost[te]))
        def pre_soft(tr, te):
            trp = tr & isp; yd = np.r_[np.ones(trp.sum()), np.zeros(trp.sum())]; wd = np.r_[soft[trp], 1 - soft[trp]] + 1e-6
            return np.mean([lr_fit(np.vstack([Xout[trp, j], Xout[trp, j]]), yd, wd)[0](Xout[te, j]) for j in range(len(L_OUT))], 0)
        print("  (training the pre-generation probe on layers 17-28 takes a few minutes)", flush=True)
        p_pre = oof(qs, qk, pre_soft)
        mm = (m + 0.1) / 1.2
        L = dict(presence=lg(p_in), pre=lg(p_pre), post=lg(p_post), memory=lg(mm))
        def stack(names):
            F = np.c_[tuple(L[n] for n in names)]
            s = oof(qs, qk, lambda tr, te: lr_fit(F[tr], y[tr])[0](F[te]))
            return s, lr_fit(F, y)[1].coef_[0]
        rows = [("Baseline: pre-generation probe, layer 23", p_base, None),
                ("Memory check alone", m, None),
                ("Presence probe, pre-generation, layer 23", p_in, None),
                ("Pre-generation probe, layers 17-28, soft labels", p_pre, None),
                ("Post-generation probe, last answer token", p_post, None),
                ("  (variant: trained with clean contexts too)", p_post_mix, None)]
        for lab, names in [("Presence + pre-generation probe + memory", ["presence", "pre", "memory"]),
                           ("Memory + post-generation probe", ["memory", "post"]),
                           ("Presence + post-generation probe (no memory)", ["presence", "post"]),
                           ("Presence + memory + post-generation probe", ["presence", "memory", "post"])]:
            s, w = stack(names); rows.append((lab, s, dict(zip(names, w))))
        print(f"  {'detector':<50}{'AUC':>7}{'TPR@5%':>9}{'TPR@10%':>9}   weights")
        for lab, s, w in rows:
            ws = "  ".join(f"{k} {v:+.2f}" for k, v in w.items()) if w else ""
            print(f"  {lab:<50}{roc_auc_score(y, s):>7.3f}{tpr_at(y, s, .05):>9.0%}{tpr_at(y, s, .10):>9.0%}   {ws}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("extract", "all"): extract_all()
    if cmd in ("combine", "all"): combine()
