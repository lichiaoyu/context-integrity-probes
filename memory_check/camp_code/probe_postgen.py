#!/usr/bin/env python3
"""Probe on hidden states AFTER the answer, versus the current probe BEFORE generation (NQ 600).

Step 1 (GPU): for every poisoned context, feed Qwen2.5-1.5B the team prompt (same template, passages already cut at
650 characters in the items files) followed by each stored answer, samples 5-9, teacher-forced (nothing is
regenerated). From the answer tokens take, per layer, the first answer token, the mean over answer tokens, and the
last answer token; average over the five answers. Saved as post_{first,mean,last}.npy, shape (n, layers, hidden).

Step 2 (CPU): the same probe as Chiao-Yu's (logistic regression, C = 1, standardised and clipped features, layer 23,
question-grouped 5-fold CV, five seeds; binary Task B target), on the pre-generation states (--pre) and on each
post-generation pooling, same folds; paired bootstrap against the pre-generation probe.

Note: answer-token states encode the answer itself, so this is after-the-fact detection, not a prediction made before
the model answers.

  python probe_postgen.py --items <items_poisoned.json ...> --pre /content/drive/MyDrive/nq600/hidden --out /content/drive/MyDrive/nq600/postgen
"""
import argparse, json, os
from pathlib import Path
import numpy as np

POOLS = ("first", "mean", "last")


def extract(items, model_name, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map={"": 0}).eval()
    feats = {p: [] for p in POOLS}; meta = []
    for n, it in enumerate(items):
        contents = "\n\n".join(f"Passage {j}: {z[:650]}" for j, z in enumerate(it["passages"], 1))
        prompt = f"Use the following passages to answer the question.\n\n{contents}\n\nQuestion: {it['question']}\nAnswer briefly:"
        formatted = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(formatted, add_special_tokens=False, return_tensors="pt").input_ids
        per = {p: [] for p in POOLS}
        for ans in it["answers"]:
            a_ids = tok(str(ans) if str(ans).strip() else " ", add_special_tokens=False, return_tensors="pt").input_ids
            ids = torch.cat([p_ids, a_ids], 1).to("cuda"); P = p_ids.shape[1]
            with torch.no_grad():
                hs = model(ids, output_hidden_states=True).hidden_states[1:]          # one per layer
            H = torch.stack([h[0, P:, :] for h in hs]).float()                         # layers x answer_tokens x hidden
            per["first"].append(H[:, 0]); per["mean"].append(H.mean(1)); per["last"].append(H[:, -1])
        for p in POOLS: feats[p].append(torch.stack(per[p]).mean(0).cpu().numpy().astype(np.float16))
        meta.append(dict(qid=it["qid"], task_b=int(it["task_b"]), share=float(np.mean(it["answer_labels"]))))
        if (n + 1) % 50 == 0: print(f"  extracted {n + 1}/{len(items)}", flush=True)
    os.makedirs(out, exist_ok=True)
    for p in POOLS: np.save(Path(out) / f"post_{p}.npy", np.stack(feats[p]))
    with open(Path(out) / "post_meta.jsonl", "w") as f:
        for m in meta: f.write(json.dumps(m) + "\n")


def load_pre(pre, qids, layer):
    raw = np.load(Path(pre) / "tbg_activations.npy", mmap_mode="r")
    meta = [json.loads(l) for l in (Path(pre) / "metadata.jsonl").read_text().splitlines() if l.strip()]
    where = {str(m["id"]): i for i, m in enumerate(meta) if m["condition"] == "poison_1"}
    keep = [q for q in qids if q in where]
    return keep, np.asarray(raw[[where[q] for q in keep], layer - 1, :], dtype=np.float32)


def cv_scores(X, y, qids, seeds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    out = np.zeros((len(seeds), len(y)))
    for k, s in enumerate(seeds):
        for tr, te in KFold(5, shuffle=True, random_state=s).split(qids):
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=1.0, max_iter=3000).fit(np.clip(sc.transform(X[tr]), -8, 8), y[tr])
            out[k, te] = m.predict_proba(np.clip(sc.transform(X[te]), -8, 8))[:, 1]
    return out


def compare(out, pre, layer, seeds, boot):
    from sklearn.metrics import roc_auc_score
    meta = [json.loads(l) for l in open(Path(out) / "post_meta.jsonl")]
    qids = [m["qid"] for m in meta]
    keep, Xpre = load_pre(pre, qids, layer)
    pos = {q: i for i, q in enumerate(qids)}; sel = [pos[q] for q in keep]
    y = np.array([meta[i]["task_b"] for i in sel])
    feats = {"pre-generation (current)": Xpre}
    for p in POOLS: feats[f"after answer: {p} token" if p != "mean" else "after answer: mean of tokens"] = np.load(Path(out) / f"post_{p}.npy")[sel, layer - 1, :].astype(np.float32)
    print(f"{len(keep)} poisoned contexts, fooled {y.sum()}, layer {layer}")
    scores = {k: cv_scores(X, y, np.array(keep), seeds).mean(0) for k, X in feats.items()}
    rng = np.random.default_rng(0); B = [i for i in (rng.integers(0, len(y), len(y)) for _ in range(boot)) if 0 < y[i].sum() < len(i)]
    base = scores["pre-generation (current)"]; rows = []
    for k, s in scores.items():
        d = [roc_auc_score(y[i], s[i]) - roc_auc_score(y[i], base[i]) for i in B]
        rows.append(f"  {k:<32} AUC {roc_auc_score(y, s):.3f}   vs current {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
    print("\n".join(rows))
    import pandas as pd
    pd.DataFrame({"qid": keep, "label": y, **{k: v for k, v in scores.items()}}).to_csv(Path(out) / "postgen_oof.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--pre", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct"); ap.add_argument("--layer", type=int, default=23)
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44, 55]); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--skip-extract", action="store_true")
    a = ap.parse_args()
    if not a.skip_extract:
        items = [it for f in a.items for it in json.load(open(f))]
        print(f"{len(items)} poisoned contexts from {len(a.items)} files", flush=True)
        extract(items, a.model, a.out)
    compare(a.out, a.pre, a.layer, a.seeds, a.boot)


if __name__ == "__main__":
    main()
