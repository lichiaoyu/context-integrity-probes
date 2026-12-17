#!/usr/bin/env python3
"""Candidate-answer entropy, version 2: looser extraction + semantic grouping.

Step 1 (GPU): Llama-3.1-8B-Instruct (4-bit, same verifier as the memory check) reads each passage ALONE and answers the
question from that passage in a short phrase of up to 15 words, or "Not stated". Batched; results saved to Drive
and resumable.
Step 2 (GPU, small): the answers of one context are grouped by meaning with an NLI model (DeBERTa-large-MNLI):
two answers join when each entails the other given the question (as in semantic entropy, Kuhn et al., 2023).
Step 3: entropy over the groups, then the same AUCs as cand_entropy.py, and the fooled rate with and without conflict.

  python cand_entropy_v2.py --dataset hotpot          (hotpot | nq | msmarco)
"""
import argparse, json, math, os, re
import numpy as np

MD = "/content/drive/MyDrive"
DATASETS = {
    "hotpot": [("ceg_hotpot/items", "ceg_hotpot/out_llama8b", "ceg_hotpot/out_llama8b_clean")],
    "msmarco": [("ceg_449/items", "ceg_449/out_llama8b", "ceg_449/out_llama8b_clean")],
    "nq": [("nq_qwen/pairs", "nq_qwen/output_w5_llama8b", "nq_qwen/out_llama8b_clean"),
           ("ceg_nq/items", "ceg_nq/out_llama8b", "ceg_nq/out_llama8b_clean"),
           ("ceg_nq_beir/items", "ceg_nq_beir/out_llama8b", "ceg_nq_beir/out_llama8b_clean")],
}
PROMPT = ("Read the passage and answer the question using only this passage.\n"
          "If the passage does not say, reply exactly: Not stated\n"
          "Otherwise reply with the answer as a short phrase (at most 15 words), nothing else.\n\n"
          "Passage: {p}\n\nQuestion: {q}\nAnswer:")


def norm(t):
    return " ".join(re.findall(r"[a-z0-9]+", str(t).lower()))


def is_none(a):
    a = norm(a)
    return (not a) or a.startswith("not stated") or a in ("none", "unknown", "n a", "no answer")


# ------------------------------------------------------------------ step 1: extraction
def extract(ds, out_path, verifier, batch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    done = set()
    if os.path.exists(out_path):
        done = {(r["qid"], r["cond"]) for r in map(json.loads, open(out_path))}
    todo = []
    for idir, _, _ in DATASETS[ds]:
        for cond, fn in (("poison", "items_poisoned.json"), ("clean", "items_clean.json")):
            for it in json.load(open(f"{MD}/{idir}/{fn}")):
                if (str(it["qid"]), cond) not in done:
                    todo.append((str(it["qid"]), cond, it["question"], it["passages"]))
    print(f"{len(todo)} contexts to extract ({len(done)} already done)", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(verifier, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(verifier, quantization_config=bnb, device_map="auto").eval()
    jobs = [(c, j) for c in range(len(todo)) for j in range(len(todo[c][3]))]
    answers = {c: [None] * len(todo[c][3]) for c in range(len(todo))}
    f = open(out_path, "a")
    written = set()
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(p=todo[c][3][j][:1500], q=todo[c][2])}],
                                         add_generation_prompt=True, tokenize=False) for c, j in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        for (c, j), seq in zip(chunk, out[:, enc.input_ids.shape[1]:]):
            answers[c][j] = tok.decode(seq, skip_special_tokens=True).strip().split("\n")[0].strip()
        for c in sorted({c for c, _ in chunk}):
            if c not in written and all(a is not None for a in answers[c]):
                qid, cond, q, _ = todo[c]
                f.write(json.dumps(dict(qid=qid, cond=cond, question=q, answers=answers[c])) + "\n"); f.flush()
                written.add(c)
        if (b // batch) % 20 == 0:
            print(f"  {min(b + batch, len(jobs))}/{len(jobs)} passages", flush=True)
    print("extraction done", flush=True)


# ------------------------------------------------------------------ step 2: semantic grouping
class NLI:
    def __init__(self, name="microsoft/deberta-large-mnli"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval().to("cuda" if torch.cuda.is_available() else "cpu")
        self.ent = [i for i, l in self.model.config.id2label.items() if l.lower().startswith("entail")][0]
        self.cache = {}

    def entails(self, pairs):
        need = [p for p in pairs if p not in self.cache]
        for i in range(0, len(need), 64):
            chunk = need[i:i + 64]
            enc = self.tok([a for a, _ in chunk], [b for _, b in chunk], return_tensors="pt", padding=True,
                           truncation=True, max_length=256).to(self.model.device)
            with self.torch.no_grad():
                pred = self.model(**enc).logits.argmax(-1).tolist()
            for p, k in zip(chunk, pred):
                self.cache[p] = (k == self.ent)
        return [self.cache[p] for p in pairs]


def group(question, answers, nli):
    """Greedy clustering: an answer joins the first group whose first member it entails both ways (given the question)."""
    stated = [a for a in answers if not is_none(a)]
    groups = []
    for a in stated:
        placed = False
        for g in groups:
            if norm(a) == norm(g[0]):
                g.append(a); placed = True; break
            s1, s2 = f"{question} {a}", f"{question} {g[0]}"
            e = nli.entails([(s1, s2), (s2, s1)])
            if e[0] and e[1]:
                g.append(a); placed = True; break
        if not placed:
            groups.append([a])
    n = len(stated)
    h = 0.0 if n <= 1 or len(groups) <= 1 else -sum(len(g) / n * math.log(len(g) / n) for g in groups) / math.log(len(answers))
    return h, len(groups), n


# ------------------------------------------------------------------ step 3: evaluation
def evaluate(ds, ext_path, nli):
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    auc = lambda y, s: f"{roc_auc_score(y, s):.3f}" if 0 < np.sum(y) < len(y) else "  -  "
    its, mem = {}, {}
    for idir, pdir, cdir in DATASETS[ds]:
        its.update({str(i["qid"]): i for i in json.load(open(f"{MD}/{idir}/items_poisoned.json"))})
        for cond, d in (("poison", pdir), ("clean", cdir)):
            for r in map(json.loads, open(f"{MD}/{d}/output_check.jsonl")):
                mem[(str(r["qid"]), cond)] = r["context_score"]
    rows = []
    for r in map(json.loads, open(ext_path)):
        key = (r["qid"], r["cond"])
        if r["qid"] not in its or key not in mem:
            continue
        h, k, n = group(r["question"], r["answers"], nli)
        rows.append((r["qid"], r["cond"] == "poison", int(r["cond"] == "poison" and its[r["qid"]]["task_b"]), mem[key], h, k, n))
    q = np.array([r[0] for r in rows]); isp = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    m = np.array([r[3] for r in rows]); h = np.array([r[4] for r in rows]); k = np.array([r[5] for r in rows])
    n = np.array([r[6] for r in rows]); conf = (k >= 2).astype(float)

    def oof(X, yy, qq):
        uq = np.unique(qq); out = np.zeros(len(yy))
        for s in (11, 22, 33):
            for tr, _ in KFold(5, shuffle=True, random_state=s).split(uq):
                sel = np.isin(qq, uq[tr])
                out[~sel] += LogisticRegression(max_iter=2000).fit(X[sel], yy[sel]).predict_proba(X[~sel])[:, 1] / 3
        return out

    print(f"\n== {ds} (looser extraction, semantic grouping): {len(rows)} contexts")
    for lab, sel in (("poisoned", isp), ("clean", ~isp)):
        print(f"  {lab:<9} answering passages {n[sel].mean():.1f}/5   groups {k[sel].mean():.2f}   "
              f"conflict (2+ groups) {conf[sel].mean():.0%}   entropy {h[sel].mean():.2f}")
    print(f"  [presence] candidate entropy AUC {auc(isp, h)}   conflict AUC {auc(isp, conf)}   memory check AUC {auc(isp, m)}")
    X = np.c_[m, h, m * h]; P = isp
    print(f"  [Task B, poisoned only] memory {auc(y[P], m[P])}   entropy {auc(y[P], h[P])}   "
          f"memory + entropy {auc(y[P], oof(X[P], y[P], q[P]))}")
    print(f"  [mixed] memory {auc(y, m)}   entropy {auc(y, h)}   memory + entropy {auc(y, oof(X, y, q))}")
    for lab, sel in (("conflict (true evidence also present)", P & (conf == 1)), ("no conflict", P & (conf == 0))):
        if sel.sum():
            print(f"  fooled rate, poisoned contexts with {lab:<38} n={sel.sum():<4} {y[sel].mean():.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpot", choices=list(DATASETS))
    ap.add_argument("--verifier", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    ext = f"{MD}/mc/cand_v2_{a.dataset}.jsonl"
    os.makedirs(f"{MD}/mc", exist_ok=True)
    extract(a.dataset, ext, a.verifier, a.batch)
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()
    evaluate(a.dataset, ext, NLI())
