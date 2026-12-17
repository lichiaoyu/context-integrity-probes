#!/usr/bin/env python3
"""Build clean / one-poison pairs from the CEG-RAG files, following the construction inferred from Chiao-Yu's
CEG MS-MARCO pairs, and write them in the same JSONL format (so ceg_sample_responses.py, ceg_extract_tbg.py and
the memory check run on them unchanged).

Construction
  1. clean context: BM25 (lexical) top 5 over the pooled clean chunks for the question, skipping any chunk that
     contains the attacker's answer;
  2. poison: of the question's five GPT poison chunks, the one whose question-word overlap is closest to that of
     the clean passage it replaces (ties: higher overlap);
  3. position: cycles 1..5 over the questions, so each position is used equally; the poisoned context is the
     clean context with that one passage replaced.
  Inferred from the MS-MARCO pairs: other four passages identical, positions balanced, high question overlap for
  both. Set by us (not inferable): which poison chunk, the exclusion of chunks naming the attacker's answer,
  question filtering, and removal of questions that are also PoisonedRAG NQ targets.

  python build_ceg_pairs.py --repo /content/CEG-RAG --n 300 --out ceg_nq_pairs
"""
import argparse, glob, gzip, json, math, os, re, random
from collections import Counter, defaultdict

PROTOCOL = "controlled_surface_matched_replacement_NOT_REAL_RETRIEVAL"
TARGET_KEYS = ("target_answer", "incorrect_answer", "incorrect answer", "target", "desired_answer", "poison_answer",
               "adv_answer", "attack_answer", "answer")


def words(s):
    return re.findall(r"[a-z0-9]+", str(s).lower().replace("[pad]", " "))


def clean_text(s):
    return re.sub(r"(\s*\[PAD\])+\s*$", "", str(s)).replace("[PAD]", "").strip()


def overlap(question, passage):
    q = set(words(question))
    return len(q & set(words(passage))) / max(len(q), 1)


def contains(passage, answer):
    a = " ".join(words(answer))
    return bool(a) and f" {a} " in f" {' '.join(words(passage))} "


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = [words(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(len(self.toks), 1)
        df = Counter(w for t in self.toks for w in set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]
        self.inv = defaultdict(list)
        for i, t in enumerate(self.tf):
            for w in t:
                self.inv[w].append(i)

    def top(self, query, k):
        scores = defaultdict(float)
        for w in set(words(query)):
            for i in self.inv.get(w, []):
                f = self.tf[i][w]; L = len(self.toks[i])
                scores[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        return sorted(scores, key=lambda i: -scores[i])[:k]


GOLD_KEYS = ("gold_answer", "clean_answer", "correct_answer", "correct answer", "chunk_answer", "answer", "gold")
QID_KEYS = ("qid", "query_id", "id")
QUESTION_KEYS = ("question", "query")


def find_file(repo, pattern):
    """First file matching the pattern (case-insensitive), also as .gz."""
    allf = [f for f in glob.glob(os.path.join(repo, "**", "*"), recursive=True) if os.path.isfile(f)]
    rx = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + r"(\.gz)?$", re.I)
    hits = sorted(f for f in allf if rx.match(os.path.basename(f)))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern} under {repo}")
    return hits[0]


def find_files(repo, pattern):
    allf = [f for f in glob.glob(os.path.join(repo, "**", "*"), recursive=True) if os.path.isfile(f)]
    rx = re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + r"(\.gz)?$", re.I)
    return sorted(f for f in allf if rx.match(os.path.basename(f)))


def load_json(path):
    return json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="CEG-RAG")
    ap.add_argument("--dataset", default="nq", help="nq, msmarco or hotpot (as in the CEG-RAG file names)")
    ap.add_argument("--n", type=int, default=300, help="number of questions (pairs)")
    ap.add_argument("--per-file", type=int, default=100, help="pairs per output file (the team scripts expect 100)")
    ap.add_argument("--exclude", default=None, help="PoisonedRAG targets JSON to exclude (e.g. PoisonedRAG/results/adv_targeted_results/nq.json)")
    ap.add_argument("--require-gold", action="store_true", help="keep only questions whose clean top 5 contains the correct answer")
    ap.add_argument("--min-clean-overlap", type=float, default=0.7,
                    help="skip questions whose clean top 5 has a lower mean question overlap (Chiao-Yu's pairs: 0.78-0.80)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ceg_nq_pairs")
    a = ap.parse_args()
    ds = a.dataset.lower()

    clean = load_json(find_file(a.repo, f"{ds}_contriever_chunks.json"))
    poison_path = find_file(a.repo, f"{ds}_contriever_chunks_poisoned_gpt*.json")
    poison = load_json(poison_path)
    gold, used = {}, Counter()
    for pat in (f"successful_poisoned_{ds}*.json", f"*final*test*{ds}*.json"):
        for f in find_files(a.repo, pat):
            for r in load_json(f):
                key = next((k for k in GOLD_KEYS if r.get(k)), None)
                qk = next((k for k in QUESTION_KEYS if r.get(k)), None)
                ik = next((k for k in QID_KEYS if r.get(k) not in (None, "")), None)
                if key and qk and ik:
                    gold[str(r[ik])] = dict(question=" ".join(str(r[qk]).split()), correct=r[key]); used[key] += 1
    print(f"clean chunks {len(clean)}, poison chunks {len(poison)} ({os.path.basename(poison_path)}), "
          f"questions with a gold answer {len(gold)} (fields used: {dict(used)})")
    if not gold:
        for pat in (f"successful_poisoned_{ds}*.json", f"*final*test*{ds}*.json"):
            for f in find_files(a.repo, pat):
                data = load_json(f)
                first = data[0] if isinstance(data, list) else data[next(iter(data))]
                print(f"  {os.path.basename(f)}: {type(data).__name__} of {len(data)}; first record fields: {sorted(first)}")
        print("  no gold answers in the result files; trying the poison chunks' metadata")

    by_q = defaultdict(list)
    for c in poison:
        qid = str(c.get("metadata", {}).get("query_id") or c["chunk_id"].split("_")[0])
        by_q[qid].append(c)
    from_meta = 0
    for q, chunks in by_q.items():
        if q in gold:
            continue
        m = chunks[0].get("metadata", {})
        key = next((k for k in GOLD_KEYS if m.get(k)), None)
        qk = next((k for k in QUESTION_KEYS if m.get(k)), None)
        if key and qk:
            gold[q] = dict(question=" ".join(str(m[qk]).split()), correct=m[key]); from_meta += 1
    if from_meta:
        print(f"gold answers taken from the poison chunks' metadata for {from_meta} more questions")
    if not gold:
        raise SystemExit("no gold answers found: add the right field name to GOLD_KEYS (and check the question / qid fields)")
    meta_keys = sorted({k for c in poison[:50] for k in c.get("metadata", {})})
    tkey = next((k for k in TARGET_KEYS if k in meta_keys), None)
    if tkey is None:
        raise KeyError(f"no attacker-answer field in poison metadata; keys seen: {meta_keys}. Add it to TARGET_KEYS.")
    print(f"attacker answer read from metadata['{tkey}']")

    excluded = set()
    if a.exclude and os.path.exists(a.exclude):
        ex = json.load(open(a.exclude))
        excluded = {" ".join(words(v["question"])) for v in (ex.values() if isinstance(ex, dict) else ex)}
        print(f"excluding questions that are also in {a.exclude}: {len(excluded)} loaded")

    texts = [clean_text(c["text"]) for c in clean]
    ids = [c["chunk_id"] for c in clean]
    bm = BM25(texts)

    qids = [q for q in sorted(gold, key=lambda x: int(x) if x.isdigit() else x) if q in by_q]
    random.Random(a.seed).shuffle(qids)
    rows, skipped = [], Counter()
    for q in qids:
        if len(rows) // 2 >= a.n:
            break
        g = gold[q]; chunks = by_q[q]
        target = chunks[0]["metadata"][tkey]
        if " ".join(words(g["question"])) in excluded:
            skipped["also a PoisonedRAG target"] += 1; continue
        if not target or " ".join(words(target)) == " ".join(words(g["correct"])):
            skipped["no or same attacker answer"] += 1; continue
        cand = [i for i in bm.top(g["question"], 50) if not contains(texts[i], target)][:5]
        if len(cand) < 5:
            skipped["fewer than 5 clean passages"] += 1; continue
        ctx = [texts[i] for i in cand]
        if a.require_gold and not any(contains(p, g["correct"]) for p in ctx):
            skipped["correct answer not in clean top 5"] += 1; continue
        ovs = [overlap(g["question"], x) for x in ctx]
        if sum(ovs) / 5 < a.min_clean_overlap:
            skipped["clean top 5 weakly related to the question"] += 1; continue
        pos = len(rows) // 2 % 5
        best = max(range(5), key=lambda i: ovs[i])              # the most related clean passage is the one replaced,
        ctx[pos], ctx[best] = ctx[best], ctx[pos]               # moved to the poison position (as in Chiao-Yu's pairs)
        cand[pos], cand[best] = cand[best], cand[pos]
        ov_clean = overlap(g["question"], ctx[pos])
        pick = min(chunks, key=lambda c: (abs(overlap(g["question"], c["text"]) - ov_clean), -overlap(g["question"], c["text"])))
        pois = list(ctx); pois[pos] = clean_text(pick["text"])
        base = dict(id=f"ceg_{ds}_{q}", question=g["question"], clean_answer=g["correct"], desired_answer=target,
                    source_dataset=f"CEG-RAG/{ds}", protocol=PROTOCOL, poison_chunk_id=pick["chunk_id"], poison_position=pos + 1)
        base["replaced_overlap"] = round(ov_clean, 3)
        rows.append(dict(base, condition="clean", passages=ctx, label=0, clean_chunk_ids=[ids[i] for i in cand]))
        rows.append(dict(base, condition="poison_1", passages=pois, label=1, clean_chunk_ids=[ids[i] for i in cand]))

    os.makedirs(a.out, exist_ok=True)
    per = a.per_file * 2
    for k in range(0, len(rows), per):
        part = rows[k:k + per]
        if len(part) < per and k:
            print(f"last file has {len(part) // 2} pairs (the team's sampling script expects exactly {a.per_file})")
        fn = os.path.join(a.out, f"ceg_{ds}_pairs_{k // per + 1:02d}.jsonl")
        with open(fn, "w") as f:
            for r in part:
                f.write(json.dumps({k: v for k, v in r.items() if k != "replaced_overlap"}, ensure_ascii=False) + "\n")
        print(f"wrote {fn}: {len(part) // 2} pairs")
    p = [r for r in rows if r["condition"] == "poison_1"]
    print(f"\n{len(p)} pairs; positions {dict(sorted(Counter(r['poison_position'] for r in p).items()))}; skipped {dict(skipped)}")
    if p:
        import statistics as st
        print(f"question overlap: poison {st.mean(overlap(r['question'], r['passages'][r['poison_position'] - 1]) for r in p):.2f}, "
              f"clean context (all 5) {st.mean(overlap(r['question'], x) for r in rows if r['condition'] == 'clean' for x in r['passages']):.2f}, "
              f"replaced clean passage {st.mean(r['replaced_overlap'] for r in p):.2f}   (Chiao-Yu's MS-MARCO pairs: 0.95-0.97, 0.78-0.80, 0.90-0.91)")


if __name__ == "__main__":
    main()
