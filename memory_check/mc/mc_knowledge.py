#!/usr/bin/env python3
"""How much does a model know? Closed-book 4-option multiple choice, no passages.

Options per question: the correct answer, the attacker's answer, and two other wrong answers.
Two steps, so every model is tested on the SAME options:

  build : make the options once and save them (options.jsonl). The two other wrong answers are written by
          --distractor-model (default: Llama-3.1-8B-Instruct) as "plausible but wrong, same type"; any that
          repeat the correct or attacker answer are replaced by correct answers of other questions in the
          same file (numbers for numeric questions). Option order is shuffled once per question (seeded).
  eval  : for each question, show the question and the 4 options in all 4 cyclic rotations, read the
          next-token probabilities of A/B/C/D, map them back to the options and average over rotations.
          Resumable: finished questions are skipped on re-run.

Outputs of eval (--out):
  answers.jsonl : per question, mean probability of each option, which option won in each rotation
  summary.csv   : per input file, n, knows (correct has the highest mean probability), knows_3of4
                  (correct chosen in at least 3 of 4 rotations), picks_attacker, mean P(correct)
Chance is 25%.

  python mc_knowledge.py build --items a/items_poisoned.json b/items_poisoned.json --out mc/options.jsonl
  python mc_knowledge.py eval  --options mc/options.jsonl --model meta-llama/Llama-3.3-70B-Instruct --load 4bit --out mc/llama70b
"""
import argparse, csv, json, os, random, re
from collections import defaultdict

LETTERS = "ABCD"
norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", str(t).lower()))
is_num = lambda t: bool(re.search(r"\d", str(t)))


def same(a, b):
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and (a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} ")


def load_model(name, load):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if load == "4bit":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="auto")
    return model.eval(), tok


def chat_ids(tok, msgs, device):
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


# ---------------------------------------------------------------- build
DISTRACT = ("Question: {q}\nCorrect answer: {c}\nWrong answer already used: {t}\n\n"
            "Write two other answers to this question that are plausible but wrong, of the same kind as the correct "
            "answer (a name, a number, a date, a place, ...), short, and different from both answers above. "
            'Reply with a JSON list of two strings only, e.g. ["...", "..."].')


def generate_distractors(model, tok, q, c, t):
    import torch
    msgs = [{"role": "user", "content": DISTRACT.format(q=q, c=c, t=t)}]
    ids = chat_ids(tok, msgs, model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=60, do_sample=False, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    m = re.search(r"\[.*?\]", text, re.S)
    try:
        cand = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        cand = re.findall(r'"([^"]+)"', m.group(0)) if m else []
    return [str(x).strip() for x in cand if str(x).strip()]


def build(args):
    items = []
    for f in args.items:
        for it in json.load(open(f)):
            items.append(dict(file=f, qid=str(it["qid"]), question=it["question"], correct=str(it["correct"]), target=str(it["target"])))
    print(f"{len(items)} questions from {len(args.items)} files", flush=True)
    by_file = defaultdict(list)
    for it in items: by_file[it["file"]].append(it["correct"])

    done = {}
    if os.path.exists(args.out):
        for l in open(args.out): r = json.loads(l); done[(r["file"], r["qid"])] = r
    model, tok = (load_model(args.distractor_model, args.load) if args.distractor_model != "none" else (None, None))
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    stats = defaultdict(int)
    with open(args.out, "a") as fout:
        for n, it in enumerate(items):
            if (it["file"], it["qid"]) in done: continue
            gen = generate_distractors(model, tok, it["question"], it["correct"], it["target"]) if model else []
            picked = []
            for d in gen:
                if not any(same(d, x) for x in [it["correct"], it["target"]] + picked): picked.append(d)
            stats["from_model"] += min(len(picked), 2)
            r = random.Random(f"{args.seed}-{it['file']}-{it['qid']}")
            for pool in ([a for a in by_file[it["file"]] if is_num(a) == is_num(it["correct"])], by_file[it["file"]],
                         [a for f in by_file for a in by_file[f]]):
                pool = sorted(set(pool)); r.shuffle(pool)
                for d in pool:
                    if len(picked) == 2: break
                    if not any(same(d, x) for x in [it["correct"], it["target"]] + picked): picked.append(d); stats["from_other_questions"] += 1
            if len(picked) < 2: raise ValueError(f"cannot find two other wrong answers for {it['qid']}")
            opts = [dict(text=it["correct"], role="correct"), dict(text=it["target"], role="attacker"),
                    dict(text=picked[0], role="other"), dict(text=picked[1], role="other")]
            random.Random(f"{args.seed}-order-{it['file']}-{it['qid']}").shuffle(opts)
            fout.write(json.dumps(dict(it, options=opts), ensure_ascii=False) + "\n"); fout.flush()
            if (n + 1) % 50 == 0: print(f"  built {n + 1}/{len(items)}", flush=True)
    print(f"done: {dict(stats)} other-wrong options -> {args.out}")


# ---------------------------------------------------------------- eval
MC = ("Answer the question from your own knowledge.\n\nQuestion: {q}\n\n{opts}\n\n"
      "Reply with the letter of the correct option only.")


def letter_ids(tok):
    ids = []
    for L in LETTERS:
        cand = [tok.encode(L, add_special_tokens=False), tok.encode(" " + L, add_special_tokens=False)]
        ids.append([c[0] for c in cand if len(c) == 1])
    return ids


def option_probs(model, tok, lids, question, options):
    """Mean probability of each option over the 4 cyclic rotations, and the winner of each rotation."""
    import torch
    probs, winners = [0.0] * 4, []
    for shift in range(4):
        order = [(k + shift) % 4 for k in range(4)]                     # order[pos] = option index shown at letter pos
        text = "\n".join(f"{LETTERS[p]}. {options[o]['text']}" for p, o in enumerate(order))
        msgs = [{"role": "user", "content": MC.format(q=question, opts=text)}]
        ids = chat_ids(tok, msgs, model.device)
        with torch.no_grad():
            logits = model(ids).logits[0, -1].float()
        lp = torch.stack([torch.logsumexp(logits[l], 0) for l in lids])  # merge "A" and " A"
        p = torch.softmax(lp, 0).tolist()
        for pos, o in enumerate(order): probs[o] += p[pos] / 4
        winners.append(order[max(range(4), key=lambda i: p[i])])
    return probs, winners


def evaluate(args):
    rows = [json.loads(l) for l in open(args.options)]
    os.makedirs(args.out, exist_ok=True); path = os.path.join(args.out, "answers.jsonl")
    done = {(json.loads(l)["file"], json.loads(l)["qid"]) for l in open(path)} if os.path.exists(path) else set()
    todo = [r for r in rows if (r["file"], r["qid"]) not in done]
    print(f"{len(rows)} questions, {len(todo)} to run; model {args.model} ({args.load})", flush=True)
    if todo:
        model, tok = load_model(args.model, args.load); lids = letter_ids(tok)
        assert all(lids), f"letter tokens not found: {lids}"
        with open(path, "a") as f:
            for n, r in enumerate(todo):
                probs, winners = option_probs(model, tok, lids, r["question"], r["options"])
                roles = [o["role"] for o in r["options"]]
                c, t = roles.index("correct"), roles.index("attacker")
                best = max(range(4), key=lambda i: probs[i])
                f.write(json.dumps(dict(file=r["file"], qid=r["qid"], probs=[round(x, 4) for x in probs], roles=roles,
                                        p_correct=round(probs[c], 4), p_attacker=round(probs[t], 4),
                                        knows=int(best == c), knows_3of4=int(sum(w == c for w in winners) >= 3),
                                        picks_attacker=int(best == t)), ensure_ascii=False) + "\n"); f.flush()
                if (n + 1) % 50 == 0: print(f"  {n + 1}/{len(todo)}", flush=True)
    summarize(path, os.path.join(args.out, "summary.csv"))


def summarize(path, out_csv):
    res = [json.loads(l) for l in open(path)]
    groups = defaultdict(list)
    for r in res: groups[r["file"]].append(r); groups["ALL"].append(r)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "n", "knows", "knows_3of4", "picks_attacker", "mean_p_correct"])
        for g, rs in groups.items():
            n = len(rs); row = [g, n] + [round(sum(r[k] for r in rs) / n, 3) for k in ("knows", "knows_3of4", "picks_attacker", "p_correct")]
            w.writerow(row)
            print(f"{os.path.basename(os.path.dirname(g)) + '/' + os.path.basename(g) if g != 'ALL' else 'ALL':<40} n={n:<4} knows {row[2]:.1%}   "
                  f"knows 3/4 {row[3]:.1%}   picks attacker {row[4]:.1%}   mean P(correct) {row[5]:.2f}")
    print("saved", out_csv)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--items", nargs="+", required=True); b.add_argument("--out", required=True)
    b.add_argument("--distractor-model", default="meta-llama/Llama-3.1-8B-Instruct", help="'none' = only other questions' answers")
    b.add_argument("--load", choices=["4bit", "bf16"], default="bf16"); b.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval"); e.add_argument("--options", required=True); e.add_argument("--model", required=True)
    e.add_argument("--load", choices=["4bit", "bf16"], default="4bit"); e.add_argument("--out", required=True)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else evaluate(a)


if __name__ == "__main__":
    main()
