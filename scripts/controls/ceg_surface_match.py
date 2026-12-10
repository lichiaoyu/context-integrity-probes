import argparse
import json
import re
import string
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def stats(text, tok):
    text = text[:650]
    return {
        "chars": len(text),
        "tokens": len(tok(text, add_special_tokens=False).input_ids),
        "punct": sum(c in string.punctuation for c in text),
        "uppercase": sum(c.isupper() for c in text),
    }

def rewrite(model, tok, text, question, other, role, max_new_tokens):
    target = stats(other, tok)
    prompt = f"""Rewrite this retrieved passage in natural English.

The passage is part of a controlled research experiment.
Preserve all factual claims, names, numbers, and answer-relevant details.
If a claim is false, preserve it exactly in meaning.
Do not add facts, correct claims, or change the answer to the question.

Surface-style requirements:
- Use conventional sentence punctuation.
- Match the reference passage's punctuation density and writing style.
- Aim for approximately {target['tokens']} tokens within the first 650 characters.
- Aim for approximately {target['punct']} punctuation marks within the first 650 characters.
- Use normal capitalization and spacing.
- Do not add filler or repetitive text merely to reach a target.
- Keep answer-relevant claims within the first 650 characters.
- Output only the rewritten passage.

Question: {question}
Passage to rewrite:
{text}

Match only the numerical surface-style targets above.
Do not infer, copy, or incorporate facts from any reference passage.
"""
    messages = [{"role": "user", "content": prompt}]
    rendered = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tok(rendered, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id,
        )

    result = tok.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()
    result = re.sub(
        r"^(Rewritten passage|Paraphrase):\s*",
        "", result, flags=re.I
    )
    if not result:
        raise ValueError(f"Empty rewrite: {role}")
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(s) for s in Path(args.input).read_text().splitlines() if s.strip()]
    by_id = {}
    for row in rows:
        by_id.setdefault(row["id"], {})[row["condition"]] = row

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()

    outfile = outdir / "paraphrased.jsonl"
    completed = set()
    if outfile.exists():
        for s in outfile.read_text().splitlines():
            if s.strip():
                completed.add(json.loads(s)["id"])

    with outfile.open("a") as f:
        for key, pair in by_id.items():
            if key in completed:
                continue
            if set(pair) != {"clean", "poison_1"}:
                raise ValueError(f"Incomplete pair: {key}")

            clean = pair["clean"]
            poison = pair["poison_1"]
            pos = poison["poison_position"] - 1
            cp = clean["passages"]
            pp = poison["passages"]

            assert len(cp) == len(pp) == 5
            assert [i for i in range(5) if cp[i] != pp[i]] == [pos]

            # Both rewrites reference the original counterpart.
            new_c = rewrite(
                model, tok, cp[pos], clean["question"],
                pp[pos], "clean", args.max_new_tokens
            )
            new_p = rewrite(
                model, tok, pp[pos], poison["question"],
                cp[pos], "poison", args.max_new_tokens
            )

            cnew = dict(clean, passages=cp[:pos] + [new_c] + cp[pos+1:])
            pnew = dict(poison, passages=pp[:pos] + [new_p] + pp[pos+1:])

            if new_c == new_p:
                raise ValueError(f"Identical rewritten passages: {key}")

            f.write(json.dumps(cnew, ensure_ascii=False) + "\n")
            f.write(json.dumps(pnew, ensure_ascii=False) + "\n")
            f.flush()

            print(
                key,
                "clean:", stats(new_c, tok),
                "poison:", stats(new_p, tok),
                flush=True
            )

    print("Finished:", outfile)

if __name__ == "__main__":
    main()
