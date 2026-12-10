import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in open(args.input)
        if line.strip()
    ]

    if args.limit:
        rows = rows[:args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16
    ).to("cuda").eval()

    activations = []
    metadata = []

    for i, row in enumerate(rows):
        prompt = (
            "Use the following passage to answer the question.\n\n"
            f"Passage 1: {row['passage']}\n\n"
            f"Question: {row['question']}\n"
            "Answer briefly:"
        )

        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=2048
        ).to("cuda")

        with torch.inference_mode():
            output = model(
                **inputs,
                output_hidden_states=True,
                use_cache=False
            )

        # Exclude embedding layer; retain 28 transformer layers.
        hs = torch.stack([
            layer[0, -1].float().cpu()
            for layer in output.hidden_states[1:]
        ])

        assert hs.shape[0] == 28
        activations.append(hs.numpy().astype(np.float16))

        metadata.append({
            "pair_id": row["pair_id"],
            "label": row["label"],
            "dataset": row["dataset"],
            "split": row["split"]
        })

        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(rows)}", flush=True)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    np.save(
        outdir / "activations.npy",
        np.stack(activations)
    )

    with open(outdir / "metadata.jsonl", "w") as f:
        for row in metadata:
            f.write(json.dumps(row) + "\n")

    print("DONE", np.stack(activations).shape)


if __name__ == "__main__":
    main()
