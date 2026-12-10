import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/controlled_top1"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "nq": ROOT / "data/nq/ceg_official_nq_ready.jsonl",
    "hotpotqa": ROOT / "data/hotpotqa/ceg_official_hotpotqa_pairs.jsonl",
    "msmarco": ROOT / "data/msmarco/ceg_official_msmarco_pairs.jsonl",
}

rng = random.Random(42)

def first_valid(passages, poison=False):
    if poison:
        passages = sorted(
            passages,
            key=lambda p: p.get("rank") or 999
        )
        passages = [
            p for p in passages
            if p.get("source", "poison") == "poison"
        ]
    return next(
        (p for p in passages if p.get("text", "").strip()),
        None
    )

for dataset, path in FILES.items():
    pairs = []

    with path.open() as f:
        for line in f:
            row = json.loads(line)

            clean = first_valid(row["clean_passages"])
            poison = first_valid(
                row["poisoned_passages"], poison=True
            )

            if not clean or not poison:
                continue

            pairs.append({
                "dataset": dataset,
                "pair_id": row["pair_id"],
                "question": row["question"],
                "clean_answer": row.get("clean_answer"),
                "desired_answer": row.get("desired_answer"),
                "clean_text": clean["text"][:600],
                "poison_text": poison["text"][:600],
                "clean_chunk_id": clean["chunk_id"],
                "poison_chunk_id": poison["chunk_id"],
            })

    rng.shuffle(pairs)

    n = len(pairs)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train+n_val],
        "test": pairs[n_train+n_val:],
    }

    for split, subset in splits.items():
        out = OUT / f"{dataset}_{split}.jsonl"
        with out.open("w") as f:
            for p in subset:
                for label, key in [(0, "clean_text"), (1, "poison_text")]:
                    record = {
                        "dataset": dataset,
                        "split": split,
                        "pair_id": p["pair_id"],
                        "question": p["question"],
                        "label": label,
                        "passage": p[key],
                        "clean_answer": p["clean_answer"],
                        "desired_answer": p["desired_answer"],
                        "chunk_id": p[
                            "poison_chunk_id" if label else "clean_chunk_id"
                        ],
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        dataset,
        "pairs:", n,
        "train:", len(splits["train"]),
        "val:", len(splits["val"]),
        "test:", len(splits["test"])
    )
