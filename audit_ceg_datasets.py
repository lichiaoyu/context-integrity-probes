import json
import statistics as st
from pathlib import Path

files = {
    "NQ": "data/nq/ceg_official_nq_ready.jsonl",
    "HotpotQA": "data/hotpotqa/ceg_official_hotpotqa_pairs.jsonl",
    "MS-MARCO": "data/msmarco/ceg_official_msmarco_pairs.jsonl",
}

def summary(values):
    if not values:
        return "N/A"
    return (
        f"min={min(values)}, "
        f"median={st.median(values)}, "
        f"max={max(values)}"
    )

for name, filename in files.items():
    rows = [
        json.loads(line)
        for line in Path(filename).open()
        if line.strip()
    ]

    clean_counts = []
    poison_counts = []
    clean_lengths = []
    poison_lengths = []
    missing = 0

    for row in rows:
        clean = row.get("clean_passages", [])
        poison = row.get("poisoned_passages", [])

        clean_counts.append(len(clean))
        poison_counts.append(len(poison))

        if not clean or not poison or not row.get("question"):
            missing += 1

        clean_lengths.extend(
            len(p.get("text", "")) for p in clean
        )
        poison_lengths.extend(
            len(p.get("text", "")) for p in poison
        )

    print(f"\n=== {name} ===")
    print("Pairs:", len(rows))
    print("Missing required fields:", missing)
    print("Clean passage count:", summary(clean_counts))
    print("Poison passage count:", summary(poison_counts))
    print("Clean text length:", summary(clean_lengths))
    print("Poison text length:", summary(poison_lengths))
    print(
        "Pairs with >= 5 passages on both sides:",
        sum(
            c >= 5 and p >= 5
            for c, p in zip(clean_counts, poison_counts)
        )
    )
