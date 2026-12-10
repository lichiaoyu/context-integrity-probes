import json
from pathlib import Path
from collections import Counter

root = Path.home() / "PoisonedRAG"

source = root / "camp_ceg_successful_matched_800.jsonl"
metadata = root / "camp_ceg_successful_attention/metadata.jsonl"
output = root / "camp_ceg_successful_449_share.jsonl"

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

meta = load_jsonl(metadata)
rows = load_jsonl(source)

wanted = [(r["id"], r["condition"]) for r in meta]

assert len(wanted) == 898, f"Expected 898 contexts, got {len(wanted)}"
assert len(set(wanted)) == 898, "Duplicate metadata keys"

counts = Counter(r["id"] for r in meta)
assert len(counts) == 449, f"Expected 449 IDs, got {len(counts)}"
assert all(v == 2 for v in counts.values()), "Incomplete pairs"

lookup = {}
for row in rows:
    key = (row["id"], row["condition"])
    assert key not in lookup, f"Duplicate source key: {key}"
    lookup[key] = row

missing = [key for key in wanted if key not in lookup]
assert not missing, f"Missing contexts: {missing[:10]}"

selected = [lookup[key] for key in wanted]

assert all(
    isinstance(r.get("passages"), list) and r["passages"]
    for r in selected
), "Missing passages"

with open(output, "w", encoding="utf-8") as f:
    for row in selected:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Exported:", output)
print("Contexts:", len(selected))
print("Pairs:", len(counts))
print("Conditions:", dict(Counter(r["condition"] for r in selected)))
