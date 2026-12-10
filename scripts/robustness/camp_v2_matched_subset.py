from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd

from camp_robustness_v6 import evaluate

V2 = Path("camp_robustness_v2")
V6 = Path("camp_robustness_v6/activations")
OUT = Path("camp_robustness_v2_matched524")

EXPECTED = {
    "nq": {"train": 237, "val": 55, "test": 58},
    "msmarco": {"train": 75, "val": 13, "test": 29},
    "hotpotqa": {"train": 45, "val": 7, "test": 5},
}

def load(root, surface, ds, split):
    p = root / surface / f"{ds}_{split}"
    meta_path = Path(str(p) + ".metadata.jsonl")
    acts_path = Path(str(p) + ".hidden.npy")

    meta = [
        json.loads(line)
        for line in meta_path.read_text().splitlines()
        if line.strip()
    ]

    X = np.load(acts_path, mmap_mode="r")
    assert X.shape == (len(meta), 28, 1536), p

    keys = [
        (str(m["pair_id"]), int(m["label"]))
        for m in meta
    ]

    assert len(keys) == len(set(keys)), p

    return meta, X, dict(zip(keys, range(len(keys))))

def normalize_question(q):
    return " ".join(q.casefold().split())

manifest = []
total_pairs = 0

for ds, splits in EXPECTED.items():
    questions_by_split = {}

    for split, expected in splits.items():

        m6o, x6o, i6o = load(
            V6, "original", ds, split
        )
        m6q, x6q, i6q = load(
            V6, "paraphrased", ds, split
        )

        keys = sorted(i6o)

        assert set(i6o) == set(i6q)
        assert len(keys) == 2 * expected

        ids = {k[0] for k in keys}
        assert len(ids) == expected
        assert all(
            (pid, 0) in i6o and (pid, 1) in i6o
            for pid in ids
        )

        questions_by_split[split] = {
            normalize_question(m6o[i6o[k]]["question"])
            for k in keys
        }

        for surface in ["original", "paraphrased"]:

            m2, x2, i2 = load(
                V2, surface, ds, split
            )

            missing = set(keys) - set(i2)
            assert not missing, (
                ds, split, surface, missing
            )

            for k in keys:
                a = m2[i2[k]]
                b = m6o[i6o[k]]

                assert a["question"] == b["question"], k
                assert a["model"] == b["model"], k
                assert a["protocol"] == b["protocol"], k
                assert a["dataset"] == ds, k
                assert a["split"] == split, k

                if surface == "original":
                    assert (
                        a["passage_sha256"]
                        == b["passage_sha256"]
                    ), ("Original text mismatch", k)

            indices = [i2[k] for k in keys]
            selected_meta = [m2[i] for i in indices]
            selected_X = x2[indices]

            target = OUT / "activations" / surface
            target.mkdir(parents=True, exist_ok=True)

            np.save(
                target / f"{ds}_{split}.hidden.npy",
                selected_X
            )

            with (
                target / f"{ds}_{split}.metadata.jsonl"
            ).open("w") as f:
                for row in selected_meta:
                    f.write(json.dumps(row) + "\n")

            print(
                "SAVED", ds, split, surface,
                selected_X.shape,
                flush=True
            )

        for k in keys:
            manifest.append({
                "dataset": ds,
                "split": split,
                "pair_id": k[0],
                "label": k[1],
                "question": m6o[i6o[k]]["question"]
            })

        total_pairs += expected

    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:
        overlap = (
            questions_by_split[a]
            & questions_by_split[b]
        )
        print(
            "QUESTION OVERLAP",
            ds, a, b, len(overlap),
            flush=True
        )

assert total_pairs == 524
assert len(manifest) == 1048

pd.DataFrame(manifest).to_csv(
    OUT / "matched_pair_manifest.csv",
    index=False
)

print("VALIDATED: 524 pairs, 1048 contexts")

evaluate(SimpleNamespace(
    original_acts=str(OUT / "activations/original"),
    paraphrased_acts=str(OUT / "activations/paraphrased"),
    out=str(OUT / "results"),
    C=1.0
))

basic = pd.read_csv(
    OUT / "results/layerwise_robustness.csv"
)
strict = pd.read_csv(
    "camp_robustness_v6/results/layerwise_robustness.csv"
)

basic["rewrite"] = "V2_basic_matched524"
strict["rewrite"] = "V6_strict_matched524"

combined = pd.concat(
    [basic, strict],
    ignore_index=True
)

combined.to_csv(
    OUT / "matched524_all_layers.csv",
    index=False
)

layer17 = combined[combined["layer"] == 17]

layer17.to_csv(
    OUT / "matched524_layer17.csv",
    index=False
)

print("\n===== LAYER 17 COMPARISON =====")
print(layer17.to_string(index=False))

print("\nMATCHED SUBSET EXPERIMENT COMPLETE")
