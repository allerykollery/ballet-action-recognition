"""Step 0 - Fixed train / val / test split by VIDEO (never by window).

Rule (decided before any training result was seen):
  1. A clip whose YouTube channel appears more than once in data/clips.csv
     (in any class) always goes to TRAIN, so the same channel/studio/dancer
     can never be on both sides of the split.
  2. From the remaining channel-unique clips of each class, a seeded random
     permutation (seed 42) picks 2 TEST clips and 1 VAL clip.
  3. Everything else is TRAIN  ->  5 train / 1 val / 2 test per class.

    python scripts\\p0_make_split.py
"""
from pathlib import Path
from collections import Counter
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ("demi_plie", "grand_battement", "arabesque")
SEED = 42
N_TEST, N_VAL = 2, 1


def main():
    with open(ROOT / "data" / "clips.csv", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    channel_count = Counter(c["channel"] for c in clips)
    rng = np.random.default_rng(SEED)

    split = {"train": [], "val": [], "test": []}
    for cls in CLASSES:
        rows = sorted((c for c in clips if c["class"] == cls), key=lambda c: c["clip"])
        shared = [c["clip"] for c in rows if channel_count[c["channel"]] > 1]
        unique = [c["clip"] for c in rows if channel_count[c["channel"]] == 1]
        order = [unique[i] for i in rng.permutation(len(unique))]
        split["test"] += order[:N_TEST]
        split["val"] += order[N_TEST:N_TEST + N_VAL]
        split["train"] += shared + order[N_TEST + N_VAL:]
        print(f"{cls:16s} shared-channel->train: {shared}")
        print(f"{'':16s} test: {order[:N_TEST]}  val: {order[N_TEST:N_TEST + N_VAL]}")

    for k in split:
        split[k] = sorted(split[k])
    split["rule"] = __doc__.strip().splitlines()[2:9]
    split["seed"] = SEED
    with open(ROOT / "data" / "split.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2, ensure_ascii=False)
    print({k: len(split[k]) for k in ("train", "val", "test")})


if __name__ == "__main__":
    main()
