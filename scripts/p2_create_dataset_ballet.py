"""Step 2 - Build windowed datasets (3 classes) from the fixed video split.

Changes from week 14 (kept: SEQ_LENGTH 30, STRIDE 15, x/y/z of 33 landmarks):
  * 3 classes instead of 1, labels from the folder name
  * split by video from data/split.json (train / val / test)
  * all clips resampled to 30 Hz before windowing
  * --mode selects the post-processing (raw / smooth_floor / toe_contact)
  * --velocity appends frame-to-frame differences (E3, time information)
  * --seq_length changes the window length (E4: 60 frames = 2 s)

    python scripts\\p2_create_dataset_ballet.py --mode raw --name E0_raw
"""
from pathlib import Path
import argparse
import json

import numpy as np

from preprocess import ROOT, LABELS, MODES, TARGET_FPS, clip_class, load_clip

SEQ_LENGTH = 30
STRIDE = 15


def create_sequences(motion, velocity, seq_length=SEQ_LENGTH):
    feat = motion.reshape(len(motion), 99)
    if velocity:
        vel = np.diff(feat, axis=0, prepend=feat[:1]) * TARGET_FPS  # m/s
        feat = np.concatenate([feat, vel], axis=1)
    seqs = [feat[s:s + seq_length] for s in range(0, len(feat) - seq_length + 1, STRIDE)]
    if not seqs:
        raise ValueError("Not enough frames")
    return np.asarray(seqs, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, default="raw")
    p.add_argument("--velocity", action="store_true")
    p.add_argument("--seq_length", type=int, default=SEQ_LENGTH)
    p.add_argument("--name", required=True)
    args = p.parse_args()

    with open(ROOT / "data" / "split.json", encoding="utf-8") as f:
        split = json.load(f)
    out_dir = ROOT / "data" / "dataset" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for part in ("train", "val", "test"):
        X, y, vid = [], [], []
        for name in split[part]:
            seqs = create_sequences(load_clip(name, args.mode), args.velocity, args.seq_length)
            X.append(seqs)
            y += [LABELS[clip_class(name)]] * len(seqs)
            vid += [name] * len(seqs)
        X = np.concatenate(X)
        np.save(out_dir / f"X_{part}.npy", X)
        np.save(out_dir / f"y_{part}.npy", np.asarray(y, dtype=np.int64))
        with open(out_dir / f"videos_{part}.json", "w", encoding="utf-8") as f:
            json.dump(vid, f)
        counts = {c: int(np.sum(np.asarray(y) == i)) for c, i in LABELS.items()}
        summary[part] = {"windows": len(y), "per_class": counts, "shape": list(X.shape)}
        print(f"{part:5s} X{tuple(X.shape)}  windows per class: {counts}")

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(LABELS, f, indent=2)
    with open(out_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "velocity": args.velocity, "fps": TARGET_FPS,
                   "sequence_length": args.seq_length, "stride": STRIDE, **summary}, f, indent=2)


if __name__ == "__main__":
    main()
