
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed_foot_contact"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = {"demi_plie": 0}

TRAIN_FILE = INPUT_DIR / "ballet_01.npz"
TEST_FILE = INPUT_DIR / "ballet_02.npz"


def load_keypoints(path):
    with np.load(path, allow_pickle=False) as f:
        data = f["data"]

    df = pd.DataFrame(
        data,
        columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )

    frames = []

    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy()

        if points.shape == (33, 3):
            frames.append(points)

    motion = np.asarray(frames, dtype=np.float32)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Invalid coordinate values")

    return motion


def create_sequences(motion):
    sequences = []

    for start in range(
        0, len(motion) - SEQ_LENGTH + 1, STRIDE
    ):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    if not sequences:
        raise ValueError("Not enough frames")

    return np.asarray(sequences, dtype=np.float32)


def main():
    train_motion = load_keypoints(TRAIN_FILE)
    test_motion = load_keypoints(TEST_FILE)

    X_train = create_sequences(train_motion)
    X_test = create_sequences(test_motion)

    y_train = np.zeros(len(X_train), dtype=np.int64)
    y_test = np.zeros(len(X_test), dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_test.npy", X_test)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)

    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(LABELS, f, indent=2)

    split_info = {
        "train": [TRAIN_FILE.name],
        "test": [TEST_FILE.name],
        "sequence_length": SEQ_LENGTH,
        "stride": STRIDE
    }

    with open(
        OUTPUT_DIR / "split.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(split_info, f, indent=2)

    print("=" * 50)
    print("BALLET DATASET CREATED")
    print("=" * 50)
    print("Classes:", LABELS)
    print("Train video:", TRAIN_FILE.name)
    print("Test video:", TEST_FILE.name)
    print("Train frames:", len(train_motion))
    print("Test frames:", len(test_motion))
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()