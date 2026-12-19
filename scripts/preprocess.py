"""Shared loading / resampling / post-processing used by p2 and p5.

Post-processing modes (applied identically to every clip of every class, so
no label information is used):
  raw          E0  world coordinates as extracted (baseline)
  smooth_floor E1  5-frame moving average + floor alignment
                   (lower toe tip -> y=0). Same two functions as week-14 p1_2,
                   WITHOUT the two-toe constraint, so a raised leg is kept.
  toe_contact  E2  full week-14 p1_2 v3 pipeline: moving average + floor
                   alignment + bilateral toe-contact constraint (pulls BOTH
                   feet to the floor).
"""
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_2_post_processing import moving_average, baseline_height, bilateral_toe_contact  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_keypoints"
CLASSES = ("demi_plie", "grand_battement", "arabesque")
LABELS = {c: i for i, c in enumerate(CLASSES)}
TARGET_FPS = 30.0
MODES = ("raw", "smooth_floor", "toe_contact")


def clip_class(name):
    return {"plie": "demi_plie", "battement": "grand_battement",
            "arabesque": "arabesque"}[name.rsplit("_", 1)[0]]


def load_raw(name):
    """Return (frame_idx[T], xyz[T,33,3]) for one clip."""
    with np.load(RAW_DIR / clip_class(name) / f"{name}.npz", allow_pickle=False) as f:
        rows = f["data"].astype(np.float64)
    t = len(rows) // 33
    frames = rows[:, 0].reshape(t, 33)[:, 0]
    assert np.array_equal(rows[:, 1].reshape(t, 33)[0], np.arange(33))
    return frames, rows[:, 2:5].reshape(t, 33, 3)


def resample(frames, seq, fps):
    """Linear interpolation onto a common 30 Hz time grid.

    Clips come at 24 / 25 / 29.97 / 30 fps; without this a 30-frame window
    would cover 1.0 s in one clip and 1.25 s in another. Missing (undetected)
    frames are filled by the same interpolation.
    """
    t = frames / fps
    t_new = np.arange(t[0], t[-1] + 1e-9, 1.0 / TARGET_FPS)
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(t_new, t, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape(len(t_new), 33, 3)


def postprocess(seq, mode):
    if mode == "raw":
        return seq
    floor = baseline_height(moving_average(seq, window=5))
    if mode == "smooth_floor":
        return floor
    if mode == "toe_contact":
        return bilateral_toe_contact(floor)
    raise ValueError(mode)


def load_clip(name, mode):
    with open(ROOT / "data" / "extraction_stats.json", encoding="utf-8") as f:
        fps = json.load(f)[name]["fps"]
    frames, seq = load_raw(name)
    return postprocess(resample(frames, seq, fps), mode)
