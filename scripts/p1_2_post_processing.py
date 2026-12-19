"""Assignment 02 — Ballet demi-plié: bilateral toe-contact correction.

Creates a THIRD experimental result, leaving the raw, height-only and
height-plus-smoothing files unchanged.

Steps: (1) 5-frame centered moving average, (2) align the lower foot tip
with y=0 each frame, (3) gently lower each foot-tip's leg chain so that
BOTH toes (MediaPipe landmark 31/32) lie on the floor plane.

IMPORTANT: This is a *heuristic* for footage where BOTH toe tips are planted.
It is NOT true inverse kinematics or ground-truth 3D motion reconstruction.
It must not be applied to jumps or movements that intentionally raise a foot.

Run from final_project folder, in ai_ml_final conda environment:
    python scripts/p1_2_post_processing_v3.py --show ballet_01
    python scripts/p1_2_post_processing_v3.py --show ballet_02
    python scripts/p1_2_post_processing_v3.py

The Viser comparison colors are BLUE=height+smoothed and PURPLE=extra toe
contact correction. Camera orbit can reverse their visual left/right positions.
"""

from pathlib import Path
import argparse
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT / "week14_single_class" / "data" / "raw_keypoints"
OUT_DIR = PROJECT / "week14_single_class" / "data" / "processed_foot_contact"
VIDEO_NAMES = ("ballet_01", "ballet_02")

# MediaPipe BlazePose landmark IDs; user's ballet is predominantly two-foot planted.
# Downstream limb weights keep feet intact while blending corrections into knees.
LEG_CHAINS = (
    {"hip": 23, "knee": 25, "ankle": 27, "heel": 29, "toe": 31},
    {"hip": 24, "knee": 26, "ankle": 28, "heel": 30, "toe": 32},
)


def load_raw(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find: {path}")
    with np.load(path, allow_pickle=False) as f:
        rows = f["data"].astype(np.float64)
    if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or len(rows) % 33:
        raise ValueError(f"Unexpected raw data format: {path}, {rows.shape}")
    t = len(rows) // 33
    if not np.array_equal(rows[:, 1].reshape(t, 33).astype(int), np.broadcast_to(np.arange(33), (t, 33))):
        raise ValueError(f"Landmark IDs are not ordered 0..32 in {path}")
    frames = rows[:, 0].reshape(t, 33)
    if not np.all(frames == frames[:, :1]) or np.any(np.diff(frames[:, 0]) <= 0):
        raise ValueError("Invalid frame IDs")
    if np.any(np.diff(frames[:, 0]) != 1):
        print("[NOTE] Undetected frames found; the smoothing window will span gaps")
    seq = rows[:, 2:5].reshape(t, 33, 3).copy()
    if not np.isfinite(seq).all():
        raise ValueError("Non-finite coordinates detected")
    return rows, seq


def moving_average(seq, window=5):
    if window < 3 or window % 2 == 0:
        raise ValueError("--window must be an odd integer >=3")
    radius = window // 2
    padded = np.pad(seq, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    return sum(padded[i:i+len(seq)] for i in range(window)) / window


def baseline_height(seq):
    out = seq.copy()
    floor = np.minimum(out[:, 31, 1], out[:, 32, 1])
    out[:, :, 1] -= floor[:, None]
    out[:, :, 1] = np.maximum(out[:, :, 1], 0.0)
    return out


def bilateral_toe_contact(height_smoothed):
    """Experimental toe floor constraint with soft blend along each leg.

    Assumes toes are planted for the WHOLE clip. The ankle/heel/toe are moved
    downward by the detected gap; the knee is partly moved to avoid a sharp
    kink at the ankle. A more accurate physical solution would require IK.
    Nothing is changed in X or Z. The movement of the hips is preserved.
    """
    out = height_smoothed.copy()
    for leg in LEG_CHAINS:
        toe = leg["toe"]
        gap = np.maximum(out[:, toe, 1].copy(), 0.0)  # feet aligned to shared floor y=0
        # Gently distribute adjustment to the lower limb; do NOT move the hip.
        for joint_id, weight in (
            (leg["knee"], 0.35),
            (leg["ankle"], 1.00),
            (leg["heel"], 1.00),
            (leg["toe"], 1.00),
        ):
            out[:, joint_id, 1] = np.maximum(0.0, out[:, joint_id, 1] - weight * gap)
        out[:, toe, 1] = 0.0  # two-foot contact assumption
    return out


def mean_max_toe_gap(seq):
    gap = np.abs(seq[:, 31, 1] - seq[:, 32, 1])
    return np.mean(gap), np.max(gap)


def relative_leg_length_change(baseline, candidate):
    edges = [(23,25),(25,27),(27,29),(29,31),(24,26),(26,28),(28,30),(30,32)]
    raw_lengths = np.stack([np.linalg.norm(baseline[:,a]-baseline[:,b], axis=-1) for a,b in edges], axis=1)
    new_lengths = np.stack([np.linalg.norm(candidate[:,a]-candidate[:,b], axis=-1) for a,b in edges], axis=1)
    return float(np.mean(np.abs(new_lengths-raw_lengths) / np.maximum(raw_lengths,1e-6)))


def process(name, window):
    rows, raw = load_raw(RAW_DIR / f"{name}.npz")
    smooth_height = baseline_height(moving_average(raw, window=window))
    constrained = bilateral_toe_contact(smooth_height)
    gap_before = mean_max_toe_gap(smooth_height)
    gap_after = mean_max_toe_gap(constrained)
    deformation = relative_leg_length_change(smooth_height, constrained)

    output = rows.copy()
    output[:, 2:5] = constrained.reshape(-1,3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / f"{name}.npz"
    np.savez(dest, data=output)

    print(f"\n[{name}] {len(raw)} frames")
    print(f"  toe height gap (mean/max) before : {gap_before[0]:.4f} / {gap_before[1]:.4f} m (estimated units)")
    print(f"  toe height gap (mean/max) after  : {gap_after[0]:.4f} / {gap_after[1]:.4f} m (forced by constraint)")
    print(f"  relative lower-leg segment length change: {100*deformation:.2f}% (smaller is better)")
    if gap_before[1] > 0.10 or deformation > 0.05:
        print("  [CAUTION] A large correction may distort the legs. Compare with source footage!")
    print(f"  saved: {dest}")
    return smooth_height, constrained


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--show", choices=VIDEO_NAMES)
    p.add_argument("--window", type=int, default=5)
    args = p.parse_args()
    results = {name: process(name, args.window) for name in VIDEO_NAMES}

    if args.show:
        sys.path.insert(0, str(PROJECT))
        from utils.viser_test import PoseViser
        print("\nBLUE  = height-adjusted + smoothed")
        print("PURPLE = height-adjusted + smoothed + two-toe ground constraint")
        print("IMPORTANT: use Viser's actual HTTP port (often http://localhost:8080)")
        before, after = results[args.show]
        PoseViser(fps=30).play_two_sequences(before, after)


if __name__ == "__main__":
    main()
