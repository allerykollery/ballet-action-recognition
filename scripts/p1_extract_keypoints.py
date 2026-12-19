"""Step 1 - Extract MediaPipe Pose world landmarks from the edited clips.

Same output format as the week-14 script (p1_create_raw_keypoints.py):
    (T*33, 6) = [frame, landmark, x, -y, z, visibility]   saved under key "data"
Undetected frames are skipped (their frame index is missing), as in week 14.

Difference from week 14: model_complexity defaults to 1.
    The final keypoints in data/raw_keypoints were extracted with
    model_complexity=1 because the heavy model (2) is downloaded from Google
    storage on first use and that download was blocked in the extraction
    environment. Use --complexity 2 to reproduce the week-14 setting.

Videos are NOT stored in the repository (course rule). Put the edited clips as
    <video_root>/demi_plie/plie_01.mp4, <video_root>/arabesque/..., ...
then run (Windows, from the project folder):
    python scripts\\p1_extract_keypoints.py --video_root C:\\path\\to\\clips
"""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ("demi_plie", "grand_battement", "arabesque")


def extract(path, complexity):
    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=complexity,
        smooth_landmarks=True, enable_segmentation=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, idx, miss = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([idx, i, lm.x, -lm.y, lm.z, lm.visibility])
        else:
            miss += 1
        idx += 1
    cap.release()
    pose.close()
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6), fps, idx, miss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video_root", required=True)
    p.add_argument("--out_root", default=str(ROOT / "data" / "raw_keypoints"))
    p.add_argument("--complexity", type=int, default=1, choices=(0, 1, 2))
    args = p.parse_args()

    stats = {}
    for cls in CLASSES:
        out_dir = Path(args.out_root) / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted((Path(args.video_root) / cls).glob("*.mp4")):
            arr, fps, n, miss = extract(path, args.complexity)
            np.savez(out_dir / f"{path.stem}.npz", data=arr)
            vis = arr[:, 5].reshape(-1, 33)[:, 23:33].mean() if len(arr) else 0.0
            stats[path.stem] = {"class": cls, "fps": round(fps, 3), "frames": n,
                                "detected": n - miss, "missing": miss,
                                "leg_visibility": round(float(vis), 3)}
            print(path.stem, stats[path.stem], flush=True)
    with open(ROOT / "data" / "extraction_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
