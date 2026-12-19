"""Step 8 - Failure analysis of the final model (E1): are the wrong arabesque
windows the ones where no foot is raised?

A window is 'foot down' when the raised-toe height (max of the two toe y after
floor alignment) stays below 0.25 m for all 30 frames.

    python scripts\\p8_failure_analysis.py
"""
from pathlib import Path
import json

import numpy as np
import torch

from p3_train_mlp_ballet import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
NAME, SEEDS, UP_M = "E1_smooth_floor", (42, 43, 44, 45, 46), 0.25
CLASSES = ("demi_plie", "grand_battement", "arabesque")


def foot_down(X):
    r = X.reshape(len(X), 30, 33, 3)
    return np.maximum(r[:, :, 31, 1], r[:, :, 32, 1]).max(1) < UP_M


def main():
    d = ROOT / "data" / "dataset" / NAME
    out = {"foot_down_windows": {}, "test_arabesque": {}}
    for part in ("train", "test"):
        X, y = np.load(d / f"X_{part}.npy"), np.load(d / f"y_{part}.npy")
        down = foot_down(X)
        out["foot_down_windows"][part] = {c: f"{int((down & (y == i)).sum())}/{int((y == i).sum())}"
                                          for i, c in enumerate(CLASSES)}
    X, y = np.load(d / "X_test.npy"), np.load(d / "y_test.npy")
    down, ara = foot_down(X), y == 2
    rows = []
    for s in SEEDS:
        m = ActionMLP()
        m.load_state_dict(torch.load(ROOT / "checkpoints" / NAME / f"seed{s}" / "best_mlp.pth",
                                     map_location="cpu", weights_only=True))
        m.eval()
        with torch.no_grad():
            p = m(torch.tensor(X)).argmax(1).numpy()
        rows.append({"seed": s,
                     "foot_down_acc": float((p[ara & down] == 2).mean()),
                     "foot_down_pred_battement": int((p[ara & down] == 1).sum()),
                     "foot_up_acc": float((p[ara & ~down] == 2).mean()),
                     "foot_up_pred_battement": int((p[ara & ~down] == 1).sum())})
    out["test_arabesque"] = {"windows_foot_down": int((ara & down).sum()),
                             "windows_foot_up": int((ara & ~down).sum()),
                             "foot_down_acc_mean": float(np.mean([r["foot_down_acc"] for r in rows])),
                             "foot_up_acc_mean": float(np.mean([r["foot_up_acc"] for r in rows])),
                             "per_seed": rows}
    (ROOT / "results" / "failure_analysis").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "failure_analysis" / "foot_down_windows.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
