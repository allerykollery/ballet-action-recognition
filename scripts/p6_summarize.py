"""Step 6 - Collect all experiments into results/experiments_summary.(csv|png).

    python scripts\\p6_summarize.py
"""
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPS = [("E0_raw", "E0 raw coordinates (baseline)"),
        ("E1_smooth_floor", "E1 smoothing + floor alignment"),
        ("E2_toe_contact", "E2 week-14 toe-contact correction"),
        ("E3_smooth_floor_velocity", "E3 E1 + velocity features"),
        ("E4_smooth_floor_win60", "E4 E1 + 2 s window (60 frames)")]


def main():
    rows = []
    for name, label in EXPS:
        e = json.load(open(ROOT / "results" / name / "evaluation.json", encoding="utf-8"))
        s = e["summary"]
        hist = [json.load(open(ROOT / "checkpoints" / name / f"seed{k}" / "training_history.json"))
                for k in e["per_seed"]]
        val_acc = [h["val_accuracy"][h["best_epoch"] - 1] for h in hist]
        rows.append({
            "experiment": name, "description": label, "seeds": len(hist),
            "val_acc_mean": round(100 * np.mean(val_acc), 1), "val_acc_std": round(100 * np.std(val_acc), 1),
            "test_window_acc_mean": round(100 * s["window_accuracy"]["mean"], 1),
            "test_window_acc_std": round(100 * s["window_accuracy"]["std"], 1),
            "test_macro_f1_mean": round(100 * s["macro_f1"]["mean"], 1),
            "test_macro_f1_std": round(100 * s["macro_f1"]["std"], 1),
            "test_video_acc_mean": round(100 * s["video_accuracy"]["mean"], 1),
            "test_video_acc_std": round(100 * s["video_accuracy"]["std"], 1),
            "f1_demi_plie": round(s["f1"]["demi_plie"]["mean"], 2),
            "f1_grand_battement": round(s["f1"]["grand_battement"]["mean"], 2),
            "f1_arabesque": round(s["f1"]["arabesque"]["mean"], 2),
            "recall_arabesque": round(s["recall"]["arabesque"]["mean"], 2),
        })
    with open(ROOT / "results" / "experiments_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(rows))[::-1]
    m = [r["test_macro_f1_mean"] for r in rows]
    sd = [r["test_macro_f1_std"] for r in rows]
    ax.barh(y, m, height=0.5, color="#257de0", xerr=sd, error_kw={"ecolor": "#555", "capsize": 3, "lw": 1})
    for yi, mi, si in zip(y, m, sd):
        ax.text(mi + si + 1, yi, f"{mi:.1f} ± {si:.1f}", va="center", fontsize=9, color="#222")
    ax.set_yticks(y, [r["description"] for r in rows], fontsize=9)
    ax.set_xlim(0, 100); ax.set_xlabel("test macro F1 (%), mean ± std over 5 seeds")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.grid(axis="x", alpha=.25); ax.set_axisbelow(True)
    ax.set_title("3-class test result per experiment (6 unseen test videos)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "experiments_summary.png", dpi=200); plt.close(fig)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
