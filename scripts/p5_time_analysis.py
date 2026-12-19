"""Step 5 - Time analysis of the raised foot (arabesque vs grand battement).

Uses E1 data (smoothing + floor alignment, the raised leg is preserved).
For every clip and every 30 Hz frame:
    raised_height = max(left toe y, right toe y)   (lower toe is the floor, y=0)
    vertical_speed = |d raised_height / dt|
Per clip we report how long the foot stays up and how fast it moves:
    hold_ratio   share of 'foot up' time (height > 0.25 m) where speed < 0.5 m/s
    up_speed_p90 90th percentile of vertical speed while the foot is up
    mean_up_bout average length (s) of continuous 'foot up' segments
Thresholds were fixed before looking at the per-class numbers.

    python scripts\\p5_time_analysis.py
"""
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from preprocess import ROOT, CLASSES, TARGET_FPS, clip_class, load_clip  # noqa: E402

UP_M, STILL_MS = 0.25, 0.5
COLORS = {"demi_plie": "#7A7A7A", "grand_battement": "#D9822B", "arabesque": "#3478B8"}


def bouts(mask):
    out, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            out.append(n); n = 0
    if n:
        out.append(n)
    return out


def clip_stats(name):
    seq = load_clip(name, "smooth_floor")
    h = np.maximum(seq[:, 31, 1], seq[:, 32, 1])
    v = np.abs(np.gradient(h) * TARGET_FPS)
    up = h > UP_M
    b = bouts(up)
    return h, v, {
        "clip": name, "class": clip_class(name), "seconds": round(len(h) / TARGET_FPS, 2),
        "up_ratio": round(float(up.mean()), 3),
        "max_height_m": round(float(np.percentile(h, 99)), 3),
        "hold_ratio": round(float((v[up] < STILL_MS).mean()) if up.any() else float("nan"), 3),
        "up_speed_p90": round(float(np.percentile(v[up], 90)) if up.any() else float("nan"), 3),
        "mean_up_bout_s": round(float(np.mean(b)) / TARGET_FPS if b else 0.0, 2),
    }


def main():
    with open(ROOT / "data" / "split.json", encoding="utf-8") as f:
        split = json.load(f)
    part_of = {n: p for p in ("train", "val", "test") for n in split[p]}
    out_dir = ROOT / "results" / "time_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for name in sorted(part_of):
        h, v, s = clip_stats(name)
        s["split"] = part_of[name]
        rows.append(s)
        curves[name] = h
    with open(out_dir / "clip_time_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = {}
    for c in ("grand_battement", "arabesque"):
        r = [x for x in rows if x["class"] == c]
        summary[c] = {k: {"median": float(np.nanmedian([x[k] for x in r])),
                          "min": float(np.nanmin([x[k] for x in r])),
                          "max": float(np.nanmax([x[k] for x in r]))}
                      for k in ("up_ratio", "max_height_m", "hold_ratio", "up_speed_p90", "mean_up_bout_s")}
    with open(out_dir / "class_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Figure 1: raised-toe height over time, 2 train clips per class
    examples = {"grand_battement": ["battement_02", "battement_06"],
                "arabesque": ["arabesque_05", "arabesque_07"],
                "demi_plie": ["plie_02", "plie_06"]}
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharey=True)
    for ax, c in zip(axes, ("grand_battement", "arabesque", "demi_plie")):
        for n, ls in zip(examples[c], ("-", "--")):
            h = curves[n][: int(15 * TARGET_FPS)]
            ax.plot(np.arange(len(h)) / TARGET_FPS, h, ls, color=COLORS[c], lw=1.4, label=n)
        ax.axhline(UP_M, color="k", lw=.6, ls=":")
        ax.set_ylabel("raised toe height (m)"); ax.set_title(c.replace("_", " ")); ax.grid(alpha=.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s), first 15 s of each clip")
    fig.tight_layout(); fig.savefig(out_dir / "raised_toe_height.png", dpi=200); plt.close(fig)

    # Figure 2: per-clip hold ratio vs vertical speed
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for c in ("grand_battement", "arabesque"):  # demi plie: toe never above 0.25 m
        r = [x for x in rows if x["class"] == c and not np.isnan(x["hold_ratio"])]
        ax.scatter([x["up_speed_p90"] for x in r], [x["hold_ratio"] for x in r],
                   color=COLORS[c], label=c.replace("_", " "), s=40)
        for x in r:
            ax.annotate(x["clip"].split("_")[1], (x["up_speed_p90"], x["hold_ratio"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("vertical toe speed while raised, 90th pct (m/s)")
    ax.set_ylabel("hold ratio (raised & nearly still)")
    ax.grid(alpha=.3); ax.legend(title="demi plié: foot never raised", title_fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "hold_vs_speed.png", dpi=200); plt.close(fig)

    for x in rows:
        print(x)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
