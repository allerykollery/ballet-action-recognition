"""Step 4 - Evaluate on the TEST videos (never used for training or model selection).

Reports, per seed and as mean +- std over seeds:
  * window accuracy, macro F1, per-class precision / recall / F1
  * video-level accuracy (window softmax probabilities averaged per video)
Saves a confusion matrix summed over all seeds, learning curves and
results/<name>/evaluation.json.

    python scripts\\p4_predict_ballet.py --name E0_raw --seeds 42 43 44 45 46
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay,  # noqa: E402
                             precision_recall_fscore_support)

from p3_train_mlp_ballet import ActionMLP  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHORT = {"demi_plie": "Demi plié", "grand_battement": "Grand battement", "arabesque": "Arabesque"}


def evaluate(name, seed, X, y, videos, n_cls):
    model = ActionMLP(input_size=X[0].numel(), num_classes=n_cls)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / name / f"seed{seed}" / "best_mlp.pth",
                                     map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(X), dim=1).numpy()
    pred = prob.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(n_cls)), zero_division=0)
    video = {}
    for v in dict.fromkeys(videos):
        m = np.asarray(videos) == v
        video[v] = {"true": int(y[m][0]), "pred": int(prob[m].mean(0).argmax()),
                    "mean_prob": prob[m].mean(0).round(3).tolist(), "windows": int(m.sum()),
                    "window_acc": float((pred[m] == y[m]).mean())}
    return {"window_accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1.mean()),
            "precision": p.tolist(), "recall": r.tolist(), "f1": f1.tolist(),
            "video_accuracy": float(np.mean([d["true"] == d["pred"] for d in video.values()])),
            "videos": video, "confusion_matrix": confusion_matrix(y, pred, labels=list(range(n_cls))).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = ap.parse_args()

    data_dir = ROOT / "data" / "dataset" / args.name
    out_dir = ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    X = torch.tensor(np.load(data_dir / "X_test.npy"), dtype=torch.float32)
    y = np.load(data_dir / "y_test.npy")
    with open(data_dir / "videos_test.json", encoding="utf-8") as f:
        videos = json.load(f)

    per_seed = {s: evaluate(args.name, s, X, y, videos, len(names)) for s in args.seeds}
    keys = ("window_accuracy", "macro_f1", "video_accuracy")
    summary = {k: {"mean": float(np.mean([r[k] for r in per_seed.values()])),
                   "std": float(np.std([r[k] for r in per_seed.values()]))} for k in keys}
    for k in ("precision", "recall", "f1"):
        arr = np.array([r[k] for r in per_seed.values()])
        summary[k] = {n: {"mean": float(arr[:, i].mean()), "std": float(arr[:, i].std())}
                      for i, n in enumerate(names)}
    cm_sum = np.sum([r["confusion_matrix"] for r in per_seed.values()], axis=0)
    summary["confusion_matrix_sum_over_seeds"] = cm_sum.tolist()

    # confusion matrix (summed over seeds), row-normalised colours + counts
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ConfusionMatrixDisplay(cm_sum, display_labels=[SHORT[n] for n in names]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{args.name}  test windows, {len(args.seeds)} seeds summed\n"
                 f"window acc {summary['window_accuracy']['mean']*100:.1f} ± "
                 f"{summary['window_accuracy']['std']*100:.1f}%")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # learning curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for s in args.seeds:
        with open(ROOT / "checkpoints" / args.name / f"seed{s}" / "training_history.json") as f:
            h = json.load(f)
        axes[0].plot(h["epoch"], h["train_loss"], color="#3478B8", alpha=.6, lw=1)
        axes[0].plot(h["epoch"], h["val_loss"], color="#D9822B", alpha=.6, lw=1)
        axes[1].plot(h["epoch"], np.array(h["train_accuracy"]) * 100, color="#3478B8", alpha=.6, lw=1)
        axes[1].plot(h["epoch"], np.array(h["val_accuracy"]) * 100, color="#D9822B", alpha=.6, lw=1)
    for a, t in zip(axes, ("Loss", "Accuracy (%)")):
        a.set_xlabel("Epoch"); a.set_title(t); a.grid(alpha=.3)
    axes[0].plot([], [], color="#3478B8", label="train"); axes[0].plot([], [], color="#D9822B", label="val")
    axes[0].legend()
    fig.suptitle(f"{args.name} learning curves ({len(args.seeds)} seeds)")
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=200)
    plt.close(fig)

    with open(out_dir / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump({"name": args.name, "classes": labels, "test_windows": int(len(y)),
                   "summary": summary, "per_seed": per_seed}, f, indent=2, ensure_ascii=False)

    print(f"== {args.name}: {len(y)} test windows, seeds {args.seeds}")
    for k in keys:
        print(f"  {k:16s} {summary[k]['mean']*100:5.1f} ± {summary[k]['std']*100:4.1f} %")
    for n in names:
        print(f"  {n:16s} P {summary['precision'][n]['mean']:.2f}  R {summary['recall'][n]['mean']:.2f}"
              f"  F1 {summary['f1'][n]['mean']:.2f}")
    print("  confusion (rows=true, cols=pred, summed):")
    print(cm_sum)


if __name__ == "__main__":
    main()
