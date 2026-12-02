
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from p3_train_mlp_ballet import ActionMLP

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    class_names = [
        name for name, idx in
        sorted(labels.items(), key=lambda x: x[1])
    ]

    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    model = ActionMLP(
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    X = torch.tensor(
        X_test,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)
        y_pred = logits.argmax(dim=1).cpu().numpy()

    avg_probabilities = probabilities.mean(dim=0)
    video_prediction = avg_probabilities.argmax().item()

    accuracy = accuracy_score(y_test, y_pred)
    correct = int(np.sum(y_test == y_pred))

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=list(range(len(labels)))
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d"
    )

    ax.set_title("Ballet Action Recognition\nConfusion Matrix")

    fig.text(
        0.5, 0.04,
        "Single-class pipeline test - not a performance benchmark",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])

    fig.savefig(
        RESULT_DIR / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.bar(
        ["Test Accuracy"],
        [accuracy * 100],
        color="#3478B8",
        width=0.4
    )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Ballet Action Recognition")

    ax.text(
        0,
        accuracy * 100 + 3,
        f"{accuracy * 100:.2f}%",
        ha="center",
        fontsize=18,
        fontweight="bold"
    )

    fig.text(
        0.5, 0.04,
        "Single-class test: accuracy is not evidence of learning",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])

    fig.savefig(
        RESULT_DIR / "accuracy.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    results = {
        "classes": labels,
        "test_video": "ballet_02.npz",
        "test_sequences": len(y_test),
        "correct_predictions": correct,
        "test_accuracy": float(accuracy),
        "video_prediction": class_names[video_prediction],
        "confusion_matrix": cm.tolist(),
        "note": (
            "Single-class pipeline test. "
            "Accuracy does not demonstrate classification ability."
        )
    }

    with open(
        RESULT_DIR / "evaluation.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2)

    print("=" * 50)
    print("BALLET MODEL EVALUATION")
    print("=" * 50)
    print("Test video: ballet_02.npz")
    print("Test sequences:", len(y_test))
    print("Correct predictions:", correct)
    print("Predicted action:", class_names[video_prediction])
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print("Confusion matrix:")
    print(cm)
    print("\nEvaluation completed.")
    print("Results saved to:", RESULT_DIR)


if __name__ == "__main__":
    main()