
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=1):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    num_classes = len(labels)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = ActionMLP(
        num_classes=num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": []
    }

    print("=" * 60)
    print("BALLET ACTION MLP")
    print("=" * 60)
    print("Device:", device)
    print("Classes:", labels)
    print("Training samples:", len(train_dataset))
    print("Epochs:", EPOCHS)

    if num_classes == 1:
        print(
            "\nWARNING: Single-class pipeline test."
            "\nAccuracy does not measure classification ability."
        )

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0.0
        total_correct = 0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)

            total_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        train_loss = total_loss / len(train_dataset)
        train_acc = total_correct / len(train_dataset)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}%"
        )

    torch.save(
        model.state_dict(),
        MODEL_DIR / "best_mlp.pth"
    )

    with open(
        MODEL_DIR / "training_history.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(history, f, indent=2)

    print("\nTraining pipeline completed.")
    print("Model saved:", MODEL_DIR / "best_mlp.pth")


if __name__ == "__main__":
    main()