"""Step 3 - Train the MLP (same architecture and hyper-parameters as week 14).

Changes from week 14:
  * num_classes = 3 (week 14 had 1 class -> softmax always 1 -> loss 0 ->
    zero gradient -> the weights never changed)
  * a validation set is evaluated every epoch, and the checkpoint with the
    lowest validation loss is kept (week 14 saved the last epoch)
  * --seed so the same experiment can be repeated with several seeds
  * input size follows the dataset (2970, or 5940 with --velocity)

    python scripts\\p3_train_mlp_ballet.py --name E0_raw --seed 42
"""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def load(data_dir, part):
    X = torch.tensor(np.load(data_dir / f"X_{part}.npy"), dtype=torch.float32)
    y = torch.tensor(np.load(data_dir / f"y_{part}.npy"), dtype=torch.long)
    return X, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_dir = ROOT / "data" / "dataset" / args.name
    model_dir = ROOT / "checkpoints" / args.name / f"seed{args.seed}"
    model_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    X_tr, y_tr = load(data_dir, "train")
    X_va, y_va = load(data_dir, "val")
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))

    model = ActionMLP(input_size=X_tr[0].numel(), num_classes=len(labels))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {k: [] for k in ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy")}
    best = (float("inf"), 0)
    print(f"[{args.name} seed {args.seed}] train {len(y_tr)} / val {len(y_va)} windows, "
          f"input {X_tr[0].numel()}, classes {labels}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tot_loss = tot_ok = 0.0
        for X, y in loader:
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(y)
            tot_ok += (logits.argmax(1) == y).sum().item()
        model.eval()
        with torch.no_grad():
            v_logits = model(X_va)
            v_loss = criterion(v_logits, y_va).item()
            v_acc = (v_logits.argmax(1) == y_va).float().mean().item()
        for k, v in zip(history, (epoch, tot_loss / len(y_tr), tot_ok / len(y_tr), v_loss, v_acc)):
            history[k].append(v)
        if v_loss < best[0]:
            best = (v_loss, epoch)
            torch.save(model.state_dict(), model_dir / "best_mlp.pth")
        print(f"Epoch {epoch:02d}/{EPOCHS} | loss {history['train_loss'][-1]:.4f} "
              f"acc {history['train_accuracy'][-1]*100:5.1f}% | val loss {v_loss:.4f} acc {v_acc*100:5.1f}%")

    history["best_epoch"] = best[1]
    history["best_val_loss"] = best[0]
    with open(model_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"best epoch {best[1]} (val loss {best[0]:.4f}) -> {model_dir / 'best_mlp.pth'}")


if __name__ == "__main__":
    main()
