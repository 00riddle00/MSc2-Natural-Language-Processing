# vim: set ft=python tw=88 nu ai et ts=4 sw=4:

"""Task 2, part 3: train a simple CNN on clean log-mel spectrograms.

The model is fixed for all experiments: three convolution blocks (3x3
convolution, ReLU, 2x2 max pooling) followed by two fully connected layers. It
is trained on the clean training set only; the validation set (other speakers)
picks the epoch whose weights are kept. Noise is added only at test time, in
evaluate.py.

Usage:
    uv run python train.py              # full run
    uv run python train.py --epochs 1   # quick smoke test

Inputs:  data/features/{train,val}.npz (from features.py)
Outputs: outputs/model.pt, outputs/train.json, outputs/history.csv,
         outputs/training.pdf/.png, outputs/model_summary.txt
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 451
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 1e-3  # Adam
DROPOUT = 0.3

FEATURES = Path("data/features")
OUT = Path("outputs")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Model
# ---------------------------------------------------------------------------
class SpeechCNN(nn.Module):
    """2-D CNN: (batch, 1, 40 mel bands, 101 frames) -> 10 word scores."""

    def __init__(self, n_classes=10, n_mels=40, n_frames=101):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        # Each max pooling halves both axes (rounding down): 40x101 -> 5x12.
        flat = 64 * (n_mels // 8) * (n_frames // 8)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(DROPOUT),
            nn.Linear(flat, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(128, n_classes),  # logits; softmax is inside the loss
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------
def load_split(split):
    d = np.load(FEATURES / f"{split}.npz")
    return d["X"], d["y"]


def to_tensors(X, y, mean, std):
    """Standardize with the training-set mean and std; add the channel axis."""
    X = torch.from_numpy((X - mean) / std).unsqueeze(1)
    return torch.utils.data.TensorDataset(X, torch.from_numpy(y))


def run_epoch(model, loader, loss_fn, optimizer=None):
    """One pass over the data; trains if an optimizer is given."""
    model.train(optimizer is not None)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            loss = loss_fn(logits, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
def plot_history(history):
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    for split in ("train", "val"):
        label = "training" if split == "train" else "validation"
        ax1.plot(epochs, [h[f"{split}_loss"] for h in history], label=label)
        ax2.plot(epochs, [h[f"{split}_acc"] for h in history], label=label)
    ax1.set(xlabel="Epoch", ylabel="Cross-entropy loss")
    ax2.set(xlabel="Epoch", ylabel="Accuracy")
    for ax in (ax1, ax2):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"training.{ext}", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(exist_ok=True)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    mean, std = float(X_train.mean()), float(X_train.std())
    train_loader = torch.utils.data.DataLoader(
        to_tensors(X_train, y_train, mean, std), batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        to_tensors(X_val, y_val, mean, std), batch_size=256
    )

    model = SpeechCNN(n_mels=X_train.shape[1], n_frames=X_train.shape[2]).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    n_params = sum(p.numel() for p in model.parameters())
    summary = f"{model}\n\nTrainable parameters: {n_params:,}\n"
    (OUT / "model_summary.txt").write_text(summary)
    print(summary)
    print(f"Training on {DEVICE} for {args.epochs} epochs")

    history, best_acc, best_epoch = [], -1.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(
                {"state_dict": model.state_dict(), "mean": mean, "std": std},
                OUT / "model.pt",
            )
        print(
            f"epoch {epoch:2d}  train loss {train_loss:.3f} acc {train_acc:.3f}  "
            f"val loss {val_loss:.3f} acc {val_acc:.3f}"
            + ("  (best)" if best_epoch == epoch else "")
        )
    elapsed = time.time() - start

    with (OUT / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history)
    info = {
        "input_shape": [1, X_train.shape[1], X_train.shape[2]],
        "trainable_parameters": n_params,
        "loss": "cross-entropy",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "epochs": args.epochs,
        "dropout": DROPOUT,
        "seed": SEED,
        "standardization": {"mean_db": round(mean, 3), "std_db": round(std, 3)},
        "train_recordings": len(y_train),
        "val_recordings": len(y_val),
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "training_time_s": round(elapsed, 1),
        "device": str(DEVICE),
    }
    (OUT / "train.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"Best validation accuracy {best_acc:.4f} at epoch {best_epoch};"
        f" {elapsed:.0f} s. Weights in {OUT / 'model.pt'}"
    )


if __name__ == "__main__":
    main()
