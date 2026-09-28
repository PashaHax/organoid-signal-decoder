"""Training loop skeleton for SpikeCNN.

Expects preprocessed arrays in data/processed/:
    X.npy  float32, shape (n_windows, n_channels, n_bins)
    y.npy  int64,   shape (n_windows,)   0 = baseline, 1 = stimulated

Usage:
    python -m src.training.train --epochs 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.cnn import SpikeCNN
from src.training.evaluate import evaluate_model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(X: np.ndarray, y: np.ndarray, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader]:
    # NOTE: a random split leaks across time within a recording. Once you have
    # multiple recordings/organoids, split by recording instead.
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    to_ds = lambda a, b: TensorDataset(torch.from_numpy(a).float(), torch.from_numpy(b).long())
    return (
        DataLoader(to_ds(X_tr, y_tr), batch_size=batch_size, shuffle=True),
        DataLoader(to_ds(X_val, y_val), batch_size=batch_size),
    )


def train_one_epoch(model, loader, optimizer, loss_fn, device) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    out_path: Path | None = None,
) -> SpikeCNN:
    torch.manual_seed(seed)
    device = get_device()
    train_loader, val_loader = make_loaders(X, y, batch_size, seed)

    model = SpikeCNN(n_channels=X.shape[1], n_classes=int(y.max()) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        metrics = evaluate_model(model, val_loader, device)
        print(f"epoch {epoch:3d} | loss {loss:.4f} | val acc {metrics['accuracy']:.3f} | val F1 {metrics['f1_macro']:.3f}")
        if out_path and metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "n_channels": X.shape[1]}, out_path)
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", type=Path, default=Path("checkpoints/spike_cnn.pt"))
    args = p.parse_args()

    X = np.load(args.data_dir / "X.npy")
    y = np.load(args.data_dir / "y.npy")
    train(X, y, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, out_path=args.out)


if __name__ == "__main__":
    main()
