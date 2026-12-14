# Запуск: uv run python -m mlops_basics.profiling

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mlops_basics.model import PressureMLP
from mlops_basics.train import load_data


def profile_training(epochs=3, batch_size=64, lr=0.001, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train_n, X_val, y_val_n, y_val_raw, stats = load_data(seed=seed)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_n))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = PressureMLP(in_dim=4, hidden=(32, 16), dropout=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    epoch_times = []
    losses = []
    grad_norms = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        elapsed = time.perf_counter() - start
        epoch_times.append(elapsed)
        losses.append(epoch_loss / n_batches)

        # Норма градиента последнего батча
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        grad_norms.append(total_norm ** 0.5)

        print(f"эпоха {epoch} | time={elapsed:.4f}s | loss={losses[-1]:.4f} | grad_norm={grad_norms[-1]:.4f}")

    memory_mb = 0.0
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / (1024 * 1024)
    except ImportError:
        memory_mb = -1.0

    report = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "epoch_times_sec": [round(t, 4) for t in epoch_times],
        "total_time_sec": round(sum(epoch_times), 4),
        "losses": [round(l, 4) for l in losses],
        "grad_norms": [round(g, 4) for g in grad_norms],
        "memory_mb": round(memory_mb, 2),
    }

    return report


def main():
    os.makedirs("reports/profiling", exist_ok=True)
    report = profile_training(epochs=3)
    with open("reports/profiling/summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("report saved -> reports/profiling/summary.json")


if __name__ == "__main__":
    main()