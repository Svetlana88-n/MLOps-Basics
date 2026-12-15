# обучение MLP-регрессора с логированием в MLflow
# использует RMSE и MAE из mlops_basics

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mlops_basics import mae, rmse
from mlops_basics.model import PressureMLP


def load_data(csv_path="data/raw.csv", seed=42, val_size=0.2):
    # читаем данные, делим на train/val
    df = pd.read_csv(csv_path)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n_val = int(len(df) * val_size)
    val_df = df.iloc[:n_val].reset_index(drop=True)
    train_df = df.iloc[n_val:].reset_index(drop=True)

    # признаки и цель
    feature_cols = ["temp", "humidity", "wind", "hour"]
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["pressure_hpa"].values.astype(np.float32).reshape(-1, 1)
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df["pressure_hpa"].values.astype(np.float32).reshape(-1, 1)

    # нормализация X по train
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - x_mean) / x_std
    X_val = (X_val - x_mean) / x_std

    # нормализация y по train
    y_mean = y_train.mean()
    y_std = y_train.std() + 1e-8
    y_train_n = (y_train - y_mean) / y_std
    y_val_n = (y_val - y_mean) / y_std

    return X_train, y_train_n, X_val, y_val_n, y_val, (x_mean, x_std, y_mean, y_std)


def train_model(
    lr=0.001,
    hidden=(32, 16),
    dropout=0.1,
    epochs=40,
    batch_size=64,
    weight_decay=1e-4,
    seed=42,
    track=False,
    run_name="baseline",
    verbose=True,
):
    # фиксируем seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train_n, X_val, y_val_n, y_val_raw, stats = load_data(seed=seed)
    x_mean, x_std, y_mean, y_std = stats


    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train_n))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val_n))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = PressureMLP(in_dim=4, hidden=hidden, dropout=dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_rmse": [], "val_mae": []}

    # логирование в MLflow
    if track:
        mlflow.set_experiment("pressure-forecast")
        mlflow.start_run(run_name=run_name)
        mlflow.log_params({
            "lr": lr,
            "hidden": str(hidden),
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "weight_decay": weight_decay,
            "seed": seed,
        })

    # цикл обучения
    best_val_rmse = float("inf")
    best_state = None
    patience = 7
    patience_counter = 0

    for epoch in range(1, epochs + 1):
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

        train_loss = epoch_loss / n_batches

        # валидация
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in val_loader:
                preds.append(model(xb).numpy())
        y_pred_n = np.concatenate(preds).flatten()
        y_pred = y_pred_n * y_std + y_mean
        y_true = y_val_raw.flatten()

        val_rmse = rmse(y_true.tolist(), y_pred.tolist())
        val_mae = mae(y_true.tolist(), y_pred.tolist())

        history["train_loss"].append(train_loss)
        history["val_rmse"].append(val_rmse)
        history["val_mae"].append(val_mae)

        if track:
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_rmse": val_rmse,
                "val_mae": val_mae,
            }, step=epoch)

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"эпоха {epoch:3d} | train_loss={train_loss:.4f} | val_rmse={val_rmse:.4f} | val_mae={val_mae:.4f}")

        # Early stopping
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"early stop на эпохе {epoch}, best val_rmse={best_val_rmse:.4f}")
                break

    # загружаем лучшую модель
    model.load_state_dict(best_state)

    # финальные метрики
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in val_loader:
            preds.append(model(xb).numpy())
    y_pred_n = np.concatenate(preds).flatten()
    y_pred = y_pred_n * y_std + y_mean
    y_true = y_val_raw.flatten()

    final_rmse = rmse(y_true.tolist(), y_pred.tolist())
    final_mae = mae(y_true.tolist(), y_pred.tolist())

    if track:
        mlflow.log_metric("final_val_rmse", final_rmse)
        mlflow.log_metric("final_val_mae", final_mae)
        mlflow.end_run()

    return {
        "model": model,
        "history": history,
        "final_val_rmse": final_rmse,
        "final_val_mae": final_mae,
        "y_mean": float(y_mean),
        "y_std": float(y_std),
    }