# CLI-скрипт для обучения модели
# запуск uv run python scripts/train.py --epochs 40 --track

import argparse
import json
import os

import torch

from mlops_basics.train import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden", type=int, nargs=2, default=[32, 16])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--run-name", type=str, default="baseline")
    args = parser.parse_args()

    result = train_model(
        lr=args.lr,
        hidden=tuple(args.hidden),
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        seed=args.seed,
        track=args.track,
        run_name=args.run_name,
    )

    # сохраняем модель и метрики (для DVC-стадии train)
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # в checkpoint кладём state_dict + y_mean, y_std для денормализации в API
    checkpoint = {
        "state_dict": result["model"].state_dict(),
        "y_mean": result["y_mean"],
        "y_std": result["y_std"],
    }
    torch.save(checkpoint, "artifacts/model.pt")

    metrics = {
        "final_val_rmse": round(result["final_val_rmse"], 4),
        "final_val_mae": round(result["final_val_mae"], 4),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    with open("reports/train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("final val_rmse:", metrics["final_val_rmse"])
    print("final val_mae:", metrics["final_val_mae"])
    print("model saved -> artifacts/model.pt")
    print("metrics saved -> reports/train_metrics.json")


if __name__ == "__main__":
    main()