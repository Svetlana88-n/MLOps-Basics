# запуск uv run python -m mlops_basics.registry

import json
import os

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from mlops_basics.model import PressureMLP


def register_model(
    model_path="artifacts/model.pt",
    onnx_path="artifacts/model.onnx",
    metrics_path="reports/train_metrics.json",
    model_name="pressure-regressor",
):
    
    model = PressureMLP(in_dim=4, hidden=(32, 16), dropout=0.1)
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # метрики
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    input_example = np.random.randn(4, 4).astype(np.float32)

    # логируем модель в MLflow
    mlflow.set_experiment("pressure-forecast")
    with mlflow.start_run(run_name="registry") as run:
        mlflow.log_metrics({
            "final_val_rmse": metrics["final_val_rmse"],
            "final_val_mae": metrics["final_val_mae"],
        })
        mlflow.pytorch.log_model(
            model,
            name="model",
            registered_model_name=model_name,
            input_example=input_example,
        )

    # назначаем alias champion на последнюю версию
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    latest = max(versions, key=lambda v: int(v.version))
    client.set_registered_model_alias(model_name, "champion", latest.version)
    print(f"registered {model_name} v{latest.version}, alias champion")

    return {
        "model_name": model_name,
        "version": int(latest.version),
        "alias": "champion",
    }


def main():
    os.makedirs("reports", exist_ok=True)
    result = register_model()
    with open("reports/registry.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("report saved -> reports/registry.json")


if __name__ == "__main__":
    main()