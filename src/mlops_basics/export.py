# экспорт модели в ONNX + проверка parity (PyTorch vs ONNX)
# запуск uv run python -m mlops_basics.export

import json
import os

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from mlops_basics.model import PressureMLP


class DenormWrapper(nn.Module):
    """оборачивает модель: выход = y_std * model(x) + y_mean."""

    def __init__(self, model, y_mean, y_std):
        super().__init__()
        self.model = model
        self.y_mean = y_mean
        self.y_std = y_std

    def forward(self, x):
        return self.model(x) * self.y_std + self.y_mean


def export_to_onnx(model_path="artifacts/model.pt", onnx_path="artifacts/model.onnx"):
    # загрузка checkpoint
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    y_mean = checkpoint["y_mean"]
    y_std = checkpoint["y_std"]

    model = PressureMLP(in_dim=4, hidden=(32, 16), dropout=0.1)
    model.load_state_dict(state)
    model.eval()

    # оборачиваем с денормализацией
    wrapper = DenormWrapper(model, y_mean, y_std)
    wrapper.eval()

    dummy = torch.randn(1, 4)

    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        onnx_path,
        input_names=["features"],
        output_names=["pressure"],
        dynamic_axes={"features": {0: "batch"}, "pressure": {0: "batch"}},
        opset_version=17,
    )
    print("ONNX saved ->", onnx_path)
    return onnx_path


def check_parity(model_path="artifacts/model.pt", onnx_path="artifacts/model.onnx"):
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    y_mean = checkpoint["y_mean"]
    y_std = checkpoint["y_std"]

    model = PressureMLP(in_dim=4, hidden=(32, 16), dropout=0.1)
    model.load_state_dict(state)
    model.eval()

    wrapper = DenormWrapper(model, y_mean, y_std)
    wrapper.eval()

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    results = []
    for batch_size in [1, 4, 32]:
        x = torch.randn(batch_size, 4)
        with torch.no_grad():
            pt_out = wrapper(x).numpy()

        onnx_out = session.run(None, {"features": x.numpy()})[0]

        max_diff = float(np.max(np.abs(pt_out - onnx_out)))
        results.append({"batch_size": batch_size, "max_diff": max_diff})
        print(f"batch={batch_size} | max_diff={max_diff:.2e}")

    return results


def main():
    os.makedirs("reports", exist_ok=True)
    onnx_path = export_to_onnx()
    results = check_parity(onnx_path=onnx_path)

    report = {
        "onnx_path": onnx_path,
        "parity": results,
        "max_diff_overall": max(r["max_diff"] for r in results),
    }
    with open("reports/onnx_validation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("report saved -> reports/onnx_validation.json")


if __name__ == "__main__":
    main()