# Запуск uv run uvicorn mlops_basics.api:app --host 0.0.0.0 --port 8000

import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


app = FastAPI(title="Pressure Forecast API")


class PredictRequest(BaseModel):
    features: list[list[float]]


class PredictResponse(BaseModel):
    predictions: list[float]


# загружаем ONNX-модель при старте
MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.onnx")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


@app.get("/health")
def health():
    return {"status": "ok", "model_path": MODEL_PATH}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # проверка что в каждом объекте 4 признака
    for row in req.features:
        if len(row) != 4:
            raise HTTPException(status_code=422, detail="each row must have 4 features")

    x = np.array(req.features, dtype=np.float32)
    outputs = session.run(None, {"features": x})[0]
    predictions = outputs.flatten().tolist()
    return PredictResponse(predictions=predictions)