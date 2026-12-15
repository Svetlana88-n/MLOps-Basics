# FastAPI-сервис для инференса ONNX-модели
# Запуск uv run uvicorn mlops_basics.api:app --host 0.0.0.0 --port 8000

import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel


app = FastAPI(title="Pressure Forecast API")


class PredictRequest(BaseModel):
    features: list[list[float]]


class PredictResponse(BaseModel):
    predictions: list[float]


# pагружаем ONNX-модель при старте
MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.onnx")
API_KEY = os.environ.get("API_KEY", "")  # если пусто — проверка отключена
APP_VERSION = os.environ.get("APP_VERSION", "dev")

session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


@app.get("/health")
def health():
    return {"status": "ok", "model_path": MODEL_PATH, "version": APP_VERSION}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, x_api_key: str = Header(default="")):
    # tсли API_KEY задан, то требуем совпадения заголовка
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")

    # проверяем, что в каждом объекте 4 признака
    for row in req.features:
        if len(row) != 4:
            raise HTTPException(status_code=422, detail="each row must have 4 features")

    x = np.array(req.features, dtype=np.float32)
    outputs = session.run(None, {"features": x})[0]
    predictions = outputs.flatten().tolist()
    return PredictResponse(predictions=predictions)