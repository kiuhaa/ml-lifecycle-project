"""API для классификации IT-заявок."""
import json
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

MODEL_NAME = "it-ticket-classifier"
logger = logging.getLogger("uvicorn.error")


class PredictRequest(BaseModel):
    text: str = Field(strict=True, min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Текст не может быть пустым")
        return value


class PredictResponse(BaseModel):
    category: str
    confidence: float
    model_version: str
    request_id: str


def load_release():
    """Загружаем версию модели из MLflow Registry один раз при старте."""
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    model_name = os.getenv("MODEL_NAME", MODEL_NAME)
    version = os.getenv("MODEL_VERSION")
    if version:
        info = client.get_model_version(model_name, version)
    else:
        info = client.get_model_version_by_alias(
            model_name, os.getenv("MODEL_ALIAS", "champion")
        )
    model = mlflow.sklearn.load_model(f"models:/{model_name}/{info.version}")
    return model, {"model_name": model_name, "model_version": str(info.version), "run_id": info.run_id}


def create_app(model=None, metadata=None):
    """Возможность передать модель нужна для локальных проверок без сервера MLflow."""
    @asynccontextmanager
    async def lifespan(app):
        if model is None:
            app.state.model, app.state.metadata = load_release()
        else:
            app.state.model, app.state.metadata = model, metadata
        yield

    app = FastAPI(title="IT Ticket Classification", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        start = perf_counter()
        request.state.request_id = str(uuid4())
        request.state.input_length = None
        request.state.category = None
        request.state.confidence = None
        request.state.inference_ms = None
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            # Исходный текст заявки и персональные данные в лог не записываем.
            info = getattr(app.state, "metadata", {}) or {}
            logger.info(json.dumps({
                "request_id": request.state.request_id,
                "path": request.url.path if request.url.path in ("/predict", "/health", "/version", "/docs", "/openapi.json") else "/other",
                "status": status,
                "latency_ms": round((perf_counter() - start) * 1000, 3),
                "model_version": info.get("model_version"),
                "input_length": request.state.input_length,
                "category": request.state.category,
                "confidence": request.state.confidence,
                "inference_ms": request.state.inference_ms,
            }, ensure_ascii=False))

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        return JSONResponse(status_code=422, content={
            "detail": "Ожидается непустая строка длиной до 500 символов",
            "request_id": request.state.request_id,
        })

    @app.get("/health")
    def health():
        if getattr(app.state, "model", None) is None:
            raise HTTPException(status_code=503, detail="Модель недоступна")
        return {"status": "ok"}

    @app.get("/version")
    def model_version():
        return app.state.metadata

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request):
        request.state.input_length = len(payload.text)
        inference_start = perf_counter()
        try:
            category = str(app.state.model.predict([payload.text])[0])
            confidence = float(app.state.model.predict_proba([payload.text])[0].max())
        except Exception:
            raise HTTPException(status_code=503, detail="Ошибка классификации")
        finally:
            request.state.inference_ms = round((perf_counter() - inference_start) * 1000, 3)
        request.state.category = category
        request.state.confidence = confidence
        return PredictResponse(
            category=category, confidence=confidence,
            model_version=app.state.metadata["model_version"],
            request_id=request.state.request_id,
        )

    return app


app = create_app()
