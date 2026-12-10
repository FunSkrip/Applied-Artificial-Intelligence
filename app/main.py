"""FastAPI-приложение «NYC Taxi Long Trip API» (ЛР6–8).

Веб-интерфейс:
- `GET /` — страница с формой и результатом прогноза (тёмная тема);
- `GET /static/*` — статические файлы интерфейса.

API:
- `GET /health` — статус сервиса и загруженной модели;
- `GET /model-info` — порог, признаки и версия модели;
- `POST /predict` — предсказание `long_trip` и запись строки в SQLite;
- `POST /feedback` — фактический исход поездки (идемпотентный upsert);
- `POST /admin/reload` — перечитывание модели с диска (нужен `X-Admin-Token`);
- `GET /metrics` — Prometheus text exposition.

Модель загружается один раз при старте (lifespan):
- путь к пайплайну — env `MODEL_PATH`, по умолчанию `models/baseline.joblib`;
- путь к метаданным — env `META_PATH`, по умолчанию `<MODEL_PATH без .joblib>_meta.json`
  (для baseline это `models/baseline_meta.json`).
- база предсказаний — env `PREDICTION_DB_PATH`, по умолчанию
  `data/monitoring/inference.db`.

Невалидные входные данные отклоняются автоматически с HTTP 422 (Pydantic v2).
"""

from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import metrics
from app.logging_store import PredictionStore
from app.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReloadResponse,
    TripRequest,
)
from app.service import ModelService

DEFAULT_MODEL_PATH: str = "models/baseline.joblib"
DEFAULT_ADMIN_TOKEN: str = "dev-admin-token"
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"

logger = logging.getLogger(__name__)


def _resolve_paths() -> tuple[Path, Path]:
    """Определяет пути к пайплайну и метаданным из переменных окружения."""
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    meta_env = os.environ.get("META_PATH", "").strip()
    meta_path = Path(meta_env) if meta_env else model_path.with_name(model_path.stem + "_meta.json")
    return model_path, meta_path


def _publish_model_info(service: ModelService) -> None:
    """Обновляет gauge `nyc_taxi_model_info` под текущую модель."""
    metrics.MODEL_INFO.clear()
    metrics.MODEL_INFO.labels(
        model_name=service.model_name,
        model_version=service.model_version,
    ).set(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружает модель, открывает SQLite и публикует метрики при старте."""
    model_path, meta_path = _resolve_paths()
    app.state.service = ModelService(model_path=model_path, meta_path=meta_path)
    app.state.store = PredictionStore()
    _publish_model_info(app.state.service)
    try:
        yield
    finally:
        app.state.store.close()


app = FastAPI(
    title="NYC Taxi Long Trip API",
    version="1.2.0",
    description=(
        "API прогноза длительных поездок NYC Yellow Taxi (2019-01). "
        "На вход — pre-trip признаки поездки, на выход — вероятность и класс "
        "`long_trip` (длительность >= 90-го перцентиля)."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Считает `nyc_taxi_requests_total` и `nyc_taxi_request_duration_seconds`."""
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        path = getattr(route, "path", None) or request.url.path
        metrics.REQUESTS_TOTAL.labels(request.method, path, str(status_code)).inc()
        metrics.REQUEST_DURATION.labels(request.method, path).observe(elapsed)


def _service() -> ModelService:
    """Сервис, загруженный в lifespan."""
    return app.state.service


def _store() -> PredictionStore:
    """SQLite-хранилище, открытое в lifespan."""
    return app.state.store


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Веб-интерфейс: форма ввода и результат прогноза."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Проверка живости сервиса и загрузки модели."""
    svc = _service()
    return HealthResponse(status="ok", model_loaded=True, model_name=svc.model_name)


@app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
def model_info() -> ModelInfoResponse:
    """Метаданные загруженной модели: порог, признаки, версия."""
    svc = _service()
    return ModelInfoResponse(
        model_name=svc.model_name,
        model_version=svc.model_version,
        threshold=svc.threshold,
        decision_threshold=svc.decision_threshold,
        features=svc.features,
        categorical_features=svc.categorical_features,
    )


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(request: TripRequest) -> PredictResponse:
    """Предсказание, запись в SQLite и бизнес-метрики.

    Ошибка записи в хранилище логируется и не влияет на ответ.
    """
    svc = _service()
    request_id = str(uuid.uuid4())
    started = time.perf_counter()
    response = svc.predict(request, request_id=request_id)
    latency_ms = (time.perf_counter() - started) * 1000.0

    metrics.PREDICTIONS_TOTAL.labels(str(response.long_trip)).inc()
    metrics.PREDICTION_PROBABILITY.observe(response.probability)

    try:
        _store().insert_prediction(
            request_id=response.request_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            model_version=response.model_version,
            features=svc.features_dict(request),
            probability=response.probability,
            prediction=response.long_trip,
            latency_ms=latency_ms,
        )
    except Exception:
        logger.exception("Не удалось сохранить предсказание %s", response.request_id)
    return response


@app.post("/feedback", response_model=FeedbackResponse, tags=["feedback"])
def feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Идемпотентно сохраняет фактический исход поездки."""
    if not _store().upsert_feedback(
        request_id=payload.request_id,
        long_trip=payload.long_trip,
        trip_duration_min=payload.trip_duration_min,
    ):
        raise HTTPException(status_code=404, detail="request_id не найден")
    return FeedbackResponse(status="ok", request_id=payload.request_id)


@app.post("/admin/reload", response_model=ReloadResponse, tags=["admin"])
def admin_reload(
    x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None,
) -> ReloadResponse:
    """Перечитывает модель и метаданные с диска; защищено токеном."""
    expected = os.environ.get("ADMIN_TOKEN", DEFAULT_ADMIN_TOKEN)
    if not x_admin_token or not secrets.compare_digest(x_admin_token, expected):
        raise HTTPException(status_code=401, detail="Неверный X-Admin-Token")
    svc = _service()
    svc.reload()
    _publish_model_info(svc)
    return ReloadResponse(status="ok", model_version=svc.model_version)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus text exposition метрик API."""
    payload, content_type = metrics.exposition()
    return Response(content=payload, media_type=content_type)
