"""FastAPI-приложение «NYC Taxi Long Trip API» (ЛР6).

Веб-интерфейс:
- `GET /` — страница с формой и результатом прогноза (тёмная тема);
- `GET /static/*` — статические файлы интерфейса.

API:
- `GET /health` — статус сервиса и загруженной модели;
- `GET /model-info` — порог, признаки и версия модели;
- `POST /predict` — предсказание `long_trip` для одной поездки.

Модель загружается один раз при старте (lifespan):
- путь к пайплайну — env `MODEL_PATH`, по умолчанию `models/baseline.joblib`;
- путь к метаданным — env `META_PATH`, по умолчанию `<MODEL_PATH без .joblib>_meta.json`
  (для baseline это `models/baseline_meta.json`).

Невалидные входные данные отклоняются автоматически с HTTP 422 (Pydantic v2).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import HealthResponse, ModelInfoResponse, PredictResponse, TripRequest
from app.service import ModelService

DEFAULT_MODEL_PATH: str = "models/baseline.joblib"
STATIC_DIR: Path = Path(__file__).resolve().parent / "static"


def _resolve_paths() -> tuple[Path, Path]:
    """Определяет пути к пайплайну и метаданным из переменных окружения."""
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    meta_env = os.environ.get("META_PATH", "").strip()
    meta_path = Path(meta_env) if meta_env else model_path.with_name(model_path.stem + "_meta.json")
    return model_path, meta_path


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружает модель и метаданные один раз при старте приложения."""
    model_path, meta_path = _resolve_paths()
    app.state.service = ModelService(model_path=model_path, meta_path=meta_path)
    yield


app = FastAPI(
    title="NYC Taxi Long Trip API",
    version="1.1.0",
    description=(
        "API прогноза длительных поездок NYC Yellow Taxi (2019-01). "
        "На вход — pre-trip признаки поездки, на выход — вероятность и класс "
        "`long_trip` (длительность >= 90-го перцентиля)."
    ),
    lifespan=lifespan,
)


def _service() -> ModelService:
    """Сервис, загруженный в lifespan."""
    return app.state.service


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
    """Предсказание: вероятность длительной поездки и класс по порогу."""
    return _service().predict(request)
