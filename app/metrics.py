"""Prometheus-метрики API (ЛР7–8).

Метрики регистрируются в собственном `CollectorRegistry`, поэтому повторный
импорт модуля или создание нескольких `TestClient` не приводит к ошибке
`Duplicated timeseries`. Экспозиция отдаётся функцией `exposition()`.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry(auto_describe=True)

REQUESTS_TOTAL = Counter(
    "nyc_taxi_requests_total",
    "Количество HTTP-запросов к API",
    ["method", "path", "status"],
    registry=REGISTRY,
)

REQUEST_DURATION = Histogram(
    "nyc_taxi_request_duration_seconds",
    "Длительность HTTP-запросов к API в секундах",
    ["method", "path"],
    registry=REGISTRY,
)

PREDICTIONS_TOTAL = Counter(
    "nyc_taxi_predictions_total",
    "Количество предсказаний по классам",
    ["class"],
    registry=REGISTRY,
)

PREDICTION_PROBABILITY = Histogram(
    "nyc_taxi_prediction_probability",
    "Распределение вероятностей long_trip=1",
    registry=REGISTRY,
)

MODEL_INFO = Gauge(
    "nyc_taxi_model_info",
    "Информация о загруженной модели (значение всегда 1)",
    ["model_name", "model_version"],
    registry=REGISTRY,
)


def exposition() -> tuple[bytes, str]:
    """Возвращает Prometheus text exposition и content-type."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
