"""Pydantic-схемы запросов и ответов API (Pydantic v2).

Валидация входных данных повторяет ограничения очистки из ЛР3:
- passenger_count: 1..6 (src/quality/rules.py);
- VendorID: 1 или 2;
- RatecodeID: 1..6;
- PULocationID / DOLocationID: 1..263 (количество такси-зон NYC);
- store_and_fwd_flag: "Y"/"N" (флаг хранения поездки до отправки вендору).

Невалидные запросы автоматически возвращают HTTP 422 (обрабатывается FastAPI).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TripRequest(BaseModel):
    """Параметры поездки, известные ДО её начала (pre-trip признаки)."""

    model_config = ConfigDict(extra="forbid")

    VendorID: Literal[1, 2] = Field(description="Код вендора (1=Creative Mobile, 2=VeriFone)")
    tpep_pickup_datetime: datetime = Field(
        description="Дата-время посадки (naive, локальное время NYC)"
    )
    passenger_count: int = Field(ge=1, le=6, description="Число пассажиров (1–6)")
    PULocationID: int = Field(ge=1, le=263, description="ID такси-зоны посадки (1–263)")
    DOLocationID: int = Field(ge=1, le=263, description="ID такси-зоны высадки (1–263)")
    RatecodeID: int = Field(ge=1, le=6, description="Код тарифа (1–6)")
    store_and_fwd_flag: Literal["Y", "N"] = Field(
        description="Флаг отложенной отправки данных: Y=хранилась, N=передана сразу"
    )


class PredictResponse(BaseModel):
    """Результат предсказания: будет ли поездка длительной."""

    request_id: str = Field(description="Идентификатор запроса (uuid4) для отправки feedback")
    long_trip: int = Field(description="Класс: 1 — длительная (>= threshold), 0 — обычная")
    probability: float = Field(ge=0.0, le=1.0, description="Вероятность класса long_trip=1")
    threshold: float = Field(description="Порог длительности (минуты), по которому обучена модель")
    model_name: str = Field(description="Имя модели (из метаданных)")
    model_version: str = Field(description="Версия модели (из метаданных)")


class FeedbackRequest(BaseModel):
    """Фактический исход поездки для мониторинга и дообучения."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(description="Идентификатор предсказания (request_id из /predict)")
    long_trip: Literal[0, 1] = Field(description="Фактический класс: 1 — длительная, 0 — обычная")
    trip_duration_min: float | None = Field(
        default=None,
        ge=0,
        le=1440,
        description="Фактическая длительность поездки (минуты), опционально",
    )


class FeedbackResponse(BaseModel):
    """Результат приёма feedback."""

    status: str = Field(description="Статус: ok")
    request_id: str = Field(description="Идентификатор предсказания")


class ReloadResponse(BaseModel):
    """Результат перечитывания модели с диска."""

    status: str = Field(description="Статус: ok")
    model_version: str = Field(description="Версия модели после перезагрузки")


class HealthResponse(BaseModel):
    """Статус сервиса и загруженной модели."""

    status: str = Field(description="Статус сервиса: ok")
    model_loaded: bool = Field(description="Загружена ли модель в память")
    model_name: str = Field(description="Имя загруженной модели")


class ModelInfoResponse(BaseModel):
    """Метаданные загруженной модели."""

    model_name: str = Field(description="Имя модели")
    model_version: str = Field(description="Версия модели")
    threshold: float = Field(description="Порог long_trip (90-й перцентиль длительности, минуты)")
    decision_threshold: float = Field(description="Решающий порог вероятности для класса")
    features: list[str] = Field(description="Признаки, ожидаемые моделью (порядок важен)")
    categorical_features: list[str] = Field(description="Категориальные признаки")
