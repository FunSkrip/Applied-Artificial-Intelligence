"""Сервис прогноза: загрузка joblib-пайплайна и предсказание long_trip.

Логика построения признаков в точности повторяет `src/features/build.py` (A0):
- `pickup_hour`, `pickup_dayofweek` (0=пн..6=вс), `is_weekend` — из даты-времени посадки;
- категории и зоны передаются как есть, порядок колонок == `schema.FEATURE_COLUMNS`.

Пайплайн (готовит A4) = ColumnTransformer(OrdinalEncoder с unknown_value=-1 на
категориальных признаках) + HistGradientBoostingClassifier; на вход `predict_proba`
подаётся DataFrame ровно с теми колонками и в том же порядке, что и при обучении.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.schemas import PredictResponse, TripRequest
from src.data.schema import CATEGORICAL_FEATURES, FEATURE_COLUMNS


class ModelService:
    """Загружает пайплайн и метаданные, строит признаки и отдаёт предсказание."""

    def __init__(self, model_path: str | Path, meta_path: str | Path) -> None:
        self._model_path = Path(model_path)
        self._meta_path = Path(meta_path)
        self._pipeline: Any = joblib.load(self._model_path)
        self._meta: dict[str, Any] = self._load_meta()

    def _load_meta(self) -> dict[str, Any]:
        """Читает метаданные модели (JSON).

        Порог длительности принимается и как `threshold`, и как
        `long_trip_threshold_min` (формат, который пишет src/training/train.py);
        отсутствие обоих ключей — ошибка.
        """
        if not self._meta_path.exists():
            raise FileNotFoundError(f"Метаданные модели не найдены: {self._meta_path}")
        with self._meta_path.open(encoding="utf-8") as fh:
            meta = json.load(fh)
        if not (meta.get("threshold") or meta.get("long_trip_threshold_min")):
            raise ValueError(
                f"В метаданных {self._meta_path} нет порога "
                f"('threshold' / 'long_trip_threshold_min')"
            )
        return meta

    @property
    def threshold(self) -> float:
        """Порог long_trip (минуты), по которому размечена цель (90-й перцентиль)."""
        value = self._meta.get("threshold", self._meta.get("long_trip_threshold_min"))
        return float(value)

    @property
    def decision_threshold(self) -> float:
        """Решающий порог вероятности для класса (по умолчанию 0.5)."""
        return float(self._meta.get("decision_threshold", 0.5))

    @property
    def features(self) -> list[str]:
        """Признаки, ожидаемые моделью (порядок важен)."""
        return list(self._meta.get("features", FEATURE_COLUMNS))

    @property
    def categorical_features(self) -> list[str]:
        """Категориальные признаки модели."""
        return list(self._meta.get("categorical_features", CATEGORICAL_FEATURES))

    @property
    def model_name(self) -> str:
        """Имя модели: из метаданных (`model_name`) или имя файла пайплайна."""
        return str(self._meta.get("model_name") or self._model_path.stem)

    @property
    def model_version(self) -> str:
        """Версия модели: model_version / mlflow_run_id / created_at из метаданных."""
        for key in ("model_version", "mlflow_run_id", "created_at"):
            value = self._meta.get(key)
            if value:
                return str(value)
        return "unknown"

    def _to_features(self, request: TripRequest) -> pd.DataFrame:
        """Строит DataFrame с признаками в порядке `FEATURE_COLUMNS`."""
        dt = request.tpep_pickup_datetime
        dayofweek = dt.weekday()  # 0=понедельник .. 6=воскресенье, как в src/features/build.py
        row: dict[str, Any] = {
            "pickup_hour": dt.hour,
            "pickup_dayofweek": dayofweek,
            "is_weekend": int(dayofweek >= 5),
            "passenger_count": request.passenger_count,
            "VendorID": request.VendorID,
            "RatecodeID": request.RatecodeID,
            "store_and_fwd_flag": request.store_and_fwd_flag,
            "PULocationID": request.PULocationID,
            "DOLocationID": request.DOLocationID,
        }
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    def predict(self, request: TripRequest) -> PredictResponse:
        """Вероятность long_trip=1 и класс по решающему порогу вероятности.

        Класс: `proba >= decision_threshold` (0.5 по умолчанию). Поле `threshold`
        в ответе — порог длительности в минутах из метаданных (по нему размечена
        цель `long_trip = trip_duration_min >= threshold`).
        """
        df = self._to_features(request)
        proba_matrix = self._pipeline.predict_proba(df)
        # Индекс колонки класса 1 (обычно последний, но не полагаемся на порядок)
        classes = list(getattr(self._pipeline, "classes_", [0, 1]))
        pos_idx = classes.index(1) if 1 in classes else 1
        probability = float(proba_matrix[0, pos_idx])
        return PredictResponse(
            long_trip=int(probability >= self.decision_threshold),
            probability=probability,
            threshold=self.threshold,
            model_name=self.model_name,
            model_version=self.model_version,
        )
