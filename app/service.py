"""Сервис прогноза: загрузка joblib-пайплайна и предсказание long_trip.

Логика построения признаков в точности повторяет `src/features/build.py`:
- `pickup_hour`, `pickup_dayofweek` (0=пн..6=вс), `is_weekend` — из даты-времени посадки;
- категории и зоны передаются как есть, порядок колонок == `schema.FEATURE_COLUMNS`.

Пайплайн = ColumnTransformer(OrdinalEncoder с unknown_value=-1 на
категориальных признаках) + HistGradientBoostingClassifier; на вход `predict_proba`
подаётся DataFrame ровно с теми колонками и в том же порядке, что и при обучении.

Сервис потокобезопасен: `predict` работает со снимком состояния (пайплайн +
метаданные), а `reload` атомарно подменяет его, не прерывая текущие запросы.
"""

from __future__ import annotations

import json
import threading
import uuid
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
        self._lock = threading.RLock()
        pipeline = joblib.load(self._model_path)
        meta = self._read_meta(self._meta_path)
        self._state: tuple[Any, dict[str, Any]] = (pipeline, meta)

    @staticmethod
    def _read_meta(meta_path: Path) -> dict[str, Any]:
        """Читает и валидирует метаданные модели (JSON).

        Порог длительности принимается и как `threshold`, и как
        `long_trip_threshold_min` (формат метаданных модели);
        отсутствие обоих ключей — ошибка.
        """
        if not meta_path.exists():
            raise FileNotFoundError(f"Метаданные модели не найдены: {meta_path}")
        with meta_path.open(encoding="utf-8") as fh:
            meta = json.load(fh)
        if not (meta.get("threshold") or meta.get("long_trip_threshold_min")):
            raise ValueError(
                f"В метаданных {meta_path} нет порога ('threshold' / 'long_trip_threshold_min')"
            )
        return meta

    def _snapshot(self) -> tuple[Any, dict[str, Any]]:
        """Возвращает согласованную пару (пайплайн, метаданные)."""
        with self._lock:
            return self._state

    @staticmethod
    def _meta_threshold(meta: dict[str, Any]) -> float:
        """Порог long_trip в минутах из метаданных."""
        return float(meta.get("threshold", meta.get("long_trip_threshold_min")))

    @staticmethod
    def _meta_decision_threshold(meta: dict[str, Any]) -> float:
        """Решающий порог вероятности для класса (по умолчанию 0.5)."""
        return float(meta.get("decision_threshold", 0.5))

    def _meta_model_name(self, meta: dict[str, Any]) -> str:
        """Имя модели из метаданных или имя файла пайплайна."""
        return str(meta.get("model_name") or self._model_path.stem)

    @staticmethod
    def _meta_model_version(meta: dict[str, Any]) -> str:
        """Версия модели: model_version / mlflow_run_id / created_at."""
        for key in ("model_version", "mlflow_run_id", "created_at"):
            value = meta.get(key)
            if value:
                return str(value)
        return "unknown"

    @property
    def threshold(self) -> float:
        """Порог long_trip (минуты), по которому размечена цель (90-й перцентиль)."""
        _, meta = self._snapshot()
        return self._meta_threshold(meta)

    @property
    def decision_threshold(self) -> float:
        """Решающий порог вероятности для класса (по умолчанию 0.5)."""
        _, meta = self._snapshot()
        return self._meta_decision_threshold(meta)

    @property
    def features(self) -> list[str]:
        """Признаки, ожидаемые моделью (порядок важен)."""
        _, meta = self._snapshot()
        return list(meta.get("features", FEATURE_COLUMNS))

    @property
    def categorical_features(self) -> list[str]:
        """Категориальные признаки модели."""
        _, meta = self._snapshot()
        return list(meta.get("categorical_features", CATEGORICAL_FEATURES))

    @property
    def model_name(self) -> str:
        """Имя модели: из метаданных (`model_name`) или имя файла пайплайна."""
        _, meta = self._snapshot()
        return self._meta_model_name(meta)

    @property
    def model_version(self) -> str:
        """Версия модели: model_version / mlflow_run_id / created_at из метаданных."""
        _, meta = self._snapshot()
        return self._meta_model_version(meta)

    def _feature_row(self, request: TripRequest) -> dict[str, Any]:
        """Строит JSON-сериализуемый словарь признаков одной поездки."""
        dt = request.tpep_pickup_datetime
        dayofweek = dt.weekday()  # 0=понедельник .. 6=воскресенье, как в src/features/build.py
        return {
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

    def features_dict(self, request: TripRequest) -> dict[str, Any]:
        """Признаки запроса в виде dict для записи в SQLite (9 колонок)."""
        return self._feature_row(request)

    def _to_features(self, request: TripRequest) -> pd.DataFrame:
        """Строит DataFrame с признаками в порядке `FEATURE_COLUMNS`."""
        row = self._feature_row(request)
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    def predict(
        self,
        request: TripRequest,
        request_id: str | None = None,
    ) -> PredictResponse:
        """Вероятность long_trip=1 и класс по решающему порогу вероятности.

        Класс: `proba >= decision_threshold` (0.5 по умолчанию). Поле `threshold`
        в ответе — порог длительности в минутах из метаданных (по нему размечена
        цель `long_trip = trip_duration_min >= threshold`). `request_id` задаёт
        вызывающий код; если не передан — генерируется uuid4.
        """
        pipeline, meta = self._snapshot()
        df = self._to_features(request)
        proba_matrix = pipeline.predict_proba(df)
        # Индекс колонки класса 1 (обычно последний, но не полагаемся на порядок)
        classes = list(getattr(pipeline, "classes_", [0, 1]))
        pos_idx = classes.index(1) if 1 in classes else 1
        probability = float(proba_matrix[0, pos_idx])
        return PredictResponse(
            request_id=request_id or str(uuid.uuid4()),
            long_trip=int(probability >= self._meta_decision_threshold(meta)),
            probability=probability,
            threshold=self._meta_threshold(meta),
            model_name=self._meta_model_name(meta),
            model_version=self._meta_model_version(meta),
        )

    def reload(self) -> None:
        """Перечитывает пайплайн и метаданные с диска и атомарно подменяет состояние."""
        pipeline = joblib.load(self._model_path)
        meta = self._read_meta(self._meta_path)
        with self._lock:
            self._state = (pipeline, meta)
