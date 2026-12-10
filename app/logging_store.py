"""SQLite-хранилище предсказаний и обратной связи (ЛР7–8).

Один процесс API пишет в базу под общим lock; чтение окна для монитора
выполняется через LEFT JOIN feedback. Путь к базе берётся из env
`PREDICTION_DB_PATH` (по умолчанию `data/monitoring/inference.db`).

Соединение открывается с `check_same_thread=False` и `busy_timeout=5000`,
журнал — WAL. Ошибка записи предсказания логируется и не пробрасывается
наружу, чтобы сбой хранилища не ломал ответ `/predict`.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "data/monitoring/inference.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id     TEXT PRIMARY KEY,
    created_at     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    features_json  TEXT NOT NULL,
    probability    REAL NOT NULL,
    prediction     INTEGER NOT NULL,
    latency_ms     REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON predictions(created_at);

CREATE TABLE IF NOT EXISTS feedback (
    request_id        TEXT PRIMARY KEY,
    long_trip         INTEGER NOT NULL CHECK (long_trip IN (0, 1)),
    trip_duration_min REAL,
    created_at        TEXT NOT NULL,
    FOREIGN KEY (request_id) REFERENCES predictions(request_id)
);
"""


def _utc_now_iso() -> str:
    """Текущее время в UTC в формате ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def _json_default(value: Any) -> Any:
    """Сериализует numpy-скаляры (у них есть `.item()`) для JSON."""
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Объект типа {type(value).__name__} не сериализуется в JSON")


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Определяет путь к базе: аргумент, env `PREDICTION_DB_PATH` или default."""
    if db_path is not None:
        raw = str(db_path).strip()
        return Path(raw or DEFAULT_DB_PATH)
    env_path = os.environ.get("PREDICTION_DB_PATH", "").strip()
    return Path(env_path or DEFAULT_DB_PATH)


class PredictionStore:
    """Потокобезопасное SQLite-хранилище предсказаний и feedback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        """Открывает соединение, включает WAL и создаёт схему при необходимости."""
        self._path = _resolve_db_path(db_path)
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._path),
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA busy_timeout=5000")
                self._conn.execute("PRAGMA synchronous=NORMAL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._conn.executescript(_SCHEMA)
                self._conn.commit()
            except Exception:
                self._conn.close()
                raise

    @property
    def db_path(self) -> Path:
        """Путь к файлу базы данных."""
        return self._path

    def close(self) -> None:
        """Закрывает соединение с базой (повторный вызов безопасен)."""
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                logger.exception("Ошибка при закрытии SQLite-хранилища %s", self._path)

    def insert_prediction(
        self,
        request_id: str,
        created_at: str,
        model_version: str,
        features: dict[str, Any],
        probability: float,
        prediction: int,
        latency_ms: float | None,
    ) -> bool:
        """Пишет предсказание; при любой ошибке логирует её и возвращает False."""
        try:
            features_json = json.dumps(features, ensure_ascii=False, default=_json_default)
            with self._lock, self._conn:
                self._conn.execute(
                    """
                        INSERT INTO predictions (
                            request_id, created_at, model_version, features_json,
                            probability, prediction, latency_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                    (
                        request_id,
                        created_at,
                        model_version,
                        features_json,
                        float(probability),
                        int(prediction),
                        float(latency_ms) if latency_ms is not None else None,
                    ),
                )
            return True
        except Exception:
            logger.exception("Не удалось записать предсказание %s в SQLite", request_id)
            return False

    def upsert_feedback(
        self,
        request_id: str,
        long_trip: int,
        trip_duration_min: float | None = None,
    ) -> bool:
        """Идемпотентно сохраняет feedback; False, если request_id нет в predictions."""
        long_trip = int(long_trip)
        if long_trip not in (0, 1):
            raise ValueError("long_trip должен быть 0 или 1")
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM predictions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if exists is None:
                return False
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO feedback (request_id, long_trip, trip_duration_min, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(request_id) DO UPDATE SET
                        long_trip = excluded.long_trip,
                        trip_duration_min = excluded.trip_duration_min,
                        created_at = excluded.created_at
                    """,
                    (request_id, long_trip, trip_duration_min, _utc_now_iso()),
                )
        return True

    def fetch_window(self, limit: int) -> list[dict[str, Any]]:
        """Последние `limit` предсказаний с метками feedback (или None)."""
        limit = max(0, int(limit))
        if limit == 0:
            return []
        query = """
            SELECT
                p.request_id, p.created_at, p.model_version, p.features_json,
                p.probability, p.prediction, p.latency_ms,
                f.long_trip, f.trip_duration_min
            FROM predictions p
            LEFT JOIN feedback f USING (request_id)
            ORDER BY p.created_at DESC, p.rowid DESC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(query, (limit,)).fetchall()

        window: list[dict[str, Any]] = []
        for row in rows:
            try:
                features = json.loads(row["features_json"])
            except (TypeError, json.JSONDecodeError):
                logger.warning(
                    "Повреждён features_json у request_id=%s — используется пустой объект",
                    row["request_id"],
                )
                features = {}
            window.append(
                {
                    "request_id": row["request_id"],
                    "created_at": row["created_at"],
                    "model_version": row["model_version"],
                    "features": features,
                    "probability": row["probability"],
                    "prediction": row["prediction"],
                    "latency_ms": row["latency_ms"],
                    "long_trip": row["long_trip"],
                    "trip_duration_min": row["trip_duration_min"],
                }
            )
        return window

    def count_predictions(self) -> int:
        """Общее число записанных предсказаний."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
        return int(row["cnt"])

    def count_labeled(self) -> int:
        """Число предсказаний, для которых есть feedback."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM feedback f
                JOIN predictions p USING (request_id)
                """
            ).fetchone()
        return int(row["cnt"])


_default_store: PredictionStore | None = None
_default_store_lock = threading.Lock()


def get_default_store() -> PredictionStore:
    """Хранилище по env `PREDICTION_DB_PATH` (пересоздаётся при смене пути)."""
    global _default_store
    path = _resolve_db_path()
    with _default_store_lock:
        if _default_store is None or _default_store.db_path != path:
            if _default_store is not None:
                _default_store.close()
            _default_store = PredictionStore(path)
        return _default_store


def insert_prediction(
    request_id: str,
    created_at: str,
    model_version: str,
    features: dict[str, Any],
    probability: float,
    prediction: int,
    latency_ms: float | None,
) -> bool:
    """Модульная обёртка над `PredictionStore.insert_prediction`."""
    return get_default_store().insert_prediction(
        request_id,
        created_at,
        model_version,
        features,
        probability,
        prediction,
        latency_ms,
    )


def upsert_feedback(
    request_id: str,
    long_trip: int,
    trip_duration_min: float | None = None,
) -> bool:
    """Модульная обёртка над `PredictionStore.upsert_feedback`."""
    return get_default_store().upsert_feedback(request_id, long_trip, trip_duration_min)


def fetch_window(limit: int) -> list[dict[str, Any]]:
    """Модульная обёртка над `PredictionStore.fetch_window`."""
    return get_default_store().fetch_window(limit)


def count_predictions() -> int:
    """Модульная обёртка над `PredictionStore.count_predictions`."""
    return get_default_store().count_predictions()


def count_labeled() -> int:
    """Модульная обёртка над `PredictionStore.count_labeled`."""
    return get_default_store().count_labeled()
