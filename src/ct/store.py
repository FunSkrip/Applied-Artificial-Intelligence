"""Read-only чтение SQLite с labeled-окном для continuous training (ЛР7-8).

Запрос повторяет контракт: последние ``limit`` записей из ``predictions``,
у которых есть feedback. Соединение открывается в режиме ``mode=ro``, поэтому
CT физически не может изменить БД API.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import schema

DEFAULT_DB_PATH = "data/monitoring/inference.db"
METADATA_COLUMNS = [
    "trip_duration_min",
    "request_id",
    "created_at",
    "model_version",
    "probability",
    "prediction",
]
LABELED_COLUMNS = [*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN, *METADATA_COLUMNS]

_LABELED_SQL = """
SELECT p.request_id,
       p.created_at,
       p.model_version,
       p.features_json,
       p.probability,
       p.prediction,
       f.long_trip,
       f.trip_duration_min
FROM predictions AS p
JOIN feedback AS f ON f.request_id = p.request_id
ORDER BY p.created_at DESC
LIMIT ?
"""

_COUNT_SQL = """
SELECT COUNT(*)
FROM predictions AS p
JOIN feedback AS f ON f.request_id = p.request_id
"""


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Возвращает путь к БД: аргумент или env ``PREDICTION_DB_PATH``."""
    raw = db_path if db_path is not None else os.environ.get("PREDICTION_DB_PATH", DEFAULT_DB_PATH)
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Открывает SQLite только для чтения (URI ``mode=ro``)."""
    path = get_db_path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"База предсказаний не найдена: {path}")
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    connection.row_factory = sqlite3.Row
    return connection


def _empty_window() -> pd.DataFrame:
    """Пустой DataFrame с колонками labeled-окна."""
    return pd.DataFrame(columns=LABELED_COLUMNS)


def _parse_features(raw: Any) -> dict[str, Any]:
    """Разбирает ``features_json``; повреждённый JSON даёт пустой словарь."""
    if not raw:
        return {}
    try:
        features = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return features if isinstance(features, dict) else {}


def fetch_labeled_window(
    limit: int = 5000,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Читает последние ``limit`` записей с feedback (сначала новые).

    Возвращает DataFrame с 9 признаками, ``long_trip`` и метаданными
    (``trip_duration_min``, ``request_id``, ``created_at``, ``model_version``,
    ``probability``, ``prediction``). Порядок строк — ``created_at DESC``, как в
    контракте; для временного сплита сервис сам разворачивает окно.
    """
    if int(limit) <= 0:
        return _empty_window()

    with closing(_connect(db_path)) as connection:
        rows = connection.execute(_LABELED_SQL, (int(limit),)).fetchall()

    records: list[dict[str, Any]] = []
    for row in rows:
        features = _parse_features(row["features_json"])
        record: dict[str, Any] = {column: features.get(column) for column in schema.FEATURE_COLUMNS}
        record[schema.TARGET_COLUMN] = row["long_trip"]
        record["trip_duration_min"] = row["trip_duration_min"]
        record["request_id"] = row["request_id"]
        record["created_at"] = row["created_at"]
        record["model_version"] = row["model_version"]
        record["probability"] = row["probability"]
        record["prediction"] = row["prediction"]
        records.append(record)

    if not records:
        return _empty_window()

    window = pd.DataFrame(records, columns=LABELED_COLUMNS)
    window[schema.TARGET_COLUMN] = pd.to_numeric(
        window[schema.TARGET_COLUMN], errors="coerce"
    ).astype("Int64")
    for column in (
        "trip_duration_min",
        "probability",
        "prediction",
        "VendorID",
        "RatecodeID",
        "PULocationID",
        "DOLocationID",
    ):
        window[column] = pd.to_numeric(window[column], errors="coerce")
    window["store_and_fwd_flag"] = window["store_and_fwd_flag"].astype("object")
    return window


def count_labeled(db_path: str | Path | None = None) -> int:
    """Количество записей predictions, у которых есть feedback."""
    with closing(_connect(db_path)) as connection:
        row = connection.execute(_COUNT_SQL).fetchone()
    return int(row[0]) if row is not None else 0


def count(db_path: str | Path | None = None) -> int:
    """Псевдоним :func:`count_labeled` для краткости."""
    return count_labeled(db_path)
