"""Тесты SQLite-хранилища предсказаний и feedback (ЛР7–8).

База создаётся во временном каталоге через env `PREDICTION_DB_PATH`.
Проверяются схема, JSON-сериализация признаков, порядок окна, идемпотентный
upsert feedback, 404-сценарий (False для неизвестного request_id) и счётчики.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from app.logging_store import PredictionStore

FEATURES: dict[str, object] = {
    "pickup_hour": 22,
    "pickup_dayofweek": 4,
    "is_weekend": 0,
    "passenger_count": 1,
    "VendorID": 2,
    "RatecodeID": 1,
    "store_and_fwd_flag": "N",
    "PULocationID": 230,
    "DOLocationID": 132,
}


@pytest.fixture()
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Хранилище в tmp_path; путь задаётся через PREDICTION_DB_PATH."""
    db_path = tmp_path / "monitoring" / "inference.db"
    monkeypatch.setenv("PREDICTION_DB_PATH", str(db_path))
    instance = PredictionStore()
    yield instance
    instance.close()


def _insert(
    store: PredictionStore,
    request_id: str,
    created_at: str = "2026-01-01T00:00:00+00:00",
    *,
    features: dict[str, object] | None = None,
    probability: float = 0.75,
    prediction: int = 1,
    latency_ms: float | None = 12.5,
) -> bool:
    """Пишет одно предсказание с признаками по умолчанию."""
    return store.insert_prediction(
        request_id=request_id,
        created_at=created_at,
        model_version="test-0",
        features=FEATURES if features is None else features,
        probability=probability,
        prediction=prediction,
        latency_ms=latency_ms,
    )


def test_schema_created_from_env(store: PredictionStore) -> None:
    """База создаётся по env-пути вместе с родительским каталогом и таблицами."""
    db_path = Path(os.environ["PREDICTION_DB_PATH"])
    assert db_path.exists()
    assert db_path.parent.is_dir()
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        index_names = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
    assert {"predictions", "feedback"} <= tables
    assert "idx_predictions_created" in index_names


def test_insert_and_fetch_window(store: PredictionStore) -> None:
    """fetch_window отдаёт записи от новых к старым и распаковывает features_json."""
    assert _insert(store, "req-1", "2026-01-01T00:00:00+00:00") is True
    assert (
        _insert(
            store,
            "req-2",
            "2026-01-01T00:00:01+00:00",
            probability=0.9,
            prediction=0,
        )
        is True
    )

    window = store.fetch_window(10)
    assert [row["request_id"] for row in window] == ["req-2", "req-1"]
    assert set(window[0]) == {
        "request_id",
        "created_at",
        "model_version",
        "features",
        "probability",
        "prediction",
        "latency_ms",
        "long_trip",
        "trip_duration_min",
    }
    assert window[0]["features"] == FEATURES
    assert window[0]["model_version"] == "test-0"
    assert window[0]["probability"] == pytest.approx(0.9)
    assert window[0]["prediction"] == 0
    assert window[0]["latency_ms"] == pytest.approx(12.5)
    assert window[0]["long_trip"] is None
    assert window[0]["trip_duration_min"] is None

    assert [row["request_id"] for row in store.fetch_window(1)] == ["req-2"]
    assert store.fetch_window(0) == []
    assert store.count_predictions() == 2
    assert store.count_labeled() == 0


def test_features_json_roundtrip(store: PredictionStore) -> None:
    """Признаки с строковым флагом корректно проходят JSON-сериализацию."""
    features = {**FEATURES, "store_and_fwd_flag": "Y"}
    assert _insert(store, "req-json", features=features) is True
    row = store.fetch_window(1)[0]
    assert row["features"] == features
    assert row["features"]["store_and_fwd_flag"] == "Y"


def test_feedback_upsert_is_idempotent(store: PredictionStore) -> None:
    """Повторный feedback обновляет ту же строку, а не создаёт новую."""
    assert _insert(store, "req-1") is True
    assert store.upsert_feedback("req-1", 0) is True
    row = store.fetch_window(10)[0]
    assert row["long_trip"] == 0
    assert row["trip_duration_min"] is None
    assert store.count_labeled() == 1

    assert store.upsert_feedback("req-1", 1, trip_duration_min=12.3) is True
    window = store.fetch_window(10)
    assert len(window) == 1
    assert window[0]["long_trip"] == 1
    assert window[0]["trip_duration_min"] == pytest.approx(12.3)
    assert store.count_labeled() == 1


def test_feedback_unknown_request_returns_false(store: PredictionStore) -> None:
    """Feedback для неизвестного request_id не пишется (API отдаёт 404)."""
    assert store.upsert_feedback("missing", 1) is False
    assert store.count_predictions() == 0
    assert store.count_labeled() == 0


def test_insert_errors_are_logged_not_raised(store: PredictionStore) -> None:
    """Дубликат request_id и несериализуемые признаки не бросают исключение."""
    assert _insert(store, "req-1") is True
    assert _insert(store, "req-1") is False
    assert _insert(store, "req-2", features={"bad": {1, 2, 3}}) is False
    assert store.count_predictions() == 1
