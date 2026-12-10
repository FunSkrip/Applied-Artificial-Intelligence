"""Тесты FastAPI-сервиса мониторинга на временной SQLite (ЛР7–8).

Один интеграционный тест прогоняет реальный Evidently на окне 350 строк,
проверяет /analyze, /status, /metrics и сохранение отчётов. Второй тест
проверяет пропуск окна меньше MONITOR_MIN_ROWS. Env выставляется до импорта
модуля сервиса; lifespan читает настройки при создании приложения.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.logging_store import PredictionStore
from src.data import schema
from src.monitoring.drift import FEATURES

LOCATIONS = [132, 138, 161, 237, 236]
DROPOFFS = [48, 79, 107, 141, 170]

METRIC_NAMES = [
    "nyc_taxi_drift_share",
    "nyc_taxi_dataset_drift",
    'nyc_taxi_feature_drift{feature="pickup_hour"}',
    'nyc_taxi_feature_drifted{feature="PULocationID"}',
    "nyc_taxi_prediction_drift",
    "nyc_taxi_window_rows",
    "nyc_taxi_labeled_rows",
    "nyc_taxi_quality_available",
    "nyc_taxi_model_roc_auc",
    "nyc_taxi_model_f1",
    "nyc_taxi_model_pr_auc",
    "nyc_taxi_monitor_last_success_timestamp",
    "nyc_taxi_monitor_runs_total",
]


def _taxi_frame(rows: int, seed: int) -> pd.DataFrame:
    """Синтетическое окно: 9 признаков + prediction + оба класса long_trip."""
    rng = np.random.default_rng(seed)
    day = rng.integers(0, 7, rows)
    frame = pd.DataFrame(
        {
            "pickup_hour": rng.integers(0, 24, rows),
            "pickup_dayofweek": day,
            "is_weekend": (day >= 5).astype(int),
            "passenger_count": rng.integers(1, 7, rows),
            "VendorID": rng.choice([1, 2], rows, p=[0.55, 0.45]),
            "RatecodeID": rng.choice([1, 2, 3, 5], rows, p=[0.7, 0.15, 0.1, 0.05]),
            "store_and_fwd_flag": rng.choice(["N", "Y"], rows, p=[0.95, 0.05]),
            "PULocationID": rng.choice(LOCATIONS, rows),
            "DOLocationID": rng.choice(DROPOFFS, rows),
            "prediction": rng.uniform(0, 1, rows),
            "long_trip": (np.arange(rows) % 2).astype("int8"),
        }
    )
    return frame[[*FEATURES, "prediction", schema.TARGET_COLUMN]]


def _feature_dict(row: pd.Series) -> dict[str, object]:
    """9 JSON-сериализуемых признаков одной строки."""
    return {
        "pickup_hour": int(row["pickup_hour"]),
        "pickup_dayofweek": int(row["pickup_dayofweek"]),
        "is_weekend": int(row["is_weekend"]),
        "passenger_count": int(row["passenger_count"]),
        "VendorID": int(row["VendorID"]),
        "RatecodeID": int(row["RatecodeID"]),
        "store_and_fwd_flag": str(row["store_and_fwd_flag"]),
        "PULocationID": int(row["PULocationID"]),
        "DOLocationID": int(row["DOLocationID"]),
    }


def _write_reference(path: Path, rows: int = 400, seed: int = 7) -> pd.DataFrame:
    """Пишет reference parquet со схемой контракта."""
    frame = _taxi_frame(rows, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def _seed_database(db_path: Path, rows: int = 350, seed: int = 8) -> pd.DataFrame:
    """Заполняет SQLite предсказаниями и feedback через PredictionStore."""
    frame = _taxi_frame(rows, seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = PredictionStore(db_path)
    try:
        for index, row in frame.iterrows():
            request_id = f"req-{index:04d}"
            probability = float(row["prediction"])
            assert store.insert_prediction(
                request_id=request_id,
                created_at=(start + timedelta(seconds=int(index))).isoformat(),
                model_version="test-version",
                features=_feature_dict(row),
                probability=probability,
                prediction=int(probability >= 0.5),
                latency_ms=1.5,
            )
            assert store.upsert_feedback(
                request_id=request_id,
                long_trip=int(row["long_trip"]),
                trip_duration_min=12.0,
            )
    finally:
        store.close()
    return frame


def _configure_env(
    monkeypatch,
    tmp_path: Path,
    *,
    reference_path: Path,
    db_path: Path,
    min_rows: int = 300,
) -> Path:
    """Выставляет env сервиса и возвращает каталог отчётов."""
    reports_dir = tmp_path / "drift_reports"
    monkeypatch.setenv("PREDICTION_DB_PATH", str(db_path))
    monkeypatch.setenv("REFERENCE_PATH", str(reference_path))
    monkeypatch.setenv("REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("MONITOR_DISABLE_LOOP", "1")
    monkeypatch.setenv("MONITOR_INTERVAL_SECONDS", "15")
    monkeypatch.setenv("MONITOR_WINDOW_ROWS", "1000")
    monkeypatch.setenv("MONITOR_MIN_ROWS", str(min_rows))
    monkeypatch.setenv("DRIFT_SHARE_THRESHOLD", "0.3")
    monkeypatch.setenv("QUALITY_MIN_ROWS", "200")
    return reports_dir


def test_monitor_analyze_real_evidently(monkeypatch, tmp_path) -> None:
    """Реальный Evidently на 350 строках: /analyze, /status, /metrics, отчёты."""
    db_path = tmp_path / "inference.db"
    reference_path = tmp_path / "reference.parquet"
    _write_reference(reference_path)
    _seed_database(db_path, rows=350)
    reports_dir = _configure_env(
        monkeypatch,
        tmp_path,
        reference_path=reference_path,
        db_path=db_path,
    )

    from src.monitoring import service as monitor_service

    with TestClient(monitor_service.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["reference_present"] is True

        response = client.post("/analyze")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "success", body
        assert body["trigger"] == "manual"
        assert body["window_rows"] == 350
        assert body["labeled_rows"] == 350
        assert body["quality_available"] == 1
        assert 0.0 <= body["drift_share"] <= 1.0
        assert set(body["feature_scores"]) == set(FEATURES)
        assert set(body["feature_drifted"]) == set(FEATURES)
        assert isinstance(body["prediction_drift"], float)

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        for name in METRIC_NAMES:
            assert name in metrics.text, f"нет метрики {name}"

        status = client.get("/status")
        assert status.status_code == 200
        assert status.json()["timestamp"] == body["timestamp"]
        assert status.json()["status"] == "success"

    assert (reports_dir / "latest.html").exists()
    assert (reports_dir / "latest.json").exists()
    payload = json.loads((reports_dir / "latest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "success"
    assert payload["window_rows"] == 350
    assert payload["quality_available"] == 1
    assert payload["artifacts"]["html"].endswith("latest.html")
    assert list(reports_dir.glob("*.html"))
    assert list(reports_dir.glob("*.json"))


def test_monitor_analyze_skipped_when_window_too_small(monkeypatch, tmp_path) -> None:
    """Окно меньше MONITOR_MIN_ROWS → status=skipped и window_rows обновлён."""
    db_path = tmp_path / "inference.db"
    reference_path = tmp_path / "reference.parquet"
    _write_reference(reference_path, rows=200, seed=21)
    _seed_database(db_path, rows=50, seed=22)
    reports_dir = _configure_env(
        monkeypatch,
        tmp_path,
        reference_path=reference_path,
        db_path=db_path,
        min_rows=300,
    )

    from src.monitoring import service as monitor_service

    with TestClient(monitor_service.app) as client:
        response = client.post("/analyze")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "skipped"
        assert body["window_rows"] == 50
        assert body["min_rows"] == 300
        assert body["drift_share"] == 0.0
        assert body["quality_available"] == 0

        metrics = client.get("/metrics")
        assert "nyc_taxi_window_rows 50" in metrics.text
        assert "nyc_taxi_monitor_runs_total" in metrics.text

    assert (reports_dir / "latest.json").exists()
