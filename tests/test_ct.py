"""Тесты CT: решающие функции, SQLite-store и цикл обучения/промоушена."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ct import service as service_module
from src.ct.decide import (
    cooldown_ok,
    promotion_decision,
    should_trigger,
    validate_features,
)
from src.ct.service import CTService, CTSettings
from src.ct.store import LABELED_COLUMNS, count_labeled, fetch_labeled_window
from src.data import schema
from src.training.train import save_model, train_pipeline

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    request_id     TEXT PRIMARY KEY,
    created_at     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    features_json  TEXT NOT NULL,
    probability    REAL NOT NULL,
    prediction     INTEGER NOT NULL,
    latency_ms     REAL
);
CREATE TABLE IF NOT EXISTS feedback (
    request_id        TEXT PRIMARY KEY,
    long_trip         INTEGER NOT NULL CHECK (long_trip IN (0, 1)),
    trip_duration_min REAL,
    created_at        TEXT NOT NULL,
    FOREIGN KEY (request_id) REFERENCES predictions(request_id)
);
"""


def _feature_record(index: int) -> dict[str, object]:
    """Валидный набор 9 признаков (все значения в диапазонах контракта)."""
    return {
        "pickup_hour": index % 24,
        "pickup_dayofweek": index % 7,
        "is_weekend": int(index % 7 >= 5),
        "passenger_count": 1 + index % 6,
        "VendorID": 1 + index % 2,
        "RatecodeID": 1 + index % 6,
        "store_and_fwd_flag": "Y" if index % 2 else "N",
        "PULocationID": 1 + index % 263,
        "DOLocationID": 1 + (index * 7) % 263,
    }


def _features_frame(rows: int = 5) -> pd.DataFrame:
    """DataFrame только с 9 признаками для validate_features."""
    return pd.DataFrame([_feature_record(i) for i in range(rows)])


def _labeled_frame(n_rows: int = 120, seed: int = 11) -> pd.DataFrame:
    """Синтетические признаки + long_trip с обоими классами."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame([_feature_record(i) for i in range(n_rows)])
    hours = rng.integers(0, 24, n_rows)
    night = (hours <= 5) | (hours >= 20)
    target = (night ^ (rng.random(n_rows) < 0.15)).astype("int8")
    target[0], target[1] = 1, 0
    frame[schema.TARGET_COLUMN] = target
    return frame[[*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]]


def _make_labeled_db(path: Path, frame: pd.DataFrame) -> Path:
    """Создаёт SQLite по схеме контракта и заполняет predictions/feedback."""
    connection = sqlite3.connect(path)
    try:
        connection.executescript(SCHEMA_SQL)
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for index, row in frame.reset_index(drop=True).iterrows():
            request_id = f"r{index:05d}"
            created_at = (base + timedelta(seconds=int(index))).isoformat()
            features = {
                column: (str(row[column]) if column == "store_and_fwd_flag" else int(row[column]))
                for column in schema.FEATURE_COLUMNS
            }
            connection.execute(
                "INSERT INTO predictions "
                "(request_id, created_at, model_version, features_json, probability, "
                " prediction, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    request_id,
                    created_at,
                    "test-model",
                    json.dumps(features),
                    0.5,
                    int(row[schema.TARGET_COLUMN]),
                    1.0,
                ),
            )
            connection.execute(
                "INSERT INTO feedback "
                "(request_id, long_trip, trip_duration_min, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    request_id,
                    int(row[schema.TARGET_COLUMN]),
                    15.0 + index,
                    created_at,
                ),
            )
        connection.commit()
    finally:
        connection.close()
    return path


def _alert(name: str = "DatasetDriftDetected", status: str = "firing") -> dict:
    """Alertmanager-алерт минимальной формы."""
    return {"status": status, "labels": {"alertname": name}}


# ---------------------------------------------------------------------------
# should_trigger
# ---------------------------------------------------------------------------
def test_should_trigger_firing_known_alert() -> None:
    """Firing-алерт из набора контракта запускает CT."""
    triggered, names = should_trigger([_alert()])
    assert triggered is True
    assert names == ["DatasetDriftDetected"]


@pytest.mark.parametrize(
    "alerts",
    [
        [],
        None,
        [_alert(status="resolved")],
        [_alert(name="MonitorStale")],
        [{"labels": {"alertname": "DatasetDriftDetected"}}],
        [{"status": "firing", "labels": {}}],
    ],
)
def test_should_trigger_ignores_resolved_unknown_and_malformed(alerts) -> None:
    """Resolved, чужие и некорректные алерты не запускают CT."""
    assert should_trigger(alerts) == (False, [])


def test_should_trigger_deduplicates_and_keeps_order() -> None:
    """Имена алертов уникальны и сохраняют порядок появления."""
    alerts = [
        _alert("HighDriftShare"),
        _alert("DatasetDriftDetected"),
        _alert("HighDriftShare"),
    ]
    triggered, names = should_trigger(alerts)
    assert triggered is True
    assert names == ["HighDriftShare", "DatasetDriftDetected"]


def test_should_trigger_mixed_firing_and_resolved() -> None:
    """Resolved-алерт не мешает firing-алерту из набора запустить CT."""
    triggered, names = should_trigger(
        [_alert(status="resolved"), _alert("ModelQualityDrop", status="firing")]
    )
    assert triggered is True
    assert names == ["ModelQualityDrop"]


# ---------------------------------------------------------------------------
# validate_features
# ---------------------------------------------------------------------------
def test_validate_features_accepts_valid_frame() -> None:
    """Валидные признаки не дают нарушений."""
    assert validate_features(_features_frame()) == []


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("passenger_count", 0),
        ("passenger_count", 7),
        ("VendorID", 3),
        ("RatecodeID", 0),
        ("PULocationID", 0),
        ("DOLocationID", 264),
        ("store_and_fwd_flag", "X"),
        ("pickup_hour", 24),
        ("pickup_dayofweek", 7),
        ("is_weekend", 2),
    ],
)
def test_validate_features_rejects_out_of_range(column: str, value: object) -> None:
    """Каждый диапазон контракта действительно проверяется."""
    frame = _features_frame()
    frame.loc[0, column] = value
    violations = validate_features(frame)
    assert violations
    assert any(column in violation for violation in violations)


def test_validate_features_rejects_nulls_and_missing_columns() -> None:
    """Null в признаке и отсутствующая колонка диагностируются раздельно."""
    frame = _features_frame()
    frame.loc[0, "passenger_count"] = np.nan
    violations = validate_features(frame)
    assert any("passenger_count" in item and "null" in item for item in violations)

    without_vendor = frame.drop(columns=["VendorID"])
    missing = validate_features(without_vendor)
    assert any("VendorID" in item and "отсутствует" in item for item in missing)


def test_validate_features_reports_multiple_violations() -> None:
    """Несколько нарушений возвращаются списком, а не первым исключением."""
    frame = _features_frame()
    frame.loc[0, "passenger_count"] = 0
    frame.loc[1, "pickup_hour"] = 25
    frame.loc[2, "store_and_fwd_flag"] = "?"
    violations = validate_features(frame)
    assert len(violations) >= 3
    joined = " ".join(violations)
    assert "passenger_count" in joined
    assert "pickup_hour" in joined
    assert "store_and_fwd_flag" in joined


# ---------------------------------------------------------------------------
# promotion_decision и cooldown_ok
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("prod", "candidate", "expected", "reason_part"),
    [
        (
            {"roc_auc": 0.90, "f1": 0.70},
            {"roc_auc": 0.91, "f1": 0.72},
            True,
            "gate",
        ),
        (
            {"roc_auc": 0.90, "f1": 0.70},
            {"roc_auc": 0.89, "f1": 0.68},
            True,
            "gate",
        ),
        (
            {"roc_auc": 0.90, "f1": 0.70},
            {"roc_auc": 0.88, "f1": 0.69},
            False,
            "roc_auc",
        ),
        (
            {"roc_auc": 0.90, "f1": 0.70},
            {"roc_auc": 0.89, "f1": 0.67},
            False,
            "f1",
        ),
        (
            {"roc_auc": 0.70, "f1": 0.60},
            {"roc_auc": 0.79, "f1": 0.60},
            False,
            "0.80",
        ),
        (
            {"roc_auc": 0.90, "f1": 0.70},
            {"roc_auc": math.nan, "f1": 0.70},
            False,
            "candidate roc_auc",
        ),
        (
            {"roc_auc": None, "f1": 0.70},
            {"roc_auc": 0.90, "f1": 0.70},
            False,
            "production roc_auc",
        ),
        (
            {"roc_auc": 0.90, "f1": 0.70},
            {"roc_auc": 0.90},
            False,
            "candidate f1",
        ),
    ],
)
def test_promotion_decision_gate(
    prod: dict,
    candidate: dict,
    expected: bool,
    reason_part: str,
) -> None:
    """Gate принимает/отклоняет строго по каждому условию контракта."""
    promote, reason = promotion_decision(prod, candidate)
    assert promote is expected
    assert reason_part.lower() in reason.lower()


def test_promotion_decision_handles_missing_metrics() -> None:
    """None/пустые словари не приводят к исключению."""
    promote, reason = promotion_decision(None, None)
    assert promote is False
    assert "roc_auc" in reason


@pytest.mark.parametrize(
    ("last_run", "now", "cooldown", "expected"),
    [
        (None, 1000.0, 600, True),
        (400.0, 1000.0, 600, True),
        (500.0, 1000.0, 600, False),
        (0.0, 1000.0, 600, True),
        (1100.0, 1000.0, 600, False),
        ("2026-01-01T00:00:00+00:00", "2026-01-01T00:10:00+00:00", 600, True),
        ("not-a-timestamp", 1000.0, 600, True),
    ],
)
def test_cooldown_ok(last_run, now, cooldown: float, expected: bool) -> None:
    """Cooldown принимает epoch/ISO/None и учитывает точную границу."""
    assert cooldown_ok(last_run, now, cooldown) is expected


def test_cooldown_ok_with_datetime() -> None:
    """datetime-объекты тоже поддерживаются."""
    now = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
    last = now - timedelta(minutes=5)
    assert cooldown_ok(last, now, 300) is True
    assert cooldown_ok(last, now, 600) is False
    assert cooldown_ok(last - timedelta(minutes=5), now, 600) is True


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------
def test_store_reads_labeled_window(tmp_path: Path) -> None:
    """Store читает только строки с feedback, новые первыми, и парсит JSON."""
    db_path = _make_labeled_db(tmp_path / "inference.db", _labeled_frame(5, seed=3))

    window = fetch_labeled_window(10, db_path=db_path)
    assert list(window.columns) == LABELED_COLUMNS
    assert len(window) == 5
    # В _make_labeled_db feedback есть у всех 5 строк; порядок — created_at DESC.
    assert window["request_id"].tolist() == [f"r{i:05d}" for i in range(4, -1, -1)]
    assert window.loc[0, "pickup_hour"] == _feature_record(4)["pickup_hour"]
    assert window.loc[0, "store_and_fwd_flag"] == _feature_record(4)["store_and_fwd_flag"]
    assert count_labeled(db_path) == 5
    assert len(fetch_labeled_window(2, db_path=db_path)) == 2
    assert fetch_labeled_window(0, db_path=db_path).empty


def test_store_ignores_predictions_without_feedback(tmp_path: Path) -> None:
    """JOIN feedback исключает предсказания без разметки."""
    db_path = _make_labeled_db(tmp_path / "inference.db", _labeled_frame(4, seed=5))
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("DELETE FROM feedback WHERE request_id = ?", ("r00002",))
        connection.commit()
    finally:
        connection.close()

    window = fetch_labeled_window(10, db_path=db_path)
    assert len(window) == 3
    assert "r00002" not in set(window["request_id"])
    assert count_labeled(db_path) == 3


def test_store_missing_db_raises(tmp_path: Path) -> None:
    """Отсутствующая БД — явная ошибка, а не тихий пустой DataFrame."""
    with pytest.raises(FileNotFoundError):
        fetch_labeled_window(10, db_path=tmp_path / "missing.db")


# ---------------------------------------------------------------------------
# run_cycle: promotion, reject, registry, reload
# ---------------------------------------------------------------------------
def test_run_cycle_promotes_then_rejects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Цикл промоутит кандидата, пишет артефакты, затем отклоняет слабого."""
    models_dir = tmp_path / "models"
    db_path = _make_labeled_db(tmp_path / "inference.db", _labeled_frame(60, seed=21))

    production_model = train_pipeline(_labeled_frame(150, seed=31), random_state=1)
    candidate_model = train_pipeline(_labeled_frame(150, seed=32), random_state=2)
    production_model_path = models_dir / "production.joblib"
    production_meta_path = models_dir / "production_meta.json"
    save_model(
        production_model,
        {
            "model_name": "test_production",
            "model_version": "prod-v1",
            "threshold": 25.2,
            "decision_threshold": 0.5,
        },
        production_model_path,
        production_meta_path,
    )

    settings = CTSettings(
        db_path=db_path,
        model_path=production_model_path,
        meta_path=production_meta_path,
        api_url="http://api.test",
        admin_token="secret-token",
        window_rows=60,
        min_rows=20,
        cooldown_seconds=600,
        max_rows=1000,
        runs_path=tmp_path / "reports" / "ct" / "runs.jsonl",
    )
    service = CTService(settings)

    candidate_metrics = {
        "roc_auc": 0.92,
        "pr_auc": 0.70,
        "f1": 0.70,
        "precision": 0.68,
        "recall": 0.72,
        "accuracy": 0.88,
    }
    production_metrics = {
        "roc_auc": 0.90,
        "pr_auc": 0.68,
        "f1": 0.69,
        "precision": 0.67,
        "recall": 0.71,
        "accuracy": 0.87,
    }

    monkeypatch.setattr(service_module, "train_pipeline", lambda *args, **kwargs: candidate_model)

    def fake_evaluate(model, df, threshold=0.5):
        return dict(candidate_metrics if model is candidate_model else production_metrics)

    monkeypatch.setattr(service_module, "evaluate", fake_evaluate)

    reload_calls: list[dict] = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"status": "ok", "model_version": "new"}

    def fake_post(url, headers=None, timeout=None, **kwargs):
        reload_calls.append({"url": url, "headers": headers, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(service_module.requests, "post", fake_post)

    first = service.run_cycle(trigger="test", force=True)
    assert first["status"] == "promoted", first
    assert first["reason"] == "promotion gate пройден"
    assert first["versions"]["production"] == "prod-v1"
    candidate_version = first["versions"]["candidate"]
    assert candidate_version.startswith("ct-")

    promoted_meta = json.loads(production_meta_path.read_text(encoding="utf-8"))
    assert promoted_meta["model_version"] == candidate_version
    assert promoted_meta["previous_model_version"] == "prod-v1"
    assert promoted_meta["metrics"]["roc_auc"] == pytest.approx(0.92)
    assert (models_dir / "candidates" / f"candidate_{candidate_version}.joblib").exists()
    assert len(list((models_dir / "archive").glob("production_*.joblib"))) == 1

    registry = json.loads((models_dir / "registry.json").read_text(encoding="utf-8"))
    assert registry["model_version"] == candidate_version
    assert registry["current"]["model_version"] == candidate_version
    assert len(registry["history"]) == 1

    assert len(reload_calls) == 1
    assert reload_calls[0]["url"] == "http://api.test/admin/reload"
    assert reload_calls[0]["headers"] == {"X-Admin-Token": "secret-token"}
    assert reload_calls[0]["timeout"] == 10.0

    runs_path = settings.runs_path
    lines = runs_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    run_record = json.loads(lines[0])
    assert run_record["status"] == "promoted"
    assert run_record["metrics"]["candidate"]["roc_auc"] == pytest.approx(0.92)
    assert service.last_run["status"] == "promoted"

    # Второй прогон: кандидат хуже production и ниже жёсткого порога 0.80.
    model_bytes_before = production_model_path.read_bytes()
    monkeypatch.setattr(
        service_module,
        "evaluate",
        lambda model, df, threshold=0.5: (
            {"roc_auc": 0.70, "f1": 0.40} if model is candidate_model else production_metrics
        ),
    )

    second = service.run_cycle(trigger="manual", force=True)
    assert second["status"] == "rejected", second
    assert second["versions"]["production"] == candidate_version
    assert "roc_auc" in second["reason"]
    assert production_model_path.read_bytes() == model_bytes_before
    assert len(list((models_dir / "archive").glob("production_*.joblib"))) == 1
    assert len(runs_path.read_text(encoding="utf-8").splitlines()) == 2


# ---------------------------------------------------------------------------
# FastAPI: webhook/status/health/metrics/trigger
# ---------------------------------------------------------------------------
def test_service_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Webhook отвечает 202/200, /status, /health и /metrics работают."""
    db_path = _make_labeled_db(tmp_path / "inference.db", _labeled_frame(3, seed=41))
    model_path = tmp_path / "models" / "production.joblib"
    meta_path = tmp_path / "models" / "production_meta.json"

    monkeypatch.setenv("PREDICTION_DB_PATH", str(db_path))
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("META_PATH", str(meta_path))
    monkeypatch.setenv("CT_RUNS_PATH", str(tmp_path / "reports" / "ct" / "runs.jsonl"))
    monkeypatch.setenv("CT_MIN_ROWS", "10")

    async_calls: list[str] = []

    def fake_trigger_async(self, trigger="webhook"):
        async_calls.append(trigger)

    monkeypatch.setattr(service_module.CTService, "trigger_async", fake_trigger_async)

    with TestClient(service_module.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        accepted = client.post(
            "/webhook",
            json={
                "status": "firing",
                "alerts": [_alert("DatasetDriftDetected", status="firing")],
            },
        )
        assert accepted.status_code == 202
        assert accepted.json()["status"] == "accepted"
        assert async_calls == ["DatasetDriftDetected"]

        ignored = client.post(
            "/webhook",
            json={
                "status": "resolved",
                "alerts": [_alert("DatasetDriftDetected", status="resolved")],
            },
        )
        assert ignored.status_code == 200
        assert ignored.json()["status"] == "ignored"
        assert async_calls == ["DatasetDriftDetected"]

        foreign = client.post(
            "/webhook",
            json={"status": "firing", "alerts": [_alert("MonitorStale")]},
        )
        assert foreign.status_code == 200
        assert async_calls == ["DatasetDriftDetected"]

        assert client.get("/status").json()["status"] == "idle"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        for name in (
            "nyc_taxi_ct_runs_total",
            "nyc_taxi_ct_last_run_timestamp",
            "nyc_taxi_ct_last_success_timestamp",
            "nyc_taxi_ct_candidate_roc_auc",
            "nyc_taxi_ct_production_roc_auc",
        ):
            assert name in metrics.text

        # В БД только 3 labeled rows при CT_MIN_ROWS=10 → skipped, без обучения.
        manual = client.post("/trigger?force=true")
        assert manual.status_code == 200
        body = manual.json()
        assert body["status"] == "skipped"
        assert "labeled rows" in body["reason"]
        assert client.get("/status").json()["status"] == "skipped"
