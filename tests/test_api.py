"""Тесты API через TestClient на dummy-пайплайне, обученном прямо в тесте.

Для CI без реальной модели: перед стартом приложения обучается мини-пайплайн
(50 синтетических строк) той же структуры, что и боевой
(ColumnTransformer(OrdinalEncoder) + HistGradientBoostingClassifier),
сохраняется во временный каталог, а пути подставляются через переменные
окружения MODEL_PATH / META_PATH / PREDICTION_DB_PATH / ADMIN_TOKEN.

Кейсы:
- GET /health -> 200, status=ok, model_loaded=True;
- GET /model-info -> 200, threshold и признаки совпадают с метаданными;
- POST /predict валидный -> 200, request_id (uuid4) присутствует и уникален;
- passenger_count=0 -> 422;
- PULocationID=0 -> 422;
- RatecodeID=9 -> 422;
- пропущенное поле -> 422;
- POST /feedback -> 200, повторный upsert, 404 и 422;
- POST /admin/reload -> 401 без/с неверным токеном, 200 с верным;
- GET /metrics -> имена метрик из контракта и model_info.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path

# Корень проекта в sys.path, чтобы импортировать src и app без установки пакета
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.data.schema import CATEGORICAL_FEATURES, FEATURE_COLUMNS

THRESHOLD = 0.5
ADMIN_TOKEN = "test-admin-token"


def _synthetic_frame(n_rows: int = 50) -> pd.DataFrame:
    """Синтетические поездки в том же формате, что и признаки обучения."""
    rng = np.random.default_rng(42)
    hours = rng.integers(0, 24, n_rows)
    df = pd.DataFrame(
        {
            "pickup_hour": hours,
            "pickup_dayofweek": rng.integers(0, 7, n_rows),
            "is_weekend": rng.integers(0, 2, n_rows),
            "passenger_count": rng.integers(1, 7, n_rows),
            "VendorID": rng.integers(1, 3, n_rows),
            "RatecodeID": rng.integers(1, 7, n_rows),
            "store_and_fwd_flag": rng.choice(["Y", "N"], n_rows),
            "PULocationID": rng.integers(1, 264, n_rows),
            "DOLocationID": rng.integers(1, 264, n_rows),
        }
    )
    # Цель: "ночные" поездки (до 5 утра или после 20) — длительные + шум
    y = ((hours <= 4) | (hours >= 20)).astype(int)
    y = np.clip(y + rng.integers(0, 2, n_rows) * rng.integers(0, 2, n_rows), 0, 1)
    # Гарантируем наличие обоих классов на случай вырождения
    y[0], y[1] = 1, 0
    return df[FEATURE_COLUMNS], pd.Series(y, name="long_trip")


def _dummy_pipeline(x: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Пайплайн той же структуры, что и боевой (A4)."""
    prep = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            )
        ],
        remainder="passthrough",
    )
    clf = HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=False,
        random_state=42,
    )
    pipeline = Pipeline([("prep", prep), ("clf", clf)])
    pipeline.fit(x, y)
    return pipeline


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """TestClient с dummy-моделью и SQLite во временном каталоге."""
    x, y = _synthetic_frame(n_rows=50)
    pipeline = _dummy_pipeline(x, y)

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_path)
    meta_path = tmp_path / "model_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "threshold": THRESHOLD,
                "features": FEATURE_COLUMNS,
                "categorical_features": CATEGORICAL_FEATURES,
                "model_name": "dummy_test_hgb",
                "model_version": "test-0",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("META_PATH", str(meta_path))
    monkeypatch.setenv("PREDICTION_DB_PATH", str(tmp_path / "inference.db"))
    monkeypatch.setenv("ADMIN_TOKEN", ADMIN_TOKEN)

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def _valid_payload() -> dict:
    """Валидная поездка: вечер пятницы, Манхэттен -> JFK."""
    return {
        "VendorID": 2,
        "tpep_pickup_datetime": "2019-01-25T22:00:00",
        "passenger_count": 1,
        "PULocationID": 230,
        "DOLocationID": 132,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
    }


def _predict_request_id(client: TestClient) -> str:
    """Делает валидный прогноз и возвращает его request_id."""
    response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 200
    return response.json()["request_id"]


def test_health(client: TestClient) -> None:
    """GET /health возвращает 200 и ok."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "dummy_test_hgb"


def test_model_info(client: TestClient) -> None:
    """GET /model-info отдаёт порог и признаки из метаданных."""
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == THRESHOLD
    assert body["features"] == FEATURE_COLUMNS
    assert body["categorical_features"] == CATEGORICAL_FEATURES
    assert body["model_name"] == "dummy_test_hgb"


def test_predict_valid(client: TestClient) -> None:
    """POST /predict с валидной поездкой -> 200, корректная вероятность и класс."""
    response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["long_trip"] in (0, 1)
    assert body["threshold"] == THRESHOLD
    assert body["model_name"] == "dummy_test_hgb"
    assert body["model_version"] == "test-0"
    # request_id — валидный uuid4
    assert uuid.UUID(body["request_id"]).version == 4


def test_predict_request_ids_are_unique(client: TestClient) -> None:
    """Каждый вызов /predict получает новый request_id."""
    first = _predict_request_id(client)
    second = _predict_request_id(client)
    assert first != second


def test_feedback_upsert(client: TestClient) -> None:
    """Feedback сохраняется и повторно обновляет ту же запись."""
    request_id = _predict_request_id(client)

    response = client.post(
        "/feedback",
        json={"request_id": request_id, "long_trip": 1, "trip_duration_min": 12.3},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "request_id": request_id}

    response = client.post(
        "/feedback",
        json={"request_id": request_id, "long_trip": 0},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "request_id": request_id}


def test_feedback_unknown_request_id(client: TestClient) -> None:
    """Feedback для неизвестного request_id -> 404."""
    response = client.post(
        "/feedback",
        json={"request_id": str(uuid.uuid4()), "long_trip": 1},
    )
    assert response.status_code == 404


def test_feedback_invalid_long_trip(client: TestClient) -> None:
    """long_trip=2 не проходит валидацию -> 422."""
    request_id = _predict_request_id(client)
    response = client.post(
        "/feedback",
        json={"request_id": request_id, "long_trip": 2},
    )
    assert response.status_code == 422


def test_admin_reload_unauthorized(client: TestClient) -> None:
    """Без заголовка или с неверным токеном /admin/reload -> 401."""
    assert client.post("/admin/reload").status_code == 401
    response = client.post(
        "/admin/reload",
        headers={"X-Admin-Token": "wrong-token"},
    )
    assert response.status_code == 401


def test_admin_reload_ok(client: TestClient) -> None:
    """С верным X-Admin-Token модель перечитывается -> 200 и версия."""
    response = client.post(
        "/admin/reload",
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "test-0"}


def test_admin_reload_updates_model_version(client: TestClient) -> None:
    """После изменения метаданных reload подхватывает новую версию."""
    meta_path = Path(os.environ["META_PATH"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["model_version"] = "test-1"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    response = client.post(
        "/admin/reload",
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert response.status_code == 200
    assert response.json()["model_version"] == "test-1"
    assert client.get("/model-info").json()["model_version"] == "test-1"


def test_metrics_exposition(client: TestClient) -> None:
    """GET /metrics отдаёт Prometheus text с метриками контракта."""
    client.post("/predict", json=_valid_payload())
    client.get("/health")

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    body = response.text
    for metric_name in (
        "nyc_taxi_requests_total",
        "nyc_taxi_request_duration_seconds",
        "nyc_taxi_predictions_total",
        "nyc_taxi_prediction_probability",
        "nyc_taxi_model_info",
    ):
        assert metric_name in body
    assert 'model_name="dummy_test_hgb"' in body
    assert 'model_version="test-0"' in body
    assert 'path="/predict"' in body


@pytest.mark.parametrize(
    "overrides,invalid_field",
    [
        ({"passenger_count": 0}, "passenger_count"),
        ({"PULocationID": 0}, "PULocationID"),
        ({"RatecodeID": 9}, "RatecodeID"),
        ({"VendorID": 3}, "VendorID"),
        ({"store_and_fwd_flag": "X"}, "store_and_fwd_flag"),
    ],
)
def test_predict_invalid_values(client: TestClient, overrides: dict, invalid_field: str) -> None:
    """POST /predict с недопустимыми значениями -> 422."""
    payload = _valid_payload()
    payload.update(overrides)
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_field(client: TestClient) -> None:
    """POST /predict с пропущенным полем -> 422."""
    payload = _valid_payload()
    del payload["passenger_count"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
