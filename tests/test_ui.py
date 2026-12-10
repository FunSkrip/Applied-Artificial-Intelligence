"""Тесты веб-интерфейса (ЛР6).

Проверяем, что FastAPI отдаёт страницу с формой и статические файлы.
Модель подменяется dummy-пайплайном, как в tests/test_api.py, чтобы тесты
работали в CI без артефактов обучения.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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


def _synthetic_frame(n_rows: int = 50) -> tuple[pd.DataFrame, pd.Series]:
    """Синтетические признаки поездок и бинарная цель."""
    rng = np.random.default_rng(42)
    hours = rng.integers(0, 24, n_rows)
    frame = pd.DataFrame(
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
    target = ((hours <= 4) | (hours >= 20)).astype(int)
    target[0], target[1] = 1, 0
    return frame[FEATURE_COLUMNS], pd.Series(target, name="long_trip")


def _dummy_pipeline(features: pd.DataFrame, target: pd.Series) -> Pipeline:
    """Пайплайн той же структуры, что и боевой."""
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
    classifier = HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=False,
        random_state=42,
    )
    pipeline = Pipeline([("prep", prep), ("clf", classifier)])
    pipeline.fit(features, target)
    return pipeline


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """TestClient с dummy-моделью из временного каталога."""
    features, target = _synthetic_frame()
    pipeline = _dummy_pipeline(features, target)

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_path)
    meta_path = tmp_path / "model_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "threshold": 25.2,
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
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin-token")

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def test_index_page(client: TestClient) -> None:
    """GET / отдаёт HTML-страницу с формой прогноза."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "NYC Taxi" in response.text
    assert 'id="predict-form"' in response.text
    assert 'id="PULocationID"' in response.text


def test_static_assets(client: TestClient) -> None:
    """CSS и JS интерфейса доступны по /static/."""
    for path in ("/static/styles.css", "/static/app.js"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.text


def test_ui_is_linked_to_api(client: TestClient) -> None:
    """В HTML есть ссылки на API-документацию и health."""
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/docs"' in response.text
    assert 'href="/health"' in response.text
