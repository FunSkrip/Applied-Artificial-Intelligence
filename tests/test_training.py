"""Тесты обучения кандидата CT (src/training/train.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.ct.decide import promotion_decision
from src.data import schema
from src.training.train import (
    evaluate,
    load_features,
    main,
    save_model,
    time_split,
    train_pipeline,
)

REQUIRED_METRICS = {"roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"}


def _synthetic_features(
    n_rows: int = 400,
    seed: int = 7,
    category_flag: bool = False,
) -> pd.DataFrame:
    """Синтетические pre-trip признаки с обоими классами long_trip.

    Ночные поездки чаще длительные — этого достаточно, чтобы HGB выучил
    неконстантную зависимость. Крайние строки принудительно делают оба класса
    в train и valid при любом seed.
    """
    rng = np.random.default_rng(seed)
    hours = rng.integers(0, 24, n_rows)
    night = (hours <= 5) | (hours >= 20)
    flag = rng.choice(["Y", "N"], n_rows)
    frame = pd.DataFrame(
        {
            "pickup_hour": hours,
            "pickup_dayofweek": rng.integers(0, 7, n_rows),
            "is_weekend": rng.integers(0, 2, n_rows),
            "passenger_count": rng.integers(1, 7, n_rows),
            "VendorID": rng.integers(1, 3, n_rows),
            "RatecodeID": rng.integers(1, 7, n_rows),
            "store_and_fwd_flag": flag,
            "PULocationID": rng.integers(1, 264, n_rows),
            "DOLocationID": rng.integers(1, 264, n_rows),
        }
    )
    if category_flag:
        frame["store_and_fwd_flag"] = pd.Categorical(frame["store_and_fwd_flag"])

    probability = 0.12 + 0.55 * night + 0.10 * (frame["passenger_count"] >= 4)
    target = (rng.random(n_rows) < probability).astype("int8")
    target.iloc[0], target.iloc[1] = 1, 0
    target.iloc[-2], target.iloc[-1] = 0, 1
    frame[schema.TARGET_COLUMN] = target
    return frame[[*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]]


@pytest.fixture()
def synthetic() -> pd.DataFrame:
    """400 синтетических строк с валидной схемой."""
    return _synthetic_features()


def test_time_split_preserves_order_and_sizes(synthetic: pd.DataFrame) -> None:
    """Сплит 80/20 идёт по исходному порядку, без сортировки и перемешивания."""
    train, valid = time_split(synthetic, valid_frac=0.2)

    assert len(train) == 320
    assert len(valid) == 80
    pd.testing.assert_frame_equal(train, synthetic.iloc[:320].reset_index(drop=True))
    pd.testing.assert_frame_equal(valid, synthetic.iloc[320:].reset_index(drop=True))

    with pytest.raises(ValueError):
        time_split(synthetic, valid_frac=0.0)
    with pytest.raises(ValueError):
        time_split(synthetic, valid_frac=1.0)


def test_train_pipeline_supports_category_and_str(synthetic: pd.DataFrame) -> None:
    """Пайплайн обучается и со строковым, и с category-флагом."""
    train, valid = time_split(synthetic, valid_frac=0.2)
    category_frame = train.copy()
    category_frame["store_and_fwd_flag"] = pd.Categorical(category_frame["store_and_fwd_flag"])

    for frame in (train, category_frame):
        model = train_pipeline(frame, max_rows=200, random_state=42)
        probabilities = model.predict_proba(valid[schema.FEATURE_COLUMNS])
        assert probabilities.shape == (len(valid), 2)
        assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))

        classifier = model.named_steps["clf"]
        assert classifier.class_weight == "balanced"
        assert classifier.max_iter == 200
        assert classifier.learning_rate == pytest.approx(0.1)
        assert classifier.max_leaf_nodes == 31
        assert classifier.early_stopping is True
        assert classifier.random_state == 42


def test_train_pipeline_requires_both_classes(synthetic: pd.DataFrame) -> None:
    """Обучение на одном классе — понятная ValueError, а не падение sklearn."""
    one_class = synthetic.copy()
    one_class[schema.TARGET_COLUMN] = 0
    with pytest.raises(ValueError, match="оба класса"):
        train_pipeline(one_class)


def test_evaluate_returns_contract_metrics(synthetic: pd.DataFrame) -> None:
    """evaluate возвращает шесть метрик в допустимых диапазонах."""
    train, valid = time_split(synthetic, valid_frac=0.2)
    model = train_pipeline(train)
    metrics = evaluate(model, valid)

    assert set(metrics) == REQUIRED_METRICS
    for name, value in metrics.items():
        assert isinstance(value, float), name
        assert math.isfinite(value), name
        assert 0.0 <= value <= 1.0, name
    assert metrics["roc_auc"] > 0.5


def test_evaluate_one_class_returns_nan(synthetic: pd.DataFrame) -> None:
    """На одном классе и на пустой выборке метрики — NaN без исключения."""
    train, valid = time_split(synthetic, valid_frac=0.2)
    model = train_pipeline(train)

    one_class = valid.copy()
    one_class[schema.TARGET_COLUMN] = 0
    metrics = evaluate(model, one_class)
    assert all(math.isnan(value) for value in metrics.values())

    empty = valid.iloc[0:0].copy()
    empty_metrics = evaluate(model, empty)
    assert all(math.isnan(value) for value in empty_metrics.values())


def test_save_and_load_model_meta(synthetic: pd.DataFrame, tmp_path: Path) -> None:
    """joblib + JSON сохраняются и читаются, обязательные поля на месте."""
    train, valid = time_split(synthetic, valid_frac=0.2)
    model = train_pipeline(train)
    metrics = evaluate(model, valid)

    model_path = tmp_path / "candidate.joblib"
    meta_path = tmp_path / "candidate_meta.json"
    meta = {
        "threshold": 25.2,
        "decision_threshold": 0.5,
        "model_name": "test_candidate",
        "model_version": "test-version",
        "created_at": "2026-01-01T00:00:00+00:00",
        "metrics": metrics,
    }
    saved = save_model(model, meta, model_path, meta_path)

    loaded_model = joblib.load(model_path)
    loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    expected = loaded_model.predict_proba(valid[schema.FEATURE_COLUMNS])
    actual = model.predict_proba(valid[schema.FEATURE_COLUMNS])
    np.testing.assert_allclose(expected, actual)

    assert model_path.exists() and meta_path.exists()
    assert saved == loaded_meta
    assert loaded_meta["threshold"] == 25.2
    assert loaded_meta["long_trip_threshold_min"] == 25.2
    assert loaded_meta["decision_threshold"] == 0.5
    assert loaded_meta["features"] == schema.FEATURE_COLUMNS
    assert loaded_meta["categorical_features"] == schema.CATEGORICAL_FEATURES
    assert loaded_meta["model_name"] == "test_candidate"
    assert loaded_meta["model_version"] == "test-version"
    assert loaded_meta["created_at"] == "2026-01-01T00:00:00+00:00"
    assert set(loaded_meta["metrics"]) == REQUIRED_METRICS


def test_load_features_filters_columns(synthetic: pd.DataFrame, tmp_path: Path) -> None:
    """load_features оставляет ровно 9 признаков + long_trip и int8-цель."""
    df = synthetic.assign(noise=1)
    path = tmp_path / "features.parquet"
    df.to_parquet(path, index=False)

    loaded = load_features(path)
    assert list(loaded.columns) == [*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]
    assert loaded[schema.TARGET_COLUMN].dtype == np.dtype("int8")
    assert len(loaded) == len(df)


def test_cli_trains_and_writes_artifacts(synthetic: pd.DataFrame, tmp_path: Path) -> None:
    """CLI обучает кандидата на отдельных train/valid и пишет joblib+meta."""
    train, valid = time_split(synthetic, valid_frac=0.2)
    train_path = tmp_path / "train.parquet"
    valid_path = tmp_path / "valid.parquet"
    out_path = tmp_path / "candidate.joblib"
    train.to_parquet(train_path, index=False)
    valid.to_parquet(valid_path, index=False)

    exit_code = main(
        [
            "--features",
            str(train_path),
            "--valid",
            str(valid_path),
            "--out",
            str(out_path),
            "--threshold",
            "25.2",
            "--max-rows",
            "250",
        ]
    )
    assert exit_code == 0
    assert out_path.exists()
    meta_path = out_path.with_name("candidate_meta.json")
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["threshold"] == 25.2
    assert meta["metrics"]["roc_auc"] == meta["metrics_test"]["roc_auc"]


def test_promotion_gate_accepts_comparable_candidate(synthetic: pd.DataFrame) -> None:
    """Gate из контракта принимает кандидата с метриками на уровне production."""
    train, valid = time_split(synthetic, valid_frac=0.2)
    model = train_pipeline(train)
    metrics = evaluate(model, valid)
    better = dict(metrics, roc_auc=max(0.81, min(1.0, metrics["roc_auc"] + 0.01)))

    promote, reason = promotion_decision(metrics, better)
    assert promote is True
    assert "gate" in reason.lower()
