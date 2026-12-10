"""Тесты drift-анализа Evidently и quality-метрик (ЛР7–8).

Синтетические окна детерминированы (numpy seed), поэтому проверки
воспроизводимы: одинаковое распределение не даёт dataset drift, сдвиг
нескольких признаков — даёт, а quality-метрики считаются только при двух
классах и достаточном числе labeled-строк.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.monitoring.drift import FEATURES, evaluate_quality, run_drift

LOCATIONS = [132, 138, 161, 237, 236]
DROPOFFS = [48, 79, 107, 141, 170]


def _make_frame(rows: int = 1200, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    """Синтетическое окно с 9 признаками, prediction и long_trip.

    При ``drift=True`` сдвигаются pickup_hour, PULocationID, passenger_count,
    VendorID и prediction — этого достаточно для share > 0.3 из 10 колонок.
    """
    rng = np.random.default_rng(seed)
    day = rng.integers(0, 7, rows)
    frame = pd.DataFrame(
        {
            "pickup_hour": rng.integers(14, 24, rows) if drift else rng.integers(0, 24, rows),
            "pickup_dayofweek": day,
            "is_weekend": (day >= 5).astype(int),
            "passenger_count": rng.integers(2, 7, rows) if drift else rng.integers(1, 7, rows),
            "VendorID": rng.choice(
                [1, 2],
                rows,
                p=[0.2, 0.8] if drift else [0.55, 0.45],
            ),
            "RatecodeID": rng.choice([1, 2, 3, 5], rows, p=[0.7, 0.15, 0.1, 0.05]),
            "store_and_fwd_flag": rng.choice(["N", "Y"], rows, p=[0.95, 0.05]),
            "PULocationID": rng.choice(
                LOCATIONS,
                rows,
                p=[0.05, 0.05, 0.1, 0.4, 0.4] if drift else [0.2] * 5,
            ),
            "DOLocationID": rng.choice(DROPOFFS, rows),
            "prediction": (
                np.clip(0.55 + 0.35 * rng.beta(2, 2, rows), 0, 1)
                if drift
                else rng.uniform(0, 1, rows)
            ),
            "long_trip": rng.integers(0, 2, rows).astype("int8"),
        }
    )
    return frame[[*FEATURES, "prediction", schema.TARGET_COLUMN]]


def test_run_drift_same_distribution() -> None:
    """Одинаковое распределение → низкий share и dataset_drift=0."""
    reference = _make_frame(rows=1200, seed=1)
    current = _make_frame(rows=1200, seed=2)

    result = run_drift(reference, current, drift_share=0.3)

    assert set(result) >= {
        "drift_share",
        "dataset_drift",
        "drifted_count",
        "feature_scores",
        "feature_drifted",
        "prediction_drift",
        "raw_report",
        "snapshot",
    }
    assert 0.0 <= result["drift_share"] < 0.3
    assert result["dataset_drift"] == 0
    assert result["drifted_count"] == round(result["drift_share"] * len(FEATURES + ["prediction"]))
    assert set(result["feature_scores"]) == set(FEATURES)
    assert set(result["feature_drifted"]) == set(FEATURES)
    assert all(value in (0, 1) for value in result["feature_drifted"].values())
    assert isinstance(result["prediction_drift"], float)
    assert result["raw_report"]["metrics"]
    assert result["snapshot"] is not None


def test_run_drift_detects_shifted_features() -> None:
    """Сдвиг pickup_hour/PULocationID и др. → share > 0.3 и dataset_drift=1."""
    reference = _make_frame(rows=1200, seed=11)
    current = _make_frame(rows=1200, seed=12, drift=True)

    result = run_drift(reference, current, drift_share=0.3)

    assert result["drift_share"] > 0.3
    assert result["dataset_drift"] == 1
    assert result["drifted_count"] >= 4
    assert result["feature_drifted"]["pickup_hour"] == 1
    assert result["feature_drifted"]["PULocationID"] == 1
    assert result["feature_scores"]["pickup_hour"] > 0.1
    assert result["prediction_drift"] > 0.1


def test_run_drift_requires_all_columns() -> None:
    """Отсутствие колонки (например, prediction) — ValueError."""
    reference = _make_frame(rows=400, seed=3)
    current = _make_frame(rows=400, seed=4).drop(columns=["prediction"])

    with pytest.raises(ValueError, match="prediction"):
        run_drift(reference, current)


def _quality_frame(rows: int = 250, one_class: bool = False) -> pd.DataFrame:
    """Окно с вероятностями и метками для quality-метрик."""
    probabilities = np.linspace(0.05, 0.95, rows)
    labels = (probabilities >= 0.5).astype(int)
    if one_class:
        labels = np.zeros(rows, dtype=int)
    return pd.DataFrame({"prediction": probabilities, "long_trip": labels})


def test_evaluate_quality_with_both_classes() -> None:
    """Два класса и >= min_rows → доступные ROC-AUC/PR-AUC/F1/accuracy."""
    frame = _quality_frame(rows=250)
    quality = evaluate_quality(frame, min_rows=200)

    assert quality["quality_available"] is True
    assert quality["labeled_rows"] == 250
    assert quality["roc_auc"] == pytest.approx(1.0)
    assert quality["pr_auc"] == pytest.approx(1.0)
    assert quality["f1"] == pytest.approx(1.0)
    assert quality["accuracy"] == pytest.approx(1.0)


def test_evaluate_quality_one_class_or_small_window() -> None:
    """Один класс или мало строк → quality_available=False, метрики None."""
    one_class = evaluate_quality(_quality_frame(rows=250, one_class=True), min_rows=200)
    small = evaluate_quality(_quality_frame(rows=50), min_rows=200)

    for quality in (one_class, small):
        assert quality["quality_available"] is False
        assert quality["roc_auc"] is None
        assert quality["pr_auc"] is None
        assert quality["f1"] is None
        assert quality["accuracy"] is None
    assert one_class["labeled_rows"] == 250
    assert small["labeled_rows"] == 50
