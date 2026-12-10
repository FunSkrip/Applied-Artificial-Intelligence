"""Drift-анализ Evidently и quality-метрики monitor (ЛР7–8).

Дрейф считается `DataDriftPreset` по 9 признакам модели и колонке
``prediction`` (wasserstein для числовых, Jensen–Shannon для категориальных,
порог 0.1, доля дрейфующих колонок 0.3). Результат парсится из
``snapshot.dict()`` в компактный словарь; сам snapshot возвращается для
сохранения HTML-отчёта.

Качество модели оценивается на labeled-строках окна (feedback): ROC-AUC,
PR-AUC, F1 при пороге вероятности 0.5 и accuracy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from src.data import schema
from src.monitoring.config import load_settings

FEATURES: list[str] = list(schema.FEATURE_COLUMNS)
CATEGORICAL_FEATURES: list[str] = list(schema.CATEGORICAL_FEATURES)
NUMERICAL_FEATURES: list[str] = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]
NUMERICAL_COLUMNS: list[str] = [*NUMERICAL_FEATURES, "prediction"]
CATEGORICAL_COLUMNS: list[str] = CATEGORICAL_FEATURES
DRIFT_COLUMNS: list[str] = [*FEATURES, "prediction"]

# Все колонки, передаваемые в DataDriftPreset, обязаны быть описаны здесь.
DATA_DEFINITION = DataDefinition(
    numerical_columns=list(NUMERICAL_COLUMNS),
    categorical_columns=list(CATEGORICAL_COLUMNS),
)

DEFAULT_DRIFT_SHARE = 0.3
DEFAULT_NUM_THRESHOLD = 0.1
DEFAULT_CAT_THRESHOLD = 0.1


def _prepare_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Проверяет схему, приводит dtypes и убирает строки с пропусками.

    Evidently не любит NaN в категориальных колонках, поэтому строки с
    отсутствующими признаками отбрасываются. Если после очистки данных нет,
    выбрасывается ValueError.
    """
    missing = [column for column in DRIFT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{name}: отсутствуют колонки для drift-анализа: {missing}")

    prepared = frame.loc[:, DRIFT_COLUMNS].copy()
    for column in NUMERICAL_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    for column in CATEGORICAL_COLUMNS:
        prepared[column] = prepared[column].astype("object")
        prepared[column] = prepared[column].where(prepared[column].notna(), None)

    prepared = prepared.dropna(subset=DRIFT_COLUMNS).reset_index(drop=True)
    if prepared.empty:
        raise ValueError(f"{name}: после очистки не осталось строк для drift-анализа")
    return prepared


def _to_dataset(frame: pd.DataFrame) -> Dataset:
    """Оборачивает DataFrame в Evidently Dataset с общей DataDefinition."""
    return Dataset.from_pandas(frame, data_definition=DATA_DEFINITION)


def _normalize_status(status: Any) -> str:
    """Приводит TestStatus/строку к верхнему регистру без префикса класса."""
    return str(getattr(status, "value", status)).upper()


def _test_statuses(raw: dict[str, Any]) -> dict[str, str]:
    """Карта ``metric_id -> status`` из секции tests (join только по metric_id)."""
    statuses: dict[str, str] = {}
    for test in raw.get("tests", []):
        config = test.get("metric_config") or {}
        metric_id = config.get("metric_id")
        if metric_id:
            statuses[str(metric_id)] = _normalize_status(test.get("status"))
    return statuses


def _dataset_metric(raw: dict[str, Any]) -> dict[str, Any]:
    """Находит метрику DriftedColumnsCount среди metrics снапшота."""
    for metric in raw.get("metrics", []):
        config = metric.get("config") or {}
        if str(config.get("type", "")).endswith(":DriftedColumnsCount"):
            return metric
    raise RuntimeError("В отчёте Evidently нет метрики DriftedColumnsCount")


def _column_metrics(
    raw: dict[str, Any],
    statuses: dict[str, str],
) -> tuple[dict[str, float], dict[str, int]]:
    """Извлекает score и флаг дрейфа для каждой колонки ValueDrift."""
    scores: dict[str, float] = {}
    drifted: dict[str, int] = {}
    for metric in raw.get("metrics", []):
        config = metric.get("config") or {}
        if not str(config.get("type", "")).endswith(":ValueDrift"):
            continue
        column = str(config.get("column", ""))
        if not column:
            continue
        try:
            score = float(metric.get("value"))
        except (TypeError, ValueError):
            score = float("nan")
        threshold = float(config.get("threshold", DEFAULT_NUM_THRESHOLD))
        status = statuses.get(str(metric.get("id", "")))
        if status is None:
            # Fallback, если Evidently не сгенерировал тест для колонки.
            is_drifted = bool(math.isfinite(score) and score >= threshold)
        else:
            is_drifted = status == "FAIL"
        scores[column] = score
        drifted[column] = int(is_drifted)
    return scores, drifted


def run_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_share: float = DEFAULT_DRIFT_SHARE,
) -> dict[str, Any]:
    """Считает data drift и возвращает компактный результат.

    Порядок ``run(current, reference)`` соответствует контракту. В результате:
    ``drift_share`` (фактическая доля дрейфующих колонок), ``dataset_drift``
    (0/1, ``share >= drift_share``), ``drifted_count``, ``feature_scores`` и
    ``feature_drifted`` по 9 признакам, ``prediction_drift`` (score), а также
    ``raw_report`` и ``snapshot`` для сохранения артефактов.
    """
    prepared_reference = _prepare_frame(reference, "reference")
    prepared_current = _prepare_frame(current, "current")

    report = Report(
        [
            DataDriftPreset(
                columns=list(DRIFT_COLUMNS),
                num_method="wasserstein",
                num_threshold=DEFAULT_NUM_THRESHOLD,
                cat_method="jensenshannon",
                cat_threshold=DEFAULT_CAT_THRESHOLD,
                drift_share=float(drift_share),
            )
        ],
        include_tests=True,
    )
    snapshot = report.run(_to_dataset(prepared_current), _to_dataset(prepared_reference))
    raw = snapshot.dict()

    dataset_metric = _dataset_metric(raw)
    dataset_value = dataset_metric.get("value") or {}
    share = float(dataset_value.get("share", 0.0))
    count = int(dataset_value.get("count", 0))
    if not math.isfinite(share):
        share = 0.0

    statuses = _test_statuses(raw)
    column_scores, column_drifted = _column_metrics(raw, statuses)

    feature_scores = {
        feature: float(column_scores.get(feature, float("nan"))) for feature in FEATURES
    }
    feature_drifted = {feature: int(column_drifted.get(feature, 0)) for feature in FEATURES}
    prediction_score = float(column_scores.get("prediction", float("nan")))

    return {
        "drift_share": share,
        "dataset_drift": int(share >= float(drift_share)),
        "drifted_count": count,
        "feature_scores": feature_scores,
        "feature_drifted": feature_drifted,
        "prediction_drift": prediction_score,
        "raw_report": raw,
        "snapshot": snapshot,
    }


def _unavailable_quality(labeled_rows: int = 0) -> dict[str, Any]:
    """Результат quality-анализа, когда метрики посчитать нельзя."""
    return {
        "quality_available": False,
        "labeled_rows": int(labeled_rows),
        "roc_auc": None,
        "pr_auc": None,
        "f1": None,
        "accuracy": None,
    }


def evaluate_quality(
    df: pd.DataFrame,
    min_rows: int | None = None,
) -> dict[str, Any]:
    """Считает метрики качества на labeled-строках окна.

    Учитываются только строки с непустым ``long_trip``. Метрики доступны,
    если labeled-строк не меньше ``min_rows`` (по умолчанию env
    ``QUALITY_MIN_ROWS`` = 200) и присутствуют оба класса. Иначе
    ``quality_available=False``, а метрики — ``None``.
    """
    if min_rows is None:
        min_rows = load_settings().quality_min_rows
    min_rows = max(0, int(min_rows))

    if df is None or len(df) == 0:
        return _unavailable_quality()
    if "long_trip" not in df.columns or "prediction" not in df.columns:
        return _unavailable_quality()

    work = df[["long_trip", "prediction"]].reset_index(drop=True)
    labels = pd.to_numeric(work["long_trip"], errors="coerce")
    labeled_mask = labels.notna()
    labeled_rows = int(labeled_mask.sum())
    if labeled_rows < min_rows:
        return _unavailable_quality(labeled_rows)

    probabilities = pd.to_numeric(work.loc[labeled_mask, "prediction"], errors="coerce")
    valid_mask = probabilities.notna() & np.isfinite(probabilities.to_numpy(dtype=float))
    valid_labels = labels.loc[labeled_mask].loc[valid_mask]
    valid_probabilities = probabilities.loc[valid_mask]
    if len(valid_labels) < min_rows:
        return _unavailable_quality(labeled_rows)

    target = valid_labels.to_numpy(dtype=int)
    scores = valid_probabilities.to_numpy(dtype=float)
    if np.unique(target).size < 2:
        return _unavailable_quality(labeled_rows)

    predictions = (scores >= 0.5).astype(int)
    return {
        "quality_available": True,
        "labeled_rows": labeled_rows,
        "roc_auc": float(roc_auc_score(target, scores)),
        "pr_auc": float(average_precision_score(target, scores)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(target, predictions)),
    }
