"""Чистые решающие функции continuous training (ЛР7-8).

Модуль не делает I/O и не зависит от FastAPI: его функции удобно тестировать
изолированно. Все правила повторяют контракт ``docs/lab7-8_contracts.md``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.data import schema

# Alertmanager-алерты, на которые реагирует CT.
TRIGGER_ALERTS: frozenset[str] = frozenset(
    {
        "DatasetDriftDetected",
        "HighDriftShare",
        "PredictionDriftDetected",
        "ModelQualityDrop",
    }
)
TRIGGER_ALERT_NAMES = TRIGGER_ALERTS

# Допустимые диапазоны признаков из контракта (включительно).
FEATURE_RANGES: dict[str, tuple[int, int]] = {
    "passenger_count": (1, 6),
    "VendorID": (1, 2),
    "RatecodeID": (1, 6),
    "PULocationID": (1, 263),
    "DOLocationID": (1, 263),
    "pickup_hour": (0, 23),
    "pickup_dayofweek": (0, 6),
    "is_weekend": (0, 1),
}
ALLOWED_CATEGORY_VALUES: dict[str, frozenset[str]] = {
    "store_and_fwd_flag": frozenset({"Y", "N"}),
}


def should_trigger(alerts: list[dict[str, Any]] | None) -> tuple[bool, list[str]]:
    """Проверяет, нужно ли запускать CT по списку алертов Alertmanager.

    Учитываются только алерты со ``status == "firing"`` и ``alertname`` из
    :data:`TRIGGER_ALERTS`. Возвращает ``(запускать, имена_алертов)``; имена
    уникальны и сохраняют порядок появления. Resolved и чужие алерты
    игнорируются, поэтому пустой список даёт ``(False, [])``.
    """
    matched: list[str] = []
    for alert in alerts or []:
        if not isinstance(alert, dict):
            continue
        status = str(alert.get("status", "")).lower()
        if status != "firing":
            continue
        labels = alert.get("labels")
        if not isinstance(labels, dict):
            labels = {}
        name = labels.get("alertname") or alert.get("alertname")
        if isinstance(name, str) and name in TRIGGER_ALERTS and name not in matched:
            matched.append(name)
    return bool(matched), matched


def validate_features(df: pd.DataFrame) -> list[str]:
    """Проверяет 9 признаков перед обучением и возвращает список нарушений.

    Проверяются non-null и диапазоны/допустимые значения из контракта:
    ``passenger_count 1..6``, ``VendorID 1..2``, ``RatecodeID 1..6``,
    ``PULocationID/DOLocationID 1..263``, ``store_and_fwd_flag in {Y,N}``,
    ``pickup_hour 0..23``, ``pickup_dayofweek 0..6``, ``is_weekend 0..1``.
    Пустой список означает, что данные валидны.
    """
    if df is None:
        return ["датафрейм признаков отсутствует"]

    violations: list[str] = []
    missing = [column for column in schema.FEATURE_COLUMNS if column not in df.columns]
    for column in missing:
        violations.append(f"{column}: колонка отсутствует")

    for column in schema.FEATURE_COLUMNS:
        if column not in df.columns:
            continue
        series = df[column]

        nulls = int(series.isna().sum())
        if nulls:
            violations.append(f"{column}: {nulls} пропусков (null)")

        if column in FEATURE_RANGES:
            low, high = FEATURE_RANGES[column]
            numbers = pd.to_numeric(series, errors="coerce")
            bad = series.notna() & (numbers.isna() | (numbers < low) | (numbers > high))
            count = int(bad.sum())
            if count:
                violations.append(f"{column}: {count} значений вне диапазона {low}..{high}")
        elif column in ALLOWED_CATEGORY_VALUES:
            allowed = ALLOWED_CATEGORY_VALUES[column]
            bad = series.notna() & ~series.astype(str).isin(allowed)
            count = int(bad.sum())
            if count:
                violations.append(f"{column}: {count} значений вне множества {sorted(allowed)}")
    return violations


def _finite(value: Any) -> float | None:
    """Возвращает конечное float-значение или None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def promotion_decision(
    prod_metrics: dict[str, Any] | None,
    cand_metrics: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Применяет promotion gate контракта к метрикам production и кандидата.

    Кандидат продвигается, только если одновременно выполнены условия:

    - ``candidate_roc_auc >= production_roc_auc - 0.01``;
    - ``candidate_f1 >= production_f1 - 0.02``;
    - ``candidate_roc_auc >= 0.80``;
    - используемые метрики конечны (NaN/None/отсутствие — отказ).

    Возвращает ``(promote, reason)``; причина содержит все нарушения через
    ``"; "``, а при успехе — короткое подтверждение.
    """
    production = prod_metrics if isinstance(prod_metrics, dict) else {}
    candidate = cand_metrics if isinstance(cand_metrics, dict) else {}

    prod_roc_auc = _finite(production.get("roc_auc"))
    prod_f1 = _finite(production.get("f1"))
    cand_roc_auc = _finite(candidate.get("roc_auc"))
    cand_f1 = _finite(candidate.get("f1"))

    reasons: list[str] = []
    if prod_roc_auc is None:
        reasons.append("production roc_auc отсутствует или не конечна")
    if prod_f1 is None:
        reasons.append("production f1 отсутствует или не конечна")
    if cand_roc_auc is None:
        reasons.append("candidate roc_auc отсутствует или не конечна")
    if cand_f1 is None:
        reasons.append("candidate f1 отсутствует или не конечна")
    if reasons:
        return False, "; ".join(reasons)

    # Контракт требует конечности метрик: проверяем и дополнительные метрики,
    # если они переданы (отсутствующие не считаются нарушением).
    for label, metrics in (("production", production), ("candidate", candidate)):
        for key in ("pr_auc", "precision", "recall", "accuracy"):
            if key in metrics and _finite(metrics.get(key)) is None:
                reasons.append(f"{label} {key} не конечна")
    if reasons:
        return False, "; ".join(reasons)

    # tolerance 1e-12 защищает от ошибок представления на точных границах gate.
    if cand_roc_auc + 1e-12 < prod_roc_auc - 0.01:
        reasons.append(
            f"candidate roc_auc {cand_roc_auc:.4f} < production {prod_roc_auc:.4f} - 0.01"
        )
    if cand_f1 + 1e-12 < prod_f1 - 0.02:
        reasons.append(f"candidate f1 {cand_f1:.4f} < production {prod_f1:.4f} - 0.02")
    if cand_roc_auc + 1e-12 < 0.80:
        reasons.append(f"candidate roc_auc {cand_roc_auc:.4f} < 0.80")

    if reasons:
        return False, "; ".join(reasons)
    return True, "promotion gate пройден"


def _to_epoch(value: Any) -> float | None:
    """Приводит timestamp (epoch, datetime, ISO-строку) к unix time."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            pass
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    return None


def cooldown_ok(last_run_ts: Any, now_ts: Any, cooldown: float) -> bool:
    """Проверяет, истёк ли cooldown между прогонами CT.

    ``last_run_ts``/``now_ts`` принимают unix time, ``datetime`` или ISO-строку.
    Отсутствие или неразборчивость последнего запуска трактуется как «можно
    запускать». Ровно истёкший cooldown считается достаточным.
    """
    last_epoch = _to_epoch(last_run_ts)
    if last_epoch is None:
        return True
    now_epoch = _to_epoch(now_ts)
    if now_epoch is None:
        return True
    try:
        cooldown_seconds = max(0.0, float(cooldown))
    except (TypeError, ValueError):
        cooldown_seconds = 0.0
    return now_epoch - last_epoch >= cooldown_seconds
