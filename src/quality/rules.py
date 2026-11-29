"""Декларативные правила качества данных.

Правила повторяют очистку из ЛР3 (src/prepare.py) и контракт Great
Expectations из ЛР2: после очистки все правила должны выполняться.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd


def rule_datetime_order(df: pd.DataFrame) -> pd.Series:
    """dropoff строго позже pickup."""
    return df["tpep_dropoff_datetime"] > df["tpep_pickup_datetime"]


def rule_duration_positive(df: pd.DataFrame) -> pd.Series:
    return df["trip_duration_min"] > 0


def rule_duration_max(df: pd.DataFrame) -> pd.Series:
    """Длительность не более 720 минут (12 часов)."""
    return df["trip_duration_min"] <= 720


def rule_passenger_in_range(df: pd.DataFrame) -> pd.Series:
    return df["passenger_count"].between(1, 6)


def rule_distance_positive(df: pd.DataFrame) -> pd.Series:
    return df["trip_distance"] > 0


def rule_fare_positive(df: pd.DataFrame) -> pd.Series:
    return df["fare_amount"] > 0


def rule_total_positive(df: pd.DataFrame) -> pd.Series:
    return df["total_amount"] > 0


QUALITY_RULES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "dropoff > pickup": rule_datetime_order,
    "trip_duration_min > 0": rule_duration_positive,
    "trip_duration_min <= 720": rule_duration_max,
    "passenger_count in [1, 6]": rule_passenger_in_range,
    "trip_distance > 0": rule_distance_positive,
    "fare_amount > 0": rule_fare_positive,
    "total_amount > 0": rule_total_positive,
}


def clean_mask(df: pd.DataFrame) -> pd.Series:
    """Итоговая маска строк, удовлетворяющих ВСЕМ правилам."""
    mask = pd.Series(True, index=df.index)
    for rule in QUALITY_RULES.values():
        mask &= rule(df)
    return mask


def count_violations(df: pd.DataFrame) -> dict[str, int]:
    """Количество строк, нарушающих каждое правило."""
    return {name: int((~rule(df)).sum()) for name, rule in QUALITY_RULES.items()}
