"""Декларативные правила качества данных (перенос выводов EDA в код).

Правила соответствуют контракту из ЛР2: логически некорректные строки
удаляются, после очистки контракт должен проходить полностью.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd


def rule_passenger_count_positive(df: pd.DataFrame) -> pd.Series:
    return df["passenger_count"] >= 1


def rule_trip_distance_positive(df: pd.DataFrame) -> pd.Series:
    return df["trip_distance"] > 0


def rule_duration_positive(df: pd.DataFrame) -> pd.Series:
    return df["trip_duration_minutes"] > 0


def rule_duration_max(df: pd.DataFrame) -> pd.Series:
    return df["trip_duration_minutes"] <= 1440


def rule_fare_non_negative(df: pd.DataFrame) -> pd.Series:
    return df["fare_amount"] >= 0


def rule_total_non_negative(df: pd.DataFrame) -> pd.Series:
    return df["total_amount"] >= 0


def rule_datetimes_valid(df: pd.DataFrame) -> pd.Series:
    return df["tpep_pickup_datetime"].notna() & df["tpep_dropoff_datetime"].notna()


QUALITY_RULES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "passenger_count >= 1": rule_passenger_count_positive,
    "trip_distance > 0": rule_trip_distance_positive,
    "trip_duration_minutes > 0": rule_duration_positive,
    "trip_duration_minutes <= 1440": rule_duration_max,
    "fare_amount >= 0": rule_fare_non_negative,
    "total_amount >= 0": rule_total_non_negative,
    "datetimes present": rule_datetimes_valid,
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
