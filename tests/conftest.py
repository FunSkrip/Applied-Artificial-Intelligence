"""Общие фикстуры и хелперы для тестов (ЛР5).

Обеспечивает:
- корень репозитория в ``sys.path``, чтобы работали импорты ``src.*``;
- хелпер-фикстуру ``make_synthetic_df`` — детерминированный (seed 0) синтетический
  набор со схемой 2019-01 (``schema.RAW_COLUMNS`` + ``trip_duration_min`` + ``long_trip``):
  валидные строки плюс по строке-нарушителю на каждое правило очистки.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import schema


def _template_row() -> dict[str, object]:
    """Валидная строка-шаблон для строк-нарушителей (нарушается только нужное)."""
    return {
        "VendorID": 1,
        "tpep_pickup_datetime": pd.Timestamp("2019-01-15 10:00:00"),
        "tpep_dropoff_datetime": pd.Timestamp("2019-01-15 10:30:00"),
        "passenger_count": 2,
        "trip_distance": 3.0,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 100,
        "DOLocationID": 100,
        "payment_type": 1,
        "fare_amount": 15.0,
        "extra": 0.5,
        "mta_tax": 0.5,
        "tip_amount": 2.0,
        "tolls_amount": 0.0,
        "improvement_surcharge": 0.3,
        "total_amount": 18.5,
    }


def _violator_rows() -> list[dict[str, object]]:
    """По строке-нарушителю на каждое правило очистки (см. src/quality/rules.py)."""
    template = _template_row()
    violations: list[dict[str, object]] = [
        {"tpep_dropoff_datetime": pd.Timestamp("2019-01-15 09:30:00")},  # dropoff <= pickup
        {"tpep_dropoff_datetime": pd.Timestamp("2019-01-15 10:00:00")},  # длительность 0
        {"tpep_dropoff_datetime": pd.Timestamp("2019-01-16 02:40:00")},  # длительность 1000
        {"passenger_count": 0},
        {"passenger_count": 9},
        {"trip_distance": 0.0},
        {"fare_amount": 0.0},
        {"total_amount": 0.0},
        {"tpep_pickup_datetime": pd.NaT},  # NaN в дате pickup
        {"tpep_dropoff_datetime": pd.NaT},  # NaN в дате dropoff
    ]
    return [{**template, **overrides} for overrides in violations]


@pytest.fixture
def make_synthetic_df() -> Callable[[int], pd.DataFrame]:
    """Фабрика синтетических данных (детерминированная, seed 0).

    Возвращает функцию ``_make(rows)``: DataFrame со схемой 2019-01
    (``schema.RAW_COLUMNS`` + ``trip_duration_min`` + ``long_trip``) из ``rows``
    валидных строк и по одной строке-нарушителю на каждое правило очистки.
    """
    return _make_synthetic_df


def _make_synthetic_df(rows: int = 30) -> pd.DataFrame:
    """Детерминированный (seed 0) DataFrame со схемой 2019-01.

    Содержит ``rows`` валидных строк и по одной строке-нарушителю на каждое
    правило очистки. ``long_trip`` вычисляется по 90-му перцентилю длительности
    (как в пайплайне очистки).
    """
    rng = np.random.default_rng(0)
    start = pd.Timestamp("2019-01-01 00:00:00")
    pickup = start + pd.to_timedelta(rng.integers(0, 31 * 24 * 60, rows), unit="min")
    dropoff = pickup + pd.to_timedelta(rng.integers(5, 121, rows), unit="min")

    valid = pd.DataFrame(
        {
            "VendorID": rng.integers(1, 3, rows),
            "tpep_pickup_datetime": pickup,
            "tpep_dropoff_datetime": dropoff,
            "passenger_count": rng.integers(1, 7, rows),
            "trip_distance": np.round(rng.uniform(0.5, 20.0, rows), 2),
            "RatecodeID": np.full(rows, 1),
            "store_and_fwd_flag": np.full(rows, "N"),
            "PULocationID": rng.integers(1, 264, rows),
            "DOLocationID": rng.integers(1, 264, rows),
            "payment_type": np.full(rows, 1),
            "fare_amount": np.round(rng.uniform(5.0, 60.0, rows), 2),
            "extra": np.full(rows, 0.5),
            "mta_tax": np.full(rows, 0.5),
            "tip_amount": np.round(rng.uniform(0.0, 10.0, rows), 2),
            "tolls_amount": np.zeros(rows),
            "improvement_surcharge": np.full(rows, 0.3),
            "total_amount": np.round(rng.uniform(7.0, 70.0, rows), 2),
        }
    )

    df = pd.concat([valid, pd.DataFrame(_violator_rows())], ignore_index=True)
    df["trip_duration_min"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    duration = df["trip_duration_min"]
    threshold = float(np.quantile(duration[(duration > 0) & (duration <= 720)], 0.90))
    df["long_trip"] = (duration >= threshold).astype("int8")
    return df[schema.RAW_COLUMNS + [schema.DURATION_COLUMN, schema.TARGET_COLUMN]]
