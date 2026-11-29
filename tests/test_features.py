"""Тесты построения признаков (src/features/build.py, контракт из брифа A0).

Проверяем состав колонок, корректность временных признаков на известных датах,
отсутствие leakage-колонок и целочисленность локаций.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import schema
from src.features.build import build_features


def _known_rows() -> pd.DataFrame:
    """Две строки с известными датами: вторник и суббота января 2019."""
    return pd.DataFrame(
        {
            "VendorID": [1, 2],
            "tpep_pickup_datetime": pd.to_datetime(["2019-01-01 00:30:00", "2019-01-05 14:00:00"]),
            "tpep_dropoff_datetime": pd.to_datetime(["2019-01-01 01:00:00", "2019-01-05 14:20:00"]),
            "passenger_count": [2, 3],
            "trip_distance": [2.0, 5.0],
            "RatecodeID": [1, 1],
            "store_and_fwd_flag": ["N", "N"],
            "PULocationID": [100, 200],
            "DOLocationID": [101, 201],
            "payment_type": [1, 1],
            "fare_amount": [10.0, 20.0],
            "extra": [0.5, 0.5],
            "mta_tax": [0.5, 0.5],
            "tip_amount": [2.0, 3.0],
            "tolls_amount": [0.0, 0.0],
            "improvement_surcharge": [0.3, 0.3],
            "total_amount": [12.0, 24.0],
            "trip_duration_min": [30.0, 20.0],
            "long_trip": [0, 1],
        }
    )


def test_features_columns_match_schema() -> None:
    """Колонки признаков точно == schema.FEATURE_COLUMNS."""
    frame = _known_rows()
    x, _ = build_features(frame)

    assert list(x.columns) == schema.FEATURE_COLUMNS


def test_features_temporal_values() -> None:
    """Временные признаки на известных датах считаются корректно."""
    frame = _known_rows()
    x, _ = build_features(frame)

    # 2019-01-01 00:30 — вторник (dayofweek=1), не выходной;
    # 2019-01-05 14:00 — суббота (dayofweek=5), выходной.
    assert x["pickup_hour"].tolist() == [0, 14]
    assert x["pickup_dayofweek"].tolist() == [1, 5]
    assert x["is_weekend"].tolist() == [0, 1]


def test_features_no_leakage_columns() -> None:
    """Ни одна leakage-колонка не попадает в признаки."""
    frame = _known_rows()
    x, _ = build_features(frame)

    assert set(x.columns).isdisjoint(set(schema.LEAKAGE_COLUMNS))


def test_features_location_ids_are_integers() -> None:
    """PULocationID / DOLocationID — целочисленные."""
    frame = _known_rows()
    x, _ = build_features(frame)

    assert pd.api.types.is_integer_dtype(x["PULocationID"].dtype)
    assert pd.api.types.is_integer_dtype(x["DOLocationID"].dtype)


def test_features_target_is_long_trip() -> None:
    """y повторяет колонку long_trip."""
    frame = _known_rows()
    _, y = build_features(frame)

    assert np.asarray(y).tolist() == [0, 1]


def test_features_hour_and_dayofweek_ranges() -> None:
    """pickup_hour в [0, 23], pickup_dayofweek в [0, 6], is_weekend в {0, 1}."""
    frame = _known_rows()
    x, _ = build_features(frame)

    assert x["pickup_hour"].between(0, 23).all()
    assert x["pickup_dayofweek"].between(0, 6).all()
    assert x["is_weekend"].isin([0, 1]).all()
