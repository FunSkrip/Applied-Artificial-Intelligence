"""Тесты очистки данных (src/data/clean.py, контракт из брифа A0).

Проверяем:
- ``clean_trips`` удаляет ровно строки-нарушители + дубликат;
- ``long_trip`` вычисляется от порога и имеет dtype int8;
- после очистки нет NaN в обязательных колонках и все правила выполнены.
"""

from __future__ import annotations

import pandas as pd

from src.data import schema
from src.data.clean import clean_trips
from src.quality.rules import clean_mask

# Параметры очистки — структура как в params.yaml (секция cleaning).
PARAMS = {
    "cleaning": {
        "max_duration_minutes": 720,
        "min_passenger_count": 1,
        "max_passenger_count": 6,
        "long_trip_quantile": 0.90,
    }
}


def test_clean_removes_exactly_violators_and_duplicate(make_synthetic_df) -> None:
    """Остаются только валидные строки: нарушители и дубликат удалены."""
    df = make_synthetic_df(rows=30)
    duplicate = df.iloc[[0]].copy()
    df = pd.concat([df, duplicate], ignore_index=True)

    clean, threshold = clean_trips(df, PARAMS)

    assert threshold > 0, "порог должен вычисляться из данных"
    assert len(clean) == 30, f"ожидалось 30 валидных строк, осталось {len(clean)}"
    # Сохранились именно валидные строки (проверяем по времени pickup).
    assert set(clean["tpep_pickup_datetime"]) == set(df.iloc[:30]["tpep_pickup_datetime"])


def test_clean_long_trip_from_threshold(make_synthetic_df) -> None:
    """long_trip == (trip_duration_min >= threshold), dtype int8."""
    df = make_synthetic_df(rows=30)
    clean, threshold = clean_trips(df, PARAMS)

    assert str(clean["long_trip"].dtype) == "int8"
    expected = (clean["trip_duration_min"] >= threshold).astype("int8")
    assert clean["long_trip"].equals(expected)


def test_clean_no_nan_in_required_columns(make_synthetic_df) -> None:
    """После очистки нет NaN в обязательных колонках и длительности."""
    df = make_synthetic_df(rows=30)
    clean, _ = clean_trips(df, PARAMS)

    for column in schema.REQUIRED_COLUMNS + [schema.DURATION_COLUMN]:
        assert not clean[column].isna().any(), f"есть NaN в {column}"


def test_clean_all_quality_rules_hold(make_synthetic_df) -> None:
    """После очистки выполняются все правила качества (clean_mask полностью True)."""
    df = make_synthetic_df(rows=30)
    clean, _ = clean_trips(df, PARAMS)

    assert clean_mask(clean).all()


def test_clean_keeps_schema_columns(make_synthetic_df) -> None:
    """Колонки результата содержат исходную схему + длительность + цель."""
    df = make_synthetic_df(rows=10)
    clean, _ = clean_trips(df, PARAMS)

    expected_columns = schema.RAW_COLUMNS + [schema.DURATION_COLUMN, schema.TARGET_COLUMN]
    assert set(expected_columns).issubset(set(clean.columns))


def test_clean_long_trip_balance(make_synthetic_df) -> None:
    """Доля long_trip == 1 около заданного квантиля (0.90 -> ~10%)."""
    df = make_synthetic_df(rows=200)
    clean, _ = clean_trips(df, PARAMS)

    share = float(clean["long_trip"].mean())
    assert 0.0 < share < 0.25, f"доля long_trip = {share:.3f} не похожа на ~10%"
