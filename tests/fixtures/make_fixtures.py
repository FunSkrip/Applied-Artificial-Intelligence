"""Генератор фикстур для тестов GX-контракта (ЛР5).

Запуск из корня репозитория::

    python tests/fixtures/make_fixtures.py

Создаёт в ``tests/fixtures/``:
- ``sample_bad.parquet`` — 100–200 строк с заданным набором нарушений;
- ``sample_clean.parquet`` — 100–200 строк без нарушений.

Детерминирован (seed 42), размер каждого файла < 100 КБ.
Ожидаемый набор нарушений ``sample_bad`` зафиксирован в ``tests/test_contract.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FIXTURES_DIR = Path(__file__).resolve().parent
SEED = 42
VALID_ROWS = 140

# Валидная строка-шаблон: нарушается только колонка из списка нарушений.
TEMPLATE = {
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

# Нарушения sample_bad: NaN в датах/дистанции, пассажиры вне [1, 6],
# нулевая дистанция, длительность вне (0, 720], long_trip вне {0, 1}.
VIOLATIONS = [
    {"tpep_pickup_datetime": pd.NaT},
    {"tpep_pickup_datetime": pd.NaT},
    {"tpep_dropoff_datetime": pd.NaT},
    {"trip_distance": np.nan},
    {"passenger_count": 0},
    {"passenger_count": 0},
    {"passenger_count": 9},
    {"trip_distance": 0.0},
    {"trip_distance": 0.0},
    {"trip_duration_min": 0.0},
    {"trip_duration_min": 1000.0},
    {"long_trip": 2},
]


def _valid_rows(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n валидных строк: все правила качества выполнены."""
    start = pd.Timestamp("2019-01-01 00:00:00")
    pickup = start + pd.to_timedelta(rng.integers(0, 31 * 24 * 60, n), unit="min")
    dropoff = pickup + pd.to_timedelta(rng.integers(5, 121, n), unit="min")
    return pd.DataFrame(
        {
            "VendorID": rng.integers(1, 3, n),
            "tpep_pickup_datetime": pickup,
            "tpep_dropoff_datetime": dropoff,
            "passenger_count": rng.integers(1, 7, n),
            "trip_distance": np.round(rng.uniform(0.5, 20.0, n), 2),
            "RatecodeID": np.full(n, 1),
            "store_and_fwd_flag": np.full(n, "N"),
            "PULocationID": rng.integers(1, 264, n),
            "DOLocationID": rng.integers(1, 264, n),
            "payment_type": np.full(n, 1),
            "fare_amount": np.round(rng.uniform(5.0, 60.0, n), 2),
            "extra": np.full(n, 0.5),
            "mta_tax": np.full(n, 0.5),
            "tip_amount": np.round(rng.uniform(0.0, 10.0, n), 2),
            "tolls_amount": np.zeros(n),
            "improvement_surcharge": np.full(n, 0.3),
            "total_amount": np.round(rng.uniform(7.0, 70.0, n), 2),
        }
    )


def _with_duration_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет trip_duration_min и long_trip (порог — 90-й перцентиль)."""
    df["trip_duration_min"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    duration = df["trip_duration_min"]
    threshold = float(np.quantile(duration[(duration > 0) & (duration <= 720)], 0.90))
    df["long_trip"] = (duration >= threshold).astype("int8")
    return df


def _apply_violations(df: pd.DataFrame, offset: int) -> pd.DataFrame:
    """Применяет нарушение к соответствующей строке (после вычисления long_trip)."""
    for i, overrides in enumerate(VIOLATIONS):
        for column, value in overrides.items():
            df.loc[offset + i, column] = value
    return df


def make_sample_bad() -> pd.DataFrame:
    """sample_bad: валидные строки + по строке на каждое нарушение."""
    rng = np.random.default_rng(SEED)
    valid = _valid_rows(VALID_ROWS, rng)
    bad = pd.DataFrame([{**TEMPLATE, **overrides} for overrides in VIOLATIONS])
    df = pd.concat([valid, bad], ignore_index=True)
    df = _with_duration_and_target(df)
    df = _apply_violations(df, offset=VALID_ROWS)
    return df


def make_sample_clean() -> pd.DataFrame:
    """sample_clean: только валидные строки (контракт должен пройти)."""
    rng = np.random.default_rng(SEED)
    df = _valid_rows(150, rng)
    df = _with_duration_and_target(df)
    return df


def main() -> None:
    """Пересоздаёт оба parquet-файла фикстур."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("sample_bad.parquet", make_sample_bad()),
        ("sample_clean.parquet", make_sample_clean()),
    ):
        path = FIXTURES_DIR / name
        frame.to_parquet(path, index=False)
        print(f"{path}: {len(frame)} строк, {path.stat().st_size} байт")


if __name__ == "__main__":
    main()
