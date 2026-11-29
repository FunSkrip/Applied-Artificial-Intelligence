"""Тесты GX-контракта качества данных (src/quality/contract.py).

Фикстуры ``sample_bad.parquet`` и ``sample_clean.parquet`` генерируются
скриптом ``tests/fixtures/make_fixtures.py`` (seed 42, 100–200 строк, < 100 КБ).
Ожидаемый набор нарушений ``sample_bad`` зафиксирован здесь.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.quality.contract import build_expectations, validate

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

# Набор нарушений sample_bad.parquet (согласован с make_fixtures.py).
# Ключ — описание expectation из validate(); значение — unexpected_count.
EXPECTED_FAILED_BAD = {
    "ExpectColumnValuesToNotBeNull:tpep_pickup_datetime": 2,
    "ExpectColumnValuesToNotBeNull:tpep_dropoff_datetime": 1,
    "ExpectColumnValuesToNotBeNull:trip_distance": 1,
    "ExpectColumnValuesToBeBetween:passenger_count": 3,
    "ExpectColumnValuesToBeBetween:trip_distance": 2,
    "ExpectColumnValuesToBeBetween:trip_duration_min": 2,
    "ExpectColumnValuesToBeBetween:long_trip": 1,
    "ExpectColumnValuesToBeInSet:long_trip": 1,
}


def test_fixtures_exist_and_are_small() -> None:
    """Фикстуры на месте и меньше 100 КБ."""
    for name in ("sample_bad.parquet", "sample_clean.parquet"):
        path = FIXTURES_DIR / name
        assert path.exists(), f"нет фикстуры {path}"
        assert path.stat().st_size < 100_000, f"{name} слишком большой"


def test_fixtures_row_count() -> None:
    """В фикстурах 100–200 строк (по условию ЛР5)."""
    for name in ("sample_bad.parquet", "sample_clean.parquet"):
        frame = pd.read_parquet(FIXTURES_DIR / name)
        assert 100 <= len(frame) <= 200, f"{name}: {len(frame)} строк"


def test_build_expectations_count() -> None:
    """Список проверок контракта — 10 expectation-объектов (как в ЛР2)."""
    expectations = build_expectations()
    assert len(expectations) == 10
    assert all(getattr(exp, "column", None) for exp in expectations)


def test_validate_sample_bad() -> None:
    """На «плохом» наборе validate() возвращает success=False и ожидаемые failed."""
    frame = pd.read_parquet(FIXTURES_DIR / "sample_bad.parquet")
    result = validate(frame)

    assert result["success"] is False
    assert result["total_rows"] == len(frame)
    assert isinstance(result["failed"], list) and result["failed"]

    got = {item["expectation"]: item["unexpected_count"] for item in result["failed"]}
    assert got == EXPECTED_FAILED_BAD

    for item in result["failed"]:
        assert item["unexpected_count"] > 0
        assert isinstance(item["unexpected_percent"], float)
        assert 0.0 < item["unexpected_percent"] <= 100.0


def test_validate_sample_clean() -> None:
    """На «чистом» наборе validate() возвращает success=True без failed."""
    frame = pd.read_parquet(FIXTURES_DIR / "sample_clean.parquet")
    result = validate(frame)

    assert result["success"] is True
    assert result["failed"] == []
    assert result["total_rows"] == len(frame)


def test_validate_empty_dataframe() -> None:
    """Пустой DataFrame с нужными колонками не должен падать."""
    clean = pd.read_parquet(FIXTURES_DIR / "sample_clean.parquet")
    empty = clean.iloc[:0].copy()
    result = validate(empty)
    assert result["total_rows"] == 0
