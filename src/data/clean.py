"""Очистка сырых данных NYC Yellow Taxi (2019-01) и расчёт порога long_trip.

Повторяет пайплайн ЛР3 (src/prepare.py):
    1. drop_duplicates();
    2. tpep_* -> datetime (errors="coerce"), производная trip_duration_min;
    3. inf -> NaN в числовых колонках;
    4. dropna по REQUIRED_COLUMNS + trip_duration_min;
    5. порог по 0 < trip_duration_min <= max_duration ДО фильтрации по маске;
    6. фильтрация по clean_mask() из src/quality/rules.py;
    7. long_trip = (trip_duration_min >= threshold).astype("int8"), reset_index.

CLI: python -m src.data.clean
Читает params.yaml, пишет data/processed/taxi_clean.parquet и
data/processed/meta.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data import schema
from src.quality.rules import clean_mask

# Корень проекта: src/data/clean.py -> parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Числовые колонки, в которых inf заменяем на NaN (как в ЛР3)
NUMERIC_COLS = [
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "total_amount",
    schema.DURATION_COLUMN,
]

# Колонки, приводимые к int16 для экономии памяти
INT16_COLS = ["VendorID", "RatecodeID", "payment_type", "PULocationID", "DOLocationID"]


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Читает параметры пайплайна из params.yaml."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_raw(path: str | Path) -> pd.DataFrame:
    """Читает сырой parquet, приводит tpep_* к datetime и считает длительность.

    Параметры:
        path: путь к сырому parquet.

    Возвращает:
        DataFrame с добавленной колонкой trip_duration_min (минуты).
    """
    df = pd.read_parquet(path)
    for col in ("tpep_pickup_datetime", "tpep_dropoff_datetime"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df[schema.DURATION_COLUMN] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    return df


def clean_trips(df: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, float]:
    """Очищает данные строго по шагам ЛР3 и возвращает (df, threshold).

    Порог long_trip вычисляется ДО фильтрации по маске качества — по
    значениям длительности 0 < trip_duration_min <= max_duration_minutes.
    """
    cleaning = params["cleaning"]

    # 1. Дубликаты
    df = df.drop_duplicates()

    # 2. inf -> NaN (должно идти до dropna, иначе inf проскочит в маску)
    df[NUMERIC_COLS] = df[NUMERIC_COLS].replace([np.inf, -np.inf], np.nan)

    # 3. Строки без обязательных колонок или длительности
    df = df.dropna(subset=schema.REQUIRED_COLUMNS + [schema.DURATION_COLUMN])

    # 4. Порог ДО фильтрации по маске (как в ЛР3)
    max_duration = cleaning["max_duration_minutes"]
    valid_duration = df.loc[
        (df[schema.DURATION_COLUMN] > 0) & (df[schema.DURATION_COLUMN] <= max_duration),
        schema.DURATION_COLUMN,
    ]
    if valid_duration.empty:
        raise ValueError("Нет корректных значений длительности для расчёта порога.")
    threshold = float(valid_duration.quantile(cleaning["long_trip_quantile"]))

    # 5. Маска качества из src/quality/rules.py
    df = df[clean_mask(df)]

    # 6. Целевой признак и сброс индекса
    df = df.copy()
    df[schema.TARGET_COLUMN] = (df[schema.DURATION_COLUMN] >= threshold).astype("int8")
    df = df.reset_index(drop=True)

    # 7. Компактные типы для экономии памяти
    for col in INT16_COLS:
        if col in df.columns:
            df[col] = df[col].astype("int16")
    df["passenger_count"] = df["passenger_count"].astype("uint8")
    df["store_and_fwd_flag"] = df["store_and_fwd_flag"].astype("category")

    return df, threshold


def _meta_json(
    threshold: float, rows_raw: int, rows_clean: int, class_counts: dict[str, int]
) -> dict[str, Any]:
    """Собирает словарь для data/processed/meta.json."""
    removed_pct = round((1 - rows_clean / rows_raw) * 100, 4) if rows_raw else 0.0
    class_pct = {str(k): round(v / rows_clean * 100, 4) for k, v in class_counts.items()}
    return {
        "threshold": round(threshold, 4),
        "rows_raw": rows_raw,
        "rows_clean": rows_clean,
        "removed_pct": removed_pct,
        "class_counts": class_counts,
        "class_pct": class_pct,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> None:
    """CLI: читает params.yaml, чистит данные, пишет parquet и meta.json."""
    params = load_params(PROJECT_ROOT / "params.yaml")
    data = params["data"]

    raw_path = PROJECT_ROOT / data["raw_path"]
    processed_path = PROJECT_ROOT / data["processed_path"]
    meta_path = PROJECT_ROOT / data["meta_path"]

    df = load_raw(raw_path)
    rows_raw = len(df)

    clean_df, threshold = clean_trips(df, params)
    del df  # не держим лишних копий в памяти

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(processed_path, index=False)

    class_counts = {
        str(k): int(v) for k, v in clean_df[schema.TARGET_COLUMN].value_counts().items()
    }
    meta = _meta_json(threshold, rows_raw, len(clean_df), class_counts)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(f"Строк до очистки: {rows_raw}")
    print(f"Строк после очистки: {len(clean_df)}")
    print(f"Удалено: {meta['removed_pct']}%")
    print(f"Порог long_trip: {meta['threshold']} мин")
    print(f"Баланс классов: {class_counts}")
    print(f"Результаты: {processed_path} и {meta_path}")


if __name__ == "__main__":
    main()
