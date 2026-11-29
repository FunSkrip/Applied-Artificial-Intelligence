"""Построение признаков и запись сплитов train/valid/test.

Признаки берутся СТРОГО из schema.FEATURE_COLUMNS — только данные, известные
ДО поездки (антиутечка). Колонки из schema.LEAKAGE_COLUMNS запрещены.

CLI: python -m src.features.build
Читает data/processed/taxi_clean.parquet, сплитует по времени и пишет
data/features/{train,valid,test}.parquet (признаки + long_trip).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import schema
from src.data.clean import load_params
from src.data.split import split_time

# Корень проекта: src/features/build.py -> parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Строит признаки из schema.FEATURE_COLUMNS и целевой вектор.

    Колонки результата идут ровно в порядке schema.FEATURE_COLUMNS; при
    нарушении контракта выбрасывается AssertionError.

    Возвращает:
        (X, y), где y = long_trip (int8).
    """
    pickup = df["tpep_pickup_datetime"]
    X = pd.DataFrame(index=df.index)
    X["pickup_hour"] = pickup.dt.hour.astype("uint8")
    X["pickup_dayofweek"] = pickup.dt.dayofweek.astype("uint8")
    X["is_weekend"] = (pickup.dt.dayofweek >= 5).astype("uint8")
    X["passenger_count"] = df["passenger_count"].astype("uint8")
    X["VendorID"] = df["VendorID"].astype("int16")
    X["RatecodeID"] = df["RatecodeID"].astype("int16")
    X["store_and_fwd_flag"] = df["store_and_fwd_flag"].astype("category")
    X["PULocationID"] = df["PULocationID"].astype("int16")
    X["DOLocationID"] = df["DOLocationID"].astype("int16")

    # Контракт: только и ровно колонки из FEATURE_COLUMNS
    assert list(X.columns) == schema.FEATURE_COLUMNS, (
        f"Колонки признаков {list(X.columns)} != {schema.FEATURE_COLUMNS}"
    )
    # Антиутечка: колонки из LEAKAGE_COLUMNS в признаках запрещены
    leakage = set(X.columns) & set(schema.LEAKAGE_COLUMNS)
    assert not leakage, f"В признаках обнаружены утечки: {sorted(leakage)}"

    y = df[schema.TARGET_COLUMN].astype("int8")
    return X, y


def main() -> None:
    """CLI: читает очищенные данные, сплитует, пишет признаки в data/features/."""
    params = load_params(PROJECT_ROOT / "params.yaml")
    data = params["data"]
    split = params["split"]

    clean_path = PROJECT_ROOT / data["processed_path"]
    features_dir = PROJECT_ROOT / data["features_dir"]

    df = pd.read_parquet(clean_path)
    train, valid, test = split_time(
        df, valid_frac=split["valid_frac"], test_frac=split["test_frac"]
    )
    del df  # не держим лишних копий в памяти

    features_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        X, y = build_features(part)
        out = X.copy()
        out[schema.TARGET_COLUMN] = y
        out.to_parquet(features_dir / f"{name}.parquet", index=False)
        class_share = float(y.mean()) * 100
        print(f"{name}: строк={len(out)}, long_trip=1 доля={class_share:.2f}%")
    print(f"Колонки фич: {schema.FEATURE_COLUMNS}")
    print(f"Файлы записаны в {features_dir}")


if __name__ == "__main__":
    main()
