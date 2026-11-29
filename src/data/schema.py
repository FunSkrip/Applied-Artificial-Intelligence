"""Общие константы и схемы датасета NYC Yellow Taxi (2019-01)."""

from __future__ import annotations

# Исходные колонки набора yellow_tripdata_2019-01 (TLC)
RAW_COLUMNS: list[str] = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
]

# Обязательные для очистки колонки (как в ЛР3)
REQUIRED_COLUMNS: list[str] = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "total_amount",
]

# Производный признак длительности
DURATION_COLUMN: str = "trip_duration_min"

# Целевой признак: длительная поездка (длительность >= 90-го перцентиля).
# Порог вычисляется в пайплайне по положительным длительностям <= max_duration;
# на данных 2019-01 он равен ~25.65 мин (ориентир, не хардкод).
TARGET_COLUMN: str = "long_trip"

# Признаки модели: только данные, известные ДО поездки (антиутечка)
FEATURE_COLUMNS: list[str] = [
    "pickup_hour",
    "pickup_dayofweek",
    "is_weekend",
    "passenger_count",
    "VendorID",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
]
CATEGORICAL_FEATURES: list[str] = [
    "VendorID",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
]
NUMERIC_FEATURES: list[str] = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]

# Колонки, которые нельзя использовать как признаки (целевая утечка / пост-фактум)
LEAKAGE_COLUMNS: list[str] = [
    "trip_distance",
    "trip_duration_min",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "payment_type",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
]
