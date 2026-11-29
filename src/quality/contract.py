"""Контракт качества данных на Great Expectations (повторяет ЛР2).

Используется Core 1.x API GX:
- ``gx.get_context(mode="ephemeral")``;
- pandas data source → dataframe asset → batch definition whole dataframe;
- прогон проверок по одной через ``batch.validate(expectation)``.

Список проверок тот же, что в ЛР2: наличие ключевых колонок,
отсутствие NULL, диапазоны значений и целевой признак ``long_trip`` в {0, 1}.
"""

from __future__ import annotations

from typing import Any

import great_expectations as gx
import pandas as pd


def build_expectations() -> list[Any]:
    """Список expectation-объектов контракта (как в ЛР2).

    - ExpectColumnToExist x2: ``tpep_pickup_datetime``, ``tpep_dropoff_datetime``;
    - ExpectColumnValuesToNotBeNull x3: обе даты + ``trip_distance``;
    - ``passenger_count`` между 1 и 6;
    - ``trip_distance`` > 0 (``min_value=0, strict_min=True``);
    - ``trip_duration_min`` в (0, 720] (``strict_min=True``);
    - ``long_trip`` между 0 и 1 и в множестве {0, 1}.
    """
    exp = gx.expectations
    return [
        exp.ExpectColumnToExist(column="tpep_pickup_datetime"),
        exp.ExpectColumnToExist(column="tpep_dropoff_datetime"),
        exp.ExpectColumnValuesToNotBeNull(column="tpep_pickup_datetime"),
        exp.ExpectColumnValuesToNotBeNull(column="tpep_dropoff_datetime"),
        exp.ExpectColumnValuesToNotBeNull(column="trip_distance"),
        exp.ExpectColumnValuesToBeBetween(column="passenger_count", min_value=1, max_value=6),
        exp.ExpectColumnValuesToBeBetween(column="trip_distance", min_value=0, strict_min=True),
        exp.ExpectColumnValuesToBeBetween(
            column="trip_duration_min", min_value=0, strict_min=True, max_value=720
        ),
        exp.ExpectColumnValuesToBeBetween(column="long_trip", min_value=0, max_value=1),
        exp.ExpectColumnValuesToBeInSet(column="long_trip", value_set=[0, 1]),
    ]


def _describe(expectation: Any) -> str:
    """Краткое описание expectation для отчёта: «ТипExpectation:колонка»."""
    kind = type(expectation).__name__
    column = getattr(expectation, "column", None)
    return f"{kind}:{column}" if column is not None else kind


def validate(df: pd.DataFrame) -> dict[str, Any]:
    """Прогоняет контракт на DataFrame через GX и возвращает сводку.

    Результат: ``{"success": bool, "failed": [...], "total_rows": int}``, где каждый
    элемент ``failed`` — ``{"expectation", "unexpected_count", "unexpected_percent"}``.
    Проверки выполняются реальным прогоном GX (не заглушка).
    """
    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas(name="taxi_source")
    data_asset = data_source.add_dataframe_asset(name="taxi_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("taxi_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    failed: list[dict[str, Any]] = []
    for expectation in build_expectations():
        result = batch.validate(expectation)
        if not result.success:
            details = result.result or {}
            failed.append(
                {
                    "expectation": _describe(expectation),
                    "unexpected_count": int(details.get("unexpected_count", 0)),
                    "unexpected_percent": float(details.get("unexpected_percent", 0.0)),
                }
            )
    return {"success": not failed, "failed": failed, "total_rows": len(df)}
