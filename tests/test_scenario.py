"""Тесты стресс-сценариев ЛР8 (scripts/simulate_drift.py) без сети.

Проверяются чистые функции: восстановление даты-времени из признаков,
детерминированность сдвигов, правила concept_drift и label_noise, разбор
ответов Prometheus и нормализация статуса CT. Сервисы и HTTP не нужны.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from scripts.simulate_drift import (
    BASE_PICKUP_DATE,
    build_trip_payload,
    concept_label,
    ct_run_completed,
    ct_run_identity,
    extract_ct_run,
    is_new_ct_run,
    label_noise_indices,
    monitor_field,
    monitor_summary,
    parse_prometheus_alerts,
    parse_prometheus_query,
    parse_prometheus_value,
    pickup_datetime,
    prepare_samples,
)


def _row(**overrides: Any) -> dict[str, Any]:
    """Валидная строка признаков датасета с возможностью переопределения."""
    row: dict[str, Any] = {
        "pickup_hour": 10,
        "pickup_dayofweek": 0,
        "is_weekend": 0,
        "passenger_count": 2,
        "VendorID": 1,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 43,
        "DOLocationID": 161,
        "long_trip": 0,
    }
    row.update(overrides)
    return row


def test_pickup_datetime_matches_features() -> None:
    """Дата-время восстанавливает те же день недели, час и is_weekend."""
    for day in range(7):
        for hour in (0, 5, 12, 23):
            moment = pickup_datetime(day, hour)
            assert moment.weekday() == day
            assert moment.hour == hour
            assert moment.date() >= BASE_PICKUP_DATE.date()
            assert int(day >= 5) == int(moment.weekday() >= 5)


def test_build_trip_payload_is_consistent() -> None:
    """Payload содержит ровно поля TripRequest, а datetime согласован с признаками."""
    row = _row(
        pickup_hour=23,
        pickup_dayofweek=6,
        is_weekend=1,
        passenger_count=3,
        VendorID=2,
        RatecodeID=2,
        store_and_fwd_flag="Y",
        PULocationID=132,
        DOLocationID=229,
    )
    payload = build_trip_payload(row)

    assert set(payload) == {
        "VendorID",
        "tpep_pickup_datetime",
        "passenger_count",
        "PULocationID",
        "DOLocationID",
        "RatecodeID",
        "store_and_fwd_flag",
    }
    moment = datetime.fromisoformat(payload["tpep_pickup_datetime"])
    assert moment.weekday() == 6
    assert moment.hour == 23
    assert int(moment.weekday() >= 5) == 1
    assert payload["passenger_count"] == 3
    assert payload["VendorID"] == 2
    assert payload["store_and_fwd_flag"] == "Y"


def test_build_trip_payload_rejects_invalid_hour() -> None:
    """Некорректный час признака — явная ошибка, а не молчаливый сдвиг."""
    with pytest.raises(ValueError, match="pickup_hour"):
        build_trip_payload(_row(pickup_hour=24))


def test_data_drift_is_deterministic_and_strong() -> None:
    """Сдвиг data_drift: час +8, зоны 132/230, 80 % пассажиров = 1."""
    rows = [
        _row(pickup_hour=20, pickup_dayofweek=1, PULocationID=10, passenger_count=3),
        *[
            _row(
                pickup_hour=15,
                pickup_dayofweek=1,
                PULocationID=20 + number,
                DOLocationID=30 + number,
                passenger_count=4,
                long_trip=number % 2,
            )
            for number in range(9)
        ],
    ]

    first = prepare_samples(rows, "data_drift", seed=42)
    second = prepare_samples(rows, "data_drift", seed=999)

    assert first == second
    assert [
        datetime.fromisoformat(sample.payload["tpep_pickup_datetime"]).hour for sample in first
    ] == [4, *([23] * 9)]
    assert all(sample.payload["PULocationID"] == 132 for sample in first)
    assert all(sample.payload["DOLocationID"] == 230 for sample in first)
    assert sum(sample.payload["passenger_count"] == 1 for sample in first) == 8
    assert [sample.feedback_label for sample in first] == [sample.true_label for sample in first]


def test_concept_drift_keeps_features_and_uses_new_rule() -> None:
    """concept_drift не меняет признаки, но считает новую метку."""
    rows = [
        _row(pickup_hour=23, PULocationID=43, long_trip=0),
        _row(pickup_hour=10, PULocationID=132, long_trip=0),
        _row(pickup_hour=10, PULocationID=43, long_trip=1),
        _row(pickup_hour=17, PULocationID=138, long_trip=1),
    ]
    samples = prepare_samples(rows, "concept_drift", seed=42)

    assert [sample.true_label for sample in samples] == [0, 0, 1, 1]
    assert [sample.feedback_label for sample in samples] == [1, 1, 0, 1]
    assert [sample.payload["PULocationID"] for sample in samples] == [43, 132, 43, 138]
    assert [
        datetime.fromisoformat(sample.payload["tpep_pickup_datetime"]).hour for sample in samples
    ] == [23, 10, 10, 17]


def test_normal_keeps_features_and_labels() -> None:
    """normal-сценарий не искажает ни признаки, ни feedback-метку."""
    rows = [
        _row(pickup_hour=9, PULocationID=43, long_trip=0),
        _row(pickup_hour=21, PULocationID=132, long_trip=1),
    ]
    samples = prepare_samples(rows, "normal", seed=42)

    assert [sample.payload["PULocationID"] for sample in samples] == [43, 132]
    assert [
        datetime.fromisoformat(sample.payload["tpep_pickup_datetime"]).hour for sample in samples
    ] == [9, 21]
    assert [sample.feedback_label for sample in samples] == [0, 1]
    assert [sample.feedback_label for sample in samples] == [
        sample.true_label for sample in samples
    ]


def test_concept_label_boundaries() -> None:
    """Правило новой концепции: 18–23 включительно или аэропортовая зона."""
    assert concept_label(_row(pickup_hour=17, PULocationID=43)) == 0
    assert concept_label(_row(pickup_hour=18, PULocationID=43)) == 1
    assert concept_label(_row(pickup_hour=23, PULocationID=43)) == 1
    assert concept_label(_row(pickup_hour=0, PULocationID=43)) == 0
    for zone in (132, 138, 230):
        assert concept_label(_row(pickup_hour=10, PULocationID=zone)) == 1


def test_label_noise_flips_exactly_30_percent() -> None:
    """label_noise инвертирует ровно 30 % меток и воспроизводится по seed."""
    rows = [_row(long_trip=number % 2, pickup_hour=number % 24) for number in range(1000)]
    expected_indices = label_noise_indices(1000, seed=42, share=0.3)

    samples = prepare_samples(rows, "label_noise", seed=42)
    repeated = prepare_samples(rows, "label_noise", seed=42)

    assert samples == repeated
    assert len(expected_indices) == 300
    flipped = {sample.index for sample in samples if sample.feedback_label != sample.true_label}
    assert flipped == expected_indices
    assert all(sample.feedback_label in (0, 1) for sample in samples)
    assert all(sample.payload["PULocationID"] == 43 for sample in samples)


def test_label_noise_is_empty_for_zero_rows() -> None:
    """Пустой сценарий не падает и не выбирает индексы."""
    assert label_noise_indices(0, seed=1) == set()


def test_parse_prometheus_query_and_value() -> None:
    """Разбор стандартного vector-ответа Prometheus."""
    payload = {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [
                {
                    "metric": {"__name__": "nyc_taxi_drift_share"},
                    "value": [1700000000.5, "0.42"],
                }
            ],
        },
    }

    parsed = parse_prometheus_query(payload)
    assert len(parsed) == 1
    assert parsed[0]["metric"]["__name__"] == "nyc_taxi_drift_share"
    assert parsed[0]["value"] == pytest.approx(0.42)
    assert parsed[0]["timestamp"] == pytest.approx(1700000000.5)
    assert parse_prometheus_value(payload) == pytest.approx(0.42)


def test_parse_prometheus_empty_and_invalid() -> None:
    """Пустые и некорректные ответы дают None/пустой список без исключений."""
    assert parse_prometheus_query(None) == []
    assert parse_prometheus_value({"status": "success", "data": {"result": []}}) is None
    assert parse_prometheus_value({"status": "error"}) is None
    bad = {"data": {"result": [{"metric": {}, "value": ["bad", "NaN"]}]}}
    parsed = parse_prometheus_query(bad)
    assert parsed[0]["timestamp"] is None
    assert parsed[0]["value"] != parsed[0]["value"]  # NaN
    assert parse_prometheus_alerts(None) == []


def test_parse_prometheus_alerts() -> None:
    """Из алертов Prometheus берутся name/state/activeAt и severity."""
    payload = {
        "status": "success",
        "data": {
            "alerts": [
                {
                    "labels": {
                        "alertname": "DatasetDriftDetected",
                        "severity": "warning",
                    },
                    "annotations": {"summary": "drift"},
                    "state": "firing",
                    "activeAt": "2026-12-10T10:00:00Z",
                    "value": "1e+00",
                }
            ]
        },
    }

    alerts = parse_prometheus_alerts(payload)
    assert len(alerts) == 1
    assert alerts[0]["name"] == "DatasetDriftDetected"
    assert alerts[0]["state"] == "firing"
    assert alerts[0]["activeAt"] == "2026-12-10T10:00:00Z"
    assert alerts[0]["severity"] == "warning"


def test_extract_ct_run_flat_and_nested() -> None:
    """Нормализация плоского и вложенного ответа CT /status."""
    flat_payload = {
        "timestamp": "2026-12-10T10:00:05+00:00",
        "trigger": "DatasetDriftDetected",
        "status": "promoted",
        "decision": "promoted",
        "reason": "gate passed",
        "metrics": {"candidate": {"roc_auc": 0.91}},
        "versions": {"candidate": "ct-1", "production": "old"},
    }
    flat = extract_ct_run(flat_payload)
    assert flat["status"] == "promoted"
    assert flat["decision"] == "promoted"
    assert flat["metrics"]["candidate"]["roc_auc"] == pytest.approx(0.91)
    assert flat["versions"]["candidate"] == "ct-1"

    nested = extract_ct_run({"last_run": flat_payload})
    assert nested["status"] == "promoted"
    assert nested["timestamp"] == flat_payload["timestamp"]
    assert extract_ct_run(None) == {}


def test_ct_run_completion_and_newness() -> None:
    """Терминальные статусы и отличие нового прогона от baseline."""
    started_at = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
    old_run = {
        "timestamp": (started_at - timedelta(hours=1)).isoformat(),
        "status": "skipped",
    }
    new_running = {
        "timestamp": (started_at + timedelta(seconds=30)).isoformat(),
        "status": "running",
    }
    new_promoted = {**new_running, "status": "promoted"}

    assert not ct_run_completed(extract_ct_run(new_running))
    assert ct_run_completed(extract_ct_run(new_promoted))
    assert not ct_run_completed(extract_ct_run({"status": "idle"}))

    old_identity = ct_run_identity(extract_ct_run(old_run))
    assert is_new_ct_run(extract_ct_run(new_running), old_identity, started_at)
    assert not is_new_ct_run(extract_ct_run(old_run), old_identity, started_at)
    pre_start_run = {
        "timestamp": (started_at - timedelta(minutes=5)).isoformat(),
        "status": "promoted",
    }
    assert not is_new_ct_run(extract_ct_run(pre_start_run), None, started_at)


def test_monitor_summary_supports_nested_status() -> None:
    """Поля monitor /status находятся и в плоском, и во вложенном ответе."""
    flat = {"drift_share": 0.4, "dataset_drift": True, "labeled_rows": 900}
    assert monitor_summary(flat) == {
        "drift_share": 0.4,
        "dataset_drift": True,
        "labeled_rows": 900,
        "window_rows": None,
    }

    nested = {
        "latest": {
            "drift": {"drift_share": 0.55, "dataset_drift": 1},
            "window": {"window_rows": 1000, "labeled_rows": 850},
        }
    }
    summary = monitor_summary(nested)
    assert summary["drift_share"] == pytest.approx(0.55)
    assert summary["dataset_drift"] == 1
    assert summary["window_rows"] == 1000
    assert summary["labeled_rows"] == 850
    assert monitor_field(flat, "missing") is None
