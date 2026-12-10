"""Стресс-сценарии ЛР8 и сбор доказательств для API, monitor, CT и Prometheus.

Скрипт формирует синтетический поток поездок из ``data/features/valid.parquet``
(запасной вариант — ``test.parquet``), отправляет его в ``POST /predict`` и
``POST /feedback`` и наблюдает за реакцией стенда:

* ``data_drift`` — сильный ковариатный сдвиг: час +8, зоны 132/230, у 80 %
  строк ``passenger_count=1``; исходная метка сохраняется;
* ``concept_drift`` — признаки не меняются, но feedback-метка считается по
  новой концепции «вечер (18–23) или аэропортовая зона {132,138,230}»;
* ``label_noise`` — признаки не меняются, 30 % меток инвертируются (seed);
* ``normal`` — контрольный поток без искажений (baseline-снимок).

Перед отправкой и после ожидания снимаются снимки ``/model-info``,
``/status`` monitor и CT, значений Prometheus и списка алертов. Результат
пишется в JSON (по умолчанию ``reports/lab8_scenario.json``). Таймаут не
является ошибкой: evidence сохраняется со ``status="timeout"``.

Запуск::

    python scripts/simulate_drift.py --scenario normal --n 1500 --no-wait
    python scripts/simulate_drift.py --scenario data_drift
    python scripts/simulate_drift.py --scenario concept_drift --timeout 240
    python scripts/simulate_drift.py --scenario label_noise --no-wait
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

LOGGER = logging.getLogger("simulate_drift")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES_DIR = PROJECT_ROOT / "data" / "features"
DEFAULT_OUTPUT = Path("reports/lab8_scenario.json")

# Базовая дата — понедельник, поэтому pickup_dayofweek совпадает с weekday().
BASE_PICKUP_DATE = datetime(2019, 1, 7)
SCENARIOS = ("data_drift", "concept_drift", "label_noise", "normal")
TERMINAL_CT_STATUSES = frozenset({"promoted", "rejected", "failed", "skipped"})
CONCEPT_AIRPORT_ZONES = frozenset({132, 138, 230})

FEATURE_COLUMNS = (
    "pickup_hour",
    "pickup_dayofweek",
    "is_weekend",
    "passenger_count",
    "VendorID",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
)
TARGET_COLUMN = "long_trip"
DATASET_COLUMNS = (*FEATURE_COLUMNS, TARGET_COLUMN)

PROMETHEUS_METRICS = (
    "nyc_taxi_drift_share",
    "nyc_taxi_dataset_drift",
    "nyc_taxi_prediction_drift",
    "nyc_taxi_model_roc_auc",
    "nyc_taxi_model_f1",
    "nyc_taxi_quality_available",
)

DEFAULT_HTTP_TIMEOUT = 10.0
POLL_SECONDS = 5.0
MAX_ERRORS = 50


@dataclass(frozen=True)
class ScenarioSample:
    """Одна поездка сценария: payload API, исходная и feedback-метка."""

    index: int
    payload: dict[str, Any]
    true_label: int
    feedback_label: int


def utc_now() -> str:
    """Текущее время в UTC в формате ISO8601."""
    return datetime.now(timezone.utc).isoformat()


def pickup_datetime(pickup_dayofweek: int, pickup_hour: int) -> datetime:
    """Восстанавливает дату-время посадки из дня недели и часа.

    Базовая дата 2019-01-07 — понедельник, поэтому при обратном разборе API
    получит те же ``pickup_dayofweek``, ``pickup_hour`` и ``is_weekend``.
    """
    day = int(pickup_dayofweek)
    hour = int(pickup_hour)
    if not 0 <= day <= 6:
        raise ValueError(f"pickup_dayofweek вне диапазона 0..6: {day}")
    if not 0 <= hour <= 23:
        raise ValueError(f"pickup_hour вне диапазона 0..23: {hour}")
    return BASE_PICKUP_DATE + timedelta(days=day, hours=hour)


def build_trip_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Строит JSON-payload TripRequest из строки признаков датасета."""
    pickup = pickup_datetime(row["pickup_dayofweek"], row["pickup_hour"])
    return {
        "VendorID": int(row["VendorID"]),
        "tpep_pickup_datetime": pickup.isoformat(),
        "passenger_count": int(row["passenger_count"]),
        "PULocationID": int(row["PULocationID"]),
        "DOLocationID": int(row["DOLocationID"]),
        "RatecodeID": int(row["RatecodeID"]),
        "store_and_fwd_flag": str(row["store_and_fwd_flag"]),
    }


def concept_label(row: dict[str, Any]) -> int:
    """Новая концепция длительной поездки: вечер или аэропортовая зона."""
    hour = int(row["pickup_hour"])
    pu_location = int(row["PULocationID"])
    return int(18 <= hour <= 23 or pu_location in CONCEPT_AIRPORT_ZONES)


def label_noise_indices(n: int, seed: int = 42, share: float = 0.3) -> set[int]:
    """Индексы строк, у которых нужно инвертировать метку (детерминированно)."""
    if n <= 0:
        return set()
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share вне диапазона 0..1: {share}")
    count = min(n, round(n * share))
    return set(random.Random(seed).sample(range(n), count))


def prepare_samples(
    rows: list[dict[str, Any]],
    scenario: str,
    seed: int = 42,
) -> list[ScenarioSample]:
    """Применяет сценарий к строкам датасета и возвращает samples для отправки."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Неизвестный сценарий: {scenario}")

    noisy_indices = label_noise_indices(len(rows), seed) if scenario == "label_noise" else set()
    samples: list[ScenarioSample] = []

    for index, row in enumerate(rows):
        true_label = int(row[TARGET_COLUMN])
        if true_label not in (0, 1):
            raise ValueError(f"long_trip должен быть 0/1, получено {true_label}")

        if scenario == "data_drift":
            drifted = dict(row)
            drifted["pickup_hour"] = (int(row["pickup_hour"]) + 8) % 24
            drifted["PULocationID"] = 132
            drifted["DOLocationID"] = 230
            # Ровно 80 % строк (4 из каждых 5) получают passenger_count=1.
            if index % 5 != 0:
                drifted["passenger_count"] = 1
            samples.append(
                ScenarioSample(
                    index=index,
                    payload=build_trip_payload(drifted),
                    true_label=true_label,
                    feedback_label=true_label,
                )
            )
        elif scenario == "concept_drift":
            samples.append(
                ScenarioSample(
                    index=index,
                    payload=build_trip_payload(row),
                    true_label=true_label,
                    feedback_label=concept_label(row),
                )
            )
        elif scenario == "normal":
            samples.append(
                ScenarioSample(
                    index=index,
                    payload=build_trip_payload(row),
                    true_label=true_label,
                    feedback_label=true_label,
                )
            )
        else:
            feedback_label = 1 - true_label if index in noisy_indices else true_label
            samples.append(
                ScenarioSample(
                    index=index,
                    payload=build_trip_payload(row),
                    true_label=true_label,
                    feedback_label=feedback_label,
                )
            )

    return samples


def load_feature_rows(
    n: int,
    seed: int = 42,
    features_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Читает ``valid.parquet`` (fallback ``test.parquet``) и сэмплирует n строк."""
    directory = Path(features_dir) if features_dir is not None else DEFAULT_FEATURES_DIR
    candidates = (directory / "valid.parquet", directory / "test.parquet")
    path = next((item for item in candidates if item.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "Не найден ни valid.parquet, ни test.parquet в "
            f"{directory}. Сначала постройте признаки (python -m src.features.build)."
        )

    frame = pd.read_parquet(path, columns=list(DATASET_COLUMNS))
    if frame.empty:
        raise ValueError(f"Файл признаков пуст: {path}")

    # Оставляем только строки, которые пройдут TripRequest API: в очищенном
    # датасете встречаются VendorID=4 и зоны 264/265, а схема API их отвергает.
    frame = frame[
        frame["VendorID"].isin([1, 2])
        & frame["passenger_count"].between(1, 6)
        & frame["RatecodeID"].between(1, 6)
        & frame["PULocationID"].between(1, 263)
        & frame["DOLocationID"].between(1, 263)
    ].reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"После фильтрации валидных для API строк не осталось: {path}")

    take = min(int(n), len(frame))
    sampled = frame.sample(n=take, random_state=seed).reset_index(drop=True)
    rows = sampled.to_dict(orient="records")
    LOGGER.info("Данные: %s, строк=%d, сэмпл=%d (seed=%d)", path, len(frame), take, seed)
    return rows, path


def parse_prometheus_query(payload: Any) -> list[dict[str, Any]]:
    """Разбирает ответ ``/api/v1/query`` в список metric/value/timestamp."""
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    result = data.get("result")
    if not isinstance(result, list):
        return []

    parsed: list[dict[str, Any]] = []
    for item in result:
        if not isinstance(item, dict):
            continue
        metric = item.get("metric")
        metric = dict(metric) if isinstance(metric, dict) else {}
        timestamp: float | None = None
        value: float | None = None
        pair = item.get("value")
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            timestamp = _as_float(pair[0])
            value = _as_float(pair[1])
        parsed.append({"metric": metric, "value": value, "timestamp": timestamp})
    return parsed


def parse_prometheus_value(payload: Any) -> float | None:
    """Возвращает значение первого вектора Prometheus (или None)."""
    parsed = parse_prometheus_query(payload)
    return parsed[0]["value"] if parsed else None


def parse_prometheus_alerts(payload: Any) -> list[dict[str, Any]]:
    """Разбирает ``/api/v1/alerts`` в список name/state/activeAt (+метаданные)."""
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    alerts = data.get("alerts")
    if not isinstance(alerts, list):
        return []

    parsed: list[dict[str, Any]] = []
    for alert in alerts:
        if not isinstance(alert, dict):
            continue
        labels = alert.get("labels")
        labels = labels if isinstance(labels, dict) else {}
        parsed.append(
            {
                "name": str(labels.get("alertname") or alert.get("name") or ""),
                "state": str(alert.get("state") or ""),
                "activeAt": alert.get("activeAt"),
                "severity": labels.get("severity"),
                "value": alert.get("value"),
            }
        )
    return parsed


def extract_ct_run(payload: Any) -> dict[str, Any]:
    """Нормализует ответ ``GET /status`` CT (плоский или вложенный last_run)."""
    if not isinstance(payload, dict):
        return {}
    run = payload
    for key in ("last_run", "latest_run", "run", "current"):
        nested = payload.get(key)
        if isinstance(nested, dict) and nested:
            run = nested
            break

    status_value = run.get("status")
    if status_value is None:
        status_value = run.get("result")
    if isinstance(status_value, dict):
        status_value = status_value.get("status") or status_value.get("result")

    decision = run.get("decision")
    if isinstance(decision, dict):
        decision = decision.get("decision") or decision.get("status")

    status = str(status_value).lower() if status_value not in (None, "") else None
    decision_value = decision if decision not in (None, "") else status
    return {
        "timestamp": run.get("timestamp") or run.get("started_at") or run.get("finished_at"),
        "trigger": run.get("trigger"),
        "status": status,
        "decision": str(decision_value).lower() if decision_value is not None else None,
        "reason": run.get("reason"),
        "metrics": run.get("metrics") if isinstance(run.get("metrics"), dict) else {},
        "versions": run.get("versions") if isinstance(run.get("versions"), dict) else {},
        "rows": run.get("rows") if isinstance(run.get("rows"), dict) else {},
        "promotion": run.get("promotion"),
    }


def ct_run_identity(run: dict[str, Any]) -> tuple[Any, ...] | None:
    """Идентичность прогона CT для сравнения baseline и текущего статуса."""
    if not run:
        return None
    if run.get("timestamp"):
        return ("timestamp", str(run["timestamp"]))
    versions = json.dumps(run.get("versions") or {}, ensure_ascii=False, sort_keys=True)
    return ("state", run.get("status"), run.get("reason"), versions)


def is_new_ct_run(
    run: dict[str, Any],
    baseline_identity: tuple[Any, ...] | None,
    started_at: datetime | None = None,
) -> bool:
    """Отличает новый прогон CT от состояния, снятого до начала сценария."""
    if not run:
        return False
    run_timestamp = _parse_iso(run.get("timestamp"))
    if (
        run_timestamp is not None
        and started_at is not None
        and run_timestamp < started_at - timedelta(seconds=5)
    ):
        return False
    if baseline_identity is None:
        return True
    return ct_run_identity(run) != baseline_identity


def ct_run_completed(run: dict[str, Any]) -> bool:
    """Завершён ли прогон CT терминальным статусом контракта."""
    return run.get("status") in TERMINAL_CT_STATUSES


def monitor_field(payload: Any, *names: str) -> Any:
    """Ищет скалярное поле в плоском или вложенном ответе monitor /status."""
    return _find_nested_scalar(payload, frozenset(names), depth=0)


def monitor_summary(payload: Any) -> dict[str, Any]:
    """Извлекает ключевые поля monitor /status для evidence и логов."""
    return {
        "drift_share": monitor_field(payload, "drift_share"),
        "dataset_drift": monitor_field(payload, "dataset_drift"),
        "labeled_rows": monitor_field(payload, "labeled_rows"),
        "window_rows": monitor_field(payload, "window_rows"),
    }


def model_version_from_info(model_info: Any) -> str | None:
    """Достаёт model_version из ответа GET /model-info."""
    if not isinstance(model_info, dict):
        return None
    version = model_info.get("model_version")
    return str(version) if version not in (None, "") else None


def collect_prometheus_metrics(
    client: httpx.Client,
    prometheus_url: str,
    errors: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Выполняет контрактные запросы Prometheus и возвращает значения метрик."""
    values: dict[str, float | None] = {}
    for metric in PROMETHEUS_METRICS:
        payload = get_json(
            client,
            f"{prometheus_url}/api/v1/query",
            errors,
            stage=f"prometheus:{metric}",
            params={"query": metric},
        )
        values[metric] = parse_prometheus_value(payload)
    return values


def collect_snapshot(
    client: httpx.Client,
    args: argparse.Namespace,
    errors: list[dict[str, Any]],
    stage: str,
) -> dict[str, Any]:
    """Снимает снимок API, monitor, CT, Prometheus и алертов."""
    return {
        "captured_at": utc_now(),
        "model_info": get_json(
            client, f"{args.base_url}/model-info", errors, stage=f"{stage}:model-info"
        ),
        "monitor_status": get_json(
            client, f"{args.monitor_url}/status", errors, stage=f"{stage}:monitor-status"
        ),
        "ct_status": get_json(client, f"{args.ct_url}/status", errors, stage=f"{stage}:ct-status"),
        "prometheus": collect_prometheus_metrics(client, args.prometheus_url, errors),
        "prometheus_alerts": parse_prometheus_alerts(
            get_json(
                client,
                f"{args.prometheus_url}/api/v1/alerts",
                errors,
                stage=f"{stage}:prometheus-alerts",
            )
        ),
    }


def get_json(
    client: httpx.Client,
    url: str,
    errors: list[dict[str, Any]],
    *,
    stage: str,
    params: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """GET JSON с записью ошибки в evidence и без исключений наружу."""
    try:
        response = client.get(url, params=params)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001 — сбой сервиса не должен ронять сценарий
        add_error(errors, stage, f"{type(exc).__name__}: {exc}", url=url)
        return None
    if not isinstance(payload, dict):
        add_error(
            errors, stage, f"ожидался JSON-объект, получено {type(payload).__name__}", url=url
        )
        return None
    return payload


def post_json(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    errors: list[dict[str, Any]],
    *,
    stage: str,
) -> dict[str, Any] | None:
    """POST JSON с записью ошибки; None означает, что запрос не удался."""
    try:
        response = client.post(url, json=payload)
        response.raise_for_status()
        body = response.json()
    except Exception as exc:  # noqa: BLE001 — частичный сбой не должен ронять сценарий
        add_error(errors, stage, f"{type(exc).__name__}: {exc}", url=url)
        return None
    if not isinstance(body, dict):
        add_error(errors, stage, f"ожидался JSON-объект, получено {type(body).__name__}", url=url)
        return None
    return body


def add_error(
    errors: list[dict[str, Any]],
    stage: str,
    message: str,
    *,
    url: str | None = None,
) -> None:
    """Добавляет ошибку в evidence, ограничивая список первыми MAX_ERRORS."""
    if len(errors) >= MAX_ERRORS:
        return
    item: dict[str, Any] = {"stage": stage, "error": message}
    if url is not None:
        item["url"] = url
    errors.append(item)


def send_predictions(
    client: httpx.Client,
    api_url: str,
    samples: list[ScenarioSample],
    errors: list[dict[str, Any]],
    stats: dict[str, Any],
) -> list[tuple[ScenarioSample, dict[str, Any]]]:
    """Отправляет POST /predict; возвращает пары sample/ответ для feedback."""
    predicted: list[tuple[ScenarioSample, dict[str, Any]]] = []
    probabilities: list[float] = []
    total = len(samples)

    for number, sample in enumerate(samples, start=1):
        body = post_json(
            client,
            f"{api_url}/predict",
            sample.payload,
            errors,
            stage="predict",
        )
        if body is None or not body.get("request_id"):
            stats["predict_failed"] += 1
            if body is not None:
                add_error(
                    errors, "predict", "в ответе отсутствует request_id", url=f"{api_url}/predict"
                )
        else:
            predicted.append((sample, body))
            stats["predict_ok"] += 1
            try:
                probabilities.append(float(body["probability"]))
            except (KeyError, TypeError, ValueError):
                add_error(errors, "predict", "в ответе нет числового probability")
            if int(body.get("long_trip", 0)) == 1:
                stats["predicted_positive"] += 1
        if number % 100 == 0 or number == total:
            LOGGER.info("predict: %d/%d (ошибок: %d)", number, total, stats["predict_failed"])

    stats["probabilities"] = probabilities
    return predicted


def send_feedback(
    client: httpx.Client,
    api_url: str,
    predicted: list[tuple[ScenarioSample, dict[str, Any]]],
    errors: list[dict[str, Any]],
    stats: dict[str, Any],
) -> None:
    """Отправляет POST /feedback с меткой сценария для всех предсказаний."""
    total = len(predicted)
    for number, (sample, body) in enumerate(predicted, start=1):
        response = post_json(
            client,
            f"{api_url}/feedback",
            {"request_id": body["request_id"], "long_trip": sample.feedback_label},
            errors,
            stage="feedback",
        )
        if response is None or str(response.get("status", "")).lower() != "ok":
            stats["feedback_failed"] += 1
        else:
            stats["feedback_ok"] += 1
            stats["feedback_positive"] += sample.feedback_label
        if number % 100 == 0 or number == total:
            LOGGER.info("feedback: %d/%d (ошибок: %d)", number, total, stats["feedback_failed"])


def wait_for_ct(
    client: httpx.Client,
    args: argparse.Namespace,
    started_at: datetime,
    baseline_ct: Any,
    errors: list[dict[str, Any]],
) -> tuple[
    bool,
    dict[str, Any],
    dict[tuple[str, str, str], dict[str, Any]],
    list[dict[str, Any]],
]:
    """Опрашивает monitor, CT и Prometheus до завершения CT или таймаута."""
    baseline_identity = ct_run_identity(extract_ct_run(baseline_ct))
    alerts: dict[tuple[str, str, str], dict[str, Any]] = {}
    observed_runs: dict[tuple[Any, ...], dict[str, Any]] = {}
    deadline = time.monotonic() + float(args.timeout)
    last_summary: dict[str, Any] | None = None
    completed = False
    latest_monitor: dict[str, Any] = {}

    while True:
        monitor_status = get_json(
            client, f"{args.monitor_url}/status", errors, stage="wait:monitor-status"
        )
        if monitor_status is not None:
            latest_monitor = monitor_status
            summary = monitor_summary(monitor_status)
            if summary != last_summary:
                LOGGER.info(
                    "monitor: drift_share=%s dataset_drift=%s labeled_rows=%s",
                    summary["drift_share"],
                    summary["dataset_drift"],
                    summary["labeled_rows"],
                )
                last_summary = summary

        ct_payload = get_json(client, f"{args.ct_url}/status", errors, stage="wait:ct-status")
        run = extract_ct_run(ct_payload)
        if run and is_new_ct_run(run, baseline_identity, started_at):
            key = ct_run_identity(run)
            if key is not None:
                previous = observed_runs.get(key)
                observed_runs[key] = run
                if previous is None or previous.get("status") != run.get("status"):
                    LOGGER.info("CT: status=%s reason=%s", run.get("status"), run.get("reason"))
            if ct_run_completed(run):
                completed = True

        alerts_payload = get_json(
            client,
            f"{args.prometheus_url}/api/v1/alerts",
            errors,
            stage="wait:prometheus-alerts",
        )
        for alert in parse_prometheus_alerts(alerts_payload):
            key = (alert["name"], alert["state"], str(alert["activeAt"]))
            alerts.setdefault(key, alert)

        now = time.monotonic()
        if completed or now >= deadline:
            break
        time.sleep(min(POLL_SECONDS, max(0.0, deadline - now)))

    LOGGER.info(
        "Ожидание завершено: completed=%s, прогонов CT=%d, алертов=%d",
        completed,
        len(observed_runs),
        len(alerts),
    )
    return completed, latest_monitor, alerts, list(observed_runs.values())


def json_safe(value: Any) -> Any:
    """Рекурсивно заменяет NaN/Infinity/Path/datetime на JSON-совместимые значения."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def write_evidence(path: Path, evidence: dict[str, Any]) -> None:
    """Атомарно пишет evidence JSON, создавая родительские каталоги."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(json_safe(evidence), ensure_ascii=False, indent=2, allow_nan=False)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    LOGGER.info("Evidence сохранён: %s", path)


def build_evidence(args: argparse.Namespace) -> dict[str, Any]:
    """Выполняет сценарий целиком и возвращает evidence (без записи на диск)."""
    started_at = datetime.now(timezone.utc)
    errors: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "predict_ok": 0,
        "predict_failed": 0,
        "predicted_positive": 0,
        "feedback_ok": 0,
        "feedback_failed": 0,
        "feedback_positive": 0,
        "probabilities": [],
    }
    evidence: dict[str, Any] = {
        "scenario": args.scenario,
        "started_at": started_at.isoformat(),
        "finished_at": None,
        "status": "error",
        "n": args.n,
        "seed": args.seed,
        "urls": {
            "base": args.base_url,
            "prometheus": args.prometheus_url,
            "monitor": args.monitor_url,
            "ct": args.ct_url,
        },
        "baseline": None,
        "after": None,
        "alerts": [],
        "ct_runs": [],
        "model_versions": {"before": None, "after": None},
        "monitor_status": None,
        "monitor_summary": None,
        "predictions": {},
        "feedback": {},
        "errors": errors,
    }

    try:
        rows, features_path = load_feature_rows(args.n, args.seed)
        evidence["features_path"] = str(features_path)
        samples = prepare_samples(rows, args.scenario, args.seed)
        evidence["n"] = len(samples)
        LOGGER.info("Сценарий %s: %d строк, seed=%d", args.scenario, len(samples), args.seed)

        with httpx.Client(timeout=httpx.Timeout(DEFAULT_HTTP_TIMEOUT, connect=5.0)) as client:
            baseline = collect_snapshot(client, args, errors, "baseline")
            evidence["baseline"] = baseline
            evidence["model_versions"]["before"] = model_version_from_info(
                baseline.get("model_info")
            )

            predicted = send_predictions(client, args.base_url, samples, errors, stats)
            send_feedback(client, args.base_url, predicted, errors, stats)

            completed = False
            alerts: dict[tuple[str, str, str], dict[str, Any]] = {}
            latest_monitor: dict[str, Any] = {}
            observed_runs: list[dict[str, Any]] = []
            if not predicted:
                evidence["status"] = "error"
                add_error(errors, "predict", "ни одно предсказание не отправлено")
            elif args.no_wait:
                evidence["status"] = "no_wait"
            else:
                completed, latest_monitor, alerts, observed_runs = wait_for_ct(
                    client, args, started_at, baseline.get("ct_status"), errors
                )
                evidence["status"] = "completed" if completed else "timeout"
                evidence["alerts"] = list(alerts.values())

            after = collect_snapshot(client, args, errors, "after")
            evidence["after"] = after
            evidence["monitor_status"] = after.get("monitor_status") or latest_monitor
            evidence["monitor_summary"] = monitor_summary(evidence["monitor_status"])
            evidence["model_versions"]["after"] = model_version_from_info(after.get("model_info"))

            final_run = extract_ct_run(after.get("ct_status"))
            baseline_identity = ct_run_identity(extract_ct_run(baseline.get("ct_status")))
            if final_run and is_new_ct_run(final_run, baseline_identity, started_at):
                observed_runs.append(final_run)
                if evidence["status"] == "timeout" and ct_run_completed(final_run):
                    evidence["status"] = "completed"
            if evidence["model_versions"]["after"] is None:
                versions = final_run.get("versions") if final_run else {}
                production = versions.get("production") if isinstance(versions, dict) else None
                if production:
                    evidence["model_versions"]["after"] = str(production)

            # Алерты, увиденные в финальном снимке, тоже важны при --no-wait.
            for alert in after.get("prometheus_alerts") or []:
                key = (alert["name"], alert["state"], str(alert["activeAt"]))
                alerts.setdefault(key, alert)
            evidence["alerts"] = list(alerts.values())
            evidence["ct_runs"] = _dedupe_runs(observed_runs)

    except Exception as exc:  # evidence должен сохраниться при любом сбое
        LOGGER.exception("Сценарий завершился ошибкой")
        evidence["status"] = "error"
        add_error(errors, "fatal", f"{type(exc).__name__}: {exc}")

    probabilities = stats["probabilities"]
    evidence["predictions"] = {
        "sent": stats["predict_ok"],
        "failed": stats["predict_failed"],
        "predicted_positive": stats["predicted_positive"],
        "mean_probability": (
            round(sum(probabilities) / len(probabilities), 6) if probabilities else None
        ),
    }
    evidence["feedback"] = {
        "sent": stats["feedback_ok"],
        "failed": stats["feedback_failed"],
        "label_positive": stats["feedback_positive"],
    }
    evidence["finished_at"] = utc_now()
    return evidence


def _dedupe_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Удаляет дубли прогонов CT, оставляя последнее наблюдение каждого."""
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for run in runs:
        key = ct_run_identity(run)
        if key is not None:
            by_key[key] = run
    return list(by_key.values())


def _find_nested_scalar(payload: Any, names: frozenset[str], depth: int) -> Any:
    """Рекурсивно ищет первое скалярное поле из names (глубина до 2)."""
    if depth > 2 or not isinstance(payload, dict):
        return None
    for name in names:
        if name in payload:
            value = payload[name]
            if not isinstance(value, (dict, list, tuple)):
                return value
    for value in payload.values():
        if isinstance(value, dict):
            found = _find_nested_scalar(value, names, depth + 1)
            if found is not None:
                return found
    return None


def _as_float(value: Any) -> float | None:
    """Безопасно приводит значение Prometheus к float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_iso(value: Any) -> datetime | None:
    """Разбирает ISO8601-строку в aware datetime; None при ошибке."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _positive_int(value: str) -> int:
    """argparse-тип: целое положительное число."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"ожидалось целое число: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("значение должно быть > 0")
    return parsed


def _non_negative_float(value: str) -> float:
    """argparse-тип: неотрицательное число секунд."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"ожидалось число: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("значение должно быть >= 0")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Стресс-сценарии ЛР8: дрейф данных, концепции и шум меток.",
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="data_drift")
    parser.add_argument("--n", type=_positive_int, default=1500)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--prometheus-url", default="http://localhost:9090")
    parser.add_argument("--monitor-url", default="http://localhost:8001")
    parser.add_argument("--ct-url", default="http://localhost:8002")
    parser.add_argument("--timeout", type=_non_negative_float, default=180.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="не ждать реакции monitor/CT, сохранить снимок сразу после отправки",
    )
    args = parser.parse_args(argv)
    args.base_url = args.base_url.rstrip("/")
    args.prometheus_url = args.prometheus_url.rstrip("/")
    args.monitor_url = args.monitor_url.rstrip("/")
    args.ct_url = args.ct_url.rstrip("/")
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI: выполняет сценарий, сохраняет evidence и возвращает код выхода."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx/httpcore на INFO печатают каждый запрос и зашумляют прогресс сценария.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    args = parse_args(argv)
    evidence = build_evidence(args)
    write_evidence(args.output, evidence)
    LOGGER.info(
        "Итог: status=%s, model %s -> %s, CT=%s",
        evidence["status"],
        evidence["model_versions"]["before"],
        evidence["model_versions"]["after"],
        [run.get("status") for run in evidence["ct_runs"]],
    )
    return 0 if evidence["status"] != "error" else 2


if __name__ == "__main__":
    raise SystemExit(main())
