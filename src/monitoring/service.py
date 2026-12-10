"""FastAPI-сервис мониторинга дрейфа и качества модели (ЛР7–8).

Сервис слушает порт 8001 и отдаёт:

- ``GET /health`` — живость, наличие reference и статус последнего прогона;
- ``GET /metrics`` — Prometheus text exposition;
- ``GET /status`` — компактный результат последнего прогона;
- ``POST /analyze`` — ручной внеочередной прогон drift + quality.

В lifespan инициализируются метрики, при необходимости собирается reference,
открывается SQLite и запускается фоновый цикл (если ``MONITOR_DISABLE_LOOP``
не равен 1). Каждый прогон читает последние ``MONITOR_WINDOW_ROWS`` записей,
пропускает окно меньше ``MONITOR_MIN_ROWS`` и сохраняет HTML/JSON в
``REPORTS_DIR`` (``latest.html``, ``latest.json`` плюс timestamped-копии).

Ошибки Evidently, пустая БД, один класс в feedback и отсутствие reference не
роняют сервис: прогон получает ``status=failed``/``skipped``, а метрики
обновляются безопасными значениями.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    generate_latest,
)

from app.logging_store import PredictionStore
from src.data import schema
from src.monitoring.config import MonitorSettings, load_settings
from src.monitoring.drift import FEATURES, evaluate_quality, run_drift
from src.monitoring.reference import ensure_reference

logger = logging.getLogger(__name__)

RUN_STATUSES: tuple[str, ...] = ("success", "skipped", "failed")

# Собственный registry: /metrics monitor не смешивается с API/CT и не падает
# при повторном импорте модуля.
REGISTRY = CollectorRegistry(auto_describe=True)

DRIFT_SHARE = Gauge(
    "nyc_taxi_drift_share",
    "Доля дрейфующих колонок в текущем окне",
    registry=REGISTRY,
)
DATASET_DRIFT = Gauge(
    "nyc_taxi_dataset_drift",
    "Флаг dataset drift: 1, если drift share >= порога",
    registry=REGISTRY,
)
FEATURE_DRIFT = Gauge(
    "nyc_taxi_feature_drift",
    "Drift score признака",
    ["feature"],
    registry=REGISTRY,
)
FEATURE_DRIFTED = Gauge(
    "nyc_taxi_feature_drifted",
    "Флаг дрейфа признака (0/1)",
    ["feature"],
    registry=REGISTRY,
)
PREDICTION_DRIFT = Gauge(
    "nyc_taxi_prediction_drift",
    "Drift score колонки prediction",
    registry=REGISTRY,
)
WINDOW_ROWS = Gauge(
    "nyc_taxi_window_rows",
    "Количество строк в текущем окне предсказаний",
    registry=REGISTRY,
)
LABELED_ROWS = Gauge(
    "nyc_taxi_labeled_rows",
    "Количество строк окна с feedback",
    registry=REGISTRY,
)
QUALITY_AVAILABLE = Gauge(
    "nyc_taxi_quality_available",
    "Доступность quality-метрик (0/1)",
    registry=REGISTRY,
)
MODEL_ROC_AUC = Gauge(
    "nyc_taxi_model_roc_auc",
    "ROC-AUC модели на labeled-окне",
    registry=REGISTRY,
)
MODEL_F1 = Gauge(
    "nyc_taxi_model_f1",
    "F1 модели при пороге вероятности 0.5 на labeled-окне",
    registry=REGISTRY,
)
MODEL_PR_AUC = Gauge(
    "nyc_taxi_model_pr_auc",
    "PR-AUC (average precision) модели на labeled-окне",
    registry=REGISTRY,
)
LAST_SUCCESS_TIMESTAMP = Gauge(
    "nyc_taxi_monitor_last_success_timestamp",
    "Unix time последнего успешного прогона monitor",
    registry=REGISTRY,
)
RUNS_TOTAL = Counter(
    "nyc_taxi_monitor_runs_total",
    "Количество прогонов monitor по статусам",
    ["status"],
    registry=REGISTRY,
)


def _init_metrics() -> None:
    """Инициализирует нулевые значения, чтобы серии были видны сразу."""
    DRIFT_SHARE.set(0)
    DATASET_DRIFT.set(0)
    for feature in FEATURES:
        FEATURE_DRIFT.labels(feature=feature).set(0)
        FEATURE_DRIFTED.labels(feature=feature).set(0)
    PREDICTION_DRIFT.set(0)
    WINDOW_ROWS.set(0)
    LABELED_ROWS.set(0)
    QUALITY_AVAILABLE.set(0)
    MODEL_ROC_AUC.set(0)
    MODEL_F1.set(0)
    MODEL_PR_AUC.set(0)
    LAST_SUCCESS_TIMESTAMP.set(0)
    for status in RUN_STATUSES:
        RUNS_TOTAL.labels(status=status).inc(0)


_init_metrics()


def _utc_iso(epoch: float | None = None) -> str:
    """ISO8601-строка UTC для текущего момента или unix time."""
    moment = datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch else datetime.now(timezone.utc)
    return moment.isoformat()


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Приводит значение к конечному float; None/NaN/Inf дают default."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _json_safe(value: Any) -> Any:
    """Рекурсивно приводит numpy/Path/NaN к JSON-совместимому виду."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Атомарно пишет JSON (временный файл рядом + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        _json_safe(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    tmp_path = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


class MonitorService:
    """Оркестратор drift/quality-прогонов с защитой от параллельного запуска."""

    def __init__(self, settings: MonitorSettings, store: PredictionStore) -> None:
        self.settings = settings
        self.store = store
        self._run_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_success_ts = 0.0
        self._last_run = self._idle_result()

    @property
    def last_run(self) -> dict[str, Any]:
        """Копия последнего прогона для GET /status."""
        with self._state_lock:
            return copy.deepcopy(self._last_run)

    @property
    def last_success_timestamp(self) -> float:
        """Unix time последнего успешного прогона (0, если не было)."""
        return self._last_success_ts

    def _base_result(
        self,
        trigger: str | None,
        timestamp: str | None,
        status: str = "skipped",
    ) -> dict[str, Any]:
        """Шаблон компактного результата прогона."""
        return {
            "timestamp": timestamp,
            "trigger": trigger,
            "status": status,
            "reason": None,
            "window_rows": 0,
            "min_rows": self.settings.min_rows,
            "labeled_rows": 0,
            "drift_share": 0.0,
            "dataset_drift": 0,
            "drifted_count": 0,
            "feature_scores": {feature: 0.0 for feature in FEATURES},
            "feature_drifted": {feature: 0 for feature in FEATURES},
            "prediction_drift": 0.0,
            "quality_available": 0,
            "model_roc_auc": 0.0,
            "model_f1": 0.0,
            "model_pr_auc": 0.0,
            "model_accuracy": 0.0,
            "artifacts": {},
        }

    def _idle_result(self) -> dict[str, Any]:
        """Состояние до первого прогона (GET /status сразу после старта)."""
        return self._base_result(None, None, "idle")

    def _store_state(self, result: dict[str, Any]) -> None:
        """Потокобезопасно сохраняет последний прогон."""
        with self._state_lock:
            self._last_run = copy.deepcopy(result)

    @staticmethod
    def _window_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
        """Собирает DataFrame окна из записей PredictionStore.fetch_window."""
        records: list[dict[str, Any]] = []
        for row in rows:
            features = row.get("features") or {}
            record = {column: features.get(column) for column in FEATURES}
            record["prediction"] = row.get("probability")
            record["long_trip"] = row.get("long_trip")
            records.append(record)

        frame = pd.DataFrame(records, columns=[*FEATURES, "prediction", "long_trip"])
        numeric = [*schema.NUMERIC_FEATURES, "prediction"]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame

    def _apply_metrics(self, result: dict[str, Any]) -> None:
        """Публикует результат прогона в Prometheus и обновляет last_success."""
        DRIFT_SHARE.set(_finite_float(result.get("drift_share")))
        DATASET_DRIFT.set(int(result.get("dataset_drift") or 0))
        feature_scores = result.get("feature_scores") or {}
        feature_drifted = result.get("feature_drifted") or {}
        for feature in FEATURES:
            FEATURE_DRIFT.labels(feature=feature).set(_finite_float(feature_scores.get(feature)))
            FEATURE_DRIFTED.labels(feature=feature).set(int(feature_drifted.get(feature) or 0))
        PREDICTION_DRIFT.set(_finite_float(result.get("prediction_drift")))
        WINDOW_ROWS.set(int(result.get("window_rows") or 0))
        LABELED_ROWS.set(int(result.get("labeled_rows") or 0))
        quality_available = int(bool(result.get("quality_available")))
        QUALITY_AVAILABLE.set(quality_available)
        MODEL_ROC_AUC.set(_finite_float(result.get("model_roc_auc")) if quality_available else 0)
        MODEL_F1.set(_finite_float(result.get("model_f1")) if quality_available else 0)
        MODEL_PR_AUC.set(_finite_float(result.get("model_pr_auc")) if quality_available else 0)

        status = str(result.get("status", "failed"))
        if status not in RUN_STATUSES:
            status = "failed"
        if status == "success":
            self._last_success_ts = time.time()
            LAST_SUCCESS_TIMESTAMP.set(self._last_success_ts)
        RUNS_TOTAL.labels(status=status).inc()

    def _write_artifacts(
        self,
        result: dict[str, Any],
        snapshot: Any | None,
    ) -> dict[str, str]:
        """Сохраняет latest/timestamped HTML и JSON; ошибки только логируются."""
        reports_dir = self.settings.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        latest_html = reports_dir / "latest.html"
        latest_json = reports_dir / "latest.json"
        timestamped_html = reports_dir / f"{stamp}.html"
        timestamped_json = reports_dir / f"{stamp}.json"

        artifacts = {
            "json": str(latest_json),
            "json_timestamped": str(timestamped_json),
        }
        if snapshot is not None:
            artifacts["html"] = str(latest_html)
            artifacts["html_timestamped"] = str(timestamped_html)
        result["artifacts"] = artifacts

        if snapshot is not None:
            try:
                # Evidently 0.7.23 принимает только str, Path молча игнорируется.
                snapshot.save_html(str(latest_html))
                shutil.copy2(latest_html, timestamped_html)
            except Exception as exc:
                logger.exception("Не удалось сохранить HTML-отчёт Evidently")
                artifacts["html_error"] = f"{type(exc).__name__}: {exc}"

        _write_json_atomic(latest_json, result)
        try:
            shutil.copy2(latest_json, timestamped_json)
        except OSError:
            logger.exception("Не удалось сохранить timestamped JSON %s", timestamped_json)
        return artifacts

    def run_once(self, trigger: str = "manual") -> dict[str, Any]:
        """Выполняет один прогон; никогда не выбрасывает исключения наружу.

        Если прогон уже идёт, возвращает ``status=skipped`` и ``busy=True``.
        """
        if not self._run_lock.acquire(blocking=False):
            result = self._base_result(trigger, _utc_iso())
            result.update(
                status="skipped",
                reason="предыдущий прогон ещё выполняется",
                busy=True,
            )
            self._apply_metrics(result)
            self._store_state(result)
            return result

        started = time.perf_counter()
        timestamp = _utc_iso()
        try:
            return self._execute(trigger, timestamp, started)
        except Exception as exc:
            logger.exception("Прогон monitor завершился ошибкой")
            result = self._base_result(trigger, timestamp, "failed")
            result["reason"] = f"{type(exc).__name__}: {exc}"
            result["duration_seconds"] = round(time.perf_counter() - started, 3)
            self._apply_metrics(result)
            try:
                self._write_artifacts(result, None)
            except Exception:
                logger.exception("Не удалось записать артефакты упавшего прогона")
            self._store_state(result)
            return result
        finally:
            self._run_lock.release()

    def _execute(
        self,
        trigger: str,
        timestamp: str,
        started: float,
    ) -> dict[str, Any]:
        """Тело прогона: окно → drift → quality → метрики → артефакты."""
        rows = self.store.fetch_window(self.settings.window_rows)
        window_rows = len(rows)
        labeled_rows = sum(1 for row in rows if row.get("long_trip") is not None)

        result = self._base_result(trigger, timestamp)
        result["window_rows"] = window_rows
        result["labeled_rows"] = labeled_rows

        if window_rows < self.settings.min_rows:
            result["reason"] = f"недостаточно строк окна: {window_rows} < {self.settings.min_rows}"
            result["duration_seconds"] = round(time.perf_counter() - started, 3)
            self._apply_metrics(result)
            try:
                self._write_artifacts(result, None)
            except Exception:
                logger.exception("Не удалось записать JSON пропущенного прогона")
            self._store_state(result)
            return result

        frame = self._window_frame(rows)
        drift_result: dict[str, Any] | None = None
        drift_error: str | None = None
        try:
            reference = pd.read_parquet(self.settings.reference_path)
            drift_result = run_drift(
                reference,
                frame,
                drift_share=self.settings.drift_share_threshold,
            )
        except Exception as exc:
            logger.exception("Drift-анализ не выполнен")
            drift_error = f"{type(exc).__name__}: {exc}"

        try:
            quality = evaluate_quality(frame, min_rows=self.settings.quality_min_rows)
        except Exception:
            logger.exception("Quality-анализ не выполнен")
            quality = {
                "quality_available": False,
                "labeled_rows": labeled_rows,
                "roc_auc": None,
                "pr_auc": None,
                "f1": None,
                "accuracy": None,
            }

        result["labeled_rows"] = int(quality.get("labeled_rows") or labeled_rows)
        result["quality_available"] = int(bool(quality.get("quality_available")))
        if result["quality_available"]:
            result["model_roc_auc"] = _finite_float(quality.get("roc_auc"))
            result["model_f1"] = _finite_float(quality.get("f1"))
            result["model_pr_auc"] = _finite_float(quality.get("pr_auc"))
            result["model_accuracy"] = _finite_float(quality.get("accuracy"))

        snapshot = None
        if drift_result is not None:
            snapshot = drift_result.get("snapshot")
            result.update(
                status="success",
                drift_share=_finite_float(drift_result.get("drift_share")),
                dataset_drift=int(drift_result.get("dataset_drift") or 0),
                drifted_count=int(drift_result.get("drifted_count") or 0),
                feature_scores={
                    feature: _finite_float((drift_result.get("feature_scores") or {}).get(feature))
                    for feature in FEATURES
                },
                feature_drifted={
                    feature: int((drift_result.get("feature_drifted") or {}).get(feature) or 0)
                    for feature in FEATURES
                },
                prediction_drift=_finite_float(drift_result.get("prediction_drift")),
            )
        else:
            result["status"] = "failed"
            result["reason"] = drift_error or "drift-анализ не выполнен"

        result["duration_seconds"] = round(time.perf_counter() - started, 3)
        self._apply_metrics(result)
        try:
            self._write_artifacts(result, snapshot)
        except Exception:
            logger.exception("Не удалось сохранить артефакты прогона")
        self._store_state(result)
        return result


def _get_service(request: Request) -> MonitorService:
    """Сервис из lifespan либо лениво созданный (например, без lifespan)."""
    service = getattr(request.app.state, "service", None)
    if service is not None:
        return service
    settings = getattr(request.app.state, "settings", None) or load_settings()
    store = PredictionStore(settings.prediction_db_path)
    service = MonitorService(settings, store)
    request.app.state.settings = settings
    request.app.state.store = store
    request.app.state.service = service
    _init_metrics()
    return service


async def _monitor_loop(service: MonitorService) -> None:
    """Фоновый цикл: прогон в отдельном потоке, затем пауза."""
    while True:
        try:
            await asyncio.to_thread(service.run_once, "scheduled")
        except Exception:
            logger.exception("Фоновый прогон monitor завершился исключением")
        await asyncio.sleep(max(0.1, service.settings.interval_seconds))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Готовит metrics/reference/store и запускает фоновый цикл."""
    _init_metrics()
    settings = load_settings()
    app.state.settings = settings
    store = PredictionStore(settings.prediction_db_path)
    app.state.store = store
    try:
        await asyncio.to_thread(
            ensure_reference,
            settings.reference_path,
            settings.reference_features_path,
            settings.reference_sample_rows,
            settings.reference_seed,
        )
    except Exception:
        logger.exception(
            "Не удалось подготовить reference %s; drift будет недоступен",
            settings.reference_path,
        )

    service = MonitorService(settings, store)
    app.state.service = service
    task: asyncio.Task[None] | None = None
    if not settings.disable_loop:
        task = asyncio.create_task(_monitor_loop(service))
        app.state.monitor_task = task
        logger.info(
            "Monitor запущен: interval=%s c, window=%s, min=%s",
            settings.interval_seconds,
            settings.window_rows,
            settings.min_rows,
        )
    else:
        logger.info("Monitor запущен без фонового цикла (MONITOR_DISABLE_LOOP=1)")

    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        store.close()


app = FastAPI(
    title="NYC Taxi Drift Monitor",
    version="1.0.0",
    description="Evidently drift + quality метрики и Prometheus exporter (ЛР7–8)",
    lifespan=lifespan,
)


@app.get("/health", tags=["system"])
def health(request: Request) -> dict[str, Any]:
    """Живость сервиса, наличие reference и статус последнего прогона."""
    settings = getattr(request.app.state, "settings", None) or load_settings()
    service = getattr(request.app.state, "service", None)
    return {
        "status": "ok",
        "service": "monitor",
        "reference_present": settings.reference_path.exists(),
        "loop_enabled": not settings.disable_loop,
        "last_run_status": service.last_run.get("status") if service else "idle",
        "last_success_timestamp": service.last_success_timestamp if service else 0.0,
    }


@app.get("/metrics", tags=["system"])
def metrics() -> Response:
    """Prometheus text exposition метрик monitor."""
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/status", tags=["system"])
def status(request: Request) -> dict[str, Any]:
    """Компактный результат последнего прогона."""
    return _get_service(request).last_run


@app.post("/analyze", tags=["monitoring"])
def analyze(request: Request) -> JSONResponse:
    """Ручной прогон drift + quality; при занятом lock — 409 и status=skipped."""
    result = _get_service(request).run_once(trigger="manual")
    status_code = 409 if result.get("busy") else 200
    return JSONResponse(status_code=status_code, content=_json_safe(result))
