"""FastAPI-сервис Continuous Training (ЛР7-8).

Эндпоинты:
- ``POST /webhook`` — приём Alertmanager payload; firing-алерт запускает цикл
  в фоновом потоке и сразу возвращает 202, resolved/чужие — 200 ignored;
- ``POST /trigger?force=true`` — ручной запуск (force игнорирует cooldown);
- ``GET /status`` — последний прогон (timestamp, trigger, status, reason,
  metrics, versions);
- ``GET /metrics`` — Prometheus-метрики CT;
- ``GET /health`` — живость сервиса.

Цикл: labeled-окно из SQLite → проверка признаков → time split 80/20 →
кандидат (OrdinalEncoder + HGB) → оценка кандидата и production на одном
holdout → promotion gate → атомарная замена production + registry + reload API.
Ошибки не роняют сервис, а фиксируются как ``status=failed``.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    generate_latest,
)

from src.ct.decide import (
    cooldown_ok,
    promotion_decision,
    should_trigger,
    validate_features,
)
from src.ct.store import fetch_labeled_window
from src.data import schema
from src.training.train import (
    DEFAULT_LONG_TRIP_THRESHOLD,
    evaluate,
    save_model,
    time_split,
    train_pipeline,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "models/production.joblib"
DEFAULT_META_PATH = "models/production_meta.json"
DEFAULT_DB_PATH = "data/monitoring/inference.db"
DEFAULT_RUNS_PATH = "reports/ct/runs.jsonl"
DEFAULT_API_URL = "http://api:8000"
DEFAULT_ADMIN_TOKEN = "dev-admin-token"
RUN_RESULTS = ("promoted", "rejected", "failed", "skipped")

# Собственный registry, чтобы /metrics CT не смешивался с другими сервисами
# и повторный импорт модуля не приводил к Duplicate timeseries.
REGISTRY = CollectorRegistry()
CT_RUNS_TOTAL = Counter(
    "nyc_taxi_ct_runs_total",
    "Количество прогонов continuous training",
    ["result"],
    registry=REGISTRY,
)
CT_LAST_RUN_TIMESTAMP = Gauge(
    "nyc_taxi_ct_last_run_timestamp",
    "Unix time последнего завершённого прогона CT",
    registry=REGISTRY,
)
CT_LAST_SUCCESS_TIMESTAMP = Gauge(
    "nyc_taxi_ct_last_success_timestamp",
    "Unix time последнего успешного (не failed) прогона CT",
    registry=REGISTRY,
)
CT_CANDIDATE_ROC_AUC = Gauge(
    "nyc_taxi_ct_candidate_roc_auc",
    "ROC-AUC кандидата на holdout",
    registry=REGISTRY,
)
CT_PRODUCTION_ROC_AUC = Gauge(
    "nyc_taxi_ct_production_roc_auc",
    "ROC-AUC production-модели на holdout",
    registry=REGISTRY,
)


@dataclass
class CTSettings:
    """Конфигурация CT из переменных окружения."""

    db_path: Path = Path(DEFAULT_DB_PATH)
    model_path: Path = Path(DEFAULT_MODEL_PATH)
    meta_path: Path = Path(DEFAULT_META_PATH)
    api_url: str = DEFAULT_API_URL
    admin_token: str = DEFAULT_ADMIN_TOKEN
    window_rows: int = 5000
    min_rows: int = 800
    cooldown_seconds: int = 600
    max_rows: int = 200_000
    runs_path: Path = Path(DEFAULT_RUNS_PATH)
    reload_timeout: float = 10.0

    def __post_init__(self) -> None:
        """Приводит пути к Path, если они переданы строками."""
        self.db_path = Path(self.db_path)
        self.model_path = Path(self.model_path)
        self.meta_path = Path(self.meta_path)
        self.runs_path = Path(self.runs_path)

    @property
    def candidates_dir(self) -> Path:
        """Каталог кандидатов рядом с production-моделью."""
        return self.model_path.parent / "candidates"

    @property
    def archive_dir(self) -> Path:
        """Каталог архива старых production-моделей."""
        return self.model_path.parent / "archive"

    @property
    def registry_path(self) -> Path:
        """JSON-реестр версий моделей."""
        return self.model_path.parent / "registry.json"


def _env_int(name: str, default: int) -> int:
    """Читает целое из env; невалидное значение — default с предупреждением."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Некорректное значение %s=%r, использую %s", name, raw, default)
        return default


def load_settings() -> CTSettings:
    """Собирает :class:`CTSettings` из окружения (значения контракта)."""
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    meta_env = os.environ.get("META_PATH", "").strip()
    meta_path = Path(meta_env) if meta_env else model_path.with_name(f"{model_path.stem}_meta.json")
    runs_path = Path(os.environ.get("CT_RUNS_PATH", DEFAULT_RUNS_PATH))
    return CTSettings(
        db_path=Path(os.environ.get("PREDICTION_DB_PATH", DEFAULT_DB_PATH)),
        model_path=model_path,
        meta_path=meta_path,
        api_url=os.environ.get("API_URL", DEFAULT_API_URL),
        admin_token=os.environ.get("ADMIN_TOKEN", DEFAULT_ADMIN_TOKEN),
        window_rows=_env_int("CT_WINDOW_ROWS", 5000),
        min_rows=_env_int("CT_MIN_ROWS", 800),
        cooldown_seconds=_env_int("CT_COOLDOWN_SECONDS", 600),
        max_rows=_env_int("CT_MAX_ROWS", 200_000),
        runs_path=runs_path,
    )


def _init_metrics() -> None:
    """Инициализирует нулевые значения метрик (чтобы серии были видны сразу)."""
    for result in RUN_RESULTS:
        CT_RUNS_TOTAL.labels(result=result).inc(0)
    CT_LAST_RUN_TIMESTAMP.set(0)
    CT_LAST_SUCCESS_TIMESTAMP.set(0)
    CT_CANDIDATE_ROC_AUC.set(0)
    CT_PRODUCTION_ROC_AUC.set(0)


def _utc_iso(epoch: float | None = None) -> str:
    """ISO8601-строка UTC для момента времени."""
    if epoch is None:
        moment = datetime.now(timezone.utc)
    else:
        moment = datetime.fromtimestamp(epoch, tz=timezone.utc)
    return moment.isoformat()


def _json_safe(value: Any) -> Any:
    """Рекурсивно заменяет NaN/Infinity/Path на JSON-совместимые значения."""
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
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _set_gauge_from_metrics(gauge: Gauge, metrics: dict[str, Any], key: str) -> None:
    """Обновляет gauge метрикой прогона; NaN сохраняется как NaN."""
    if key not in metrics:
        return
    try:
        value = float(metrics[key])
    except (TypeError, ValueError):
        value = float("nan")
    gauge.set(value if math.isfinite(value) else float("nan"))


def _model_version(meta: dict[str, Any]) -> str:
    """Версия модели из meta: model_version / mlflow_run_id / created_at."""
    for key in ("model_version", "mlflow_run_id", "created_at"):
        value = meta.get(key)
        if value:
            return str(value)
    return "unknown"


def _new_model_version() -> str:
    """Уникальная версия кандидата для registry и метаданных."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ct-{stamp}-{uuid.uuid4().hex[:8]}"


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Атомарно пишет JSON (временный файл в том же каталоге + os.replace)."""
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


def reload_api(settings: CTSettings) -> dict[str, Any]:
    """Вызывает ``POST {API_URL}/admin/reload`` с административным токеном.

    Таймаут — ``settings.reload_timeout`` (10 с по контракту). Любая ошибка
    возвращается словарём ``{"ok": False, ...}`` и не роняет CT.
    """
    url = f"{settings.api_url.rstrip('/')}/admin/reload"
    try:
        response = requests.post(
            url,
            headers={"X-Admin-Token": settings.admin_token},
            timeout=settings.reload_timeout,
        )
        raise_for_status = getattr(response, "raise_for_status", None)
        if callable(raise_for_status):
            raise_for_status()
        json_method = getattr(response, "json", None)
        body: Any = {}
        if callable(json_method):
            try:
                body = json_method()
            except ValueError:
                body = {}
        model_version = body.get("model_version") if isinstance(body, dict) else None
        try:
            status_code = int(getattr(response, "status_code", 200))
        except (TypeError, ValueError):
            status_code = 200
        return {
            "ok": True,
            "status_code": status_code,
            "model_version": model_version,
        }
    except Exception as exc:  # noqa: BLE001 — reload не должен ронять CT
        logger.warning("Не удалось перезагрузить API (%s): %s", url, exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _base_result(
    status: str,
    reason: str | None,
    trigger: str,
    timestamp: str,
) -> dict[str, Any]:
    """Базовый JSON последнего прогона/строки runs.jsonl."""
    return {
        "timestamp": timestamp,
        "trigger": trigger,
        "status": status,
        "decision": status,
        "reason": reason,
        "metrics": {"candidate": {}, "production": {}},
        "versions": {"candidate": None, "production": None},
    }


def _chronological(window: pd.DataFrame) -> pd.DataFrame:
    """Разворачивает окно из store (DESC) в хронологический порядок."""
    if "created_at" in window.columns and window["created_at"].notna().any():
        return window.sort_values("created_at", kind="stable").reset_index(drop=True)
    return window.iloc[::-1].reset_index(drop=True)


class CTService:
    """Оркестратор continuous training: cooldown, обучение, promotion, отчёты."""

    def __init__(self, settings: CTSettings | None = None) -> None:
        self.settings = settings or load_settings()
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_run: dict[str, Any] = {
            "timestamp": None,
            "trigger": None,
            "status": "idle",
            "reason": None,
            "metrics": {"candidate": {}, "production": {}},
            "versions": {"candidate": None, "production": None},
        }
        self._last_run_ts: float | None = None

    @property
    def last_run(self) -> dict[str, Any]:
        """Копия последнего прогона для GET /status."""
        with self._state_lock:
            return copy.deepcopy(self._last_run)

    @property
    def is_running(self) -> bool:
        """Выполняется ли цикл прямо сейчас."""
        return self._lock.locked()

    def _set_last_run(self, result: dict[str, Any]) -> None:
        """Потокобезопасно сохраняет последний прогон."""
        with self._state_lock:
            self._last_run = copy.deepcopy(result)

    def _set_running(self, trigger: str, timestamp: str) -> None:
        """Показывает status=running, пока идёт обучение."""
        running = _base_result("running", None, trigger, timestamp)
        self._set_last_run(running)

    def trigger_async(self, trigger: str = "webhook") -> threading.Thread:
        """Запускает цикл в фоновом daemon-потоке и возвращает поток."""
        thread = threading.Thread(
            target=self._background_run,
            args=(trigger,),
            name="ct-run",
            daemon=True,
        )
        thread.start()
        return thread

    def _background_run(self, trigger: str) -> None:
        """Тело фонового потока: любые ошибки уже обрабатываются run_cycle."""
        try:
            self.run_cycle(trigger=trigger, force=False)
        except Exception:  # pragma: no cover — защитная сетка для потока
            logger.exception("Фоновый прогон CT завершился исключением")

    def run_cycle(self, trigger: str = "manual", force: bool = False) -> dict[str, Any]:
        """Полный цикл CT; никогда не выбрасывает исключения наружу.

        ``force=True`` игнорирует cooldown (ручной /trigger). Если цикл уже
        выполняется, возвращается ``{"status": "skipped", "busy": True}`` без
        изменения состояния.
        """
        if not self._lock.acquire(blocking=False):
            return {
                "timestamp": _utc_iso(),
                "trigger": trigger,
                "status": "skipped",
                "reason": "run already in progress",
                "busy": True,
                "metrics": {"candidate": {}, "production": {}},
                "versions": {"candidate": None, "production": None},
            }

        now_ts = time.time()
        timestamp = _utc_iso(now_ts)
        try:
            self._set_running(trigger, timestamp)
            return self._execute(trigger=trigger, force=force, now_ts=now_ts, timestamp=timestamp)
        except Exception as exc:
            logger.exception("Прогон CT завершился ошибкой")
            result = _base_result("failed", f"{type(exc).__name__}: {exc}", trigger, timestamp)
            return self._complete(result, now_ts=now_ts, update_cooldown=True)
        finally:
            self._lock.release()

    def _execute(
        self,
        trigger: str,
        force: bool,
        now_ts: float,
        timestamp: str,
    ) -> dict[str, Any]:
        """Выполняет шаги контракта; ожидаемые отказы → status skipped/failed."""
        settings = self.settings

        if not force and not cooldown_ok(
            self._last_run_ts,
            now_ts,
            settings.cooldown_seconds,
        ):
            result = _base_result("skipped", "cooldown active", trigger, timestamp)
            return self._complete(result, now_ts=now_ts, update_cooldown=False)

        window = fetch_labeled_window(settings.window_rows, db_path=settings.db_path)
        n_window = len(window)
        if n_window == 0 or n_window < settings.min_rows:
            result = _base_result(
                "skipped",
                f"недостаточно labeled rows: {n_window} < {settings.min_rows}",
                trigger,
                timestamp,
            )
            result["rows"] = {"window": n_window}
            return self._complete(result, now_ts=now_ts, update_cooldown=True)

        violations = validate_features(window)
        if violations:
            result = _base_result(
                "failed",
                "нарушения контракта признаков: " + "; ".join(violations),
                trigger,
                timestamp,
            )
            result["rows"] = {"window": n_window}
            return self._complete(result, now_ts=now_ts, update_cooldown=True)

        chronological = _chronological(window)
        train_df, valid_df = time_split(chronological, valid_frac=0.2)
        rows = {
            "window": n_window,
            "train": len(train_df),
            "valid": len(valid_df),
        }

        candidate = train_pipeline(
            train_df,
            max_rows=settings.max_rows,
            random_state=42,
        )
        candidate_metrics = evaluate(candidate, valid_df)

        production_model, production_meta = self._load_production()
        production_version = _model_version(production_meta)
        production_metrics = evaluate(production_model, valid_df)

        promote, reason = promotion_decision(production_metrics, candidate_metrics)
        metrics = {
            "candidate": candidate_metrics,
            "production": production_metrics,
        }
        versions = {"candidate": None, "production": production_version}

        if not promote:
            result = _base_result("rejected", reason, trigger, timestamp)
            result["metrics"] = metrics
            result["versions"] = versions
            result["rows"] = rows
            return self._complete(result, now_ts=now_ts, update_cooldown=True)

        candidate_version = _new_model_version()
        candidate_meta = self._candidate_meta(
            candidate_version=candidate_version,
            timestamp=timestamp,
            trigger=trigger,
            production_meta=production_meta,
            production_version=production_version,
            candidate_metrics=candidate_metrics,
            production_metrics=production_metrics,
            rows=rows,
        )
        promotion_info = self._promote(
            candidate,
            candidate_meta,
            production_meta=production_meta,
            production_metrics=production_metrics,
            production_version=production_version,
            trigger=trigger,
        )

        versions["candidate"] = candidate_version
        result = _base_result("promoted", reason, trigger, timestamp)
        result["metrics"] = metrics
        result["versions"] = versions
        result["rows"] = rows
        result["promotion"] = promotion_info
        return self._complete(result, now_ts=now_ts, update_cooldown=True)

    def _load_production(self) -> tuple[Any, dict[str, Any]]:
        """Загружает production-модель и её метаданные с диска."""
        model_path = self.settings.model_path
        meta_path = self.settings.meta_path
        if not model_path.exists():
            raise FileNotFoundError(f"Production-модель не найдена: {model_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Метаданные production не найдены: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise TypeError(f"Ожидался JSON-объект в {meta_path}")
        return joblib.load(model_path), meta

    def _candidate_meta(
        self,
        candidate_version: str,
        timestamp: str,
        trigger: str,
        production_meta: dict[str, Any],
        production_version: str,
        candidate_metrics: dict[str, float],
        production_metrics: dict[str, float],
        rows: dict[str, int],
    ) -> dict[str, Any]:
        """Формирует метаданные кандидата, наследуя порог production."""
        threshold = production_meta.get("threshold") or production_meta.get(
            "long_trip_threshold_min"
        )
        if threshold is None:
            threshold = DEFAULT_LONG_TRIP_THRESHOLD
        decision_threshold = production_meta.get("decision_threshold") or 0.5
        return {
            "threshold": threshold,
            "decision_threshold": decision_threshold,
            "features": list(schema.FEATURE_COLUMNS),
            "categorical_features": list(schema.CATEGORICAL_FEATURES),
            "numeric_features": list(schema.NUMERIC_FEATURES),
            "model_name": "continuous_training_hgb",
            "model_version": candidate_version,
            "created_at": timestamp,
            "metrics": candidate_metrics,
            "metrics_test": candidate_metrics,
            "production_metrics": production_metrics,
            "previous_model_version": production_version,
            "trigger": trigger,
            "n_train": rows["train"],
            "n_valid": rows["valid"],
            "window_rows": rows["window"],
        }

    def _promote(
        self,
        model: Any,
        candidate_meta: dict[str, Any],
        production_meta: dict[str, Any],
        production_metrics: dict[str, float],
        production_version: str,
        trigger: str,
    ) -> dict[str, Any]:
        """Архивирует старую production, атомарно ставит новую, обновляет registry."""
        settings = self.settings
        version = str(candidate_meta["model_version"])
        candidate_model_path = settings.candidates_dir / f"candidate_{version}.joblib"
        candidate_meta_path = settings.candidates_dir / f"candidate_{version}_meta.json"
        save_model(model, candidate_meta, candidate_model_path, candidate_meta_path)

        settings.archive_dir.mkdir(parents=True, exist_ok=True)
        archive_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archive_model_path = settings.archive_dir / f"production_{archive_tag}.joblib"
        archive_meta_path = settings.archive_dir / f"production_{archive_tag}_meta.json"
        shutil.copy2(settings.model_path, archive_model_path)
        shutil.copy2(settings.meta_path, archive_meta_path)

        model_path = settings.model_path
        meta_path = settings.meta_path
        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_model_path = model_path.with_name(f".{model_path.name}.tmp-{uuid.uuid4().hex}")
        tmp_meta_path = meta_path.with_name(f".{meta_path.name}.tmp-{uuid.uuid4().hex}")
        try:
            save_model(model, candidate_meta, tmp_model_path, tmp_meta_path)
            os.replace(tmp_model_path, model_path)
            os.replace(tmp_meta_path, meta_path)
        except Exception:
            # Пытаемся вернуть старую production из архива, чтобы не оставить
            # модель и метаданные от разных версий.
            try:
                shutil.copy2(archive_model_path, model_path)
                shutil.copy2(archive_meta_path, meta_path)
            except OSError:
                logger.exception("Не удалось восстановить production после сбоя promotion")
            raise
        finally:
            tmp_model_path.unlink(missing_ok=True)
            tmp_meta_path.unlink(missing_ok=True)

        promotion_info: dict[str, Any] = {
            "candidate_model": str(candidate_model_path),
            "candidate_meta": str(candidate_meta_path),
            "archive_model": str(archive_model_path),
            "archive_meta": str(archive_meta_path),
            "registry_ok": True,
        }
        try:
            self._update_registry(
                candidate_meta=candidate_meta,
                candidate_metrics=candidate_meta.get("metrics", {}),
                production_metrics=production_metrics,
                production_version=production_version,
                trigger=trigger,
            )
        except Exception as exc:
            logger.exception("Не удалось обновить models/registry.json")
            promotion_info["registry_ok"] = False
            promotion_info["registry_error"] = f"{type(exc).__name__}: {exc}"

        promotion_info["reload"] = reload_api(settings)
        return promotion_info

    def _update_registry(
        self,
        candidate_meta: dict[str, Any],
        candidate_metrics: dict[str, float],
        production_metrics: dict[str, float],
        production_version: str,
        trigger: str,
    ) -> None:
        """Дописывает запись о promoted-модели в models/registry.json."""
        path = self.settings.registry_path
        registry: dict[str, Any] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    registry = loaded
            except (OSError, ValueError):
                logger.warning("registry.json повреждён, создаю заново")

        history = registry.get("history")
        if not isinstance(history, list):
            history = []
        entry = {
            "model_name": candidate_meta["model_name"],
            "model_version": candidate_meta["model_version"],
            "created_at": candidate_meta["created_at"],
            "promoted_at": _utc_iso(),
            "path": str(self.settings.model_path),
            "metrics": candidate_metrics,
            "production_metrics": production_metrics,
            "previous_model_version": production_version,
            "trigger": trigger,
        }
        history = [*history, entry][-100:]
        payload = {
            "updated_at": _utc_iso(),
            "model_name": entry["model_name"],
            "model_version": entry["model_version"],
            "current": entry,
            "history": history,
        }
        _atomic_write_json(path, payload)

    def _complete(
        self,
        result: dict[str, Any],
        now_ts: float,
        update_cooldown: bool,
    ) -> dict[str, Any]:
        """Финализирует прогон: state, Prometheus, cooldown, runs.jsonl."""
        safe_result = _json_safe(result)
        status = str(safe_result.get("status", "failed"))
        result_label = status if status in RUN_RESULTS else "failed"

        CT_RUNS_TOTAL.labels(result=result_label).inc()
        CT_LAST_RUN_TIMESTAMP.set(now_ts)
        if status != "failed":
            CT_LAST_SUCCESS_TIMESTAMP.set(now_ts)

        metrics = safe_result.get("metrics") or {}
        candidate_metrics = metrics.get("candidate") or {}
        production_metrics = metrics.get("production") or {}
        _set_gauge_from_metrics(CT_CANDIDATE_ROC_AUC, candidate_metrics, "roc_auc")
        _set_gauge_from_metrics(CT_PRODUCTION_ROC_AUC, production_metrics, "roc_auc")

        if update_cooldown:
            self._last_run_ts = now_ts
        self._set_last_run(safe_result)
        self._append_run(safe_result)
        return safe_result

    def _append_run(self, result: dict[str, Any]) -> None:
        """Дописывает строку в reports/ct/runs.jsonl; ошибки только логируются."""
        try:
            path = self.settings.runs_path
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(result, ensure_ascii=False, allow_nan=False)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:
            logger.exception("Не удалось записать %s", self.settings.runs_path)


def _get_service(request: Request) -> CTService:
    """Возвращает сервис из lifespan (или создаёт лениво для тестов)."""
    service = getattr(request.app.state, "ct_service", None)
    if service is None:
        service = getattr(request.app.state, "service", None)
    if service is None:
        _init_metrics()
        service = CTService(load_settings())
        request.app.state.ct_service = service
        request.app.state.service = service
    return service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализирует конфигурацию, метрики и оркестратор CT."""
    _init_metrics()
    app.state.ct_service = CTService(load_settings())
    app.state.service = app.state.ct_service
    logger.info("CT service запущен: model=%s", app.state.ct_service.settings.model_path)
    yield


app = FastAPI(
    title="NYC Taxi Continuous Training",
    version="1.0.0",
    description="Continuous Training по алертам дрейфа и quality drop (ЛР7-8)",
    lifespan=lifespan,
)


@app.post("/webhook", tags=["alerting"])
def webhook(payload: dict[str, Any], request: Request) -> JSONResponse:
    """Alertmanager webhook: firing-алерт запускает CT в фоне (202)."""
    raw_alerts = payload.get("alerts")
    alerts = raw_alerts if isinstance(raw_alerts, list) else []
    triggered, names = should_trigger(alerts)
    resolved = str(payload.get("status") or "").lower() == "resolved"

    if triggered and not resolved:
        trigger = ",".join(names)
        _get_service(request).trigger_async(trigger=trigger)
        return JSONResponse(status_code=202, content={"status": "accepted"})
    return JSONResponse(status_code=200, content={"status": "ignored"})


@app.post("/trigger", tags=["training"])
def trigger(request: Request, force: bool = False) -> JSONResponse:
    """Ручной запуск CT; ``force=true`` игнорирует cooldown."""
    result = _get_service(request).run_cycle(trigger="manual", force=force)
    status_code = 409 if result.get("busy") else 200
    return JSONResponse(status_code=status_code, content=_json_safe(result))


@app.get("/status", tags=["system"])
def status(request: Request) -> dict[str, Any]:
    """Последний прогон CT (timestamp, trigger, status, reason, metrics, versions)."""
    return _get_service(request).last_run


@app.get("/metrics", tags=["system"])
def metrics() -> Response:
    """Prometheus text exposition метрик CT."""
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", tags=["system"])
def health(request: Request) -> dict[str, Any]:
    """Живость сервиса и наличие production-модели."""
    service = _get_service(request)
    return {
        "status": "ok",
        "service": "ct",
        "model_present": service.settings.model_path.exists(),
        "last_run_status": service.last_run.get("status"),
    }


def run_cycle(trigger: str = "manual", force: bool = False) -> dict[str, Any]:
    """Запускает цикл у сервиса приложения (удобно для скриптов/тестов)."""
    service = getattr(app.state, "ct_service", None)
    if service is None:
        service = getattr(app.state, "service", None)
    if service is None:
        _init_metrics()
        service = CTService(load_settings())
        app.state.ct_service = service
        app.state.service = service
    return service.run_cycle(trigger=trigger, force=force)
