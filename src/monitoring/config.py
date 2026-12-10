"""Конфигурация monitor-сервиса из переменных окружения (ЛР7–8).

Все пути относительны текущего каталога запуска (как в API и CT). Значения
по умолчанию совпадают с контрактом и `.env.example`; некорректные числа не
роняют сервис, а заменяются значением по умолчанию с предупреждением в лог.

Если production-модель ещё не создана (`models/production.joblib`), пути
автоматически указывают на неизменяемый baseline — так monitor может собрать
reference до первого promotion CT.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_REFERENCE_PATH = "data/monitoring/reference.parquet"
DEFAULT_PREDICTION_DB_PATH = "data/monitoring/inference.db"
DEFAULT_MODEL_PATH = "models/production.joblib"
DEFAULT_META_PATH = "models/production_meta.json"
DEFAULT_BASELINE_MODEL_PATH = "models/baseline.joblib"
DEFAULT_BASELINE_META_PATH = "models/baseline_meta.json"
DEFAULT_FEATURES_PATH = "data/features/train.parquet"
DEFAULT_REPORTS_DIR = "reports/drift"
DEFAULT_INTERVAL_SECONDS = 15.0
DEFAULT_WINDOW_ROWS = 1000
DEFAULT_MIN_ROWS = 300
DEFAULT_DRIFT_SHARE_THRESHOLD = 0.4
DEFAULT_QUALITY_MIN_ROWS = 200
DEFAULT_SAMPLE_ROWS = 20_000
DEFAULT_SEED = 42


def _env_path(name: str, default: str) -> Path:
    """Путь из env; пустая строка и пробелы трактуются как default."""
    raw = os.environ.get(name, "").strip()
    return Path(raw or default)


def env_int(name: str, default: int) -> int:
    """Целое из env; невалидное значение — default с предупреждением."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Некорректное значение %s=%r, использую %s", name, raw, default)
        return default


def env_float(name: str, default: float) -> float:
    """Число с плавающей точкой из env; невалидное — default."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Некорректное значение %s=%r, использую %s", name, raw, default)
        return default


def env_bool(name: str, default: bool = False) -> bool:
    """Булев флаг из env: 1/true/yes/on (регистр не важен)."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _resolve_model_paths() -> tuple[Path, Path]:
    """Пути к модели и метаданным с fallback production → baseline.

    Fallback применяется только к имени `production*`: если явно задан другой
    путь и файла нет, это ошибка конфигурации, а не повод молча взять baseline.
    """
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    meta_env = os.environ.get("META_PATH", "").strip()
    meta_path = Path(meta_env) if meta_env else model_path.with_name(f"{model_path.stem}_meta.json")

    is_production = model_path.stem == Path(DEFAULT_MODEL_PATH).stem
    baseline_model = Path(DEFAULT_BASELINE_MODEL_PATH)
    baseline_meta = Path(DEFAULT_BASELINE_META_PATH)
    if is_production and not model_path.exists() and baseline_model.exists():
        logger.warning(
            "Production-модель %s не найдена, использую baseline %s",
            model_path,
            baseline_model,
        )
        model_path = baseline_model
        if not meta_path.exists() and baseline_meta.exists():
            meta_path = baseline_meta
    return model_path, meta_path


@dataclass(frozen=True)
class MonitorSettings:
    """Настройки monitor-сервиса (значения контракта ЛР7–8)."""

    reference_path: Path = Path(DEFAULT_REFERENCE_PATH)
    prediction_db_path: Path = Path(DEFAULT_PREDICTION_DB_PATH)
    model_path: Path = Path(DEFAULT_MODEL_PATH)
    meta_path: Path = Path(DEFAULT_META_PATH)
    reports_dir: Path = Path(DEFAULT_REPORTS_DIR)
    interval_seconds: float = DEFAULT_INTERVAL_SECONDS
    window_rows: int = DEFAULT_WINDOW_ROWS
    min_rows: int = DEFAULT_MIN_ROWS
    drift_share_threshold: float = DEFAULT_DRIFT_SHARE_THRESHOLD
    quality_min_rows: int = DEFAULT_QUALITY_MIN_ROWS
    disable_loop: bool = False
    reference_features_path: Path = Path(DEFAULT_FEATURES_PATH)
    reference_sample_rows: int = DEFAULT_SAMPLE_ROWS
    reference_seed: int = DEFAULT_SEED


def load_settings() -> MonitorSettings:
    """Собирает :class:`MonitorSettings` из окружения на момент вызова."""
    model_path, meta_path = _resolve_model_paths()
    return MonitorSettings(
        reference_path=_env_path("REFERENCE_PATH", DEFAULT_REFERENCE_PATH),
        prediction_db_path=_env_path("PREDICTION_DB_PATH", DEFAULT_PREDICTION_DB_PATH),
        model_path=model_path,
        meta_path=meta_path,
        reports_dir=_env_path("REPORTS_DIR", DEFAULT_REPORTS_DIR),
        interval_seconds=max(0.1, env_float("MONITOR_INTERVAL_SECONDS", DEFAULT_INTERVAL_SECONDS)),
        window_rows=max(1, env_int("MONITOR_WINDOW_ROWS", DEFAULT_WINDOW_ROWS)),
        min_rows=max(0, env_int("MONITOR_MIN_ROWS", DEFAULT_MIN_ROWS)),
        drift_share_threshold=env_float("DRIFT_SHARE_THRESHOLD", DEFAULT_DRIFT_SHARE_THRESHOLD),
        quality_min_rows=max(0, env_int("QUALITY_MIN_ROWS", DEFAULT_QUALITY_MIN_ROWS)),
        disable_loop=env_bool("MONITOR_DISABLE_LOOP", False),
        reference_features_path=_env_path("REFERENCE_FEATURES_PATH", DEFAULT_FEATURES_PATH),
        reference_sample_rows=max(1, env_int("REFERENCE_SAMPLE_ROWS", DEFAULT_SAMPLE_ROWS)),
        reference_seed=env_int("REFERENCE_SEED", DEFAULT_SEED),
    )


def get_settings() -> MonitorSettings:
    """Псевдоним :func:`load_settings` для удобства интеграции."""
    return load_settings()
