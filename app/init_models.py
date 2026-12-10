"""CLI: инициализация production-модели из baseline (ЛР7–8).

`python -m app.init_models` копирует `models/baseline.joblib` и
`models/baseline_meta.json` в `models/production.joblib` и
`models/production_meta.json`, только если целевых файлов ещё нет.

Пути переопределяются переменными окружения:
- `MODEL_PATH` / `META_PATH` — целевые production-файлы;
- `BASELINE_MODEL_PATH` / `BASELINE_META_PATH` — исходные baseline-файлы.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

DEFAULT_MODEL_PATH = "models/production.joblib"
DEFAULT_BASELINE_MODEL_PATH = "models/baseline.joblib"


def _resolve_paths() -> tuple[Path, Path, Path, Path]:
    """Определяет пути production/baseline с учётом env (как в app/main.py)."""
    model_path = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    meta_env = os.environ.get("META_PATH", "").strip()
    meta_path = Path(meta_env) if meta_env else model_path.with_name(model_path.stem + "_meta.json")

    baseline_model = Path(os.environ.get("BASELINE_MODEL_PATH", DEFAULT_BASELINE_MODEL_PATH))
    baseline_meta_env = os.environ.get("BASELINE_META_PATH", "").strip()
    baseline_meta = (
        Path(baseline_meta_env)
        if baseline_meta_env
        else baseline_model.with_name(baseline_model.stem + "_meta.json")
    )
    return model_path, meta_path, baseline_model, baseline_meta


def _copy_if_missing(source: Path, target: Path) -> bool:
    """Копирует source -> target, если target отсутствует; True при копировании."""
    if target.exists():
        print(f"[init_models] уже существует: {target}")
        return False
    if not source.exists():
        raise FileNotFoundError(f"Исходный файл не найден: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    print(f"[init_models] скопировано: {source} -> {target}")
    return True


def main() -> int:
    """Создаёт production-модель и метаданные из baseline, если их нет."""
    model_path, meta_path, baseline_model, baseline_meta = _resolve_paths()
    try:
        _copy_if_missing(baseline_model, model_path)
        _copy_if_missing(baseline_meta, meta_path)
    except (OSError, FileNotFoundError) as exc:
        print(f"[init_models] ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
