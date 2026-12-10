"""Построение reference-набора для мониторинга дрейфа (ЛР7–8).

Reference — стратифицированный сэмпл train-признаков с предсказанием текущей
production-модели (fallback — baseline). Схема parquet строго по контракту:
9 признаков + ``prediction`` (float) + ``long_trip`` (int).

CLI::

    python -m src.monitoring.reference
    python -m src.monitoring.reference --path data/monitoring/reference.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import schema
from src.monitoring.config import (
    DEFAULT_BASELINE_MODEL_PATH,
    load_settings,
)

REFERENCE_COLUMNS: list[str] = [*schema.FEATURE_COLUMNS, "prediction", schema.TARGET_COLUMN]


def _load_model(model_path: str | Path | None = None) -> tuple[Any, Path]:
    """Загружает joblib-модель: явный путь, production или fallback baseline."""
    if model_path is not None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Модель не найдена: {path}")
        return joblib.load(path), path

    path = load_settings().model_path
    if not path.exists():
        baseline = Path(DEFAULT_BASELINE_MODEL_PATH)
        if path.stem == "production" and baseline.exists():
            path = baseline
    if not path.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {path} (baseline {DEFAULT_BASELINE_MODEL_PATH} тоже отсутствует)"
        )
    return joblib.load(path), path


def _positive_proba(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Вероятность класса 1 с учётом порядка ``classes_`` пайплайна."""
    matrix = np.asarray(model.predict_proba(features), dtype=float)
    if matrix.ndim == 1:
        return matrix
    if matrix.shape[1] == 1:
        return matrix[:, 0]
    classes = list(getattr(model, "classes_", [0, 1]))
    index = classes.index(1) if 1 in classes else matrix.shape[1] - 1
    return matrix[:, index]


def _load_features(path: str | Path, sample_rows: int, seed: int) -> pd.DataFrame:
    """Читает train-признаки, проверяет схему и делает сэмпл."""
    features_path = Path(path)
    if not features_path.exists():
        raise FileNotFoundError(f"Файл признаков не найден: {features_path}")
    if sample_rows <= 0:
        raise ValueError("sample_rows должен быть положительным")

    frame = pd.read_parquet(features_path)
    required = [*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"В {features_path} отсутствуют колонки: {missing}")

    frame = frame[required].reset_index(drop=True)
    if len(frame) > sample_rows:
        frame = frame.sample(n=sample_rows, random_state=seed).reset_index(drop=True)

    target = pd.to_numeric(frame[schema.TARGET_COLUMN], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("long_trip должен принимать только значения 0/1 без пропусков")
    frame[schema.TARGET_COLUMN] = target.astype("int8")
    return frame


def build_reference(
    path: str | Path,
    features_path: str | Path = "data/features/train.parquet",
    sample_rows: int = 20_000,
    seed: int = 42,
    model_path: str | Path | None = None,
) -> pd.DataFrame:
    """Строит reference parquet с предсказанием модели и возвращает DataFrame.

    Берёт 9 признаков и ``long_trip`` из train-файла, при необходимости
    семплирует ``sample_rows`` строк (``random_state=seed``), считает
    ``prediction = predict_proba[:, 1]`` и пишет parquet рядом с ``path``.
    Родительский каталог создаётся автоматически.
    """
    frame = _load_features(features_path, sample_rows=sample_rows, seed=seed)
    model, used_model_path = _load_model(model_path)

    features = frame[list(schema.FEATURE_COLUMNS)].copy()
    for column in schema.CATEGORICAL_FEATURES:
        if isinstance(features[column].dtype, pd.CategoricalDtype):
            features[column] = features[column].astype("object")

    reference = features.copy()
    reference["prediction"] = _positive_proba(model, features).astype("float64")
    reference[schema.TARGET_COLUMN] = frame[schema.TARGET_COLUMN].to_numpy(dtype="int8")
    reference = reference[REFERENCE_COLUMNS].reset_index(drop=True)

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    reference.to_parquet(target_path, index=False)

    share = float(reference[schema.TARGET_COLUMN].mean()) if len(reference) else 0.0
    print(
        f"Reference: {target_path} | строк={len(reference)} | "
        f"long_trip=1 доля={share:.2%} | модель={used_model_path}"
    )
    return reference


def ensure_reference(
    path: str | Path | None = None,
    features_path: str | Path | None = None,
    sample_rows: int | None = None,
    seed: int | None = None,
) -> Path:
    """Возвращает путь к reference; если файла нет — строит его.

    Аргументы по умолчанию берутся из env (``REFERENCE_PATH`` и параметры
    сборки). Ошибки построения пробрасываются вызывающему коду: сервис
    логирует их и продолжает работать без reference.
    """
    settings = load_settings()
    target = Path(path) if path is not None else settings.reference_path
    if target.exists():
        return target

    build_reference(
        target,
        features_path=(
            Path(features_path) if features_path is not None else settings.reference_features_path
        ),
        sample_rows=(sample_rows if sample_rows is not None else settings.reference_sample_rows),
        seed=seed if seed is not None else settings.reference_seed,
        model_path=settings.model_path,
    )
    return target


def main(argv: list[str] | None = None) -> int:
    """CLI ручной сборки reference: ``python -m src.monitoring.reference``."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Сборка reference.parquet для Evidently (ЛР7–8)")
    parser.add_argument("--path", default=str(settings.reference_path))
    parser.add_argument("--features", default=str(settings.reference_features_path))
    parser.add_argument("--sample-rows", type=int, default=settings.reference_sample_rows)
    parser.add_argument("--seed", type=int, default=settings.reference_seed)
    parser.add_argument(
        "--model",
        default=str(settings.model_path),
        help="путь к joblib-модели (по умолчанию production с fallback baseline)",
    )
    args = parser.parse_args(argv)

    build_reference(
        args.path,
        features_path=args.features,
        sample_rows=args.sample_rows,
        seed=args.seed,
        model_path=args.model,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
