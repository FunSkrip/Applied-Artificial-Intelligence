"""Обучение кандидата для continuous training (ЛР7-8).

Модуль намеренно не зависит от MLflow: история прогонов CT хранится в JSONL,
а метаданные — в JSON рядом с joblib-моделью. Пайплайн повторяет baseline из
ноутбука ЛР4:

    ColumnTransformer(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        passthrough,
    ) + HistGradientBoostingClassifier(class_weight="balanced", ...)

Порядок строк в parquet считается хронологическим: :func:`time_split` не
сортирует и не перемешивает данные, а просто режет их на последовательные
блоки (train — прошлое, valid — будущее).

CLI::

    python -m src.training.train \\
        --features data/features/train.parquet \\
        --valid data/features/valid.parquet \\
        --out models/candidate.joblib
"""

from __future__ import annotations

import argparse
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.data import schema

DEFAULT_DECISION_THRESHOLD: float = 0.5
# Ориентир для данных 2019-01; CLI по возможности читает точный порог из meta.json.
DEFAULT_LONG_TRIP_THRESHOLD: float = 25.2
METRIC_KEYS: tuple[str, ...] = ("roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy")


def load_features(path: str | Path) -> pd.DataFrame:
    """Читает parquet с признаками и целью ``long_trip``.

    Оставляет ровно ``schema.FEATURE_COLUMNS`` + ``long_trip`` в стабильном
    порядке. Лишние колонки отбрасываются, индекс пересоздаётся. Пустые или
    небинарные метки — ошибка контракта.
    """
    df = pd.read_parquet(path)
    required = [*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"В {path} отсутствуют обязательные колонки: {missing}")

    result = df[required].copy().reset_index(drop=True)
    target = pd.to_numeric(result[schema.TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError("В long_trip есть пропуски или нечисловые значения")
    if not target.isin([0, 1]).all():
        raise ValueError("long_trip должен принимать только значения 0/1")
    result[schema.TARGET_COLUMN] = target.astype("int8")
    return result


def time_split(df: pd.DataFrame, valid_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит данные на train/valid по исходному порядку строк.

    Порядок parquet уже хронологический, поэтому сортировка не выполняется:
    первые ``1 - valid_frac`` строк — train, последние — valid (будущее).
    Возвращает копии с пересозданным индексом.
    """
    if not 0.0 < valid_frac < 1.0:
        raise ValueError("valid_frac должно лежать в интервале (0, 1)")
    n_rows = len(df)
    if n_rows < 2:
        raise ValueError("Для временного сплита нужно минимум 2 строки")

    n_valid = max(1, int(n_rows * valid_frac))
    n_train = n_rows - n_valid
    if n_train <= 0:
        raise ValueError("После выделения valid не осталось строк для train")

    train = df.iloc[:n_train].reset_index(drop=True).copy()
    valid = df.iloc[n_train:].reset_index(drop=True).copy()
    return train, valid


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Создаёт пайплайн OrdinalEncoder + HistGradientBoostingClassifier."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ord",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                schema.CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", schema.NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    classifier = HistGradientBoostingClassifier(
        class_weight="balanced",
        max_iter=200,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=True,
        random_state=random_state,
    )
    return Pipeline([("prep", preprocessor), ("clf", classifier)])


def _limit_rows(
    df: pd.DataFrame,
    max_rows: int | None,
    random_state: int,
) -> pd.DataFrame:
    """Ограничивает обучающую выборку, по возможности сохраняя баланс классов."""
    if max_rows is None or len(df) <= int(max_rows):
        return df
    if int(max_rows) <= 0:
        raise ValueError("max_rows должен быть положительным или None")

    target = df[schema.TARGET_COLUMN]
    stratify = target if target.nunique() == 2 else None
    try:
        sampled, _ = train_test_split(
            df,
            train_size=int(max_rows),
            stratify=stratify,
            random_state=random_state,
        )
    except ValueError:
        # Слишком маленькие классы для стратификации — обычная случайная выборка.
        sampled = df.sample(n=int(max_rows), random_state=random_state)
    return sampled


def train_pipeline(
    train_df: pd.DataFrame,
    max_rows: int | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Обучает пайплайн на признаках и ``long_trip``.

    Поддерживает ``store_and_fwd_flag`` как pandas ``category``, так и как
    строки. Категориальные колонки кодируются OrdinalEncoder, неизвестные
    значения получают код -1. Требует наличия обоих классов.
    """
    missing = [column for column in schema.FEATURE_COLUMNS if column not in train_df.columns]
    if schema.TARGET_COLUMN not in train_df.columns:
        missing.append(schema.TARGET_COLUMN)
    if missing:
        raise ValueError(f"В обучающих данных нет колонок: {missing}")

    data = _limit_rows(train_df, max_rows=max_rows, random_state=random_state)
    target = pd.to_numeric(data[schema.TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError("В long_trip есть пропуски или нечисловые значения")
    if target.nunique() < 2:
        raise ValueError("Для обучения нужны оба класса long_trip (0 и 1)")

    features = data[list(schema.FEATURE_COLUMNS)].copy()
    # sklearn корректно работает и с category, и со строками; приводим category
    # к object, чтобы поведение не зависело от набора категорий в parquet.
    for column in schema.CATEGORICAL_FEATURES:
        if isinstance(features[column].dtype, pd.CategoricalDtype):
            features[column] = features[column].astype("object")

    model = build_pipeline(random_state=random_state)
    model.fit(features, target.astype("int8"))
    return model


def predict_positive_proba(model: Any, features: pd.DataFrame) -> np.ndarray:
    """Вероятности класса 1 с учётом порядка ``classes_`` пайплайна."""
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim == 2:
        if probabilities.shape[1] == 1:
            return probabilities[:, 0]
        classes = list(getattr(model, "classes_", [0, 1]))
        positive_index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
        return probabilities[:, positive_index]
    return probabilities.ravel()


def evaluate(
    model: Any,
    df: pd.DataFrame,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> dict[str, float]:
    """Считает метрики классификации на holdout.

    Возвращает ``roc_auc``, ``pr_auc``, ``f1``, ``precision``, ``recall``,
    ``accuracy`` при пороге вероятности 0.5. Если в выборке только один класс
    (или она пуста), метрики не определены: возвращаются ``NaN`` без исключения.
    """
    missing = [column for column in schema.FEATURE_COLUMNS if column not in df.columns]
    if schema.TARGET_COLUMN not in df.columns:
        missing.append(schema.TARGET_COLUMN)
    if missing:
        raise ValueError(f"В данных для оценки нет колонок: {missing}")
    if len(df) == 0:
        return {key: float("nan") for key in METRIC_KEYS}

    target_raw = pd.to_numeric(df[schema.TARGET_COLUMN], errors="coerce")
    if target_raw.isna().any():
        raise ValueError("В long_trip есть пропуски или нечисловые значения")
    target = target_raw.to_numpy(dtype=np.int64)
    if np.unique(target).size < 2:
        return {key: float("nan") for key in METRIC_KEYS}

    probabilities = predict_positive_proba(model, df[list(schema.FEATURE_COLUMNS)])
    predictions = (probabilities >= threshold).astype(np.int64)
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "pr_auc": float(average_precision_score(target, probabilities)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(target, predictions)),
    }


def _jsonable(value: Any) -> Any:
    """Рекурсивно приводит значение к безопасному для JSON виду."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def _build_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Дополняет метаданные обязательными полями контракта CT."""
    payload = dict(meta or {})
    threshold = payload.get("threshold", payload.get("long_trip_threshold_min"))
    if threshold is None:
        threshold = DEFAULT_LONG_TRIP_THRESHOLD
    threshold = float(threshold)
    payload["threshold"] = threshold
    payload["long_trip_threshold_min"] = threshold
    if payload.get("decision_threshold") is None:
        payload["decision_threshold"] = DEFAULT_DECISION_THRESHOLD
    if not payload.get("features"):
        payload["features"] = list(schema.FEATURE_COLUMNS)
    if not payload.get("categorical_features"):
        payload["categorical_features"] = list(schema.CATEGORICAL_FEATURES)
    if not payload.get("numeric_features"):
        payload["numeric_features"] = list(schema.NUMERIC_FEATURES)
    if not payload.get("model_name"):
        payload["model_name"] = "hist_gradient_boosting"
    if not payload.get("model_version"):
        payload["model_version"] = uuid.uuid4().hex
    if not payload.get("created_at"):
        payload["created_at"] = datetime.now(timezone.utc).isoformat()
    metrics = payload.get("metrics")
    if metrics is None:
        metrics = payload.get("metrics_test") or {}
    payload["metrics"] = metrics
    if payload.get("metrics_test") is None:
        payload["metrics_test"] = metrics
    return payload


def save_model(
    model: Any,
    meta: dict[str, Any] | None,
    model_path: str | Path,
    meta_path: str | Path,
) -> dict[str, Any]:
    """Сохраняет joblib-модель и JSON-метаданные.

    В метаданные добавляются обязательные поля: ``threshold``,
    ``decision_threshold``, ``features``, ``categorical_features``,
    ``model_name``, ``model_version``, ``created_at`` и ``metrics``.
    JSON пишется атомарно (временный файл + ``os.replace``).
    """
    model_path = Path(model_path)
    meta_path = Path(meta_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    payload = _build_meta(meta)
    joblib.dump(model, model_path)

    serialized = json.dumps(
        _jsonable(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    tmp_path = meta_path.with_name(f".{meta_path.name}.tmp-{uuid.uuid4().hex}")
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, meta_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return payload


def _default_threshold() -> float:
    """Порог long_trip из data/processed/meta.json, иначе ориентир 25.2."""
    path = Path("data/processed/meta.json")
    if path.exists():
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return DEFAULT_LONG_TRIP_THRESHOLD


def main(argv: list[str] | None = None) -> int:
    """CLI: обучение кандидата и оценка на отдельном valid (или 80/20)."""
    parser = argparse.ArgumentParser(description="Обучение кандидата CT (ЛР7-8)")
    parser.add_argument("--features", default="data/features/train.parquet")
    parser.add_argument(
        "--valid",
        default="",
        help="отдельный valid; пусто — сделать time split от features",
    )
    parser.add_argument("--out", default="models/candidate.joblib")
    parser.add_argument("--meta", default="", help="путь к meta.json (по умолчанию рядом с --out)")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--valid-frac", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--model-name", default="candidate_hgb")
    args = parser.parse_args(argv)

    features = load_features(args.features)
    if args.valid:
        train_df = features
        valid_df = load_features(args.valid)
    else:
        train_df, valid_df = time_split(features, valid_frac=args.valid_frac)

    model = train_pipeline(train_df, max_rows=args.max_rows, random_state=42)
    metrics = evaluate(model, valid_df)
    threshold = args.threshold if args.threshold is not None else _default_threshold()

    meta: dict[str, Any] = {
        "threshold": threshold,
        "decision_threshold": DEFAULT_DECISION_THRESHOLD,
        "model_name": args.model_name,
        "model_version": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "n_train": len(train_df),
        "n_valid": len(valid_df),
    }
    out_path = Path(args.out)
    meta_path = Path(args.meta) if args.meta else out_path.with_name(f"{out_path.stem}_meta.json")
    save_model(model, meta, out_path, meta_path)

    print(f"Модель: {out_path}")
    print(f"Метаданные: {meta_path}")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if math.isfinite(value) else f"  {name}: n/a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
