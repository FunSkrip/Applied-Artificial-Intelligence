"""Обучение моделей ЛР4 (baseline + HGB) с трекингом MLflow.

Запуск (из корня проекта, одним тяжёлым прогоном):

    python -m src.training.train            # полный прогон (baseline + HGB)
    python -m src.training.train --skip-baseline   # только HGB
    python -m src.training.train --skip-hgb        # только baseline

Скрипт ждёт появления data/features/{train,valid,test}.parquet и
data/processed/meta.json (их готовит агент A0), проверяя каждые 60 с.

Результаты:
- MLflow (tracking_uri из params.yaml, эксперимент nyc_taxi_long_trip):
  два run'а `baseline_logreg` и `hgb_full` с параметрами, тегами,
  метриками на test, графиками и залогированными моделями;
- models/baseline.joblib — полный пайплайн HGB (продакшн-кандидат);
- models/baseline_meta.json — метаданные (фичи, порог, метрики, run_id);
- reports/lab4_mlflow_figures/*.png — копии графиков для отчёта.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # без GUI
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# импорты модулей проекта (src/...)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.training.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_permutation_importance,
    plot_pr_curve,
    plot_roc_curve,
    predict_proba,
)

PREDICT_THRESHOLD = 0.5  # порог отсечения для бинарных метрик


# ---------------------------------------------------------------------------
# Загрузка конфигурации и данных
# ---------------------------------------------------------------------------
def load_params() -> dict:
    """Читает params.yaml из корня проекта."""
    with open(PROJECT_ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def wait_for_data(paths: list[Path], poll_seconds: int = 60) -> None:
    """Ждёт появления всех файлов, проверяя каждые poll_seconds секунд."""
    missing = [p for p in paths if not p.exists()]
    while missing:
        shown = ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in missing)
        print(f"[wait] нет файлов: {shown}; проверю через {poll_seconds} с ...", flush=True)
        time.sleep(poll_seconds)
        missing = [p for p in paths if not p.exists()]
    print("[wait] все входные файлы на месте", flush=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """Загружает train/valid/test и порог long_trip из meta.json."""
    params = load_params()
    features_dir = PROJECT_ROOT / params["data"]["features_dir"]
    meta_path = PROJECT_ROOT / params["data"]["meta_path"]
    paths = [
        features_dir / "train.parquet",
        features_dir / "valid.parquet",
        features_dir / "test.parquet",
        meta_path,
    ]
    wait_for_data(paths)

    cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    train = pd.read_parquet(paths[0], columns=cols)
    valid = pd.read_parquet(paths[1], columns=cols)
    test = pd.read_parquet(paths[2], columns=cols)

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    threshold = float(meta["threshold"])
    print(
        f"[data] train={len(train):,} valid={len(valid):,} test={len(test):,} "
        f"threshold={threshold:.4f} мин",
        flush=True,
    )
    return train, valid, test, threshold


def stratified_sample(df: pd.DataFrame, n: int, random_state: int) -> pd.DataFrame:
    """Стратифицированная выборка до n строк (если n меньше размера)."""
    if n >= len(df):
        return df
    sample, _ = train_test_split(
        df,
        train_size=n,
        stratify=df[TARGET_COLUMN],
        random_state=random_state,
    )
    return sample


# ---------------------------------------------------------------------------
# Пайплайны моделей
# ---------------------------------------------------------------------------
def build_baseline_pipeline(params: dict) -> Pipeline:
    """Baseline: OHE(категориальные) + StandardScaler(sparse-безопасно) + LogReg.

    OHE на ~540 колонок даёт разреженную матрицу; StandardScaler(with_mean=False)
    не центрирует данные, поэтому сохраняет разреженность и не «взрывает» память.
    solver="liblinear" хорошо работает с разреженными матрицами и поддержкой
    class_weight="balanced".
    """
    cfg = params["baseline"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("ohe", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("scaler", StandardScaler(with_mean=False)),  # sparse-безопасно
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=int(cfg["max_iter"]),
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )


def build_hgb_pipeline(params: dict) -> Pipeline:
    """Основная модель: OrdinalEncoder(категориальные) + HistGradientBoosting.

    HGB сам умеет работать с категориальными кодами (через OrdinalEncoder),
    не требует масштабирования и обучается на полных ~5 млн строках.
    """
    cfg = params["model"]
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ord",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "model",
                HistGradientBoostingClassifier(
                    class_weight=str(cfg.get("class_weight", "balanced")),
                    max_iter=int(cfg.get("max_iter", 200)),
                    learning_rate=float(cfg.get("learning_rate", 0.1)),
                    max_leaf_nodes=int(cfg.get("max_leaf_nodes", 31)),
                    l2_regularization=float(cfg.get("l2_regularization", 0.0)),
                    early_stopping=True,
                    random_state=int(cfg.get("random_state", 42)),
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
def setup_mlflow(params: dict) -> None:
    """Настраивает tracking URI и эксперимент."""
    # MLflow >= 3.18 перевёл файловый backend (file:///...) в maintenance mode;
    # бриф требует именно file:///D:/OpenMusGG/mlruns, поэтому разрешаем его явно.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment"])


def log_test_metrics(y_true: pd.Series, y_proba, figures_dir: Path, prefix: str) -> dict:
    """Считает метрики на test, логирует их и графики в MLflow + файлы."""
    metrics = compute_metrics(y_true, y_proba, threshold=PREDICT_THRESHOLD)
    mlflow.log_metrics(metrics)

    fig_roc = plot_roc_curve(y_true, y_proba, metrics["roc_auc"])
    fig_pr = plot_pr_curve(y_true, y_proba, metrics["pr_auc"])
    fig_cm = plot_confusion_matrix(y_true, y_proba, threshold=PREDICT_THRESHOLD)
    mlflow.log_figure(fig_roc, "roc_curve.png")
    mlflow.log_figure(fig_pr, "pr_curve.png")
    mlflow.log_figure(fig_cm, "confusion_matrix.png")

    # копии для отчёта
    for name, fig in [("roc_curve", fig_roc), ("pr_curve", fig_pr), ("confusion_matrix", fig_cm)]:
        fig.savefig(figures_dir / f"{prefix}_{name}.png", dpi=150)

    for fig in (fig_roc, fig_pr, fig_cm):
        plt.close(fig)
    return metrics


DEFAULT_TRUSTED_TYPES: list[str] = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.compose._column_transformer._RemainderColsList",
]


def log_model_safe(pipeline, artifact_path: str, trusted_types: list[str] | None = None) -> None:
    """Логирует sklearn-модель в MLflow с fallback'ами.

    mlflow >= 3.x сериализует sklearn через skops, который блокирует внутренние
    типы (TreePredictor у HGB, _RemainderColsList у ColumnTransformer) без явного
    доверия. Если skops не сработал — пробуем pickle, затем joblib-артефакт.
    """
    types = trusted_types or DEFAULT_TRUSTED_TYPES
    try:
        mlflow.sklearn.log_model(pipeline, name=artifact_path, skops_trusted_types=types)
    except Exception as exc:  # noqa: BLE001 — совместимость версий mlflow/sklearn
        print(f"[warn] skops log_model не сработал: {exc}; пробую pickle", flush=True)
        try:
            mlflow.sklearn.log_model(
                pipeline, name=artifact_path, serialization_format="pickle"
            )
        except Exception as exc2:  # noqa: BLE001
            print(f"[warn] pickle log_model не сработал: {exc2}; сохраняю joblib", flush=True)
            tmp = PROJECT_ROOT / "models" / "_tmp_model.joblib"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, tmp)
            mlflow.log_artifact(str(tmp), artifact_path)
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------
def train_baseline(
    params: dict,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    threshold: float,
    figures_dir: Path,
) -> dict:
    """Baseline-модель: LogReg на стратифицированной выборке 1 млн строк."""
    cfg = params["baseline"]
    sample = stratified_sample(train, int(cfg["sample_rows"]), random_state=42)

    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    setup_mlflow(params)
    with mlflow.start_run(run_name="baseline_logreg") as run:
        mlflow.set_tag("model_type", "LogisticRegression (baseline)")
        mlflow.set_tag("n_train_rows", str(len(train)))
        mlflow.set_tag("n_valid_rows", str(len(valid)))
        mlflow.set_tag("n_test_rows", str(len(test)))
        mlflow.set_tag("features", ",".join(FEATURE_COLUMNS))
        mlflow.set_tag("target", TARGET_COLUMN)
        mlflow.set_tag("train_class1_share", f"{train[TARGET_COLUMN].mean():.4f}")
        mlflow.set_tag("baseline_sample_rows", str(len(sample)))
        mlflow.log_param("long_trip_threshold_min", threshold)
        mlflow.log_params(
            {
                "model": "LogisticRegression",
                "class_weight": "balanced",
                "solver": "liblinear",
                "max_iter": int(cfg["max_iter"]),
                "sample_rows": int(cfg["sample_rows"]),
                "preprocessing": "OneHotEncoder(handle_unknown='ignore') + "
                "StandardScaler(with_mean=False)",
            }
        )

        print(f"[baseline] обучаю LogReg на {len(sample):,} строках ...", flush=True)
        t0 = time.time()
        pipe = build_baseline_pipeline(params)
        pipe.fit(sample[FEATURE_COLUMNS], sample[TARGET_COLUMN])
        print(f"[baseline] обучено за {time.time() - t0:.1f} с", flush=True)

        y_proba = predict_proba(pipe, X_test)
        metrics = log_test_metrics(y_test, y_proba, figures_dir, "baseline")

        # permutation importance на 50k строках valid (3 повтора — быстрее)
        valid_sample = stratified_sample(valid, 50_000, random_state=42)
        fig_pi, _ = plot_permutation_importance(
            pipe,
            valid_sample[FEATURE_COLUMNS],
            valid_sample[TARGET_COLUMN],
            n_repeats=3,
            scoring="roc_auc",
        )
        mlflow.log_figure(fig_pi, "permutation_importance.png")
        fig_pi.savefig(figures_dir / "baseline_permutation_importance.png", dpi=150)
        plt.close(fig_pi)

        log_model_safe(pipe, "model")
        run_id = run.info.run_id
        print(f"[baseline] MLflow run_id={run_id}", flush=True)
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}", flush=True)
    return metrics


def train_hgb(
    params: dict,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    threshold: float,
    figures_dir: Path,
) -> dict:
    """Основная модель: HGB на полном train (~5 млн строк)."""
    cfg = params["model"]

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]
    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    setup_mlflow(params)
    with mlflow.start_run(run_name="hgb_full") as run:
        mlflow.set_tag("model_type", "HistGradientBoostingClassifier (full train)")
        mlflow.set_tag("n_train_rows", str(len(train)))
        mlflow.set_tag("n_valid_rows", str(len(valid)))
        mlflow.set_tag("n_test_rows", str(len(test)))
        mlflow.set_tag("features", ",".join(FEATURE_COLUMNS))
        mlflow.set_tag("target", TARGET_COLUMN)
        mlflow.set_tag("train_class1_share", f"{train[TARGET_COLUMN].mean():.4f}")
        mlflow.log_param("long_trip_threshold_min", threshold)
        mlflow.log_params(
            {
                "model": "HistGradientBoostingClassifier",
                "class_weight": str(cfg.get("class_weight", "balanced")),
                "max_iter": int(cfg.get("max_iter", 200)),
                "learning_rate": float(cfg.get("learning_rate", 0.1)),
                "max_leaf_nodes": int(cfg.get("max_leaf_nodes", 31)),
                "l2_regularization": float(cfg.get("l2_regularization", 0.0)),
                "early_stopping": True,
                "random_state": int(cfg.get("random_state", 42)),
                "preprocessing": "OrdinalEncoder(handle_unknown='use_encoded_value', "
                "unknown_value=-1)",
            }
        )

        print(f"[hgb] обучаю HGB на {len(train):,} строках (тяжёлый прогон) ...", flush=True)
        t0 = time.time()
        pipe = build_hgb_pipeline(params)
        pipe.fit(X_train, y_train)
        print(f"[hgb] обучено за {(time.time() - t0) / 60:.1f} мин", flush=True)

        y_proba = predict_proba(pipe, X_test)
        metrics = log_test_metrics(y_test, y_proba, figures_dir, "hgb")

        # permutation importance на 50k строках valid
        valid_sample = stratified_sample(valid, 50_000, random_state=42)
        fig_pi, _ = plot_permutation_importance(
            pipe,
            valid_sample[FEATURE_COLUMNS],
            valid_sample[TARGET_COLUMN],
            n_repeats=5,
            scoring="roc_auc",
        )
        mlflow.log_figure(fig_pi, "permutation_importance.png")
        fig_pi.savefig(figures_dir / "hgb_permutation_importance.png", dpi=150)
        plt.close(fig_pi)

        log_model_safe(
            pipe,
            "model",
        )
        run_id = run.info.run_id

        # финальные артефакты: joblib + метаданные
        models_dir = PROJECT_ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, models_dir / "baseline.joblib")
        meta = {
            "features": list(FEATURE_COLUMNS),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "numeric_features": list(NUMERIC_FEATURES),
            "long_trip_threshold_min": threshold,
            "model": "HistGradientBoostingClassifier",
            "metrics_test": {k: round(float(v), 6) for k, v in metrics.items()},
            "mlflow_run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": "Обучен на train; retrain на train+valid не выполнялся "
            "(зафиксировано в отчёте ЛР4)",
        }
        with open(models_dir / "baseline_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[hgb] MLflow run_id={run_id}", flush=True)
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}", flush=True)
    return metrics


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="ЛР4: обучение baseline + HGB с MLflow")
    parser.add_argument("--skip-baseline", action="store_true", help="не обучать baseline (LogReg)")
    parser.add_argument("--skip-hgb", action="store_true", help="не обучать HGB (полную модель)")
    parser.add_argument(
        "--wait-seconds", type=int, default=60, help="интервал проверки входных файлов"
    )
    args = parser.parse_args()

    params = load_params()
    train, valid, test, threshold = load_data()

    figures_dir = PROJECT_ROOT / "reports" / "lab4_mlflow_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    baseline_metrics = None
    hgb_metrics = None

    if not args.skip_baseline:
        baseline_metrics = train_baseline(params, train, valid, test, threshold, figures_dir)
    if not args.skip_hgb:
        hgb_metrics = train_hgb(params, train, valid, test, threshold, figures_dir)

    print("\n=== Итоги ===", flush=True)
    if baseline_metrics:
        print("baseline_logreg (test):")
        for k, v in baseline_metrics.items():
            print(f"  {k}: {v:.4f}")
    if hgb_metrics:
        print("hgb_full (test):")
        for k, v in hgb_metrics.items():
            print(f"  {k}: {v:.4f}")
    print(f"Порог long_trip: {threshold:.4f} мин", flush=True)


if __name__ == "__main__":
    main()
