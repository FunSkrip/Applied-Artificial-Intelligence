"""Оценка моделей: метрики и графики на тестовой выборке.

Функции используются и из :mod:`src.training.train` (внутри MLflow-run'ов),
и как самостоятельный CLI:

    python -m src.training.evaluate --model models/baseline.joblib \
        --data data/features/test.parquet --out reports/lab4_mlflow_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # без GUI: сохраняем графики в файлы
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

try:
    from sklearn.metrics import brier_score  # sklearn >= 1.8
except ImportError:  # pragma: no cover
    from sklearn.metrics import brier_score_loss as brier_score

THRESHOLD: float = 0.5  # стандартный порог отсечения вероятности


def compute_metrics(
    y_true: pd.Series | np.ndarray, y_proba: np.ndarray, threshold: float = THRESHOLD
) -> dict[str, float]:
    """Считает все метрики ЛР4 на тестовой выборке.

    Параметры
    ----------
    y_true : одномерный массив истинных меток {0, 1}.
    y_proba : одномерный массив вероятностей класса 1.
    threshold : порог отсечения вероятности для бинарных метрик.

    Возвращает
    ----------
    dict с ключами roc_auc, pr_auc, f1, precision, recall, accuracy,
    rmse, brier. ``rmse`` — RMSE между вероятностями и метками
    (по сути корень из Brier-скора, см. пояснение в отчёте).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    y_pred = (y_proba >= threshold).astype(np.int64)

    brier = float(brier_score(y_true, y_proba))
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # RMSE между вероятностью класса 1 и фактической меткой —
        # метрика калиброванности (корень из Brier-скора).
        "rmse": float(np.sqrt(np.mean((y_proba - y_true.astype(np.float64)) ** 2))),
        "brier": brier,
    }


def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, roc_auc: float | None = None):
    """ROC-кривая."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}" if roc_auc is not None else "ROC")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Случайная модель")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривая (test)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_pr_curve(y_true: np.ndarray, y_proba: np.ndarray, pr_auc: float | None = None):
    """Precision-Recall-кривая (информативнее ROC при дисбалансе ~9:1)."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"PR-AUC = {pr_auc:.4f}" if pr_auc is not None else "PR")
    baseline = float(np.mean(y_true))
    ax.axhline(baseline, color="k", ls="--", lw=1, label=f"Базовая доля класса 1 = {baseline:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR-кривая (test)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = THRESHOLD):
    """Матрица ошибок (абсолютные счётчики и доля от класса)."""
    y_pred = (y_proba >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0 (обычная)", "1 (длинная)"])
    ax.set_yticklabels(["0 (обычная)", "1 (длинная)"])
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Факт")
    ax.set_title(f"Матрица ошибок (test, порог {threshold})")
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm.sum(axis=1)[i] if cm.sum(axis=1)[i] else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({share:.1%})",
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def plot_permutation_importance(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    scoring: str = "roc_auc",
    random_state: int = 42,
):
    """Важность признаков по перестановкам (permutation importance)."""
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    order = np.argsort(result.importances_mean)[::-1]
    names = [str(X.columns[i]) for i in order]
    means = result.importances_mean[order]
    stds = result.importances_std[order]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(names)), means, xerr=stds, color="steelblue")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel(f"Падение {scoring} при перестановке признака")
    ax.set_title("Permutation importance (valid, 50k строк)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig, result


def evaluate_model(
    model, X: pd.DataFrame, y: pd.Series, threshold: float = THRESHOLD
) -> dict[str, float]:
    """Считает метрики модели на выборке (X, y)."""
    y_proba = model.predict_proba(X)[:, 1]
    return compute_metrics(y, y_proba, threshold=threshold)


def predict_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Вероятности класса 1 (совместимость pipeline/estimator)."""
    return model.predict_proba(X)[:, 1]


def main() -> None:
    """CLI: загрузка joblib-модели, метрики и графики на test."""
    parser = argparse.ArgumentParser(description="Оценка модели на test")
    parser.add_argument("--model", default="models/baseline.joblib")
    parser.add_argument("--data", default="data/features/test.parquet")
    parser.add_argument("--out", default="reports/lab4_mlflow_figures")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    model_path = project_root / args.model
    data_path = project_root / args.data
    out_dir = project_root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)
    df = pd.read_parquet(data_path)

    # используем только фичи из сохранённых метаданных, если они есть
    meta_path = model_path.with_name(model_path.stem + "_meta.json")
    feature_cols = None
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        feature_cols = list(meta.get("features", []))
    if not feature_cols:
        from src.data.schema import FEATURE_COLUMNS

        feature_cols = list(FEATURE_COLUMNS)

    X = df[feature_cols]
    y = df["long_trip"]
    y_proba = predict_proba(model, X)
    metrics = compute_metrics(y, y_proba, threshold=args.threshold)

    print("Метрики на test:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    plot_roc_curve(y, y_proba, metrics["roc_auc"]).savefig(out_dir / "roc_curve.png", dpi=150)
    plot_pr_curve(y, y_proba, metrics["pr_auc"]).savefig(out_dir / "pr_curve.png", dpi=150)
    plot_confusion_matrix(y, y_proba, args.threshold).savefig(
        out_dir / "confusion_matrix.png", dpi=150
    )
    print(f"Графики сохранены в {out_dir}")


if __name__ == "__main__":
    main()
