# Бриф A4: ЛР4 — baseline и MLflow

## Владеешь файлами
- `src/training/__init__.py`, `src/training/train.py`, `src/training/evaluate.py`
- `models/` (baseline.joblib и метаданные), `mlruns/` (трекинг MLflow)
- `notebooks/04_mlflow.ipynb`, `reports/lab4_mlflow.md`, `reports/lab4_mlflow_figures/`

## Читать (не менять)
- `src/data/schema.py`, `params.yaml`, `src/features/build.py` (делает A0)

## Запрещено
- `pip install`, `git add/commit/push`, `dvc`, `docker`
- менять чужие файлы (`src/data/*`, `src/quality/*`, `app/*`, `tests/*`, `.github/*`, `params.yaml`, `pyproject.toml`, `requirements*.txt`)
- если пакета не хватает — сообщи в итоге

## Среда
- Windows, PowerShell
- Python СТРОГО: `D:\OpenMusGG\.venv\Scripts\python.exe` (если `import sklearn, mlflow` не проходит — окружение ещё ставится, подожди 60–120 с и повтори)
- Входные данные: `data/features/{train,valid,test}.parquet` — их готовит A0 параллельно. Если файлов нет — жди, проверяй каждые 60 с.

## Задачи

1. **`src/training/train.py`**:
   - Читает фичи (`schema.FEATURE_COLUMNS`), `y = long_trip`.
   - Пайплайн: `ColumnTransformer(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` на `CATEGORICAL_FEATURES`, `passthrough` остальное) + `HistGradientBoostingClassifier(class_weight="balanced", max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=True, random_state=42)`. Параметры брать из `params.yaml` (секция `model`).
   - Baseline: `LogisticRegression(class_weight="balanced", max_iter=1000)` на стратифицированной выборке `baseline.sample_rows` = 1 000 000 строк train, препроцессинг `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`.
   - MLflow: `mlflow.set_tracking_uri` из `params.yaml` (`file:///D:/OpenMusGG/mlruns`), `mlflow.set_experiment("nyc_taxi_long_trip")`. Два run: `baseline_logreg` и `hgb_full`.
   - Логировать: параметры моделей; теги (число строк train, список фич, порог 10.5, git-файлы не трогай); метрики на TEST: `roc_auc`, `pr_auc`, `f1` (порог 0.5), `precision`, `recall`, `accuracy`, `rmse = sqrt(mean((proba - y)^2))` (это запрошенный в задании RMSE для вероятностей — поясни в отчёте), `brier_score`.
   - Артефакты: `roc_curve.png`, `pr_curve.png`, `confusion_matrix.png` (по test), `permutation_importance.png` (по valid-выборке 50k), модели — `mlflow.sklearn.log_model(...)`.
   - Сохранить: `models/baseline.joblib` — полный пайплайн HGB (ColumnTransformer+модель), обученный на train; `models/baseline_meta.json` — `{features, categorical_features, threshold, metrics(test), mlflow_run_id, created_at}`.
   - Переобучение на train+valid не делать, зафиксируй это в отчёте.
2. **`src/training/evaluate.py`**: загрузка joblib, расчёт метрик и графиков на test; вызывается из train.
3. **`reports/lab4_mlflow.md`** (рус.): цель; признаки и антиутечка (почему исключены `trip_distance`, стоимости, длительность, `payment_type`); временной сплит 70/15/15; модели и параметры; таблица метрик baseline vs HGB; выводы про дисбаланс ~19:1 (почему ROC-AUC/PR-AUC/F1 важнее accuracy), пояснение RMSE-по-вероятностям; как смотреть MLflow UI (`mlflow ui`); пути к артефактам.
4. **`notebooks/04_mlflow.ipynb`** (создай через `nbformat`, ячейки code/markdown, рус.): АВТОНОМНЫЙ Colab-блокнот: `pip install mlflow pyarrow scikit-learn joblib matplotlib seaborn pandas`; скачивание parquet с TLC; очистка/фичи/сплит (тот же код, что в скриптах, инлайн); обучение HGB на выборке (параметр `N_ROWS`, по умолчанию 2_000_000 — в Colab быстрее); MLflow в `/content/mlruns`; вывод метрик и графиков; markdown-ячейка с инструкцией `mlflow ui` + `cloudflared` (опционально); выводы. Проверь: `nbformat.read(...)` без ошибок.
5. Если конфликт с `params.yaml` — не менять, сообщить.

## Критерии приёмки
- в MLflow ≥2 run с метриками;
- `models/baseline.joblib` существует и грузится (`joblib.load` + `predict_proba`);
- отчёт с таблицей метрик; ноутбук валиден;
- в итогах: метрики обеих моделей, пути к артефактам.

Тяжёлое обучение (HGB на ~8,5 млн строк, 5–15 мин) запускай одно, не параллель с другими тяжёлыми прогонами.
