# ЛР4: Baseline и MLflow — прогноз `long_trip` для NYC Yellow Taxi (2019-01)

## 1. Цель

Построить две модели бинарной классификации «длинная поездка» (`long_trip`) для
данных NYC Yellow Taxi за январь 2019 г. и организовать их воспроизводимый трекинг
в **MLflow**:

- **baseline** — логистическая регрессия на стратифицированной выборке 1 000 000 строк;
- **основная модель** — HistGradientBoostingClassifier на полном train (~5,2 млн строк).

Критерий качества — метрики на отложенном **test** (последние 15 % января по времени):
ROC-AUC, PR-AUC, F1/precision/recall/accuracy (порог 0.5), RMSE по вероятностям и
Brier-скор.

## 2. Данные, признаки и антиутечка

Источник — официальный `yellow_tripdata_2019-01.parquet` (TLC), 7 696 617 строк.
Очистка повторяет ЛР3 (агент A0): дубликаты, `tpep_*` → datetime, `inf` → NaN,
`dropna`, правила качества (`dropoff > pickup`, `0 < duration ≤ 720 мин`,
`passenger_count ∈ [1, 6]`, `distance > 0`, `fare > 0`, `total > 0`).
После очистки — 7 470 827 строк (удалено 2.93 %).

**Целевой признак**: `long_trip = (trip_duration_min >= threshold)`, где
`threshold` — 90-й перцентиль положительных длительностей ≤ 720 мин, вычисленный
**до** фильтрации. Фактическое значение в этом прогоне — **25.2 мин**
(`data/processed/meta.json`). Доля класса 1 ≈ **10.08 %** — дисбаланс ≈ 9:1.

**Признаки — только pre-trip** (`schema.FEATURE_COLUMNS`):

| Признак | Тип | Описание |
|---|---|---|
| `pickup_hour` | числовой | час посадки 0–23 |
| `pickup_dayofweek` | числовой | день недели 0–6 |
| `is_weekend` | числовой | 1, если день недели ≥ 5 |
| `passenger_count` | числовой | пассажиры 1–6 |
| `VendorID` | категориальный | поставщик данных |
| `RatecodeID` | категориальный | код тарифа |
| `store_and_fwd_flag` | категориальный | поездка сохранена до отправки |
| `PULocationID`, `DOLocationID` | категориальный | зоны посадки/высадки |

**Почему исключены** `trip_distance`, `fare_amount`, `tip_amount`, `total_amount`,
`payment_type` и `trip_duration_min`: всё это становится известно **только после
завершения поездки**. Модель предсказывает длительность по данным, доступным до
посадки, поэтому включение этих колонок было бы утечкой целевой переменной
(особенно `trip_distance` и стоимости, которые практически совпадают с длительностью).
Координат в наборе нет — только идентификаторы зон.

## 3. Временной сплит 70/15/15

Данные отсортированы по `tpep_pickup_datetime` и разрезаны последовательными
блоками: первые 70 % января — train, следующие 15 % — valid, последние 15 % — test.
Временной сплит (а не случайный) честен для временных рядов: модель никогда не
«видит» будущее. Доля класса 1 в каждом сплите ≈ 10 %.

| Сплит | Строк | Доля класса 1 |
|---|---|---|
| train | 5 229 579 | 9.69 % |
| valid | 1 120 624 | 11.07 % |
| test | 1 120 624 | 10.89 % |

## 4. Модели и параметры

### Baseline: LogisticRegression
- Выборка: стратифицированные **1 000 000 строк** из train (`baseline.sample_rows`).
- Препроцессинг: `OneHotEncoder(handle_unknown="ignore")` на категориальных
  (≈ 540 разреженных колонок) + `StandardScaler(with_mean=False)`.
  `with_mean=False` обязателен: центрирование разрушило бы разреженность OHE
  и «взорвало» память.
- `LogisticRegression(class_weight="balanced", max_iter=1000, solver="liblinear")` —
  liblinear эффективно работает с разреженными матрицами и поддерживает
  `class_weight="balanced"`.

### Основная модель: HistGradientBoostingClassifier
- Полный train (~5,2 млн строк), параметры из `params.yaml` (секция `model`):
  `class_weight="balanced"`, `max_iter=200`, `learning_rate=0.1`,
  `max_leaf_nodes=31`, `l2_regularization=0.0`, `early_stopping=True`,
  `random_state=42`.
- Препроцессинг: `OrdinalEncoder(handle_unknown="use_encoded_value",
  unknown_value=-1)` на категориальных, остальное — `passthrough` (HGB не требует
  масштабирования).
- **Переобучение на train+valid не выполнялось** — модель обучена на train,
  valid использован только для permutation importance. Это зафиксировано и в
  `models/baseline_meta.json`.

## 5. Результаты (метрики на test)

> Порог отсечения вероятности для бинарных метрик — 0.5.

| Метрика | Baseline (LogReg, 1M) | HGB (full train) |
|---|---|---|
| ROC-AUC | **0.8571** | **0.9297** |
| PR-AUC | **0.5622** | **0.7137** |
| F1 (порог 0.5) | **0.5515** | **0.6171** |
| Precision | **0.4732** | **0.5099** |
| Recall | **0.6608** | **0.7812** |
| Accuracy | **0.8829** | **0.8944** |
| RMSE (по вероятностям) | **0.3420** | **0.3068** |
| Brier | **0.1170** | **0.0941** |

MLflow run'ы: `baseline_logreg` (`5730456d721540b1bb3a3df2aa0da0ea`),
`hgb_full` (`0bb3f372b4594d78aeaa2157c626c01d`); модели сохранены в реестре
MLflow 3.18 (`mlruns/168029994290883091/models/m-*`) и грузятся через
`mlflow.sklearn.load_model`.

Графики на test: `reports/lab4_mlflow_figures/{baseline,hgb}_roc_curve.png`,
`{baseline,hgb}_pr_curve.png`, `{baseline,hgb}_confusion_matrix.png` и
`{baseline,hgb}_permutation_importance.png` (valid, 50k строк).

## 6. Выводы

1. **Дисбаланс ≈ 9:1** делает accuracy почти бесполезной (модель-«всегда 0» даёт
   ~90 %). Смотреть нужно на PR-AUC, recall и F1 класса «длинная поездка».
   `class_weight="balanced"` в обеих моделях даёт recall класса 1 0.66–0.78
   ценой умеренной precision (~0.47–0.51).
2. **PR-AUC (0.56 → 0.71) заметно выше базовой доли класса 1 (~10.9 % на test)** —
   pre-trip признаки (час, день недели, зоны) реально разделяют обычные и длинные
   поездки; HGB на полном train выигрывает у LogReg-базовлайна по всем метрикам
   (ROC-AUC 0.8571 → 0.9297).
3. **RMSE по вероятностям** = √(mean((proba − y)²)) — это в точности корень из
   Brier-скора. Такая «RMSE» измеряет не ошибку прогноза длительности, а
   калибровку вероятностей: типичное отклонение предсказанной вероятности от
   фактической метки (0.34 у baseline, 0.31 у HGB; Brier 0.117 / 0.094 —
   существенно лучше 0.25 «случайной» модели при дисбалансе). В задании эта
   метрика запрошена как RMSE — поэтому считаем её именно по вероятностям.
4. **Permutation importance** (HGB, valid 50k): доминируют зоны
   `DOLocationID` (0.218) и `PULocationID` (0.144), затем время посадки
   (`pickup_hour` 0.041, `pickup_dayofweek` 0.022) и `RatecodeID` (0.013);
   `passenger_count`, `VendorID`, `store_and_fwd_flag`, `is_weekend` — почти
   нулевой вклад (график — `reports/lab4_mlflow_figures/hgb_permutation_importance.png`).
5. **MLflow** фиксирует параметры, теги (размеры выборок, список фич), метрики
   test, графики и сами модели; эксперимент `nyc_taxi_long_trip`, run'ы
   `baseline_logreg` и `hgb_full`.

## 7. Как открыть MLflow UI

```powershell
D:\OpenMusGG\.venv\Scripts\mlflow.exe ui --backend-store-uri file:///D:/OpenMusGG/mlruns
```

Затем открыть http://127.0.0.1:5000 — эксперимент `nyc_taxi_long_trip` с двумя
run'ами (`baseline_logreg`, `hgb_full`), метриками, параметрами и артефактами.

## 8. Артефакты

- `models/baseline.joblib` — полный пайплайн HGB (продакшн-кандидат);
- `models/baseline_meta.json` — фичи, порог, метрики test, `mlflow_run_id`, время;
- `mlruns/` — трекинг MLflow (2 run'а);
- `notebooks/04_mlflow.ipynb` — автономный Colab-блокнот с полным пайплайном;
- `reports/lab4_mlflow_figures/` — копии графиков;
- `src/training/{train,evaluate}.py` — код обучения и оценки.

## 9. Ограничения и что не удалось

- Переобучение на train+valid не делалось (по брифу).
- Тюнинг гиперпараметров не проводился — параметры зафиксированы в `params.yaml`.
- **MLflow 3.18 перевёл файловый backend (`file:///...`) в maintenance mode**: для
  работы с `mlruns/` пришлось установить `MLFLOW_ALLOW_FILE_STORE=true`
  (сделано в `src/training/train.py` и в ноутбуке; `params.yaml` не менялся).
- **skops-сериализация MLflow 3.18 блокирует внутренний тип HGB**
  (`sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`) без явного
  доверия: при первом прогоне `mlflow.sklearn.log_model` для HGB упал, поэтому
  модель перезалогирована с параметром `skops_trusted_types` (код `log_model_safe`
  обновлён, чтобы следующие прогоны логировали корректно сразу).
- `mlflow.sklearn.log_model` в 3.18 кладёт модели в новый реестр
  `mlruns/<exp_id>/models/m-<uuid>/`, а не в артефакты run'а — это поведение
  текущей версии MLflow, обе модели при этом загружаются через
  `mlflow.sklearn.load_model`.
- Метрики на test считаются при пороге отсечения 0.5; подбор порога не входил в
  задание.
