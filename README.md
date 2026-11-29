# Applied-Artificial-Intelligence — ЛР4–6

[![CI](https://github.com/FunSkrip/Applied-Artificial-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/FunSkrip/Applied-Artificial-Intelligence/actions/workflows/ci.yml)

NYC Yellow Taxi (2019-01), задача бинарной классификации «длительная поездка»:

```
long_trip = (trip_duration_min >= threshold)   # 90-й перцентиль, ≈25.2 мин, дисбаланс ~9:1
```

Репозиторий самодостаточен: обученная модель, код, блокноты, отчёты и CI
лежат внутри. Не хватает только сырых данных (110 МБ) — они скачиваются
скриптом `src/data/download.py` или автоматически в блокнотах.

## Что внутри

| Путь | Назначение |
|---|---|
| `notebooks/04_mlflow.ipynb` | ЛР4: обучение, метрики, MLflow |
| `notebooks/05_ci.ipynb` | ЛР5: CI и тесты |
| `app/` | ЛР6: FastAPI + Pydantic v2 + веб-интерфейс (тёмная тема) |
| `Dockerfile`, `docker-compose.yml` | ЛР6: упаковка в контейнер |
| `models/baseline.joblib`, `baseline_meta.json` | обученная модель и порог (включены в git) |
| `src/data/`, `src/features/`, `src/quality/` | пайплайн: загрузка, очистка, фичи, data-контракт |
| `src/training/` | обучение baseline + HistGradientBoosting, MLflow |
| `tests/` | 30 тестов: очистка, фичи, GX-контракт, API, UI |
| `reports/` | отчёты ЛР4–6, графики и скриншоты |
| `.github/workflows/ci.yml` | CI: lint + tests + docker (сборка и smoke-test образа) |

## Быстрый старт: ЛР6 (Docker)

Модель уже в репозитории, поэтому образ собирается сразу после клонирования:

```powershell
git clone https://github.com/FunSkrip/Applied-Artificial-Intelligence.git
cd Applied-Artificial-Intelligence

docker compose up --build -d
```

Открыть:

- веб-интерфейс — http://localhost:8000/
- Swagger UI — http://localhost:8000/docs
- health — http://localhost:8000/health

Остановить: `docker compose down`.

Без compose:

```powershell
docker build -t nyc-taxi-api:1.0 .
docker run -d --rm --name nyc-taxi-api -p 8000:8000 nyc-taxi-api:1.0
```

## Как воспроизвести обучение (ЛР4)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

.venv\Scripts\python -m src.data.download   # скачает parquet (~110 МБ)
.venv\Scripts\python -m src.data.clean
.venv\Scripts\python -m src.features.build
.venv\Scripts\python -m src.training.train
```

MLflow UI (Windows):

```powershell
$env:MLFLOW_ALLOW_FILE_STORE='true'
.venv\Scripts\python -m mlflow ui --backend-store-uri file:///D:/OpenMusGG/mlruns
```

Метрики лучшей модели (test): ROC-AUC **0.9297**, PR-AUC 0.7137, F1 0.6171.
Порог `long_trip` = 25.2 мин, `mlflow_run_id = 0bb3f372b4594d78aeaa2157c626c01d`.

## Тесты и линт (ЛР5)

```powershell
.venv\Scripts\python -m pytest -q      # 30 passed
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```

CI запускается на каждый push/PR: `lint` → `tests` → `docker`
(сборка образа, запуск контейнера, проверка `/health` и главной страницы).

## Данные

В git не входят (110 МБ). Источник:
https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2019-01.parquet

Скачивание: `python -m src.data.download` или ячейка в `04_mlflow.ipynb`.
После очистки: 7 470 827 строк, класс 1 — около 10 %.

## Отчёты

- `reports/lab4_mlflow.md` — ЛР4;
- `reports/lab5_ci.md` — ЛР5;
- `reports/lab6_api.md` — ЛР6 (архитектура, API, UI, Docker, тесты).

Скриншоты интерфейса: `reports/lab6_ui.png`, `reports/lab6_ui_result.png`.
