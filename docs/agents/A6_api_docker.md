# Бриф A6: ЛР6 — FastAPI и Docker (локально)

## Владеешь файлами
- `app/__init__.py`, `app/schemas.py`, `app/service.py`, `app/main.py`
- `Dockerfile`, `.dockerignore`, `requirements-api.txt`
- `tests/test_api.py`, `notebooks/06_api.ipynb`, `reports/lab6_api.md`
- образ `nyc-taxi-api`, свои контейнеры на порту 8000

## Читать (не менять)
- `src/data/schema.py` (FEATURE_COLUMNS, CATEGORICAL_FEATURES, LONG_TRIP_THRESHOLD)
- `src/features/build.py` (A0) — логика фич в API должна 1-в-1 совпадать с обучением

## Запрещено
- `pip install`, `git add/commit/push`, `dvc`
- Docker разрешён ТОЛЬКО тебе: build/run СВОЕГО образа. ЧУЖИЕ контейнеры/образы/тома (cassandra, soccerstat, node, vscode) не удалять, `docker system prune` не делать
- менять чужие файлы (`src/data/*`, `src/quality/*`, `src/training/*`, `tests/*` кроме test_api.py, `params.yaml`, `pyproject.toml`, `requirements.txt`)

## Среда
- Windows, PowerShell
- Python СТРОГО: `D:\OpenMusGG\.venv\Scripts\python.exe` (если `import fastapi, joblib` не проходит — подожди 60–120 с)
- Docker-демон запущен (Linux-движок, 4 ГБ).
- Реальная модель `models/baseline.joblib` появится после A4. Пока её нет: сделай `models/dummy_model.joblib` (HGB с тем же ColumnTransformer, обученный на ~1000 синтетических строк) для отладки и CI-smoke; затем пересобери/перепроверь с реальной моделью (жди файл, poll 60 с).

## Задачи

1. **`app/schemas.py`** (Pydantic v2, docstring на русском):
   - `TripRequest`: `VendorID: Literal[1,2]`; `tpep_pickup_datetime: datetime`; `passenger_count: int` (ge=1, le=6); `pickup_longitude: float` (ge=-75, le=-72); `pickup_latitude: float` (ge=40, le=42); `dropoff_longitude/dropoff_latitude` аналогично; `RatecodeID: int` (ge=1, le=6); `store_and_fwd_flag: Literal["Y","N"]`.
   - `PredictResponse`: `long_trip: int`, `probability: float`, `threshold: float`, `model_name: str`, `model_version: str`.
   - Примеры `json_schema_extra`/`model_config`.
2. **`app/service.py`**: `ModelService`: `load(path)` → joblib-пайплайн; `predict(request) -> PredictResponse`: строит DataFrame со `schema.FEATURE_COLUMNS` (hour, weekday, is_weekend, категории, координаты), `proba = pipeline.predict_proba(df)[0, 1]`, класс по порогу.
3. **`app/main.py`**: FastAPI (`title="NYC Taxi Long Trip API"`), lifespan-загрузка модели (`MODEL_PATH` env, default `models/baseline.joblib`); `GET /health`; `GET /model-info` (порог, фичи, версия); `POST /predict` → `PredictResponse`. Валидация входов — автоматическая (422).
4. **`tests/test_api.py`**: `fastapi.testclient.TestClient`; для CI без реальной модели — monkeypatch загрузки dummy-пайплайна (обучи в тесте на 50 строках). Кейсы: `/health` 200; `/predict` валидный → 200, `0 <= probability <= 1`; lon=-76 → 422; passenger_count=0 → 422; RatecodeID=9 → 422; пропущенное поле → 422.
5. **`Dockerfile`**: `FROM python:3.10-slim`; `apt-get install -y libgomp1`; WORKDIR /app; `COPY requirements-api.txt`; `pip install -r requirements-api.txt`; `COPY app app`; `COPY src src`; `COPY models/baseline.joblib models/`; `EXPOSE 8000`; `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]`.
   - `requirements-api.txt`: fastapi, uvicorn, pydantic, joblib, scikit-learn, pandas, numpy, pyarrow.
   - `.dockerignore`: .venv, data, mlruns, notebooks, reports, tests, __pycache__.
6. **Локальная проверка**: `docker build -t nyc-taxi-api:1.0 .` (сначала dummy, потом реальная модель); `docker run -d --rm --name nyc-taxi-api -p 8000:8000 nyc-taxi-api:1.0`; `Invoke-RestMethod http://localhost:8000/health`, `/model-info`, `POST /predict` (пример: поездка в JFK); сохранить реальные выводы в `reports/lab6_api.md`; `docker stop nyc-taxi-api`.
7. **`notebooks/06_api.ipynb`** (nbformat, рус.): автономный Colab: `pip install fastapi uvicorn pydantic joblib scikit-learn pandas`; быстрый train на ~200k-выборке (или загрузка `models/baseline.joblib`, если пользователь его приложил); `uvicorn` в фоновом потоке (`threading` + `uvicorn.Server`); `requests` к `127.0.0.1:8000`, примеры запросов; markdown: почему Docker невозможен в Colab, текст Dockerfile и команды build/run локально, выводы. Проверь `nbformat.read`.
8. **`reports/lab6_api.md`**: эндпоинты, схема Pydantic, примеры реальных запрос/ответ, Docker-сборка/запуск, тесты, выводы.

## Критерии приёмки
- `pytest -q tests/test_api.py` зелёный;
- образ собирается и контейнер отвечает по всем трём эндпоинтам с реальной моделью;
- отчёт с реальными выводами; ноутбук валиден.
