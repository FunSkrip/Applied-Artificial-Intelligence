# Applied-Artificial-Intelligence — ЛР4–6

NYC Yellow Taxi (2016-03), задача бинарной классификации «длительная поездка»:

```
long_trip = (trip_distance >= 10.5 миль)   # 95-й процентиль, дисбаланс ~19:1
```

## Структура

- `notebooks/` — Colab-блокноты ЛР4–6 (локальные деливераблы, в git не пушатся)
- `src/data/` — загрузка, очистка, временной сплит
- `src/features/` — построение признаков (антиутечка)
- `src/quality/` — правила качества и контракт Great Expectations
- `src/training/` — baseline + HistGradientBoosting, трекинг MLflow
- `app/` — FastAPI-сервис инференса
- `tests/` — юнит- и data-тесты
- `.github/workflows/ci.yml` — CI (ruff + pytest)

## Данные

`data/raw/yellow_tripdata_2016-03.parquet` (170 МБ, 12 210 952 строки)
источник: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2016-03.parquet

## Как запускать

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.data.clean
.venv\Scripts\python -m src.features.build
.venv\Scripts\python -m src.training.train
docker build -t nyc-taxi-api:1.0 .
docker run -d -p 8000:8000 nyc-taxi-api:1.0
```

Подробности — в `reports/*.md`.
