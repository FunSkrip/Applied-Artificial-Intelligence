# Applied-Artificial-Intelligence — ЛР4–6

NYC Yellow Taxi (2019-01), задача бинарной классификации «длительная поездка»:

```
long_trip = (trip_duration_min >= threshold)   # 90-й перцентиль, ≈25.65 мин, дисбаланс ~9:1
```

## Структура

- `src/data/` — загрузка, очистка, временной сплит
- `src/features/` — построение признаков (антиутечка)
- `src/quality/` — правила качества и контракт Great Expectations
- `src/training/` — baseline + HistGradientBoosting, трекинг MLflow
- `app/` — FastAPI-сервис инференса
- `tests/` — юнит- и data-тесты
- `.github/workflows/ci.yml` — CI (ruff + pytest)

## Данные

`data/raw/yellow_tripdata_2019-01.parquet` (~110 МБ, ~7.7 млн строк)
источник: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2019-01.parquet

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

После запуска:

- веб-интерфейс — http://localhost:8000/ (тёмная тема, форма + пресеты);
- Swagger UI — http://localhost:8000/docs;
- health — http://localhost:8000/health.

Вместо `docker run` можно использовать `docker compose up --build -d`
(в compose добавлен healthcheck).

Подробности — в `reports/*.md`.
