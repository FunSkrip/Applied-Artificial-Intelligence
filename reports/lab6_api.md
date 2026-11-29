# ЛР6: FastAPI-микросервис с веб-интерфейсом и Docker

**Дата:** 29.11.2026
**Цель:** обернуть модель классификации длительных поездок NYC Yellow Taxi
(`long_trip = trip_duration_min >= threshold`) в REST-микросервис на FastAPI
с собственным веб-интерфейсом, упаковать в Docker-образ и проверить все
эндпоинты и UI на живой модели.

**Важно:** ЛР6 выполнена и проверена **полностью локально** (Windows + Docker
Desktop). Google Colab для неё не используется.

---

## 1. Архитектура сервиса

```text
app/
├── __init__.py
├── schemas.py          # Pydantic v2: TripRequest, PredictResponse, ...
├── service.py          # ModelService: joblib + метаданные, predict()
├── main.py             # FastAPI: lifespan, /, /health, /model-info, /predict
└── static/             # веб-интерфейс
    ├── index.html
    ├── styles.css      # тёмная тема
    └── app.js
```

Модель и метаданные загружаются **один раз при старте** (lifespan):

- `MODEL_PATH` (env) — путь к пайплайну, по умолчанию `models/baseline.joblib`;
- `META_PATH` (env) — путь к метаданным, по умолчанию
  `<MODEL_PATH без .joblib>_meta.json` (для baseline — `models/baseline_meta.json`).

### Схема Pydantic (v2)

**`TripRequest`** (вход `/predict`, валидация повторяет очистку ЛР3):

| Поле | Тип / ограничение |
|---|---|
| `VendorID` | `Literal[1, 2]` |
| `tpep_pickup_datetime` | `datetime` (naive, локальное время NYC) |
| `passenger_count` | `int`, `ge=1, le=6` |
| `PULocationID` | `int`, `ge=1, le=263` |
| `DOLocationID` | `int`, `ge=1, le=263` |
| `RatecodeID` | `int`, `ge=1, le=6` |
| `store_and_fwd_flag` | `Literal["Y", "N"]` |

Невалидные запросы отклоняются автоматически с **HTTP 422**.

**`PredictResponse`**: `long_trip: int`, `probability: float`,
`threshold: float`, `model_name: str`, `model_version: str`.

### Признаки

Строятся идентично обучению (`src/features/build.py`):

- `pickup_hour`, `pickup_dayofweek` (0 = понедельник), `is_weekend` (0/1);
- `passenger_count`, `VendorID`, `RatecodeID`, `store_and_fwd_flag`;
- `PULocationID`, `DOLocationID`.

Порядок колонок == `schema.FEATURE_COLUMNS`. Расстояние, стоимости и
длительность в признаки не попадают (антиутечка).

Класс: `long_trip = 1`, если `probability >= decision_threshold` (0.5 по
умолчанию). Поле `threshold` в ответе — порог **длительности в минутах**
(≈25.2), по нему размечена цель.

---

## 2. Веб-интерфейс

Страница `http://localhost:8000/` отдаётся тем же FastAPI (`FileResponse`),
статика — по `/static/*`. Отдельный фронтенд и внешние CDN не нужны:
интерфейс работает офлайн, в одном контейнере.

Возможности:

- форма всех pre-trip параметров поездки с ограничениями;
- три пресета: «JFK, вечер пятницы», «Короткая поездка», «Ночь, Бронкс → JFK»;
- результат: вероятность крупным числом, класс «Длительная/Обычная»,
  порог длительности, версия модели;
- панель «О модели»: имя, порог, число признаков, статус (из `/health`);
- обработка ошибок 422 прямо на странице (список проблемных полей);
- тёмная тема, адаптивная вёрстка.

Скриншоты (реальный запущенный контейнер):

![Веб-интерфейс](lab6_ui.png)

![Результат прогноза](lab6_ui_result.png)

---

## 3. Эндпоинты API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/` | веб-интерфейс (форма + результат) |
| GET | `/static/*` | CSS/JS интерфейса |
| GET | `/health` | статус сервиса и загруженной модели |
| GET | `/model-info` | порог, решающий порог, признаки, версия модели |
| POST | `/predict` | вероятность `long_trip` и класс для одной поездки |

Документация: `http://localhost:8000/docs` (Swagger UI), `/redoc` (ReDoc).

---

## 4. Тесты

Всего **30 тестов**, все зелёные:

- `tests/test_clean.py` — 6 тестов очистки;
- `tests/test_features.py` — 6 тестов признаков;
- `tests/test_contract.py` — 6 тестов data-контракта Great Expectations;
- `tests/test_api.py` — 9 тестов API (health, model-info, predict, 422);
- `tests/test_ui.py` — 3 теста интерфейса (`/`, `/static/*`, ссылки на API).

```powershell
D:\OpenMusGG\.venv\Scripts\python.exe -m pytest -q
# 30 passed
```

Для CI без реальной модели API- и UI-тесты обучают dummy-пайплайн на 50
синтетических строках и подставляют пути через `MODEL_PATH`/`META_PATH`.

---

## 5. Docker

### Dockerfile

```dockerfile
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY app app
COPY src src
COPY models/baseline.joblib models/
COPY models/baseline_meta.json models/
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

`libgomp1` обязателен для HistGradientBoostingClassifier (OpenMP).
Статические файлы UI попадают в образ вместе с `COPY app app`.

### Запуск

```powershell
# вариант 1: docker run
docker build -t nyc-taxi-api:1.0 .
docker run -d --rm --name nyc-taxi-api -p 8000:8000 nyc-taxi-api:1.0

# вариант 2: docker compose (healthcheck + restart policy)
docker compose up --build -d
docker compose down
```

Образ: `nyc-taxi-api:1.0`, ~867 МБ (python:3.10-slim + scikit-learn).

---

## 6. Проверка на реальной модели

Модель: `ColumnTransformer(OrdinalEncoder)` + `HistGradientBoostingClassifier`,
обучена на ~5.2 млн строк train. Порог `long_trip` = 25.2 мин.
Метрики на test: `roc_auc = 0.9297`, `pr_auc = 0.7137`, `f1 = 0.6171`.

**`GET /health`:**

```json
{"status": "ok", "model_loaded": true, "model_name": "baseline"}
```

**`GET /model-info`:**

```json
{
  "model_name": "baseline",
  "model_version": "0bb3f372b4594d78aeaa2157c626c01d",
  "threshold": 25.2,
  "decision_threshold": 0.5,
  "features": ["pickup_hour", "pickup_dayofweek", "is_weekend",
               "passenger_count", "VendorID", "RatecodeID",
               "store_and_fwd_flag", "PULocationID", "DOLocationID"],
  "categorical_features": ["VendorID", "RatecodeID", "store_and_fwd_flag",
                           "PULocationID", "DOLocationID"]
}
```

**`POST /predict`** — вечер пятницы, центр Манхэттена (230) → JFK (132):

```json
{"long_trip": 1, "probability": 0.7813593124078138, "threshold": 25.2,
 "model_name": "baseline", "model_version": "0bb3f372b4594d78aeaa2157c626c01d"}
```

**`POST /predict`** — ночь субботы, Бронкс (68) → JFK (132):

```json
{"long_trip": 1, "probability": 0.9913338714378809, "threshold": 25.2,
 "model_name": "baseline", "model_version": "0bb3f372b4594d78aeaa2157c626c01d"}
```

**`POST /predict`** — утро понедельника, короткая поездка 230 → 233:

```json
{"long_trip": 0, "probability": 0.22405309024840903, "threshold": 25.2,
 "model_name": "baseline", "model_version": "0bb3f372b4594d78aeaa2157c626c01d"}
```

Невалидные запросы (`passenger_count=0`, `PULocationID=0`, `RatecodeID=9`,
пропущенное поле) — все **HTTP 422**.

UI в браузере: `http://localhost:8000/` (см. скриншоты выше), Swagger —
`http://localhost:8000/docs`.

---

## 7. Выводы

- Реализован полноценный микросервис: REST API + собственный веб-интерфейс
  в одном контейнере, без внешнего фронтенда.
- Модель загружается один раз при старте, признаки строятся идентично
  обучению; Pydantic v2 валидирует входы до обращения к модели.
- Docker-образ самодостаточен: модель, метаданные и статика UI внутри;
  запуск одной командой, есть compose с healthcheck.
- Все 30 тестов зелёные, интерфейс и API проверены на живой модели.
