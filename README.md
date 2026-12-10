# Applied-Artificial-Intelligence — ЛР 5–8

[![CI](https://github.com/FunSkrip/Applied-Artificial-Intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/FunSkrip/Applied-Artificial-Intelligence/actions/workflows/ci.yml)

**Навигация по лабораторным:** [LABS.md](LABS.md) — отчёты, код и теги ЛР5–8.

NYC Yellow Taxi (2019-01), задача бинарной классификации «длительная поездка»:

```
long_trip = (trip_duration_min >= threshold)   # 90-й перцентиль, ≈25.2 мин, дисбаланс ~9:1
```

Репозиторий самодостаточен для кода и Docker: обученная модель, сервис, тесты,
отчёты и CI лежат внутри. Сырые данные (110 МБ) и блокноты Colab в git не
входят — данные скачиваются скриптом `src/data/download.py`, блокноты сдаются
отдельно.

## Что внутри

| Путь | Назначение |
|---|---|
| `app/` | ЛР6: FastAPI + Pydantic v2 + веб-интерфейс (тёмная тема) |
| `Dockerfile`, `docker-compose.yml` | ЛР6: упаковка в контейнер |
| `models/baseline.joblib`, `baseline_meta.json` | обученная модель и порог (включены в git) |
| `src/data/`, `src/features/`, `src/quality/` | пайплайн: загрузка, очистка, фичи, data-контракт |
| `tests/` | тесты: очистка, фичи, GX-контракт, API, UI, drift, CT, сценарий |
| `.github/workflows/ci.yml` | CI: lint + tests + docker (сборка и smoke-test образа) |
| `src/monitoring/` | ЛР7: Evidently drift, reference, Prometheus exporter |
| `src/training/`, `src/ct/` | ЛР8: обучение кандидата, promotion gate, Continuous Training |
| `deploy/` | ЛР7–8: Prometheus, Alertmanager, Grafana provisioning |
| `scripts/simulate_drift.py` | ЛР8: стресс-тест и сбор доказательств |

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

## ЛР7–8: drift-мониторинг и Continuous Training

Стек ЛР7–8 добавляет к API журнал инференса, Evidently-мониторинг,
Prometheus/Alertmanager/Grafana и сервис Continuous Training:

```text
API :8000 ──► SQLite (predictions + feedback)
   │                 │
   │ /metrics         ▼
   └────────► Prometheus :9090 ◄── monitor :8001 (Evidently drift)
                     │
                     ├──► Grafana :3000
                     └──► Alertmanager :9093 ──webhook──► CT :8002
                                                              │
                              retrain → promotion gate → model → /admin/reload
```

### Запуск

```powershell
docker compose up --build -d
docker compose ps
```

Первый запуск собирает образы `nyc-taxi-monitor` и `nyc-taxi-ct`
(Evidently и scikit-learn) — это занимает несколько минут.

| Что | URL |
|---|---|
| API + Swagger | http://localhost:8000/ , http://localhost:8000/docs |
| Monitor status | http://localhost:8001/status |
| CT status | http://localhost:8002/status |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000 (admin / admin) |
| Дашборд | http://localhost:3000/d/nyc-taxi-drift |
| Evidently-отчёт | `reports/drift/latest.html` |

### API ЛР7–8

```text
POST /predict        → probability, long_trip, request_id
POST /feedback       → {request_id, long_trip, trip_duration_min?}
POST /admin/reload   → X-Admin-Token, перечитать production-модель
GET  /metrics        → Prometheus-метрики API
```

Журнал инференса: `data/monitoring/inference.db` (SQLite, WAL).
Reference для Evidently: `data/monitoring/reference.parquet`; monitor строит
его автоматически при первом старте, вручную:

```powershell
.venv\Scripts\python.exe -m src.monitoring.reference
```

### Стресс-тесты ЛР8

```powershell
# искусственный сдвиг признаков: час +8, зоны 132/230, пассажиры
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario data_drift

# concept drift: новая метка по правилу «вечер или аэропорт»
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario concept_drift

# проверка предохранителя: 30% меток испорчены, CT должен отклонить кандидата
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario label_noise
```

Каждый прогон пишет `reports/lab8_scenario.json`: метрики до/после,
сработавшие алерты, результат CT (`promoted` / `rejected` / `failed`) и
версии модели. История CT — `reports/ct/runs.jsonl`.

Проверка вручную:

```powershell
curl http://localhost:8000/model-info
curl http://localhost:8001/status
curl http://localhost:8002/status
curl http://localhost:9090/api/v1/alerts
```

## Модель

В репозитории лежит готовая модель `models/baseline.joblib` и метаданные
`models/baseline_meta.json`: порог `long_trip` = 25.2 мин, метрики на test —
ROC-AUC **0.9297**, PR-AUC 0.7137, F1 0.6171,
`mlflow_run_id = 0bb3f372b4594d78aeaa2157c626c01d`.

Переобучение для запуска ЛР6 не требуется — Docker собирается сразу после
клонирования.

## Тесты и линт (ЛР5)

```powershell
.venv\Scripts\python -m pytest -q      # 119 passed (ЛР5–8)
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```

CI запускается на каждый push/PR: `lint` → `tests` → `docker`
(сборка образа, запуск контейнера, проверка `/health` и главной страницы).

## Данные

В git не входят (110 МБ). Источник:
https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2019-01.parquet

Скачивание: `python -m src.data.download`.
После очистки: 7 470 827 строк, класс 1 — около 10 %.

## Отчёты

- `reports/lab5_ci.md` — ЛР5;
- `reports/lab6_api.md` — ЛР6 (архитектура, API, UI, Docker, тесты);
- `reports/lab7_monitoring.md` — ЛР7 (журнал, Evidently, Prometheus, Grafana);
- `reports/lab8_drift_ct.md` — ЛР8 (drift-сценарии, алерты, Continuous Training).

Скриншоты интерфейса: `reports/lab6_ui.png`, `reports/lab6_ui_result.png`.
