# ЛР7. Мониторинг дрейфа и качества модели — отчёт

**Дата:** 10.12.2026
**Цель:** сделать поведение модели NYC Taxi наблюдаемым — журналировать инференс и feedback, считать drift/quality в Evidently, публиковать метрики в Prometheus, показывать их в Grafana и запускать CT по алертам.
**Стенд:** `docker compose` из шести сервисов — `api` (8000), `monitor` (8001), `ct` (8002), `prometheus` (9090), `alertmanager` (9093), `grafana` (3000).

---

## 1. Архитектура

```text
Клиент / scripts/simulate_drift.py
        │ POST /predict, /feedback
        ▼
   API :8000 ──────────────► SQLite data/monitoring/inference.db
        │ /metrics             predictions + feedback, WAL
        │                            ▲
        │                            │ fetch_window(1000)
        ▼                            │
 Prometheus :9090 ◄────────── monitor :8001
   │  scrape 10s               Evidently: current vs reference
   │                           reference.parquet ← valid.parquet (20k, seed 42)
   ├──► Grafana :3000 (dashboard nyc-taxi-drift)
   │
   └──► Alertmanager :9093 ──webhook──► CT :8002
                                         │ retrain → promotion gate
                                         └── /admin/reload → API
```

API пишет предсказания в SQLite; monitor раз в 15 секунд читает последние 1000 строк, считает drift по reference и quality по feedback, публикует метрики и сохраняет HTML/JSON. Prometheus собирает `/metrics` API, monitor и CT каждые 10 секунд; Alertmanager отправляет срабатывания в CT, Grafana читает тот же Prometheus.

---

## 2. Логирование инференса

На каждый `POST /predict` генерируется `request_id` (uuid4): он возвращается клиенту, пишется в SQLite и используется для feedback. Ошибка записи логируется, но не ломает ответ `/predict` (`app/main.py`). Схема (`app/logging_store.py`):

```sql
CREATE TABLE predictions (
    request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
    model_version TEXT NOT NULL, features_json TEXT NOT NULL,  -- 9 признаков
    probability REAL NOT NULL, prediction INTEGER NOT NULL, latency_ms REAL
);
CREATE INDEX idx_predictions_created ON predictions(created_at);
CREATE TABLE feedback (
    request_id TEXT PRIMARY KEY,
    long_trip INTEGER NOT NULL CHECK (long_trip IN (0, 1)),
    trip_duration_min REAL, created_at TEXT NOT NULL,
    FOREIGN KEY (request_id) REFERENCES predictions(request_id)
);
```

Соединение открывается с `busy_timeout=5000`, `journal_mode=WAL`, `synchronous=NORMAL` и `foreign_keys=ON`; запись идёт под общим lock. WAL позволяет monitor отдельным процессом читать окно, пока API пишет; окно берётся через `LEFT JOIN feedback USING (request_id)` и сортируется по `created_at DESC`. `features_json` содержит только 9 колонок `schema.FEATURE_COLUMNS`.

`POST /feedback` идемпотентен (`ON CONFLICT DO UPDATE`); неизвестный `request_id` даёт 404, `long_trip` обязателен (0/1), `trip_duration_min` опционален. `POST /admin/reload` требует `X-Admin-Token` (env `ADMIN_TOKEN`), перечитывает модель с диска и атомарно подменяет её в памяти; неверный токен — 401. `/metrics` отдаёт Prometheus text exposition.

| Сервис | Метод | Путь | Назначение |
|---|---|---|---|
| api | GET | `/health` | живость и загруженная модель |
| api | GET | `/model-info` | порог, признаки, версия модели |
| api | POST | `/predict` | прогноз + запись в SQLite + `request_id` |
| api | POST | `/feedback` | фактический исход, идемпотентный upsert |
| api | POST | `/admin/reload` | перечитать production-модель |
| api | GET | `/metrics` | Prometheus text exposition API |
| monitor | GET | `/health` | наличие reference и статус последнего прогона |
| monitor | GET | `/metrics` | Prometheus text exposition monitor |
| monitor | GET | `/status` | компактный результат последнего прогона |
| monitor | POST | `/analyze` | внеочередной drift + quality |

---

## 3. Evidently: reference, схема и пороги

Reference — `data/monitoring/reference.parquet`, 20 000 строк, 11 колонок: 9 признаков + `prediction` (float) + `long_trip` (int). Фактический файл совпадает по значениям с `valid.parquet.sample(n=20000, random_state=42)`; в стенде путь задаёт `docker-compose.yml`: `REFERENCE_FEATURES_PATH=/app/data/features/valid.parquet`. В самом `src/monitoring/reference.py` дефолт — `train.parquet`, поэтому путь важно переопределять явно. `prediction` считается текущей production-моделью (fallback — baseline), `long_trip` берётся из valid.

```python
# src/monitoring/drift.py (сокращённо)
DATA_DEFINITION = DataDefinition(
    numerical_columns=[*NUMERICAL_FEATURES, "prediction"],
    categorical_columns=list(CATEGORICAL_FEATURES),
)
report = Report(
    [
        DataDriftPreset(
            columns=list(DRIFT_COLUMNS),
            num_method="wasserstein",
            num_threshold=0.1,
            cat_method="jensenshannon",
            cat_threshold=0.1,
            drift_share=0.4,
        )
    ],
    include_tests=True,
)
snapshot = report.run(_to_dataset(current), _to_dataset(reference))
```

Порог `drift_share=0.4` — эффективное значение `DRIFT_SHARE_THRESHOLD` (compose, по умолчанию 0.4). `long_trip` в drift не участвует: это метка для quality-блока. Метрики парсятся из `snapshot.dict()`:

- `DriftedColumnsCount` даёт `share` и `count`; `dataset_drift = int(share >= 0.4)`;
- `ValueDrift` даёт score каждой колонки; флаг — из теста (`status == "FAIL"`), при его отсутствии fallback `score >= threshold`;
- `prediction_drift` — score колонки `prediction`;
- quality — ROC-AUC, PR-AUC, F1 при пороге 0.5 и accuracy по строкам с непустым `long_trip`; доступен только при `labeled_rows >= 200` и обоих классах, иначе `nyc_taxi_quality_available=0`.

**Почему reference не из train.** `split_time` режет январь на последовательные блоки: train — начало месяца, valid — середина, test — конец, без перемешивания. Reference из train даёт temporal drift train→valid: нормальное окно valid-периода отличается по календарным и географическим распределениям, и ложный drift share доходит до 0.4 — ровно порог алерта. Reference из valid ближе к рабочему периоду: baseline-окно даёт 0.2 и оставляет запас до 0.4.

---

## 4. Результаты

Числа — из `reports/lab8_data_drift.json` (baseline и after) и `reports/drift/latest.json`; окно 1000 строк, labeled 1000.

| Состояние | drift_share | dataset_drift | Дрейфует колонок | prediction_drift | ROC-AUC | F1 | PR-AUC | accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline, до сдвига | 0.20 | 0 | 2/10 | 0.0295 | 0.9313 | 0.6642 | 0.7305 | 0.908 |
| после `data_drift` | 0.50 | 1 | 5/10 | 2.1113 | 0.5258 | 0.2159 | 0.2959 | 0.121 |
| `latest.json`, 13:55 UTC | 0.30 | 0 | 3/10 | 0.5067 | 0.9808 | 0.9293 | 0.9107 | 0.948 |

В baseline дрейфуют только `PULocationID` (0.1588) и `DOLocationID` (0.1743), `prediction` спокоен (0.0295). После искусственного сдвига (час +8, зоны 132/230, пассажиры) дрейфуют `pickup_hour` (0.3998), `passenger_count` (0.3805), `PULocationID` (0.8012), `DOLocationID` (0.7931) и `prediction` (2.1113): share 0.5, `dataset_drift=1`, ROC-AUC падает до 0.526, F1 — до 0.216.

Сработали `DatasetDriftDetected`, `HighDriftShare`, `PredictionDriftDetected` (firing), `ModelQualityDrop` был в pending. Alertmanager отправил webhook, CT запустился по `DatasetDriftDetected` и вернул `rejected`: candidate ROC-AUC 0.6479 < 0.80, production-версия `0bb3f37…` не изменилась.

`reports/baseline_scenario.json` — отдельный нормальный прогон: 0.2/0; после прогрева алертов нет (на старте был pending `MonitorStale`). В его снимке `labeled_rows=0` (feedback ещё не попал в окно), поэтому quality там 0. Значения 0.931/0.664 взяты из baseline-снимка `lab8_data_drift.json` с 1000 labeled rows. `latest.json` — состояние после восстановления: 0.3/0, prediction drift 0.5067, качество снова высокое.

---

## 5. Prometheus, алерты и CT

Сбор: `api:8000/metrics`, `monitor:8001/metrics`, `ct:8002/metrics`; `scrape_interval: 10s`, `evaluation_interval: 10s`.

| Метрика | Тип | Метки / смысл |
|---|---|---|
| `nyc_taxi_requests_total` | counter | `method`, `path`, `status` |
| `nyc_taxi_request_duration_seconds` | histogram | `method`, `path` |
| `nyc_taxi_predictions_total` | counter | `class` |
| `nyc_taxi_prediction_probability` | histogram | распределение вероятностей |
| `nyc_taxi_model_info` | gauge | `model_name`, `model_version` (значение 1) |
| `nyc_taxi_drift_share` | gauge | доля дрейфующих колонок |
| `nyc_taxi_dataset_drift` | gauge | 0/1 |
| `nyc_taxi_feature_drift` | gauge | `feature`, drift score |
| `nyc_taxi_feature_drifted` | gauge | `feature`, 0/1 |
| `nyc_taxi_prediction_drift` | gauge | drift score `prediction` |
| `nyc_taxi_window_rows` | gauge | строк в окне |
| `nyc_taxi_labeled_rows` | gauge | строк с feedback |
| `nyc_taxi_quality_available` | gauge | 0/1 |
| `nyc_taxi_model_roc_auc` | gauge | ROC-AUC на labeled-окне |
| `nyc_taxi_model_f1` | gauge | F1 на labeled-окне |
| `nyc_taxi_model_pr_auc` | gauge | PR-AUC на labeled-окне |
| `nyc_taxi_monitor_last_success_timestamp` | gauge | unix time успеха |
| `nyc_taxi_monitor_runs_total` | counter | `status` = success/skipped/failed |

CT дополнительно отдаёт `nyc_taxi_ct_runs_total{result}` (counter), `nyc_taxi_ct_last_run_timestamp`, `nyc_taxi_ct_last_success_timestamp`, `nyc_taxi_ct_candidate_roc_auc` и `nyc_taxi_ct_production_roc_auc` (gauge).

| Alert | Expr | For | Severity |
|---|---|---|---:|
| `DatasetDriftDetected` | `nyc_taxi_dataset_drift == 1` | 30s | warning |
| `HighDriftShare` | `nyc_taxi_drift_share > 0.4` | 30s | critical |
| `PredictionDriftDetected` | `nyc_taxi_prediction_drift > 0.6` | 30s | warning |
| `ModelQualityDrop` | `nyc_taxi_quality_available == 1 and nyc_taxi_model_roc_auc < 0.85` | 30s | critical |
| `MonitorStale` | `time() - nyc_taxi_monitor_last_success_timestamp > 120` | 1m | warning |

Alertmanager: `group_by: [alertname]`, `group_wait: 10s`, `group_interval: 30s`, `repeat_interval: 5m`; route `severity =~ "warning|critical"` → `ct-webhook` с `url: http://ct:8002/webhook` и `send_resolved: true`. CT реагирует только на `status=firing` и alertname из `DatasetDriftDetected`, `HighDriftShare`, `PredictionDriftDetected`, `ModelQualityDrop`; ручной `POST /trigger?force=true` обходит cooldown 600 с. `MonitorStale` на старте может быть pending, пока не было успешного прогона (`last_success_timestamp=0`, видно в `baseline_scenario.json`).

---

## 6. Grafana

Дашборд провижинится из `deploy/grafana/dashboards/nyc_taxi_drift.json`, UID — `nyc-taxi-drift`, datasource — Prometheus с UID `prometheus`, refresh 5s, диапазон «последние 30 минут».

Панели: RPS; latency p95; prediction positive share / avg probability; Dataset drift (0/1); Drift share (порог 0.3/0.4); Feature drift score (0.1/0.2); Prediction drift score; Model ROC AUC / F1; CT runs by result; CT last run / last success; Labeled rows (пороги 200/800); таблица firing alerts.

![Grafana: обзор](lab7_grafana_overview.jpeg)

Обзор: RPS, latency p95, положительная доля и средняя вероятность, статус «No drift», drift share, feature drift score и prediction drift score.

![Grafana: качество и CT](lab7_grafana_quality_ct.jpeg)

Качество и CT: ROC-AUC/F1, запуски CT по результатам, время последнего запуска/успеха, 1000 labeled rows и таблица firing alerts (на момент снимка пуста).

HTML-отчёты Evidently лежат локально (в git не входят из-за размера): `reports/lab7_evidently_data_drift.html` — 5/10 колонок, share 0.5; `reports/lab7_evidently_baseline.html` — 3/10, share 0.3 (снят позже, после восстановления модели; baseline-снимок до сдвига — 2/10, share 0.2 в `lab8_data_drift.json`). Свежий отчёт monitor также сохраняется в `reports/drift/latest.html` и `reports/drift/<timestamp>.html`; JSON — `reports/drift/latest.json`.

---

## 7. Как запустить и проверить

```powershell
docker compose up --build -d
docker compose ps

curl.exe -s http://localhost:8000/model-info
curl.exe -s http://localhost:8000/metrics | Select-String "nyc_taxi_"
curl.exe -s http://localhost:8001/status
curl.exe -s -X POST http://localhost:8001/analyze
curl.exe -s http://localhost:9090/api/v1/alerts
```

| Что | URL |
|---|---|
| API и Swagger | http://localhost:8000/ , http://localhost:8000/docs |
| Monitor status | http://localhost:8001/status |
| CT status | http://localhost:8002/status |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000/d/nyc-taxi-drift |

Reference строится автоматически при первом старте monitor, если файла нет; вручную — `python -m src.monitoring.reference`. Для drift нужно минимум 300 строк окна, для quality — 200 labeled, для CT — 800 labeled. `/analyze` при занятом прогоне вернёт 409 и `status=skipped`.

---

## 8. Тесты

Последний локальный прогон (без запуска compose):

```text
pytest -q                 -> 119 passed
ruff check .              -> All checks passed!
ruff format --check .     -> 46 files already formatted
```

Покрыты drift-парсинг и порог share, quality только при двух классах и достаточном окне, API-логирование и feedback, монитор-сервис и сценарный тест `tests/test_scenario.py`. Есть предупреждения `StarletteDeprecationWarning` (TestClient/httpx) и `FutureWarning` из Evidently/pandas; на результат они не влияют.

---

## 9. Выводы

- Наблюдаемость сквозная: `request_id` связывает прогноз и feedback, SQLite хранит окно для drift/quality, метрики API и monitor автоматически попадают в Prometheus, Grafana и Alertmanager.
- Evidently считает drift по 9 признакам и `prediction`; reference из valid (20k, seed 42) даёт baseline share 0.2, а искусственный сдвиг — 0.5, `dataset_drift=1` и падение ROC-AUC с 0.931 до 0.526.
- Алерты и CT связаны: firing-алерт уходит webhook'ом в CT, запускается retraining с promotion gate; в сценарии data drift кандидат отклонён (ROC-AUC 0.6479 < 0.80), production не меняется.
- Ограничения: порог 0.4 откалиброван на baseline-окне и требует пересмотра при смене трафика; `prediction` в reference зависит от версии модели, поэтому после promotion reference нужно пересобрать; quality недоступен без feedback; при окне <300 строк drift не считается.

**Дата:** 10.12.2026
