# Лабораторные работы

Репозиторий содержит **ЛР5–8**. Лабораторные 1–4 сдаются отдельно и в git не
входят (блокноты лежат локально в `notebooks/`).

| Лаба | Тема | Отчёт | Код и артефакты | Тег |
|---|---|---|---|---|
| **ЛР5** | Тесты и CI | [`reports/lab5_ci.md`](reports/lab5_ci.md) | `src/data/`, `src/features/`, `src/quality/`, `tests/`, `.github/workflows/ci.yml` | `lab5` |
| **ЛР6** | FastAPI + UI + Docker | [`reports/lab6_api.md`](reports/lab6_api.md) | `app/`, `Dockerfile`, `docker-compose.yml`, `reports/lab6_ui*.png` | `lab6` |
| **ЛР7** | Логирование инференса и drift-мониторинг | [`reports/lab7_monitoring.md`](reports/lab7_monitoring.md) | `src/monitoring/`, `app/logging_store.py`, `app/metrics.py`, `deploy/` | `lab7` |
| **ЛР8** | Data/Concept Drift и Continuous Training | [`reports/lab8_drift_ct.md`](reports/lab8_drift_ct.md) | `src/ct/`, `src/training/`, `scripts/simulate_drift.py` | `lab8` |

## Быстрый запуск ЛР7–8

```powershell
docker compose up --build -d
docker compose ps
```

| Что | URL |
|---|---|
| API + Swagger | http://localhost:8000/ , http://localhost:8000/docs |
| Monitor | http://localhost:8001/status |
| CT | http://localhost:8002/status |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000/d/nyc-taxi-drift |

Доказательства ЛР8:

- `reports/lab8_data_drift.json` — data drift, CT rejected;
- `reports/lab8_concept_drift.json` — concept drift, CT promoted;
- `reports/lab8_concept_drift_recovery.json` — восстановление качества;
- `reports/lab8_grafana_quality_drop_alert.jpeg` — алерт `ModelQualityDrop`;
- `reports/lab7_grafana_overview.jpeg`, `reports/lab7_grafana_quality_ct.jpeg` — Grafana.

HTML-отчёты Evidently (`reports/lab7_evidently_*.html`) — локальные артефакты,
в git не входят из-за размера.

## Тесты

```powershell
.venv\Scripts\python.exe -m pytest -q      # 119 passed
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

Подробности по каждой лабе — в соответствующем отчёте.
