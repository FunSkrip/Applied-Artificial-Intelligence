# ЛР8. Drift-мониторинг и Continuous Training — отчёт
## 1. Цель ЛР8 и полный контур CD4ML
Цель — проверить на живом стенде замкнутый контур: drift alert → webhook →
CT → retrain → quality gate → promote → hot reload → monitor recovery.
Обнаруживаются и ковариатный сдвиг, и смена концепции при неизменных признаках.

```text
simulate_drift.py: POST /predict + /feedback (1500 строк)
        │
        ▼
API :8000 ──► SQLite inference.db (predictions + feedback)
        │
        ▼
monitor :8001 (Evidently, окно 1000, 15 с) ──► Prometheus :9090 (for: 30s)
        │                                              │
        ▼                                              ▼
  drift_share / dataset_drift /                 Alertmanager :9093
  prediction_drift / ROC-AUC                           │ webhook
                                                      ▼
                                                  CT :8002
                     labeled 5000 → validate → time split 80/20 → HGB
                     → evaluate candidate vs production → promotion gate
                     → models/production + registry → POST /admin/reload
                                                      │
                                                      ▼
                                   следующий поток → monitor → recovery
```

Код: сценарии — `scripts/simulate_drift.py`; окно и SQLite — `src/ct/store.py`;
валидация, gate и cooldown — `src/ct/decide.py`; оркестрация, promote, registry
и reload — `src/ct/service.py`; обучение и метрики — `src/training/train.py`.

Фактический таймлайн 10.12.2026: data_drift 13:39:33 → CT 13:40:46
(`rejected`); concept_drift 13:43:38 → CT 13:45:41 (`promoted`); recovery
13:47:32, версия модели не менялась.

## 2. Сценарии `scripts/simulate_drift.py`
Скрипт читает `data/features/valid.parquet` (fallback — `test.parquet`),
фильтрует строки под схему API (`VendorID 1..2`, `passenger_count 1..6`,
`RatecodeID 1..6`, зоны `1..263`) и берёт сэмпл `n=1500`, `seed=42`.
Каждый сценарий отправляет 1500 `POST /predict`, затем 1500 `POST /feedback`;
ожидание CT по умолчанию — 180 с, опрос каждые 5 с.

| Сценарий | Признаки | Feedback-метка |
|---|---|---|
| `normal` | без изменений | исходная `long_trip` |
| `data_drift` | час +8, PU=132, DO=230, 80 % passenger=1 | исходная `long_trip` |
| `concept_drift` | без изменений | новая концепция (вечер или аэропорт) |
| `label_noise` | без изменений | 30 % меток инвертированы |

Правила:

```text
data_drift:
  pickup_hour'   = (pickup_hour + 8) mod 24
  PULocationID'  = 132;  DOLocationID' = 230
  passenger_count' = 1, если index % 5 != 0   # ровно 80 %
  feedback_label = true_label                 # исходные метки
concept_drift:
  features = без изменений
  feedback_label = 1, если 18 <= pickup_hour <= 23
                        или PULocationID in {132, 138, 230}
label_noise:
  indices = random.Random(42).sample(range(n), round(0.3 * n))
  feedback_label = 1 - true_label для indices
normal:
  features = без изменений; feedback_label = true_label
```

Evidence есть для `normal` (`reports/baseline_scenario.json`), `data_drift`,
`concept_drift` и recovery-прогона. Отдельного JSON для `label_noise` в
`reports/` нет, поэтому его результат здесь не приводится.

## 3. Data drift: алерты, CT и защита от деградации
После 1500 запросов data_drift монитор на окне 1000 строк показал сильный
ковариатный сдвиг. `PULocationID`/`DOLocationID` дали score 0.801/0.793,
`pickup_hour` — 0.400, `passenger_count` — 0.381; дрейфовали 5 из 10 колонок,
включая `prediction`.

| Метрика monitor | До (`normal`) | После `data_drift` |
|---|---:|---:|
| `drift_share` | 0.20 | **0.50** |
| `dataset_drift` | 0 | **1** |
| `drifted_count` | 2 | **5** |
| `prediction_drift` | 0.0295 | **2.1113** |
| ROC-AUC | 0.9313 | **0.5258** |
| F1 / accuracy | 0.6642 / 0.908 | 0.2159 / 0.121 |

В 13:39:59 перешли в firing `DatasetDriftDetected` (`dataset_drift=1`),
`HighDriftShare` (`0.5 > 0.4`) и `PredictionDriftDetected` (`2.111 > 0.6`);
`ModelQualityDrop` остался pending, потому что `for: 30s` ещё не истёк.
Alertmanager отправил firing-алерт в CT. Прогон CT:

- trigger `DatasetDriftDetected`, окно 3000 labeled-строк (2400 train / 600 valid);
- production на holdout: ROC-AUC 0.5086, F1 0.2249;
- кандидат: ROC-AUC **0.6479**, PR-AUC 0.3353, F1 0.2434;
- относительные условия gate выполнены, но `candidate_roc_auc >= 0.80` — нет;
- итог `rejected`, reason `candidate roc_auc 0.6479 < 0.80`;
- production остался `0bb3f372b4594d78aeaa2157c626c01d`, `/model-info` не изменился.

Это защита от деградации: качество production упало до 0.526, но кандидат на
искажённых исходных метках тоже не достиг 0.80, поэтому слабая модель не
выпущена. `promoted` не было, версия production не изменилась.

## 4. Concept drift: падение качества при неизменных признаках
Признаки те же, что в reference, поэтому data drift не срабатывает:
`drift_share=0.2`, `dataset_drift=0`. Но feedback-метка считается по новой
концепции «вечер 18–23 или зона 132/138/230»; доля положительных меток выросла
с 167/1500 (11.1 %) до 534/1500 (35.6 %), а старая модель предсказала только
218 положительных.

| Метрика monitor | До `concept_drift` | После потока |
|---|---:|---:|
| `drift_share` / `dataset_drift` | 0.20 / 0 | 0.20 / 0 |
| `prediction_drift` | 0.0295 | 0.0295 |
| ROC-AUC | 0.9313 | **0.5426** |
| F1 | 0.6642 | **0.2823** |
| PR-AUC / accuracy | 0.7305 / 0.908 | 0.4136 / 0.639 |

`ModelQualityDrop` (`quality_available=1 and roc_auc < 0.85`) перешёл в firing
в 13:44:49. CT получил trigger `ModelQualityDrop` и обучил кандидата на том же
окне 3000 строк; результат — `promoted`, `reason="promotion gate пройден"`.
Кандидат: ROC-AUC 0.9809, F1 0.9244; production на том же holdout — 0.5698 и
0.2958.

Promotion: версия **`ct-20261210T134541Z-b38ce642`**; старая production
заархивирована как `production_20261210T134541756927Z.joblib`; в
`models/registry.json` обновлены `model_version`, `current` и `history`;
`POST /admin/reload` вернул `{"ok": true, "status_code": 200,
"model_version": "ct-20261210T134541Z-b38ce642"}`; `GET /model-info` отдаёт
`model_name=continuous_training_hgb`, новую версию и порог 25.2; запись в
`reports/ct/runs.jsonl` содержит trigger, metrics, versions, promotion-пути.

## 5. Recovery: повторный поток с новой моделью
После promotion повторно отправлены 1500 строк того же `concept_drift`
(`reports/lab8_concept_drift_recovery.json`). Модель до и после — одна и та же
`ct-20261210T134541Z-b38ce642`; новых обучений нет (только `skipped` по
cooldown), `versions.before == versions.after`.

В первом снимке 13:48 `labeled_rows=0`, `dataset_drift=1`, quality недоступно;
после feedback и окна 1000 строк (`reports/drift/latest.json`, 13:55:29):

| Метрика | Значение | Порог/алерт |
|---|---:|---|
| ROC-AUC | **0.9808** | `ModelQualityDrop` требует < 0.85 — resolved |
| F1 | **0.9293** | — |
| PR-AUC / accuracy | 0.9107 / 0.948 | — |
| `drift_share` | **0.3** | < 0.4, `HighDriftShare` не firing |
| `dataset_drift` | 0 | `DatasetDriftDetected` снят |
| `prediction_drift` | **0.5067** | < 0.6, `PredictionDriftDetected` не firing |

Итог: качество вернулось с 0.543 до 0.981, F1 — с 0.282 до 0.929,
`ModelQualityDrop` больше не активен, модель не менялась. Остаточные 3/10
дрейфующих колонок — `PULocationID`, `DOLocationID` и `prediction`; share 0.3
ниже порога 0.4, в устойчивом снимке 13:55 `dataset_drift=0`, хотя prediction
drift 0.507 ещё виден (ниже alert-порога 0.6).

## 6. Скриншоты Grafana
![ModelQualityDrop firing](lab8_grafana_quality_drop_alert.jpeg)
Провал ROC-AUC/F1 после concept drift и активный `ModelQualityDrop`
(critical, component=monitor).

![Grafana: качество и CT](lab7_grafana_quality_ct.jpeg)
Восстановление качества после promotion, столбец `promoted` в панели CT и
отсутствие firing-алертов.

![Обзор](lab7_grafana_overview.jpeg)
Обзор стенда: RPS, latency p95, доля positive, `No drift`, drift share и
prediction drift.

## 7. Сводные таблицы до/после
### 7.1. Data drift: candidate vs production на одном holdout

| Метрика | production | candidate | Gate |
|---|---:|---:|---|
| ROC-AUC | 0.5086 | **0.6479** | fail: `< 0.80` |
| PR-AUC | 0.2882 | 0.3353 | — |
| F1 | 0.2249 | 0.2434 | pass: `>= prod - 0.02` |
| precision | 0.1267 | 0.1623 | — |
| recall | 1.0000 | 0.4868 | — |
| accuracy | 0.1267 | 0.6167 | — |

### 7.2. Concept drift: candidate vs production на одном holdout

| Метрика | production | candidate | Gate |
|---|---:|---:|---|
| ROC-AUC | 0.5698 | **0.9809** | pass: `>= prod - 0.01` и `>= 0.80` |
| PR-AUC | 0.4383 | 0.9149 | — |
| F1 | 0.2958 | **0.9244** | pass: `>= prod - 0.02` |
| precision | 0.4842 | 0.8889 | — |
| recall | 0.2130 | 0.9630 | — |
| accuracy | 0.6350 | 0.9433 | — |

### 7.3. Версии и алерты

| Этап | Версия production | CT | Алерты |
|---|---|---|---|
| normal | `0bb3f372…` | idle | нет |
| data_drift | `0bb3f372…` (не менялась) | rejected | DatasetDriftDetected, HighDriftShare, PredictionDriftDetected — firing |
| concept_drift | `ct-20261210T134541Z-b38ce642` | promoted | ModelQualityDrop — firing |
| recovery | `ct-20261210T134541Z-b38ce642` | skipped (cooldown) | ModelQualityDrop resolved; HighDriftShare/PredictionDriftDetected не firing |

## 8. Воспроизведение
```powershell
docker compose up --build -d
docker compose ps

# контрольный поток
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario normal --n 1500 --seed 42 --no-wait --output reports/baseline_scenario.json
# data drift: ожидается rejected, production не меняется
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario data_drift --n 1500 --seed 42 --timeout 180 --output reports/lab8_data_drift.json
# concept drift: ожидается promoted и смена версии
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario concept_drift --n 1500 --seed 42 --timeout 240 --output reports/lab8_concept_drift.json
# recovery: тот же поток уже новой моделью
.venv\Scripts\python.exe scripts\simulate_drift.py --scenario concept_drift --n 1500 --seed 42 --no-wait --output reports/lab8_concept_drift_recovery.json
```

Сброс перед чистым прогоном (скриншоты и evidence `reports/lab8_*.json`
сохраняются):

```powershell
docker compose down
Remove-Item data\monitoring\inference.db* -Force -ErrorAction SilentlyContinue
Remove-Item data\monitoring\reference.parquet -Force -ErrorAction SilentlyContinue
Remove-Item reports\drift, reports\ct -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item models\candidates, models\archive -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item models\registry.json, models\production.joblib, models\production_meta.json `
  -Force -ErrorAction SilentlyContinue
Copy-Item models\baseline.joblib models\production.joblib
Copy-Item models\baseline_meta.json models\production_meta.json
docker compose up --build -d
```

Таймауты и окна: monitor — 15 с, алерт `for: 30s`, quality — от 200 labeled
строк, CT — минимум 800 строк, cooldown — 600 с, reload API — 10 с, ожидание
сценария — 180/240 с. После feedback нужно дать монитору 2–3 цикла (30–45 с),
чтобы окно 1000 строк и quality пересчитались.

## 9. Выводы и ограничения
- Data drift обнаружен: `drift_share=0.5`, `dataset_drift=1`, `prediction_drift=2.11`; три drift-алерта firing, CT запустился.
- Quality gate защитил production: кандидат ROC-AUC 0.648 не прошёл порог 0.80, статус `rejected`, версия `0bb3f372…` не менялась.
- Concept drift обнаружен без изменения признаков через падение качества (`ROC-AUC 0.543`, `F1 0.282`) и `ModelQualityDrop`; CT обучил кандидата 0.981/0.924 и продвинул его.
- Promotion атомарный: candidate + archive + registry + reload; `/model-info` и registry показывают `ct-20261210T134541Z-b38ce642`.
- Recovery подтверждён: ROC-AUC 0.981, F1 0.929, `ModelQualityDrop` resolved, `drift_share=0.3`, `prediction_drift=0.507`; модель не менялась.
- Ограничение cooldown: повторный алерт в пределах 600 с даёт `skipped` (`cooldown active`); в `runs.jsonl` есть такой прогон в 13:48:57.
- Ограничение gate: порог `ROC-AUC >= 0.80` абсолютный; улучшение относительно production не спасает слабого кандидата (data_drift).
- Ограничение reference: `reference.parquet` строится только при отсутствии файла и не пересобирается после promotion; после смены концепции его нужно пересобрать вручную, иначе prediction drift остаётся завышенным (0.507 при качестве 0.981).
- Ограничение сценария: `concept_drift` — детерминированное правило, поэтому 0.98 отражает простоту синтетической концепции, а не гарантию качества на реальном дрейфе; окно ограничено одним seed=42.
**Дата:** 10.12.2026
