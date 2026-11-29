# ЛР5. Тесты и CI — отчёт

## Что тестируется

| Уровень | Инструмент | Файлы |
| --- | --- | --- |
| Линт и форматирование | `ruff check .`, `ruff format --check .` | весь репозиторий |
| Очистка данных | `pytest` — `tests/test_clean.py` | `src/data/clean.py`, `src/quality/rules.py` |
| Построение признаков | `pytest` — `tests/test_features.py` | `src/features/build.py`, `src/data/schema.py` |
| Контракт данных (GX) | `pytest` — `tests/test_contract.py` | `src/quality/contract.py`, фикстуры `tests/fixtures/` |
| API | `pytest` — `tests/test_api.py` (агент A6) | `app/` |

Контракт качества повторяет ЛР2 и построен на Core 1.x API Great Expectations:
`gx.get_context(mode="ephemeral")` → pandas data source → dataframe asset →
`add_batch_definition_whole_dataframe` → `batch.validate(expectation)`.
Это честный прогон 10 expectation-объектов (наличие колонок ×2, отсутствие NULL ×3,
`passenger_count` ∈ [1, 6], `trip_distance` > 0, `trip_duration_min` ∈ (0, 720],
`long_trip` ∈ [0, 1] и ∈ {0, 1}), а не заглушка.

## Состав тестов

- **tests/test_clean.py (6)** — `clean_trips` удаляет ровно строки-нарушители +
  дубликат; `long_trip == (trip_duration_min >= threshold)` с dtype `int8`;
  нет NaN в обязательных колонках; после очистки все правила `clean_mask`
  выполнены; сохранены колонки схемы; доля `long_trip == 1` ≈ 10 %.
- **tests/test_features.py (6)** — колонки признаков точно `schema.FEATURE_COLUMNS`;
  `pickup_hour`/`pickup_dayofweek`/`is_weekend` корректны на известных датах
  (01.01.2019 00:30 — вторник → (0, 1, 0); 05.01.2019 14:00 — суббота → (14, 5, 1));
  leakage-колонок нет; `PULocationID`/`DOLocationID` целочисленные; y == `long_trip`.
- **tests/test_contract.py (6)** — фикстуры `sample_bad.parquet` (152 строки) и
  `sample_clean.parquet` (150 строк), seed 42, < 100 КБ (генератор
  `tests/fixtures/make_fixtures.py`); `validate(sample_bad)` → `success=False`
  с ровно 8 ожидаемыми нарушениями и их счётчиками (2/1/1 NULL в датах и
  `trip_distance`, 3 пассажира вне [1, 6], 2 нулевые дистанции, 2 длительности
  вне (0, 720], 1×`long_trip=2` ловится и between, и in-set); `validate(sample_clean)`
  → `success=True`, пустой DataFrame не падает.
- **tests/test_api.py (9)** — API-тесты агента A6 (проходят).
- **tests/conftest.py** — корень репо в `sys.path`; фикстура-фабрика
  `make_synthetic_df(rows=...)` (seed 0): `rows` валидных строк + по
  строке-нарушителю на каждое правило очистки.

## Структура workflow (`.github/workflows/ci.yml`)

- `name: CI`, триггер `on: [push, pull_request]` — исполняется на GitHub Actions
  при каждом коммите.
- Job **lint** (`ubuntu-latest`): `actions/checkout@v4` → `actions/setup-python@v5`
  (Python 3.10, `cache: pip`) → `pip install ruff` → `ruff check .` →
  `ruff format --check .`.
- Job **tests** (`ubuntu-latest`): checkout → setup-python (3.10) →
  `pip install -r requirements-ci.txt` → `pytest -q`.

`requirements-ci.txt` содержит pandas, pyarrow, numpy, scikit-learn, joblib,
pyyaml, great-expectations (>=1.0,<2.0), pytest, ruff, fastapi, httpx, pydantic.

## Локальные результаты

```
pytest -q                 -> 27 passed, 0 failed
ruff check .              -> All checks passed!
ruff format --check .     -> 25 files already formatted
```

Два предупреждения (SettingWithCopyWarning в `src/data/clean.py` и
StarletteDeprecationWarning в `tests/test_api.py`) относятся к файлам агентов
A0/A6 и на результат не влияют.

- GX-контракт на «плохом» наборе вернул ровно ожидаемый набор failed
  (8 проверок) с корректными `unexpected_count`/`unexpected_percent`;
  на «чистом» — `success=True`.
- Нарушители очистки: 10 строк + дубликат удалены, остались ровно валидные.
- Временные признаки сверены с календарём января 2019.

## Выводы

- CI покрывает три уровня: стиль (ruff), корректность пайплайна (pytest),
  качество данных (GX) — и исполняется автоматически на каждый push/PR.
- Контракт GX реально вычисляет метрики по каждому expectation; тесты на
  фикстурах детерминированы и воспроизводимы (seed 42, генератор).
- Локальный прогон полностью повторяет job'ы workflow: всё зелёное, коммит
  можно публиковать.
