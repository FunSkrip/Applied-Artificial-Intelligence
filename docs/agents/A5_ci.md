# Бриф A5: ЛР5 — тесты и CI

## Владеешь файлами
- `src/quality/contract.py`, `src/quality/validate.py`
- `tests/` (кроме `tests/test_api.py` — это A6), `tests/fixtures/`
- `.github/workflows/ci.yml`, `requirements-ci.txt`
- `notebooks/05_ci.ipynb`, `reports/lab5_ci.md`

## Читать (не менять)
- `src/data/schema.py`, `src/quality/rules.py` (есть), `src/data/clean.py`, `src/features/build.py` (готовит A0)

## Запрещено
- `pip install`, `git add/commit/push`, `dvc`, `docker`
- менять чужие модули по логике; механические ruff-правки по всему репо разрешены (`ruff check --fix`, `ruff format`), но логику чужих модулей не трогай; при логическом конфликте — сообщи в итоге
- `tests/test_api.py` не твой

## Среда
- Windows, PowerShell
- Python СТРОГО: `D:\OpenMusGG\.venv\Scripts\python.exe` (если `import great_expectations` не проходит — пакеты ещё ставятся, подожди 60–120 с)
- `src/data/clean.py` и `src/features/build.py` появятся после A0; если их ещё нет — жди (проверяй каждые 60 с), а тесты пиши по описанным ниже контрактам.

## Задачи

1. **`src/quality/contract.py`** — Great Expectations 1.x (актуальный API):
   - контекст: `gx.get_context(mode="ephemeral")` при флаге, иначе `gx.get_context()`;
   - pandas datasource + batch на весь DataFrame: `context.data_sources.add_pandas(...)`, `add_dataframe_asset(...)`, `add_batch_definition_whole_dataframe(...)`, `batch = batch_definition.get_batch(batch_parameters={"dataframe": df})`;
   - `ExpectationSuite` "nyc_taxi_quality_contract":
     - `expect_table_columns_to_match_set` (exact_match) — набор из `schema.RAW_COLUMNS` + `trip_duration_minutes` (для очищенного/сырого df);
     - `expect_column_values_to_not_be_null` для: `passenger_count`, `trip_distance`, `tpep_pickup_datetime`, `tpep_dropoff_datetime`, `trip_duration_minutes`, `fare_amount`, `total_amount`;
     - `expect_column_values_to_be_between`: `passenger_count` >= 1; `trip_distance` > 0 (strict_min); `trip_duration_minutes` > 0 и <= 1440; `fare_amount` >= 0; `total_amount` >= 0.
   - Если какая-то функция GX не совпадает с описанием — используй `dir()/help()` и документацию пакета, подбери рабочий вызов; результат должен быть ЧЕСТНЫМ (реальный прогон ожиданий), не заглушка.
2. **`src/quality/validate.py`**: `validate(df) -> dict`: `{success: bool, failed: [{expectation, unexpected_count, unexpected_percent}], total_rows}` — по результатам `batch.validate(suite)`.
3. **`tests/conftest.py`**: добавляет корень репо в `sys.path`; хелпер `make_synthetic_df(rows=...)` — детерминированный (seed 0): валидные строки + по одной строке-нарушителю на каждое правило (passenger=0; distance=0; duration=0 и 2000; fare=-1; total=-1; NaT-даты).
4. **`tests/test_clean.py`**: `clean_trips` удаляет ровно строки-нарушители; `add_target` даёт 1 при `trip_distance >= 10.5`; проверка dtypes после очистки.
5. **`tests/test_features.py`**: колонки == `schema.FEATURE_COLUMNS`; hour/weekday/is_weekend корректны (пример: 2016-03-01 00:30 — вторник, weekday=1, weekend=0); leakage-колонок нет в результате.
6. **`tests/test_contract.py`**: фикстуры `tests/fixtures/sample_bad.parquet` и `sample_clean.parquet` (генератор `tests/fixtures/make_fixtures.py`, seed 42, 100–200 строк, размер <100 КБ). `validate(sample_bad)` → success False и ожидаемый набор failed-ожиданий; `validate(sample_clean)` → success True.
7. **`requirements-ci.txt`**: pandas, pyarrow, numpy, scikit-learn, joblib, pyyaml, great-expectations, pytest, ruff, fastapi, httpx, pydantic (для test_api от A6).
8. **`.github/workflows/ci.yml`**: `name: CI`; `on: [push, pull_request]`; jobs:
   - `lint`: ubuntu-latest, `actions/checkout@v4`, `actions/setup-python@v5` python 3.10 + `cache: pip`, `pip install ruff`, `ruff check .`, `ruff format --check .`;
   - `tests`: ubuntu-latest, checkout, setup-python 3.10 + cache, `pip install -r requirements-ci.txt`, `pytest -q`.
9. Локально добиться: `ruff check .` и `ruff format --check .` — чисто; `pytest -q` — зелёный (можешь запускать только свои тесты + smoke чужих, если чужие модули ещё не готовы).
10. **`notebooks/05_ci.ipynb`** (nbformat, рус.): описание CI-пайплайна (линт + юнит + data-тесты), показ `ci.yml`, запуск `ruff` и `pytest` в Colab (клон репозитория `https://github.com/FunSkrip/Applied-Artificial-Intelligence.git`), пояснение, что сам CI исполняется на GitHub Actions при каждом коммите, выводы. Проверь `nbformat.read`.
11. **`reports/lab5_ci.md`**: что тестируется и почему (юнит-тесты очистки/фич, data-контракт из ЛР2), структура workflow, локальные результаты, выводы.

## Критерии приёмки
- `pytest -q` зелёный локально; `ruff` чистый; workflow валидный YAML;
- контракт GX реально выполняет ожидания; в итогах — список тестов и их результаты.
