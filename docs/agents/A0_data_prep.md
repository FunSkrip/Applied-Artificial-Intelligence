# Бриф A0: подготовка данных (для ЛР4–6)

## Владеешь файлами
- `src/data/download.py`, `src/data/clean.py`, `src/data/split.py`
- `src/features/__init__.py`, `src/features/build.py`
- каталоги `data/processed/`, `data/features/`

## Читать (не менять)
- `src/data/schema.py`, `src/quality/rules.py`, `params.yaml`

## Запрещено
- `pip install`, `git add/commit/push`, `dvc`, `docker`
- менять файлы других агентов: `src/training/*`, `src/quality/*`, `app/*`, `tests/*`, `.github/*`, `pyproject.toml`, `requirements*.txt`, `README.md`, `params.yaml`
- если пакета не хватает — сообщи в итоговом отчёте, ничего не ставь сам

## Среда
- Windows, PowerShell
- Python СТРОГО: `D:\OpenMusGG\.venv\Scripts\python.exe` (оркестратор ставит пакеты в фоне; если импорт не проходит — подожди 60–120 с и повтори)
- Сырой файл: `D:\OpenMusGG\data\raw\yellow_tripdata_2016-03.parquet` — скачивается оркестратором. Ожидаемый размер 170 019 864 байт, 12 210 952 строки. Если файл отсутствует или размер меньше — жди, проверяй каждые 60 с (`Start-Sleep`), либо скачай своим `download.py`.

## Данные
TLC Yellow Taxi 2016-03, 19 колонок (см. `schema.RAW_COLUMNS`). Целевой порог: `schema.LONG_TRIP_THRESHOLD = 10.5` миль.

## Задачи

1. **`src/data/download.py`**: константа URL `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2016-03.parquet`; функция `ensure_raw(raw_path)` скачивает файл, если его нет или размер < 170 019 864; проверяет размер.

2. **`src/data/clean.py`**:
   - `load_raw(path) -> pd.DataFrame`: читает parquet, `tpep_pickup_datetime`/`tpep_dropoff_datetime` → `datetime` (`errors="coerce"`), производный признак `trip_duration_minutes = (dropoff - pickup).total_seconds() / 60`.
   - `clean_trips(df) -> pd.DataFrame`: применяет маску `clean_mask` из `src/quality/rules.py`, возвращает чистую копию с индексом по умолчанию.
   - `add_target(df) -> pd.DataFrame`: `long_trip = (trip_distance >= LONG_TRIP_THRESHOLD).astype(int)` (порог — из `schema`, не хардкод).
   - CLI `python -m src.data.clean`: читает `params.yaml` (pyyaml), пишет `data/processed/trips_clean.parquet` (все исходные колонки + `trip_duration_minutes` + `long_trip`). Для экономии памяти: `passenger_count` → uint8, `VendorID`/`RatecodeID`/`payment_type` → int8/category, `store_and_fwd_flag` → category, координаты → float32.

3. **`src/data/split.py`**: `split_time(df, valid_frac=0.15, test_frac=0.15)` — сортировка по `tpep_pickup_datetime`, последовательные временные блоки, возвращает `(train, valid, test)`. Параметры брать из `params.yaml` (секция `split`).

4. **`src/features/build.py`**:
   - `build_features(df) -> (X, y)`: признаки СТРОГО из `schema.FEATURE_COLUMNS`: `pickup_hour` (0–23), `pickup_weekday` (0–6), `is_weekend` (0/1), `passenger_count`, `VendorID`, `RatecodeID`, `store_and_fwd_flag` (категориальная), координаты посадки/высадки. Колонки из `schema.LEAKAGE_COLUMNS` использовать ЗАПРЕЩЕНО.
   - CLI `python -m src.features.build`: читает `data/processed/trips_clean.parquet`, делает сплит, пишет `data/features/train.parquet`, `valid.parquet`, `test.parquet` (колонки фич + `long_trip`).

5. Прогнать пайплайн на полных данных (`python -m src.data.clean`, затем `python -m src.features.build`).

6. Память: всего 16 ГБ, не держи лишних копий, не читай полный df без нужды. Тяжёлые прогоны — по одному.

## Критерии приёмки
- пайплайн отрабатывает без ошибок на полных данных;
- удалено ≈ 75 000 строк (~0,6 %);
- доля `long_trip == 1` в каждом сплите ≈ 5 %;
- колонки фич точно совпадают с `schema.FEATURE_COLUMNS`;
- файлы на местах, CLI запускаются повторно.

## Отчёт
Комментарии/docstring — на русском. В финальном сообщении: что сделано, команды, цифры (строк до/после очистки, % удалённых, размеры сплитов, баланс классов, список колонок фич).
