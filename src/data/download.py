"""Скачивание сырого файла NYC Yellow Taxi (2019-01).

Файл обычно скачивается оркестратором, поэтому ensure_raw() сначала ждёт
недокачанный файл и перекачивает его только при необходимости.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

# Источник TLC (NYC Taxi & Limousine Commission)
RAW_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2019-01.parquet"

# Ожидаемый размер файла в байтах (из брифа A0)
EXPECTED_SIZE = 110_439_634


def ensure_raw(
    dest: str | Path = "data/raw/yellow_tripdata_2019-01.parquet",
    url: str = RAW_URL,
    wait_seconds: int = 60,
) -> Path:
    """Гарантирует наличие полного сырого файла.

    Если файл существует, но меньше ожидаемого размера, считаем, что он ещё
    скачивается оркестратором: ждём до wait_seconds, проверяя размер каждые
    5 секунд. Если файл так и не доехал (или отсутствует) — скачиваем сами
    во временный файл *.part и атомарно переименовываем.

    Параметры:
        dest: путь назначения.
        url: URL источника.
        wait_seconds: сколько секунд ждать недокачанный файл.

    Возвращает:
        Path до готового файла.
    """
    dest = Path(dest)

    if dest.exists():
        waited = 0
        while dest.stat().st_size < EXPECTED_SIZE and waited < wait_seconds:
            time.sleep(5)
            waited += 5
        if dest.stat().st_size >= EXPECTED_SIZE:
            return dest
        # Файл явно недокачан — удаляем и качаем заново
        dest.unlink(missing_ok=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"Скачиваю {url} -> {dest} ...")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < EXPECTED_SIZE:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Файл недокачан: {tmp.stat().st_size} < {EXPECTED_SIZE} байт")
    tmp.replace(dest)
    return dest


if __name__ == "__main__":
    path = ensure_raw()
    print(f"Сырой файл готов: {path} ({path.stat().st_size} байт)")
