"""Временной сплит очищенных данных на train/valid/test.

Данные сортируются по tpep_pickup_datetime и режутся на последовательные
временные блоки (без перемешивания), чтобы проверить модель на будущих
поездках, а не на случайной выборке.
"""

from __future__ import annotations

import pandas as pd


def split_time(
    df: pd.DataFrame,
    valid_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит данные на train/valid/test по времени.

    Порядок блоков: train (начало января), valid (середина), test (конец
    января). Возвращает копии с пересозданным индексом.

    Параметры:
        df: очищенные данные с колонкой tpep_pickup_datetime.
        valid_frac: доля валидационного блока.
        test_frac: доля тестового блока.

    Возвращает:
        (train, valid, test).
    """
    if not 0 < valid_frac + test_frac < 1:
        raise ValueError("valid_frac + test_frac должно лежать в (0, 1).")

    df = df.sort_values("tpep_pickup_datetime").reset_index(drop=True)
    n = len(df)
    n_test = int(n * test_frac)
    n_valid = int(n * valid_frac)
    n_train = n - n_test - n_valid

    train = df.iloc[:n_train].reset_index(drop=True)
    valid = df.iloc[n_train : n_train + n_valid].reset_index(drop=True)
    test = df.iloc[n_train + n_valid :].reset_index(drop=True)
    return train, valid, test
