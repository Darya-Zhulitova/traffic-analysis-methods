from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

import src.level_classifier.config as cfg


@dataclass(frozen=True)
class SplitData:
    """Результат разбиения данных на обучающую и тестовую выборки."""

    x_training: pd.DataFrame
    x_test: pd.DataFrame
    y_training: pd.Series
    y_test: pd.Series


def split_training_test(x: pd.DataFrame, y: pd.Series) -> SplitData:
    """Делит данные на training/test со стратификацией."""
    x_training, x_test, y_training, y_test = train_test_split(
        x,
        y,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y,
    )
    return SplitData(x_training=x_training, x_test=x_test, y_training=y_training, y_test=y_test)
