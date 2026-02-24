from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import src.level_classifier.config as cfg


@dataclass(frozen=True)
class TrainedModel:
    """Модель и её название для эксперимента."""

    name: str
    pipeline: Pipeline


def build_logreg_pipeline(class_weight: str | None) -> Pipeline:
    """Создаёт пайплайн логистической регрессии."""
    model = LogisticRegression(
        solver="saga",
        max_iter=10_000,
        class_weight=class_weight,
        n_jobs=None,
        random_state=cfg.RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("model", model),
        ]
    )


def oversample_traininging_set(x_training: pd.DataFrame, y_training: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Делает oversampling только на training, выравнивая классы до максимума."""
    df_training = x_training.copy()
    df_training["_y"] = y_training.values

    class_counts = df_training["_y"].value_counts()
    max_count = int(class_counts.max())

    sampled_parts: list[pd.DataFrame] = []
    for cls, cnt in class_counts.items():
        part = df_training[df_training["_y"] == cls]
        sampled = part.sample(n=max_count, replace=True, random_state=cfg.RANDOM_STATE)
        sampled_parts.append(sampled)

    df_resampled = pd.concat(sampled_parts, axis=0).sample(
        frac=1.0,
        random_state=cfg.RANDOM_STATE,
    )

    y_resampled = df_resampled["_y"].copy()
    x_resampled = df_resampled.drop(columns=["_y"]).copy()
    return x_resampled, y_resampled


def training_model(
    name: str,
    x_training: pd.DataFrame,
    y_training: pd.Series,
    class_weight: str | None,
    do_oversample: bool,
) -> TrainedModel:
    """Обучает модель с заданными настройками."""
    x_fit = x_training
    y_fit = y_training

    if do_oversample:
        x_fit, y_fit = oversample_traininging_set(x_training, y_training)

    pipeline = build_logreg_pipeline(class_weight=class_weight)
    pipeline.fit(x_fit, y_fit)
    return TrainedModel(name=name, pipeline=pipeline)
