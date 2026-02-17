from __future__ import annotations

from typing import Optional

import pandas as pd

import src.data_prep.config as const
import src.data_prep.parsing_utils as parsing


def build_title_text(row: pd.Series) -> str:
    """Собирает технический текст должности из двух колонок.

    Используется только для:
    - выделения IT-разработчиков (фильтр);
    - эвристической разметки уровня.
    """
    wanted = parsing.normalize_text(row.get(const.COL_WANTED_TITLE))
    last_pos = parsing.normalize_text(row.get(const.COL_LAST_POSITION))
    return f"{wanted} {last_pos}".strip()


def infer_it_direction(title_text: str) -> int:
    """Определяет, относится ли резюме к IT-разработке.

    PoC-эвристика:
    - если в названии должности есть dev-маркеры и нет явных блок-маркеров,
      считаем, что это разработчик.
    """
    if not title_text:
        return 0

    if const.IT_DEV_BLOCK_RE.search(title_text):
        return 0

    return 1 if const.IT_DEV_ALLOW_RE.search(title_text) else 0


def add_it_direction_and_title(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет столбцы __title_text__ и IT_направление."""
    result = df.copy()
    result[const.TITLE_TEXT_COL] = result.apply(build_title_text, axis=1)
    result[const.COL_IT_DIRECTION] = result[const.TITLE_TEXT_COL].apply(infer_it_direction)
    return result


def filter_it_direction(df: pd.DataFrame) -> pd.DataFrame:
    """Оставляет только строки с IT_направление == 1."""
    return df[df[const.COL_IT_DIRECTION] == 1].copy()


def infer_level(title_text: str, exp_months: Optional[int]) -> Optional[str]:
    """Определяет уровень по названию должности и стажу.

    Правила (PoC):
    1) Если в названии есть маркеры junior/senior — используем их.
    2) Иначе по стажу (месяцы): <= 24 junior, 25..60 middle, > 60 senior.

    Доп. защита от явных конфликтов:
    - если title выглядит как senior, но стаж < CONFLICT_MIN_MONTHS_FOR_SENIOR,
      возвращаем None (лучше выкинуть, чем размечать неверно).
    """
    text = title_text or ""

    if const.SENIOR_TITLE_RE.search(text):
        if exp_months is not None and exp_months < const.CONFLICT_MIN_MONTHS_FOR_SENIOR:
            return None
        return const.LEVEL_SENIOR

    if const.JUNIOR_TITLE_RE.search(text):
        return const.LEVEL_JUNIOR

    if exp_months is None:
        return None

    if exp_months <= 24:
        return const.LEVEL_JUNIOR
    if exp_months <= 60:
        return const.LEVEL_MIDDLE
    return const.LEVEL_SENIOR


def add_level(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет колонку уровня (junior/middle/senior)."""
    result = df.copy()

    if const.TITLE_TEXT_COL not in result.columns:
        result[const.TITLE_TEXT_COL] = result.apply(build_title_text, axis=1)

    if const.COL_EXP_MONTHS not in result.columns:
        result[const.COL_EXP_MONTHS] = result[const.COL_EXPERIENCE_RAW].apply(parsing.parse_experience_months)

    result[const.LEVEL_COL] = result.apply(
        lambda row: infer_level(
            title_text=str(row.get(const.TITLE_TEXT_COL, "")),
            exp_months=row.get(const.COL_EXP_MONTHS),
        ),
        axis=1,
    )

    return result


def drop_unknown_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет строки, где уровень определить не удалось."""
    return df.dropna(subset=[const.LEVEL_COL]).copy()
