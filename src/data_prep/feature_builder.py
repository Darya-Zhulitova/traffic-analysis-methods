from __future__ import annotations

import pandas as pd

import src.data_prep.config as const
import src.data_prep.parsing_utils as parsing


def _drop_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if not str(c).startswith(const.COL_UNNAMED_PREFIX)]
    return df[cols].copy()


def build_features(df_with_level: pd.DataFrame) -> pd.DataFrame:
    """Строит базовые (не one-hot) признаки из сырого датасета.

    Parameters
    ----------
    df_with_level
        Датафрейм со столбцами из выгрузки hh.ru.

    Returns
    -------
    pd.DataFrame
        Датафрейм с добавленными колонками возраст/пол/зарплата/стаж/и т.д.
    """
    df = _drop_unnamed_columns(df_with_level)
    result = df.copy()

    # Пол + возраст
    parsed = result[const.COL_GENDER_AGE].apply(parsing.parse_gender_age)
    result[const.COL_GENDER] = parsed.apply(lambda x: x.gender)
    result[const.COL_AGE] = parsed.apply(lambda x: x.age)

    # Зарплата
    result[const.COL_SALARY_NUM] = result[const.COL_SALARY].apply(parsing.parse_salary)

    # Стаж в месяцах (может быть уже посчитан на этапе разметки)
    if const.COL_EXP_MONTHS not in result.columns:
        result[const.COL_EXP_MONTHS] = result[const.COL_EXPERIENCE_RAW].apply(parsing.parse_experience_months)

    # Дата обновления -> дней с обновления (относительно max даты в датасете, чтобы не зависеть от "сегодня")
    updated_dt = result[const.COL_UPDATED_AT].apply(parsing.parse_updated_at)
    result["__updated_dt__"] = updated_dt
    max_dt = pd.Series([d for d in updated_dt if d is not None]).max()
    if pd.isna(max_dt):
        result[const.COL_UPDATED_DAYS] = None
    else:
        result[const.COL_UPDATED_DAYS] = result["__updated_dt__"].apply(
            lambda d: (max_dt - d).days if d is not None else None
        )

    # Автомобиль
    result["auto_yes"] = result[const.COL_CAR].apply(parsing.parse_car)

    # Образование
    result["edu_level"] = result[const.COL_EDUCATION].apply(parsing.parse_education_level)

    return result


def _normalize_category(value: object) -> str:
    text = parsing.normalize_text(value).lower()
    return text if text else "не указано"


def _bucket_city(series: pd.Series) -> pd.Series:
    s = series.apply(_normalize_category)
    top = s.value_counts().head(const.CITY_TOP_N).index
    return s.where(s.isin(top), other="другой")


def build_x_clean(df_with_level: pd.DataFrame, drop_exp_feature: bool = False) -> pd.DataFrame:
    """Строит X для обучения: числовые + one-hot признаки.

    Важно: по умолчанию опыт (Стаж (месяцев)) НЕ удаляется.
    Это соответствует типичному PoC-режиму и примеру, но может давать утечку,
    если уровень размечался по стажу. Для честной оценки можно запустить
    подготовку с drop_exp_feature=True.

    Parameters
    ----------
    df_with_level
        Датафрейм со столбцом level.
    drop_exp_feature
        Удалять ли стаж из признаков.

    Returns
    -------
    pd.DataFrame
        Числовой датафрейм X_clean.
    """
    df = build_features(df_with_level)

    # Категориальные признаки
    city_bucket = _bucket_city(df[const.COL_CITY])
    employment = df[const.COL_EMPLOYMENT].apply(_normalize_category)
    schedule = df[const.COL_SCHEDULE].apply(_normalize_category)
    gender = df[const.COL_GENDER].fillna("не указано")
    edu_level = df["edu_level"].fillna("unknown")

    cat_df = pd.DataFrame(
        {
            "city": city_bucket,
            "employment": employment,
            "schedule": schedule,
            "gender": gender,
            "edu_level": edu_level,
        }
    )

    x_cat = pd.get_dummies(cat_df, prefix=cat_df.columns, dtype=int)

    # Числовые признаки
    num_cols = [const.COL_AGE, const.COL_SALARY_NUM, const.COL_EXP_MONTHS, const.COL_UPDATED_DAYS, "auto_yes"]
    num_df = df[num_cols].copy()

    # missing flags
    num_df["salary_missing"] = num_df[const.COL_SALARY_NUM].isna().astype(int)
    num_df["age_missing"] = num_df[const.COL_AGE].isna().astype(int)
    num_df["exp_missing"] = num_df[const.COL_EXP_MONTHS].isna().astype(int)
    num_df["updated_missing"] = num_df[const.COL_UPDATED_DAYS].isna().astype(int)

    # fill numeric
    for col in [const.COL_AGE, const.COL_SALARY_NUM, const.COL_EXP_MONTHS, const.COL_UPDATED_DAYS, "auto_yes"]:
        med = num_df[col].median()
        if pd.isna(med):
            med = 0
        num_df[col] = num_df[col].fillna(med)

    if drop_exp_feature and const.COL_EXP_MONTHS in num_df.columns:
        num_df = num_df.drop(columns=[const.COL_EXP_MONTHS, "exp_missing"], errors="ignore")

    # Собираем X
    x = pd.concat([num_df, x_cat], axis=1)

    # Удаляем потенциальные утечки / шум (сырой текст)
    drop_cols = [
        const.LEVEL_COL,
        const.TITLE_TEXT_COL,
        const.COL_WANTED_TITLE,
        const.COL_LAST_POSITION,
        const.COL_LAST_WORKPLACE,
        const.COL_GENDER_AGE,
        const.COL_SALARY,
        const.COL_EXPERIENCE_RAW,
        const.COL_UPDATED_AT,
        "__updated_dt__",
        const.COL_IT_DIRECTION,
        const.COL_EDUCATION,
        const.COL_CITY,
        const.COL_EMPLOYMENT,
        const.COL_SCHEDULE,
        const.COL_CAR,
    ]

    existing = [c for c in drop_cols if c in x.columns]
    x = x.drop(columns=existing, errors="ignore")

    # Стабильный порядок столбцов
    x = x.reindex(sorted(x.columns), axis=1)

    return x


def build_y(df_with_level: pd.DataFrame) -> pd.DataFrame:
    """Возвращает целевую переменную y (level) отдельным датафреймом."""
    return df_with_level[[const.LEVEL_COL]].copy()
