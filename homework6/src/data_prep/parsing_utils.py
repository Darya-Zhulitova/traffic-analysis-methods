from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

import src.data_prep.config as const


@dataclass(frozen=True)
class ParsedGenderAge:
    """Результат парсинга колонки "Пол, возраст"."""

    gender: str | None
    age: int | None


def normalize_text(value: object) -> str:
    """Нормализует текст: безопасно приводит к строке и чистит пробелы."""
    if value is None:
        return ""
    text = str(value)
    return " ".join(text.strip().split())


def parse_gender_age(value: object) -> ParsedGenderAge:
    """Парсит пол и возраст.

    Ожидаемые примеры:
    - "Мужчина, 25 лет"
    - "Женщина, 31 год"

    Parameters
    ----------
    value
        Значение из колонки "Пол, возраст".

    Returns
    -------
    ParsedGenderAge
        gender: "m"/"f"/None
        age: int/None
    """
    text = normalize_text(value)
    if not text:
        return ParsedGenderAge(gender=None, age=None)

    gender: str | None = None
    if const.GENDER_M_RE.search(text):
        gender = "m"
    elif const.GENDER_F_RE.search(text):
        gender = "f"

    age: int | None = None
    m = const.AGE_RE.search(text)
    if m:
        try:
            age = int(m.group(1))
        except ValueError:
            age = None

    return ParsedGenderAge(gender=gender, age=age)


def parse_experience_months(value: object) -> Optional[int]:
    """Преобразует опыт работы в число месяцев.

    Parameters
    ----------
    value
        Текст из колонки опыта.

    Returns
    -------
    Optional[int]
        Количество месяцев или None, если распарсить не удалось.
    """
    text = normalize_text(value)
    if not text:
        return None

    if const.EXP_NO_RE.search(text):
        return 0

    years = 0
    for m in const.EXP_YEARS_RE.finditer(text):
        try:
            years += int(m.group(1))
        except ValueError:
            continue

    months = 0
    for m in const.EXP_MONTHS_RE.finditer(text):
        try:
            months += int(m.group(1))
        except ValueError:
            continue

    total = years * 12 + months
    if total == 0:
        # если не нашли ни лет, ни месяцев (нестандартный формат)
        return None
    return total


def parse_salary(value: object) -> Optional[int]:
    """Парсит зарплату (ожидания) в число.

    Поддерживает варианты типа:
    - "120 000"
    - "от 100 000"
    - "100000 - 150000"

    Parameters
    ----------
    value
        Текст из колонки "ЗП".

    Returns
    -------
    Optional[int]
        Оценка зарплаты одним числом или None.
    """
    text = normalize_text(value)
    if not text:
        return None

    nums: list[int] = []
    for m in const.SALARY_NUMBER_RE.finditer(text):
        raw = m.group(1).replace("\u00A0", " ")
        digits = raw.replace(" ", "")
        try:
            nums.append(int(digits))
        except ValueError:
            continue

    if not nums:
        return None

    # Если указано "от ... до ...", берём среднее как одну точку.
    if len(nums) >= 2:
        nums = nums[:2]
        return int(round((nums[0] + nums[1]) / 2))

    return nums[0]


_RU_MONTHS = {
    "января": 1,
    "февраля": 2,
    "марта": 3,
    "апреля": 4,
    "мая": 5,
    "июня": 6,
    "июля": 7,
    "августа": 8,
    "сентября": 9,
    "октября": 10,
    "ноября": 11,
    "декабря": 12,
}


def _try_parse_ru_date(text: str) -> Optional[datetime]:
    # Пример: "15 февраля 2026"
    parts = text.lower().split()
    if len(parts) < 3:
        return None

    try:
        day = int(parts[0])
    except ValueError:
        return None

    month = _RU_MONTHS.get(parts[1])
    if month is None:
        return None

    try:
        year = int(parts[2])
    except ValueError:
        return None

    try:
        return datetime(year, month, day)
    except ValueError:
        return None


def parse_updated_at(value: object) -> Optional[datetime]:
    """Парсит дату обновления резюме.

    Parameters
    ----------
    value
        Текст из колонки "Обновление резюме".

    Returns
    -------
    Optional[datetime]
        Дата обновления или None.
    """
    text = normalize_text(value)
    if not text:
        return None

    ru_dt = _try_parse_ru_date(text)
    if ru_dt is not None:
        return ru_dt

    dt = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.isna(dt):
        return None

    # pandas Timestamp -> datetime
    return dt.to_pydatetime()


def parse_car(value: object) -> Optional[int]:
    """Парсит признак наличия автомобиля.

    Returns
    -------
    Optional[int]
        1 если есть, 0 если нет, None если неясно.
    """
    text = normalize_text(value).lower()
    if not text:
        return None

    if "нет" in text:
        return 0
    if "есть" in text:
        return 1
    return None


def parse_education_level(value: object) -> str:
    """Выделяет грубый уровень образования из текстового поля."""
    text = normalize_text(value).lower()
    if not text:
        return "unknown"

    if "доктор" in text or "phd" in text:
        return "phd"
    if "кандидат" in text:
        return "phd"
    if "магистр" in text or "master" in text:
        return "master"
    if "бакалав" in text or "bachelor" in text:
        return "bachelor"
    if "высш" in text or "универс" in text:
        return "higher"
    if "средн" in text and "проф" in text:
        return "vocational"
    if "средн" in text:
        return "secondary"

    return "unknown"
