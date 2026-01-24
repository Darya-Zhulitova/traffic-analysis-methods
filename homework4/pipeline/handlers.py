from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import pandas as pd

from .base import Handler
from .context import PipelineContext


COL_GENDER_AGE = "Пол, возраст"
COL_SALARY = "ЗП"
COL_CITY = "Город"
COL_EMPLOYMENT = "Занятость"
COL_SCHEDULE = "График"
COL_EXPERIENCE = "Опыт (двойное нажатие для полной версии)"
COL_EDU = "Образование и ВУЗ"
COL_AUTO = "Авто"


def _read_hh_csv(path: Path) -> pd.DataFrame:
    """Read HH CSV export (usually contains an unnamed index column)."""
    df = pd.read_csv(path, sep=",", engine="python", index_col=0)
    if df.shape[1] <= 1:
        df = pd.read_csv(path, sep=";", engine="python", index_col=0)
    return df


def _strip_nbsp(text: str) -> str:
    """Replace non-breaking spaces with regular spaces."""
    return text.replace("\u00a0", " ").replace("\xa0", " ")


def _parse_gender_age(value: object) -> Tuple[Optional[int], Optional[int]]:
    """Return (gender, age). gender: 1=male, 0=female."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, None
    s = _strip_nbsp(str(value)).lower()
    s = re.sub(r"\s+", " ", s).strip()

    gender = None
    if "муж" in s:
        gender = 1
    elif "жен" in s:
        gender = 0

    m = re.search(r"(\d{1,3})\s*г", s)
    age = int(m.group(1)) if m else None
    return gender, age


@dataclass(frozen=True)
class CurrencyConverter:
    """Offline currency converter with static rates (RUB per unit)."""

    rates: dict[str, float]

    @classmethod
    def default(cls) -> "CurrencyConverter":
        """Return default static rates."""
        return cls(
            rates={
                "руб": 1.0,
                "руб.": 1.0,
                "rur": 1.0,
                "rub": 1.0,
                "usd": 90.0,
                "$": 90.0,
                "eur": 100.0,
                "€": 100.0,
                "kzt": 0.20,
                "тенге": 0.20,
                "byn": 28.0,
                "грн": 2.5,
                "uah": 2.5,
            }
        )

    def to_rub(self, amount: float, currency: str) -> Optional[float]:
        """Convert amount to RUB. Return None if currency is unknown."""
        cur = _strip_nbsp(str(currency)).strip().lower()
        if not cur:
            return None
        rate = self.rates.get(cur)
        if rate is None:
            return None
        return amount * rate


def _parse_salary_cell(value: object, conv: CurrencyConverter) -> Optional[float]:
    """Parse 'ЗП' like '27 000 руб.' into RUB float."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = _strip_nbsp(str(value)).strip()
    if not s:
        return None

    cur = "руб"
    m_cur = re.search(
        r"(руб\.?|rur|rub|usd|eur|\$|€|kzt|byn|uah|грн|тенге)",
        s,
        flags=re.IGNORECASE,
    )
    if m_cur:
        cur = m_cur.group(1).lower()

    num = re.sub(r"[^0-9,\.]", "", s).replace(",", ".")
    if not num:
        return None
    try:
        amount = float(num)
    except ValueError:
        return None

    return conv.to_rub(amount, cur)


def _extract_city(value: object) -> str:
    """Extract city name before the first comma."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    s = _strip_nbsp(str(value)).strip()
    if not s:
        return "unknown"
    return s.split(",")[0].strip()


def _normalize_list_field(value: object) -> str:
    """Normalize comma-separated fields like 'частичная занятость, полная занятость'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    s = _strip_nbsp(str(value)).strip().lower()
    s = re.sub(r"\s+", " ", s).strip(" ,")
    return s if s else "unknown"


def _parse_experience_years(value: object) -> Optional[float]:
    """Extract total experience in years from the long text field."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = _strip_nbsp(str(value))
    m = re.search(
        r"Опыт\s+работы\s+(\d+)\s*лет?\s*(\d+)?\s*мес",
        s,
        flags=re.IGNORECASE,
    )
    if not m:
        m2 = re.search(r"Опыт\s+работы\s+(\d+)\s*лет?", s, flags=re.IGNORECASE)
        if not m2:
            return None
        years = int(m2.group(1))
        months = 0
    else:
        years = int(m.group(1))
        months = int(m.group(2)) if m.group(2) else 0
    return years + months / 12.0


def _extract_education_level(value: object) -> str:
    """Return a short education level string (avoid full university details)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    s = _strip_nbsp(str(value)).strip()
    if not s:
        return "unknown"
    words = re.split(r"\s+", s)
    level = " ".join(words[:3]).strip().lower()
    return level if level else "unknown"


def _has_car(value: object) -> int:
    """Return 1 if user has a car, else 0."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    s = _strip_nbsp(str(value)).strip().lower()
    if not s or s == "не указано":
        return 0
    return 1


class LoadCsvHandler(Handler):
    """Load CSV into context."""

    def __init__(self, printer: Callable[[str], None]) -> None:
        super().__init__()
        self._print = printer

    def process(self, ctx: PipelineContext) -> None:
        self._print(f"Loading CSV: {ctx.input_path}")
        ctx.df = _read_hh_csv(ctx.input_path)
        self._print(f"Loaded shape: {ctx.df.shape}")


class ValidateColumnsHandler(Handler):
    """Validate required columns exist in the dataset."""

    def __init__(self, printer: Callable[[str], None]) -> None:
        super().__init__()
        self._print = printer

    def process(self, ctx: PipelineContext) -> None:
        assert ctx.df is not None
        required = [
            COL_GENDER_AGE,
            COL_SALARY,
            COL_CITY,
            COL_EMPLOYMENT,
            COL_SCHEDULE,
            COL_EXPERIENCE,
            COL_EDU,
            COL_AUTO,
        ]
        missing = [c for c in required if c not in ctx.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")


class BuildTargetHandler(Handler):
    """Build y from 'ЗП' (salary in RUB) and drop rows without target."""

    def __init__(self, printer: Callable[[str], None], converter: Optional[CurrencyConverter] = None) -> None:
        super().__init__()
        self._print = printer
        self._conv = converter or CurrencyConverter.default()

    def process(self, ctx: PipelineContext) -> None:
        assert ctx.df is not None
        df = ctx.df.copy()

        y = df[COL_SALARY].apply(lambda v: _parse_salary_cell(v, self._conv))
        df["_target_salary_rub"] = y

        before = len(df)
        df = df.dropna(subset=["_target_salary_rub"])
        dropped = before - len(df)
        if dropped:
            self._print(f"Dropped rows without salary target: {dropped}")

        ctx.df = df
        ctx.y = df["_target_salary_rub"].astype("float32").to_numpy()


class FeatureExtractHandler(Handler):
    """Extract a compact feature table from raw RU columns."""

    def __init__(self, printer: Callable[[str], None], top_cities: int = 200) -> None:
        super().__init__()
        self._print = printer
        self._top_cities = top_cities

    def process(self, ctx: PipelineContext) -> None:
        assert ctx.df is not None
        df = ctx.df

        gender_age = df[COL_GENDER_AGE].apply(_parse_gender_age)
        gender = gender_age.apply(lambda t: t[0])
        age = gender_age.apply(lambda t: t[1])

        city = df[COL_CITY].apply(_extract_city)
        employment = df[COL_EMPLOYMENT].apply(_normalize_list_field)
        schedule = df[COL_SCHEDULE].apply(_normalize_list_field)
        exp_years = df[COL_EXPERIENCE].apply(_parse_experience_years)
        edu_level = df[COL_EDU].apply(_extract_education_level)
        has_car = df[COL_AUTO].apply(_has_car)

        feats = pd.DataFrame(
            {
                "gender": gender,
                "age": age,
                "city": city,
                "employment": employment,
                "schedule": schedule,
                "experience_years": exp_years,
                "education_level": edu_level,
                "has_car": has_car,
            },
            index=df.index,
        )

        top = feats["city"].value_counts().head(self._top_cities).index
        feats["city"] = feats["city"].where(feats["city"].isin(top), "other")

        ctx.df = feats


class ImputeMissingHandler(Handler):
    """Impute missing values."""

    def __init__(self, printer: Callable[[str], None]) -> None:
        super().__init__()
        self._print = printer

    def process(self, ctx: PipelineContext) -> None:
        assert ctx.df is not None
        df = ctx.df.copy()

        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].astype("string").fillna("unknown")
        ctx.df = df


class OneHotEncodeHandler(Handler):
    """One-hot encode categorical features."""

    def __init__(self, printer: Callable[[str], None]) -> None:
        super().__init__()
        self._print = printer

    def process(self, ctx: PipelineContext) -> None:
        assert ctx.df is not None
        df = ctx.df
        cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if cat_cols:
            self._print(f"One-hot encoding {len(cat_cols)} categorical columns")
            df = pd.get_dummies(df, columns=cat_cols, dummy_na=False)
        ctx.df = df


class ToNumpyHandler(Handler):
    """Convert processed dataframe into float32 numpy arrays."""

    def __init__(self, printer: Callable[[str], None]) -> None:
        super().__init__()
        self._print = printer

    def process(self, ctx: PipelineContext) -> None:
        assert ctx.df is not None
        df = ctx.df

        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.fillna(0.0)
        ctx.x = df.astype("float32").to_numpy()

        self._print(f"X shape: {ctx.x.shape}")
        if ctx.y is not None:
            self._print(f"y shape: {ctx.y.shape}")


class SaveNpyHandler(Handler):
    """Save x_data.npy and y_data.npy next to input CSV."""

    def __init__(self, printer: Callable[[str], None]) -> None:
        super().__init__()
        self._print = printer

    def process(self, ctx: PipelineContext) -> None:
        if ctx.x is None or ctx.y is None:
            raise ValueError("X or y is missing; pipeline did not produce arrays.")
        np.save(ctx.x_path, ctx.x)
        np.save(ctx.y_path, ctx.y)
        self._print(f"Saved npy files to: {ctx.input_path.parent}")


def build_default_pipeline(printer: Callable[[str], None]) -> Handler:
    """Create the default chain of handlers."""
    h1 = LoadCsvHandler(printer)
    h2 = ValidateColumnsHandler(printer)
    h3 = BuildTargetHandler(printer)
    h4 = FeatureExtractHandler(printer, top_cities=200)
    h5 = ImputeMissingHandler(printer)
    h6 = OneHotEncodeHandler(printer)
    h7 = ToNumpyHandler(printer)
    h8 = SaveNpyHandler(printer)

    h1.set_next(h2).set_next(h3).set_next(h4).set_next(h5).set_next(h6).set_next(h7).set_next(h8)
    return h1
