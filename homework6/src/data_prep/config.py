from __future__ import annotations

import re

ENCODING_UTF8_SIG = "utf-8-sig"

# --- Сырые колонки выгрузки hh.ru (как в задании пользователя) ---
COL_GENDER_AGE = "Пол, возраст"
COL_SALARY = "ЗП"
COL_WANTED_TITLE = "Ищет работу на должность:"
COL_CITY = "Город"
COL_EMPLOYMENT = "Занятость"
COL_SCHEDULE = "График"
COL_EXPERIENCE_RAW = "Опыт (двойное нажатие для полной версии)"
COL_LAST_WORKPLACE = "Последенее/нынешнее место работы"
COL_LAST_POSITION = "Последеняя/нынешняя должность"
COL_EDUCATION = "Образование и ВУЗ"
COL_UPDATED_AT = "Обновление резюме"
COL_CAR = "Авто"

# Часто встречающийся мусорный индекс из Excel/CSV
COL_UNNAMED_PREFIX = "Unnamed"

# --- Производные колонки ---
COL_GENDER = "Пол"
COL_AGE = "Возраст"
COL_EXP_MONTHS = "Стаж (месяцев)"
COL_SALARY_NUM = "ЗП (число)"
COL_UPDATED_DAYS = "Дней с обновления"
COL_IT_DIRECTION = "IT_направление"

LEVEL_COL = "level"
TITLE_TEXT_COL = "__title_text__"  # технический текст для разметки

# --- Артефакты ---
CSV_X_CLEAN = "features_clean.csv"
CSV_Y_LEVEL = "target_level.csv"
CSV_DF_WITH_LEVEL = "dataset_labeled.csv"
PREP_REPORT_TXT = "prep_summary.txt"

PLOT_BAR = "level_balance_bar.png"
PLOT_PIE = "level_balance_pie.png"
BALANCE_TXT = "level_balance.txt"

# --- Классы ---
LEVEL_JUNIOR = "junior"
LEVEL_MIDDLE = "middle"
LEVEL_SENIOR = "senior"

# --- Regex: уровни по должности ---
SENIOR_PATTERN = (
    r"(\bsenior\b|ведущ|старш|руковод|директор|head|lead|principal|architect|"
    r"team\s*lead|tech\s*lead|\bcto\b|\bархитектор\b)"
)
JUNIOR_PATTERN = r"(\bjunior\b|intern|trainingee|стажер|младш|начинающ)"

SENIOR_TITLE_RE = re.compile(SENIOR_PATTERN, flags=re.IGNORECASE)
JUNIOR_TITLE_RE = re.compile(JUNIOR_PATTERN, flags=re.IGNORECASE)

# --- Regex: выделение IT-разработчиков ---
# Делает PoC более аккуратным: фильтруем именно dev-позиции, а не «любой IT».
IT_DEV_ALLOW_PATTERN = (
    r"(разработчик|программист|software\s*engineer|developer|backend|frontend|"
    r"full\s*stack|fullstack|devops|sre|data\s*engineer|ml\s*engineer|"
    r"python|java|golang|go\b|c\+\+|c#|\.net|javascript|typescript|node\.js|"
    r"android|ios|flutter|kotlin|swift|php|scala|rust)"
)
IT_DEV_BLOCK_PATTERN = r"(тестировщик|qa\b|аналитик|pm\b|project\s*manager|product\s*manager|"
IT_DEV_BLOCK_PATTERN += r"дизайнер|support|саппорт|системный\s*администратор|администратор|"
IT_DEV_BLOCK_PATTERN += r"hr\b|рекрутер|маркетолог)"

IT_DEV_ALLOW_RE = re.compile(IT_DEV_ALLOW_PATTERN, flags=re.IGNORECASE)
IT_DEV_BLOCK_RE = re.compile(IT_DEV_BLOCK_PATTERN, flags=re.IGNORECASE)

# --- Regex: парсинг опыта ---
# Примеры:
# - "3 года 5 месяцев"
# - "1 год"
# - "6 месяцев"
# - "Нет опыта"
EXP_YEARS_RE = re.compile(r"(\d+)\s*(год|года|лет)", flags=re.IGNORECASE)
EXP_MONTHS_RE = re.compile(r"(\d+)\s*(месяц|месяца|месяцев)", flags=re.IGNORECASE)
EXP_NO_RE = re.compile(r"нет\s*опыта", flags=re.IGNORECASE)

# --- Regex: пол/возраст ---
GENDER_M_RE = re.compile(r"\b(мужчина|муж)\b", flags=re.IGNORECASE)
GENDER_F_RE = re.compile(r"\b(женщина|жен)\b", flags=re.IGNORECASE)
AGE_RE = re.compile(r"(\d{1,2})\s*(год|года|лет)", flags=re.IGNORECASE)

# --- Regex: зарплата ---
SALARY_NUMBER_RE = re.compile(r"(\d[\d\s\u00A0]*)")  # 120 000 / 120\u00A0000

# --- Настройки подготовки ---
CITY_TOP_N = 30

# Если должность говорит "senior", а стаж очень маленький — это сильный конфликт.
CONFLICT_MIN_MONTHS_FOR_SENIOR = 12
