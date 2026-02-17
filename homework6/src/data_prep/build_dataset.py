from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import src.csv_io as csv_io
import src.log_config as log_config
import src.data_prep.config as const
import src.data_prep.feature_builder as feat
import src.data_prep.target_labeling as labeling
import src.data_prep.balance_plots as plots


def parse_cli_args() -> argparse.Namespace:
    """Считывает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description=(
            "PoC: выделение резюме IT-разработчиков, разметка уровня junior/middle/senior "
            "и подготовка датасета для классификации."
        )
    )
    parser.add_argument("x_csv", type=Path, help="Путь к CSV выгрузке hh.ru")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "data")
    parser.add_argument(
        "--drop-exp-feature",
        action="store_true",
        help=(
            "Удалить стаж (Стаж (месяцев)) из признаков. Полезно для оценки без утечки, "
            "если level размечался по стажу."
        ),
    )
    return parser.parse_args()


def required_input_columns() -> list[str]:
    return [
        const.COL_GENDER_AGE,
        const.COL_SALARY,
        const.COL_WANTED_TITLE,
        const.COL_CITY,
        const.COL_EMPLOYMENT,
        const.COL_SCHEDULE,
        const.COL_EXPERIENCE_RAW,
        const.COL_LAST_WORKPLACE,
        const.COL_LAST_POSITION,
        const.COL_EDUCATION,
        const.COL_UPDATED_AT,
        const.COL_CAR,
    ]


def write_prep_summary(
    out_dir: Path,
    total: int,
    it_kept: int,
    labeled_kept: int,
    dropped_unknown: int,
) -> None:
    text = (
        f"Всего строк в исходном датасете: {total}\n"
        f"После фильтра IT-разработчиков: {it_kept}\n"
        f"После разметки и удаления unknown: {labeled_kept}\n"
        f"Удалено из-за невозможности разметки/конфликтов: {dropped_unknown}\n"
    )
    (out_dir / const.PREP_REPORT_TXT).write_text(text, encoding="utf-8")


def main() -> None:
    """Запускает подготовку датасета и сохранение артефактов."""
    args = parse_cli_args()
    logger = log_config.setup_logger("hh_dataset_prep")

    df_raw = csv_io.read_csv(args.x_csv)

    # Поддерживаем чуть "грязные" выгрузки (например, Unnamed: 0)
    missing = [c for c in required_input_columns() if c not in df_raw.columns]
    if missing:
        raise ValueError(
            "В датасете отсутствуют обязательные колонки: " + ", ".join(missing)
        )

    total = int(df_raw.shape[0])

    df_with_meta = labeling.add_it_direction_and_title(df_raw)
    df_it = labeling.filter_it_direction(df_with_meta)
    it_kept = int(df_it.shape[0])

    df_labeled = labeling.add_level(df_it)
    before_drop = int(df_labeled.shape[0])
    df_labeled = labeling.drop_unknown_levels(df_labeled)
    labeled_kept = int(df_labeled.shape[0])
    dropped_unknown = before_drop - labeled_kept

    args.out_dir.mkdir(parents=True, exist_ok=True)

    plots.plot_class_balance(df_labeled[const.LEVEL_COL], args.out_dir)

    x_clean = feat.build_x_clean(df_labeled, drop_exp_feature=args.drop_exp_feature)
    y_level = feat.build_y(df_labeled)

    csv_io.save_csv(x_clean, args.out_dir / const.CSV_X_CLEAN)
    csv_io.save_csv(y_level, args.out_dir / const.CSV_Y_LEVEL)

    # Для отладки сохраняем датасет со всем, включая level
    df_for_debug: pd.DataFrame = df_labeled.copy()
    csv_io.save_csv(df_for_debug, args.out_dir / const.CSV_DF_WITH_LEVEL)

    write_prep_summary(
        out_dir=args.out_dir,
        total=total,
        it_kept=it_kept,
        labeled_kept=labeled_kept,
        dropped_unknown=dropped_unknown,
    )

    logger.info("Готово. Артефакты сохранены в папку: %s", args.out_dir)


if __name__ == "__main__":
    main()
