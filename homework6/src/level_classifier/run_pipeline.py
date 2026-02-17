from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import src.csv_io as csv_io
import src.log_config as log_config
import src.level_classifier.config as cfg
import src.level_classifier.split as split_m
import src.level_classifier.metrics as metrics
import src.level_classifier.training as training


def parse_cli_args() -> argparse.Namespace:
    """Считывает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="PoC: обучение классификатора уровня junior/middle/senior."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("outputs") / "data")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / "model")
    return parser.parse_args()


def load_features_and_target(artifacts_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Загружает X_clean.csv и y_level.csv."""
    x_path = artifacts_dir / "features_clean.csv"
    y_path = artifacts_dir / "target_level.csv"

    x = csv_io.read_csv(x_path)
    y_df = csv_io.read_csv(y_path)

    if "level" not in y_df.columns:
        raise ValueError("В файле target_level.csv отсутствует колонка level.")

    y = y_df["level"].astype(str)
    return x, y


def write_metrics_summary(summaries: list[metrics.MetricsSummary], out_dir: Path) -> None:
    """Сохраняет сводную таблицу метрик."""
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "эксперимент": s.name,
            "accuracy": s.accuracy,
            "f1_macro": s.f1_macro,
            "f1_weighted": s.f1_weighted,
        }
        for s in summaries
    ]
    pd.DataFrame(rows).to_csv(out_dir / cfg.METRICS_CSV, index=False, encoding="utf-8-sig")


def main() -> None:
    """Запускает серию экспериментов и сохраняет результаты."""
    args = parse_cli_args()
    logger = log_config.setup_logger("hh_level_classifier")

    x, y = load_features_and_target(args.artifacts_dir)
    split = split_m.split_training_test(x, y)

    experiments = [
        (cfg.MODEL_BASELINE, None, False),
        (cfg.MODEL_BALANCED, "balanced", False),
        (cfg.MODEL_OVERSAMPLE, None, True),
    ]

    summaries: list[metrics.MetricsSummary] = []

    for exp_name, class_weight, do_oversample in experiments:
        exp_dir = args.out_dir / exp_name
        logger.info("Эксперимент: %s", exp_name)

        traininged = training.training_model(
            name=exp_name,
            x_training=split.x_training,
            y_training=split.y_training,
            class_weight=class_weight,
            do_oversample=do_oversample,
        )

        summary = metrics.evaluate_model(
            name=exp_name,
            model=traininged.pipeline,
            x_test=split.x_test,
            y_test=split.y_test,
            out_dir=exp_dir,
        )
        summaries.append(summary)

        logger.info(
            "Готово: accuracy=%.4f, f1_macro=%.4f, f1_weighted=%.4f",
            summary.accuracy,
            summary.f1_macro,
            summary.f1_weighted,
        )

    write_metrics_summary(summaries, args.out_dir)
    logger.info("Сводная таблица метрик сохранена: %s", args.out_dir / cfg.METRICS_CSV)


if __name__ == "__main__":
    main()
