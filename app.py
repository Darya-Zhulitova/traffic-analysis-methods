from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.context import PipelineContext
from pipeline.handlers import build_default_pipeline


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="app",
        description="Preprocess hh.ru CSV and save x_data.npy and y_data.npy рядом с CSV.",
    )
    parser.add_argument("csv_path", type=Path, help="Path to hh.csv")
    return parser


def main() -> int:
    """Run preprocessing pipeline."""
    parser = _build_parser()
    args = parser.parse_args()

    csv_path: Path = args.csv_path
    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        return 2

    ctx = PipelineContext(input_path=csv_path)
    pipeline = build_default_pipeline(printer=print)

    try:
        pipeline.handle(ctx)
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
        return 1

    print(f"Saved: {ctx.x_path}")
    print(f"Saved: {ctx.y_path}")
    return 0


if __name__ == "__main__":
    main()
