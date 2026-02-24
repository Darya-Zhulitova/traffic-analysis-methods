"""CLI for model inference.

Usage:
    python -m app path/to/x_data.npy

Optionally save predictions to a .npy file:
    python -m app path/to/x_data.npy --out path/to/predictions.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from app.model.predict import predict
from app.utils.io import load_npy, save_npy


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app",
        description="Predict salaries from HH.ru features (x_data.npy)",
    )
    parser.add_argument("x_path", type=Path, help="Path to x_data.npy")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to save predictions as .npy",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    x_path: Path = args.x_path
    if not x_path.exists():
        print(f"Input file not found: {x_path}")
        return 2

    try:
        x = load_npy(x_path)
        salaries = predict(x)
    except Exception as exc:
        print(f"Prediction failed: {exc}")
        return 1

    print(salaries)

    if args.out is not None:
        out_path: Path = args.out
        save_npy(np.asarray(salaries, dtype=float), out_path)

    return 0
