"""Training entrypoint.

Usage:
    python -m app.model.train path/to/x_data.npy path/to/y_data.npy

This script trains a regression model and saves it to `resources/model.joblib`.
The default model is a non-linear gradient boosting model + log target
transformation, which typically provides a noticeably better R² than a plain
linear baseline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split

from scipy.stats import loguniform

from app.config import MODEL_PATH
from app.model.factory import ModelParams, ModelType, build_model
from app.model.registry import save_model
from app.utils.io import load_npy


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.model.train",
        description="Train a regression model on HH.ru dataset (task 1 output)",
    )
    parser.add_argument("x_path", type=Path, help="Path to x_data.npy")
    parser.add_argument("y_path", type=Path, help="Path to y_data.npy")
    parser.add_argument(
        "--model",
        type=str,
        default="hgb",
        choices=("hgb", "ridge"),
        help="Model type (default: hgb)",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=5.0,
        help="Ridge alpha (only for --model ridge)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run a small hyperparameter search (slower, often improves R²)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split size",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed",
    )
    return parser


def _validate_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x)
    y = np.asarray(y)

    if x.ndim != 2:
        raise ValueError(f"x must be 2D array, got shape={x.shape}")

    # Accept (n,) or (n,1)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1:
        raise ValueError(f"y must be 1D array, got shape={y.shape}")

    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"x and y must have same number of rows: {x.shape[0]} != {y.shape[0]}"
        )

    if x.shape[0] < 2:
        raise ValueError("Need at least 2 samples to train")

    return x.astype(float), y.astype(float)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        x = load_npy(args.x_path)
        y = load_npy(args.y_path)
        x, y = _validate_xy(x, y)
    except Exception as exc:
        print(f"Failed to load/validate data: {exc}")
        return 2

    # Defensive cleaning: some pipelines may encode "missing salary" as 0.
    # Such rows degrade regression quality and make R² misleading.
    target_mask = np.isfinite(y) & (y > 0)
    if not bool(target_mask.all()):
        removed = int((~target_mask).sum())
        print(f"Dropping {removed} rows with non-positive/NaN target.")
        x = x[target_mask]
        y = y[target_mask]

    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model_type: ModelType = args.model  # type: ignore[assignment]

    if args.tune and model_type == "hgb":
        # Modest randomized search to improve R² without being too heavy.
        # We tune only the core HGBR knobs.
        base = build_model(model_type="hgb", random_state=args.random_state)
        param_distributions = {
            "regressor__model__learning_rate": loguniform(0.02, 0.2),
            "regressor__model__max_leaf_nodes": [31, 63, 127],
            "regressor__model__min_samples_leaf": [10, 20, 50, 100],
            "regressor__model__l2_regularization": loguniform(1e-6, 1e-1),
            "regressor__model__max_iter": [300, 600, 900],
        }
        search = RandomizedSearchCV(
            estimator=base,
            param_distributions=param_distributions,
            n_iter=20,
            scoring="r2",
            cv=3,
            random_state=args.random_state,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(x_train, y_train)
        model = search.best_estimator_
        print("Hyperparameter search finished.")
        print(f"Best CV R^2: {float(search.best_score_):.5f}")
        print("Best params:")
        for k, v in sorted(search.best_params_.items()):
            print(f"  {k} = {v}")
    else:
        model = build_model(
            model_type=model_type,
            random_state=args.random_state,
            ridge_alpha=args.ridge_alpha,
            hgb_params=ModelParams(),
        )
        model.fit(x_train, y_train)

    preds = model.predict(x_val)

    mae = float(mean_absolute_error(y_val, preds))
    rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
    r2 = float(r2_score(y_val, preds))

    print("Validation metrics:")
    print(f"  MAE : {mae:.3f}")
    print(f"  RMSE: {rmse:.3f}")
    print(f"  R^2 : {r2:.5f}")

    # Refit on all data before saving
    model.fit(x, y)
    save_model(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
