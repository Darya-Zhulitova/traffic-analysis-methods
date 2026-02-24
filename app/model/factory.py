"""Model factory.

This project focuses on regression quality measured by **R²**.

Baseline linear models (e.g. Ridge) often underperform on salary prediction
because the target distribution is heavy-tailed and the relationship between
features and salary is not strictly linear.

Default strategy:
1) Apply a log-transform to the target (reduces skew / heteroscedasticity).
2) Train a non-linear model that can capture interactions.

The whole pipeline (including imputing) is serialized via joblib, so inference
uses exactly the same preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ModelType = Literal["hgb", "ridge"]


@dataclass(frozen=True)
class ModelParams:
    """Hyperparameters for the default model.

    Chosen to be a strong, safe default without expensive tuning.
    """

    learning_rate: float = 0.05
    max_iter: int = 800
    max_leaf_nodes: int = 63
    min_samples_leaf: int = 20
    l2_regularization: float = 0.0
    validation_fraction: float = 0.1
    n_iter_no_change: int = 20


def _log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(x)


def _expm1(x: np.ndarray) -> np.ndarray:
    # Prevent small negative values due to numerical issues.
    return np.maximum(np.expm1(x), 0.0)


def build_model(
    *,
    model_type: ModelType = "hgb",
    random_state: int = 42,
    ridge_alpha: float = 5.0,
    hgb_params: ModelParams | None = None,
) -> Any:
    """Create a regression model.

    Args:
        model_type: Which estimator to use.
            - "hgb": HistGradientBoostingRegressor (default, usually better R²)
            - "ridge": Ridge regression baseline
        random_state: Random seed.
        ridge_alpha: Regularization strength for Ridge.
        hgb_params: Hyperparameters for HGBR.

    Returns:
        A scikit-learn estimator ready for .fit/.predict.
    """

    if model_type == "ridge":
        regressor = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=ridge_alpha, random_state=random_state)),
            ]
        )
    elif model_type == "hgb":
        p = hgb_params or ModelParams()
        regressor = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        learning_rate=p.learning_rate,
                        max_iter=p.max_iter,
                        max_leaf_nodes=p.max_leaf_nodes,
                        min_samples_leaf=p.min_samples_leaf,
                        l2_regularization=p.l2_regularization,
                        early_stopping=True,
                        validation_fraction=p.validation_fraction,
                        n_iter_no_change=p.n_iter_no_change,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"Unknown model_type={model_type!r}")

    # Target transform helps a lot on salary prediction tasks.
    return TransformedTargetRegressor(
        regressor=regressor,
        func=_log1p,
        inverse_func=_expm1,
        check_inverse=False,
    )
