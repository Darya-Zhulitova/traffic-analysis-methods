"""Model inference."""

from __future__ import annotations

import numpy as np

from app.config import MODEL_PATH
from app.model.registry import load_model


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.reshape(1, -1)
    return x


def predict(x: np.ndarray) -> list[float]:
    """Predict salaries in RUB.

    Args:
        x: feature matrix, shape (n_samples, n_features) or (n_features,)

    Returns:
        List of predicted salaries as floats.
    """
    x2 = _ensure_2d(np.asarray(x))
    model = load_model(MODEL_PATH)
    preds = model.predict(x2)
    return np.asarray(preds, dtype=float).tolist()
