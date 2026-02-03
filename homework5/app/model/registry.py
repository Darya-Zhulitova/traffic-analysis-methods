"""Model persistence helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_model(model: Any, path: Path) -> None:
    """Serialize and save the model to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Load a previously saved model.

    Raises:
        FileNotFoundError: if the model file doesn't exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run: python -m app.model.train ..."
        )
    return joblib.load(path)
