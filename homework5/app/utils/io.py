"""I/O helpers for numpy arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_npy(path: str | Path) -> np.ndarray:
    """Load a numpy array from a .npy file.

    Raises:
        FileNotFoundError: if the file doesn't exist.
        ValueError: if the file cannot be loaded.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return np.load(p, allow_pickle=False)


def save_npy(array: np.ndarray, path: str | Path) -> None:
    """Save a numpy array to a .npy file, creating parent folders if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, array)
