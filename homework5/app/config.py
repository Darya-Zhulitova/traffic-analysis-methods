"""Project configuration.

Paths are resolved relative to the repository root (the directory containing `app/`).
"""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RESOURCES_DIR = BASE_DIR / "resources"
MODEL_PATH = RESOURCES_DIR / "model.joblib"
