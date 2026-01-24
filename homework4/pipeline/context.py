from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class PipelineContext:
    """Mutable context that flows through the handler chain."""

    input_path: Path
    df: Optional[pd.DataFrame] = None
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None

    x_path: Path = field(init=False)
    y_path: Path = field(init=False)

    def __post_init__(self) -> None:
        """Compute output paths next to the input CSV."""
        out_dir = self.input_path.parent
        self.x_path = out_dir / "x_data.npy"
        self.y_path = out_dir / "y_data.npy"
