"""NPY output helpers shared by the map builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def valid_array(path: Path, shape: tuple[int, ...], dtype: np.dtype[Any]) -> bool:
    """Whether `path` is a complete C-ordered NPY of this shape and dtype."""
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        return (
            array.shape == shape
            and array.dtype == dtype
            and array.flags.c_contiguous
            and array.offset + array.nbytes == path.stat().st_size
        )
    except (OSError, ValueError, EOFError):
        return False
