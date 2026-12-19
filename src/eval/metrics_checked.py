from __future__ import annotations

import numpy as np

from src.eval.metrics import ece


def ece_checked(y_true, y_prob, n_bins: int = 10) -> float:
    if len(np.asarray(y_prob)) == 0:
        return float("nan")
    return ece(y_true, y_prob, n_bins)
