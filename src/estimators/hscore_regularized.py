from __future__ import annotations

import numpy as np

from src.estimators.hscore import hscore

NAME = "hscore_regularized"


def hscore_regularized(features: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    score, info = hscore(features, labels, shrink=True)
    return (1.0 - info["shrinkage"]) * score, info
