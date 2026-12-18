from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def pca_reduction(features: np.ndarray, n_components: int = 64) -> np.ndarray:
    return PCA(n_components=n_components, svd_solver="full").fit_transform(features).astype(
        np.float32)


def bhattacharyya_distance(mu1, mu2, sigma1, sigma2):
    avg_sigma = (sigma1 + sigma2) / 2
    first_part = np.sum((mu1 - mu2) ** 2 / avg_sigma) / 8
    second_part = np.sum(np.log(avg_sigma))
    second_part -= 0.5 * np.sum(np.log(sigma1))
    second_part -= 0.5 * np.sum(np.log(sigma2))
    return first_part + 0.5 * second_part


def gbc_score(features: np.ndarray, labels: np.ndarray, gaussian_type: str = "spherical") -> float:
    if gaussian_type not in ("diagonal", "spherical"):
        raise ValueError(gaussian_type)
    stats = {}
    for c in np.unique(labels):
        f = features[labels == c]
        stats[int(c)] = (f.mean(axis=0), np.maximum(f.var(axis=0), np.float32(1e-4)))
    total = np.float32(0)
    for c1 in stats:
        for c2 in stats:
            if c1 != c2:
                (m1, s1), (m2, s2) = stats[c1], stats[c2]
                if gaussian_type == "spherical":
                    s1, s2 = s1.mean(), s2.mean()
                total += np.exp(-bhattacharyya_distance(m1, m2, s1, s2))
    return float(-total)


def gbc(features: np.ndarray, labels: np.ndarray, n_components: int = 64) -> float:
    return gbc_score(pca_reduction(features, n_components), labels, "spherical")
