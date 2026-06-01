from __future__ import annotations

import numpy as np


def sample_gmm(
    weights: list[float],
    means: list[list[float]],
    covariances: list[list[list[float]]],
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = weights_arr / weights_arr.sum()
    means_arr = np.asarray(means, dtype=float)
    covs_arr = np.asarray(covariances, dtype=float)
    labels = rng.choice(len(weights_arr), size=n_samples, p=weights_arr)
    X = np.empty((n_samples, means_arr.shape[1]), dtype=float)
    for k in range(len(weights_arr)):
        idx = labels == k
        if np.any(idx):
            X[idx] = rng.multivariate_normal(means_arr[k], covs_arr[k], idx.sum())
    return X, labels


def well_separated(seed: int = 0, n_samples: int = 450) -> tuple[np.ndarray, np.ndarray]:
    return sample_gmm(
        weights=[0.34, 0.33, 0.33],
        means=[[-4.0, -1.5], [0.5, 3.2], [4.0, -1.0]],
        covariances=[
            [[0.45, 0.08], [0.08, 0.35]],
            [[0.35, -0.04], [-0.04, 0.45]],
            [[0.50, 0.10], [0.10, 0.40]],
        ],
        n_samples=n_samples,
        seed=seed,
    )


def initialization_sensitive(
    seed: int = 1, n_samples: int = 500
) -> tuple[np.ndarray, np.ndarray]:
    return sample_gmm(
        weights=[0.40, 0.35, 0.25],
        means=[[-2.0, 0.0], [0.4, 0.2], [2.5, 0.0]],
        covariances=[
            [[0.95, 0.35], [0.35, 0.60]],
            [[0.80, -0.25], [-0.25, 0.60]],
            [[0.90, 0.20], [0.20, 0.55]],
        ],
        n_samples=n_samples,
        seed=seed,
    )


def anisotropic_overlap(seed: int = 2, n_samples: int = 600) -> tuple[np.ndarray, np.ndarray]:
    return sample_gmm(
        weights=[0.33, 0.34, 0.33],
        means=[[-2.2, -0.8], [0.4, 0.5], [2.6, -0.4]],
        covariances=[
            [[1.80, 1.10], [1.10, 0.95]],
            [[1.10, -0.75], [-0.75, 1.20]],
            [[1.60, 0.85], [0.85, 0.75]],
        ],
        n_samples=n_samples,
        seed=seed,
    )


def misspecified(seed: int = 3, n_samples: int = 520) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X, labels = sample_gmm(
        weights=[0.45, 0.35, 0.20],
        means=[[-3.2, 0.0], [0.2, 0.2], [3.2, 0.0]],
        covariances=[
            [[0.45, 0.0], [0.0, 0.45]],
            [[0.55, 0.25], [0.25, 0.55]],
            [[0.45, 0.0], [0.0, 0.45]],
        ],
        n_samples=n_samples,
        seed=seed,
    )
    n_outliers = max(1, n_samples // 20)
    outliers = rng.uniform(low=[-5.5, -4.0], high=[5.5, 4.0], size=(n_outliers, 2))
    X[:n_outliers] = outliers
    labels[:n_outliers] = -1
    return X, labels


def overspecified(seed: int = 4, n_samples: int = 480) -> tuple[np.ndarray, np.ndarray]:
    return sample_gmm(
        weights=[0.50, 0.50],
        means=[[-2.0, 0.0], [2.0, 0.0]],
        covariances=[
            [[0.85, 0.35], [0.35, 0.75]],
            [[0.85, -0.35], [-0.35, 0.75]],
        ],
        n_samples=n_samples,
        seed=seed,
    )
