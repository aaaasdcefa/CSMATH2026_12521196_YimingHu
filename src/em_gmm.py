from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class EMGMMResult:
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    log_likelihoods: list[float]
    responsibilities: np.ndarray
    converged: bool
    n_iter: int


class EMGMM:
    """Full-covariance Gaussian mixture model fitted by exact EM."""

    def __init__(
        self,
        n_components: int,
        max_iter: int = 200,
        tol: float = 1e-5,
        reg_covar: float = 1e-6,
        init: str = "random",
        random_state: int | None = None,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components must be positive")
        if init not in {"random", "kmeans"}:
            raise ValueError("init must be 'random' or 'kmeans'")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.init = init
        self.random_state = random_state
        self.result_: EMGMMResult | None = None

    def fit(self, X: np.ndarray) -> "EMGMM":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        rng = np.random.default_rng(self.random_state)
        weights, means, covariances = self._initialize(X, rng)
        log_likelihoods: list[float] = []
        responsibilities = np.zeros((X.shape[0], self.n_components))
        converged = False

        for iteration in range(1, self.max_iter + 1):
            responsibilities, log_likelihood = self._e_step(
                X, weights, means, covariances
            )
            weights, means, covariances = self._m_step(X, responsibilities)
            log_likelihoods.append(float(log_likelihood))

            if len(log_likelihoods) > 1:
                gain = log_likelihoods[-1] - log_likelihoods[-2]
                if abs(gain) <= self.tol * (1.0 + abs(log_likelihoods[-2])):
                    converged = True
                    break

        responsibilities, final_ll = self._e_step(X, weights, means, covariances)
        if not log_likelihoods or abs(final_ll - log_likelihoods[-1]) > 1e-10:
            log_likelihoods.append(float(final_ll))

        self.result_ = EMGMMResult(
            weights=weights,
            means=means,
            covariances=covariances,
            log_likelihoods=log_likelihoods,
            responsibilities=responsibilities,
            converged=converged,
            n_iter=len(log_likelihoods),
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self.result_ is not None
        responsibilities, _ = self._e_step(
            np.asarray(X, dtype=float),
            self.result_.weights,
            self.result_.means,
            self.result_.covariances,
        )
        return responsibilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        assert self.result_ is not None
        log_prob = self._estimate_weighted_log_prob(
            np.asarray(X, dtype=float),
            self.result_.weights,
            self.result_.means,
            self.result_.covariances,
        )
        return logsumexp(log_prob, axis=1)

    def _initialize(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_samples, n_features = X.shape
        weights = np.full(self.n_components, 1.0 / self.n_components)
        base_cov = np.cov(X, rowvar=False)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]])
        base_cov = base_cov + self.reg_covar * np.eye(n_features)
        covariances = np.repeat(base_cov[None, :, :], self.n_components, axis=0)

        if self.init == "kmeans":
            means = self._kmeans_plus_plus_means(X, rng)
        else:
            indices = rng.choice(n_samples, size=self.n_components, replace=False)
            means = X[indices].copy()
            means += rng.normal(scale=0.05 * np.std(X, axis=0), size=means.shape)

        return weights, means, covariances

    def _kmeans_plus_plus_means(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        n_samples = X.shape[0]
        centers = [X[rng.integers(n_samples)]]
        for _ in range(1, self.n_components):
            dist_sq = np.min(
                np.sum((X[:, None, :] - np.asarray(centers)[None, :, :]) ** 2, axis=2),
                axis=1,
            )
            total = float(np.sum(dist_sq))
            if total <= 0:
                centers.append(X[rng.integers(n_samples)])
            else:
                probs = dist_sq / total
                centers.append(X[rng.choice(n_samples, p=probs)])
        return np.asarray(centers, dtype=float)

    def _e_step(
        self,
        X: np.ndarray,
        weights: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        weighted_log_prob = self._estimate_weighted_log_prob(
            X, weights, means, covariances
        )
        log_norm = logsumexp(weighted_log_prob, axis=1)
        responsibilities = np.exp(weighted_log_prob - log_norm[:, None])
        return responsibilities, float(np.sum(log_norm))

    def _m_step(
        self, X: np.ndarray, responsibilities: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_samples, n_features = X.shape
        nk = responsibilities.sum(axis=0) + 10 * np.finfo(float).eps
        weights = nk / n_samples
        means = (responsibilities.T @ X) / nk[:, None]
        covariances = np.empty((self.n_components, n_features, n_features))
        for k in range(self.n_components):
            diff = X - means[k]
            cov = (responsibilities[:, k][:, None] * diff).T @ diff / nk[k]
            cov.flat[:: n_features + 1] += self.reg_covar
            covariances[k] = cov
        return weights, means, covariances

    def _estimate_weighted_log_prob(
        self,
        X: np.ndarray,
        weights: np.ndarray,
        means: np.ndarray,
        covariances: np.ndarray,
    ) -> np.ndarray:
        log_gauss = np.column_stack(
            [
                self._log_multivariate_normal(X, means[k], covariances[k])
                for k in range(self.n_components)
            ]
        )
        return log_gauss + np.log(weights + np.finfo(float).tiny)

    def _log_multivariate_normal(
        self, X: np.ndarray, mean: np.ndarray, covariance: np.ndarray
    ) -> np.ndarray:
        n_features = X.shape[1]
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            covariance = covariance + self.reg_covar * np.eye(n_features)
            sign, logdet = np.linalg.slogdet(covariance)
        diff = X - mean
        solved = np.linalg.solve(covariance, diff.T).T
        mahal = np.sum(diff * solved, axis=1)
        return -0.5 * (n_features * np.log(2.0 * np.pi) + logdet + mahal)

    def _check_fitted(self) -> None:
        if self.result_ is None:
            raise RuntimeError("EMGMM instance is not fitted")
