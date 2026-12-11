"""Confound removal and ComBat site harmonisation, fitted on training subjects only."""

from __future__ import annotations

import warnings

import numpy as np


def _prepare_covariates(values: np.ndarray | None, n: int) -> np.ndarray:
    if values is None:
        return np.zeros((n, 0))
    values = np.asarray(values, dtype=float)
    return values.reshape(n, -1)


class _CovariateScaler:
    """Median imputation + standardisation learned on the training subjects."""

    def fit(self, values: np.ndarray) -> _CovariateScaler:
        if values.shape[1]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column -> 0
                median = np.nanmedian(values, axis=0)
            self.median_ = np.nan_to_num(median, nan=0.0)
        else:
            self.median_ = np.zeros(0)
        filled = np.where(np.isnan(values), self.median_, values)
        self.mean_ = filled.mean(axis=0)
        scale = filled.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(values), self.median_, values)
        return (filled - self.mean_) / self.scale_


class ConfoundRegressor:
    """Remove the linear effect of confounds (e.g. age, sex, head motion) from features.

    The regression is estimated on the training fold and applied unchanged to the test fold
    ("cross-validated confound regression", Snoek et al., 2019).
    """

    def fit(self, X: np.ndarray, confounds: np.ndarray) -> ConfoundRegressor:
        X = np.asarray(X, dtype=float)
        conf = _prepare_covariates(confounds, len(X))
        self.scaler_ = _CovariateScaler().fit(conf)
        design = np.column_stack([np.ones(len(X)), self.scaler_.transform(conf)])
        coef, *_ = np.linalg.lstsq(design, X, rcond=None)
        self.coef_ = coef[1:]
        return self

    def transform(self, X: np.ndarray, confounds: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        conf = self.scaler_.transform(_prepare_covariates(confounds, len(X)))
        return X - conf @ self.coef_


class ComBat:
    """Empirical-Bayes ComBat harmonisation (Johnson et al., 2007; Fortin et al., 2018).

    Site (batch) effects on the mean and variance of every feature are estimated on the training
    fold and removed from any subject whose site was seen during :meth:`fit`. Covariates such as
    age and sex are preserved. Diagnosis is deliberately *not* used, so test subjects can be
    harmonised without knowing their labels.
    """

    def __init__(self, empirical_bayes: bool = True, max_iter: int = 1000, tol: float = 1e-4):
        self.empirical_bayes = empirical_bayes
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X: np.ndarray, batch: np.ndarray,
            covariates: np.ndarray | None = None) -> ComBat:
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        self.batches_, batch_idx = np.unique(np.asarray(batch).astype(str), return_inverse=True)
        counts = np.bincount(batch_idx)
        if (counts < 2).any():
            small = self.batches_[counts < 2].tolist()
            raise ValueError(f"ComBat needs at least 2 subjects per site; too few in {small}")
        n_batch = len(self.batches_)
        cov = _prepare_covariates(covariates, n)
        self.cov_scaler_ = _CovariateScaler().fit(cov)
        cov = self.cov_scaler_.transform(cov)

        design = np.hstack([np.eye(n_batch)[batch_idx], cov])
        coef, *_ = np.linalg.lstsq(design, X, rcond=None)
        self.grand_mean_ = (counts / n) @ coef[:n_batch]
        self.beta_cov_ = coef[n_batch:]
        residuals = X - design @ coef
        self.var_pooled_ = np.maximum((residuals**2).mean(axis=0), 1e-12)

        z = (X - self._stand_mean(cov)) / np.sqrt(self.var_pooled_)
        gamma_hat = np.vstack([z[batch_idx == b].mean(axis=0) for b in range(n_batch)])
        delta_hat = np.vstack([z[batch_idx == b].var(axis=0, ddof=1) for b in range(n_batch)])
        delta_hat = np.maximum(delta_hat, 1e-12)
        if self.empirical_bayes:
            self.gamma_star_, self.delta_star_ = self._shrink(z, batch_idx, gamma_hat, delta_hat)
        else:
            self.gamma_star_, self.delta_star_ = gamma_hat, delta_hat
        return self

    def transform(self, X: np.ndarray, batch: np.ndarray,
                  covariates: np.ndarray | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        batch = np.asarray(batch).astype(str)
        lookup = {b: k for k, b in enumerate(self.batches_)}
        unseen = sorted(set(batch.tolist()) - set(lookup))
        if unseen:
            raise ValueError(f"Sites not seen when ComBat was fitted: {unseen}")
        batch_idx = np.array([lookup[b] for b in batch], dtype=int)
        cov = self.cov_scaler_.transform(_prepare_covariates(covariates, len(X)))
        stand_mean = self._stand_mean(cov)
        sd = np.sqrt(self.var_pooled_)
        z = (X - stand_mean) / sd
        z = (z - self.gamma_star_[batch_idx]) / np.sqrt(self.delta_star_[batch_idx])
        return z * sd + stand_mean

    def _stand_mean(self, cov: np.ndarray) -> np.ndarray:
        return self.grand_mean_[None, :] + cov @ self.beta_cov_

    def _shrink(self, z: np.ndarray, batch_idx: np.ndarray, gamma_hat: np.ndarray,
                delta_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Parametric empirical-Bayes estimates (``it.sol`` in the reference R code)."""
        gamma_bar = gamma_hat.mean(axis=1)
        tau2 = np.maximum(gamma_hat.var(axis=1, ddof=1), 1e-12)
        mean_d = delta_hat.mean(axis=1)
        var_d = np.maximum(delta_hat.var(axis=1, ddof=1), 1e-12)
        a_prior = (2 * var_d + mean_d**2) / var_d
        b_prior = (mean_d * var_d + mean_d**3) / var_d
        gamma_star = np.empty_like(gamma_hat)
        delta_star = np.empty_like(delta_hat)
        for b in range(gamma_hat.shape[0]):
            zb = z[batch_idx == b]
            n_b = zb.shape[0]
            g_old, d_old = gamma_hat[b].copy(), delta_hat[b].copy()
            for _ in range(self.max_iter):
                g_new = (tau2[b] * n_b * gamma_hat[b] + d_old * gamma_bar[b]) / (
                    tau2[b] * n_b + d_old
                )
                sum2 = ((zb - g_new) ** 2).sum(axis=0)
                d_new = (0.5 * sum2 + b_prior[b]) / (n_b / 2.0 + a_prior[b] - 1.0)
                change = max(
                    np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
                    np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8)),
                )
                g_old, d_old = g_new, d_new
                if change < self.tol:
                    break
            gamma_star[b], delta_star[b] = g_old, d_old
        return gamma_star, delta_star
