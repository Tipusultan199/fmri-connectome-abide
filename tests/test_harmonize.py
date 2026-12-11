from __future__ import annotations

import numpy as np
import pytest

from abide_connectome.harmonize import ComBat, ConfoundRegressor

SHIFT = {"A": 0.0, "B": 2.0, "C": -1.5}
SCALE = {"A": 1.0, "B": 2.5, "C": 0.6}


def _multisite(seed=0, n_per_site=60, n_features=8):
    rng = np.random.default_rng(seed)
    sites = np.repeat(list(SHIFT), n_per_site)
    age = rng.uniform(8, 30, sites.size)
    noise = rng.normal(size=(sites.size, n_features))
    shift = np.array([SHIFT[s] for s in sites])[:, None]
    scale = np.array([SCALE[s] for s in sites])[:, None]
    X = 0.1 * age[:, None] + shift + scale * noise
    return X, sites, age


def _site_means(X, sites):
    return np.array([X[sites == s].mean(axis=0) for s in np.unique(sites)])


def _site_sds(X, sites):
    return np.array([X[sites == s].std(axis=0, ddof=1) for s in np.unique(sites)])


def test_combat_without_shrinkage_equalises_site_moments():
    X, sites, _ = _multisite()
    out = ComBat(empirical_bayes=False).fit(X, sites).transform(X, sites)
    means, sds = _site_means(out, sites), _site_sds(out, sites)
    np.testing.assert_allclose(means, np.broadcast_to(X.mean(axis=0), means.shape), atol=1e-10)
    np.testing.assert_allclose(sds, np.broadcast_to(sds[0], sds.shape), rtol=1e-10)


def test_combat_removes_site_effects_and_keeps_covariates():
    X, sites, age = _multisite()
    train = np.arange(X.shape[0]) % 4 != 0
    model = ComBat().fit(X[train], sites[train], age[train])
    out = model.transform(X[~train], sites[~train], age[~train])
    before = np.ptp(_site_means(X[~train], sites[~train]), axis=0).mean()
    after = np.ptp(_site_means(out, sites[~train]), axis=0).mean()
    assert after < 0.25 * before
    sd_ratio = _site_sds(out, sites[~train]).mean(axis=1)
    assert sd_ratio.max() / sd_ratio.min() < 1.6  # was 2.5 / 0.6 before harmonisation
    slope = np.polyfit(age[~train], out[:, 0], 1)[0]
    assert slope == pytest.approx(0.1, abs=0.05)  # the age effect is preserved


def test_combat_rejects_unseen_and_tiny_sites():
    X, sites, _ = _multisite()
    model = ComBat().fit(X, sites)
    with pytest.raises(ValueError, match="not seen"):
        model.transform(X[:3], np.array(["D", "D", "D"]))
    tiny = sites.copy()
    tiny[0] = "Z"
    with pytest.raises(ValueError, match="at least 2"):
        ComBat().fit(X, tiny)


def test_confound_regressor_uses_training_estimates():
    rng = np.random.default_rng(1)
    n = 200
    confounds = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n).astype(float)])
    X = confounds @ np.array([[2.0, -1.0, 0.0], [0.5, 0.0, 1.0]]) + rng.normal(size=(n, 3))
    train, test = np.arange(150), np.arange(150, n)
    model = ConfoundRegressor().fit(X[train], confounds[train])
    cleaned = model.transform(X[train], confounds[train])
    for j in range(3):
        for k in range(2):
            assert abs(np.corrcoef(cleaned[:, j], confounds[train, k])[0, 1]) < 1e-8
    held_out = model.transform(X[test], confounds[test])
    assert abs(np.corrcoef(held_out[:, 0], confounds[test, 0])[0, 1]) < 0.3


def test_confound_regressor_imputes_missing_confounds():
    rng = np.random.default_rng(2)
    confounds = rng.normal(size=(50, 2))
    confounds[3, 1] = np.nan
    X = rng.normal(size=(50, 4))
    out = ConfoundRegressor().fit(X, confounds).transform(X, confounds)
    assert np.isfinite(out).all()
