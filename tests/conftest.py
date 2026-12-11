"""Shared fixtures. Every test uses synthetic data; nothing is downloaded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from abide_connectome.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def configs_dir() -> Path:
    return CONFIGS


@pytest.fixture
def fast_config(tmp_path):
    """The smoke configuration, shrunk so the end-to-end test takes well under a minute."""
    cfg = load_config(CONFIGS / "smoke.yaml")
    cfg.output_dir = str(tmp_path / "results")
    cfg.n_jobs = 1
    cfg.data.atlases = ["toy20"]
    cfg.models.kinds = ["correlation", "tangent"]
    cfg.models.classifiers = ["logistic_l2", "ridge"]
    cfg.cv.n_repeats = 1
    cfg.cv.n_bootstrap = 200
    cfg.permutation.n_permutations = 19
    return cfg


@pytest.fixture
def phenotypes():
    """100 subjects from five acquisition sites (UM_1 and UM_2 form one institution)."""
    rng = np.random.default_rng(0)
    sites = np.repeat(["UM_1", "UM_2", "NYU", "PITT", "USM"], 20)
    return pd.DataFrame({
        "subject_id": np.arange(100),
        "file_id": [f"S{i:03d}" for i in range(100)],
        "site": sites,
        "institution": [s.split("_")[0] for s in sites],
        "dx": np.tile([1, 0], 50),
        "age": rng.uniform(8, 30, 100),
        "sex": (rng.random(100) < 0.2).astype(float),
        "fiq": rng.normal(108, 14, 100),
        "mean_fd": rng.lognormal(np.log(0.12), 0.4, 100),
    })
