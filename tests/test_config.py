from __future__ import annotations

import pytest

from abide_connectome.config import load_config


@pytest.mark.parametrize("name", ["default", "quick", "smoke"])
def test_shipped_configs_load(configs_dir, name):
    cfg = load_config(configs_dir / f"{name}.yaml")
    assert cfg.name == name
    assert all(isinstance(v, float) for v in cfg.models.logistic_C + cfg.models.ridge_alpha)
    assert cfg.run_dir.as_posix() == f"results/{name}"


def _write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="n_split"):
        load_config(_write(tmp_path, "cv:\n  n_split: 5\n"))


def test_scientific_notation_is_coerced(tmp_path):
    # PyYAML (YAML 1.1) reads 1e-5 as the string "1e-5"
    cfg = load_config(_write(tmp_path, "models:\n  logistic_C: [1e-5, 0.1]\n"))
    assert cfg.models.logistic_C == [1e-5, 0.1]


@pytest.mark.parametrize("text", [
    "models:\n  classifiers: [xgboost]\n",
    "data:\n  atlases: [cc999]\n",
    "data:\n  atlases: [aal, aal]\n",
    "cv:\n  schemes: [kfold]\n",
    "cv:\n  n_splits: 1\n",
    "data:\n  source: synthetic\n  atlases: [toy99]\n",
    "robustness:\n  variants: [harmony]\n",
])
def test_invalid_values_are_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(_write(tmp_path, text))


def test_empty_file_gives_defaults(tmp_path):
    cfg = load_config(_write(tmp_path, ""))
    assert cfg.data.atlases == ["cc200", "aal", "ho"]
    assert cfg.cv.n_splits == 10
