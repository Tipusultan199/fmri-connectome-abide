from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from abide_connectome.config import CVConfig
from abide_connectome.evaluation import (
    classification_metrics,
    corrected_t_interval,
    make_splits,
    modal_params,
    permute_labels,
    select_best,
    summarize,
)


def test_stratified_splits_partition_subjects(phenotypes):
    splits = make_splits(phenotypes, CVConfig(schemes=["stratified"], n_splits=5, n_repeats=2),
                         seed=0)
    assert len(splits) == 10
    for repeat in (0, 1):
        tests = np.concatenate([s.test for s in splits if s.repeat == repeat])
        assert sorted(tests.tolist()) == list(range(len(phenotypes)))
    for split in splits:
        assert not set(split.train) & set(split.test)
        # strata are site x diagnosis, so every test fold contains every site
        assert set(phenotypes["site"].iloc[split.test]) == set(phenotypes["site"])


def test_loso_holds_out_whole_institutions(phenotypes):
    splits = make_splits(phenotypes, CVConfig(schemes=["loso"]), seed=0)
    institution = phenotypes["institution"].to_numpy()
    assert {s.test_group for s in splits} == {"UM", "NYU", "PITT", "USM"}
    for split in splits:
        assert set(institution[split.test]) == {split.test_group}
        assert split.test_group not in set(institution[split.train])
    um = next(s for s in splits if s.test_group == "UM")
    assert set(phenotypes["site"].iloc[um.test]) == {"UM_1", "UM_2"}


def test_classification_metrics():
    m = classification_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]),
                               np.array([0.9, 0.4, 0.3, 0.1]))
    assert m["sensitivity"] == 0.5 and m["specificity"] == 1.0
    assert m["balanced_accuracy"] == 0.75 and m["accuracy"] == 0.75
    assert m["roc_auc"] == 1.0 and m["n_test"] == 4


def test_metrics_with_a_single_class():
    m = classification_metrics(np.array([1, 1, 1]), np.array([1, 0, 1]),
                               np.array([0.6, 0.2, 0.7]))
    assert m["balanced_accuracy"] == pytest.approx(2 / 3)  # mean of the defined recalls
    assert np.isnan(m["specificity"]) and np.isnan(m["roc_auc"])


def test_corrected_interval_is_wider_than_naive():
    scores = np.array([0.6, 0.65, 0.7, 0.62, 0.68, 0.66, 0.64, 0.61, 0.69, 0.67])
    naive = corrected_t_interval(scores, 0.0)
    corrected = corrected_t_interval(scores, 1 / 9)
    assert corrected[0] < naive[0] < scores.mean() < naive[1] < corrected[1]
    assert np.isnan(corrected_t_interval(np.array([0.5]), 0.1)[0])


def _loso_frames(flip_last_site: bool):
    y = np.tile([1, 1, 0, 0], 3)
    pred = y.copy()
    score = np.tile([0.9, 0.8, 0.2, 0.1], 3)
    if flip_last_site:
        pred[8:] = 1 - pred[8:]
        score[8:] = 1 - score[8:]
    keys = {"atlas": "aal", "kind": "tangent", "classifier": "ridge", "scheme": "loso"}
    preds = pd.DataFrame({**keys, "institution": np.repeat(["S1", "S2", "S3"], 4),
                          "y_true": y, "y_pred": pred, "y_score": score})
    folds = pd.DataFrame({**keys, "split": [0, 1, 2]})
    return folds, preds


def test_loso_summary_pools_subjects_and_bootstraps_sites():
    folds, preds = _loso_frames(flip_last_site=False)
    row = summarize(folds, preds, n_boot=200, seed=0).iloc[0]
    assert row["balanced_accuracy_mean"] == 1.0
    assert row["balanced_accuracy_ci_low"] == row["balanced_accuracy_ci_high"] == 1.0
    assert row["n_folds"] == 3 and row["n_subjects"] == 12

    folds, preds = _loso_frames(flip_last_site=True)
    row = summarize(folds, preds, n_boot=500, seed=0).iloc[0]
    assert row["balanced_accuracy_mean"] == pytest.approx(2 / 3)
    assert row["roc_auc_mean"] == pytest.approx(2 / 3)  # size-weighted per-site AUCs (1, 1, 0)
    assert row["balanced_accuracy_ci_low"] < 2 / 3 < row["balanced_accuracy_ci_high"]


def test_stratified_summary_from_folds():
    folds = pd.DataFrame({
        "atlas": "aal", "kind": "tangent", "classifier": "ridge", "scheme": "stratified",
        "repeat": [0, 0, 1, 1], "n_train": 90, "n_test": 10,
        "balanced_accuracy": [0.6, 0.7, 0.65, 0.75], "accuracy": 0.7, "roc_auc": 0.7,
        "sensitivity": 0.7, "specificity": 0.7,
    })
    row = summarize(folds, pd.DataFrame(columns=list(folds.columns[:4])), 100, 0).iloc[0]
    assert row["balanced_accuracy_mean"] == pytest.approx(0.675)
    assert row["n_folds"] == 4 and row["n_subjects"] == 20


def test_permute_labels_within_site():
    rng = np.random.default_rng(0)
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 1])
    groups = np.array(list("aaaaabbbbb"))
    for _ in range(20):
        out = permute_labels(y, groups, rng)
        for g in "ab":
            assert out[groups == g].sum() == y[groups == g].sum()
    assert sorted(permute_labels(y, None, rng)) == sorted(y)


def test_select_best_and_modal_params():
    summary = pd.DataFrame({
        "atlas": ["aal", "aal", "ho"], "kind": "tangent",
        "classifier": ["logistic_l2", "ridge", "logistic_l2"], "scheme": "stratified",
        "balanced_accuracy_mean": [0.60, 0.70, 0.70], "roc_auc_mean": [0.60, 0.65, 0.75],
    })
    best = select_best(summary)
    assert (best["atlas"], best["classifier"]) == ("ho", "logistic_l2")  # tie broken by AUC
    folds = pd.DataFrame({"atlas": "ho", "kind": "tangent", "classifier": "logistic_l2",
                          "params": ['{"C": 0.1}', '{"C": 0.1}', '{"C": 1.0}']})
    assert modal_params(folds, best) == {"C": 0.1}
