"""Cross-validated evaluation: splits, benchmark, baselines, summaries, permutations, robustness.

Leakage rules followed everywhere in this module:

* every fitted step (connectome reference, scaler, harmoniser, confound model, classifier and its
  hyper-parameters) is fitted on the training fold only;
* hyper-parameters are chosen by an inner CV inside the training fold (nested CV);
* the same outer splits are reused for every pipeline and baseline, so comparisons are paired.
"""

from __future__ import annotations

import json
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from abide_connectome.config import CVConfig, ModelConfig, RunConfig
from abide_connectome.connectome import ConnectomeVectorizer
from abide_connectome.data import Dataset, PackedSeries
from abide_connectome.harmonize import ComBat, ConfoundRegressor
from abide_connectome.models import decision_scores, make_fixed, make_search, selected_params
from abide_connectome.utils import get_logger, timed

METRICS = ("balanced_accuracy", "accuracy", "roc_auc", "sensitivity", "specificity")
PIPELINE_KEYS = ["atlas", "kind", "classifier"]
SCHEME_LABELS = {"stratified": "Stratified k-fold CV", "loso": "Leave-one-site-out"}

BASELINES: dict[str, list[str]] = {
    "Chance (majority class)": [],
    "Head motion (mean FD)": ["mean_fd"],
    "Age + sex": ["age", "sex"],
    "Site": ["site"],
    "Age + sex + motion + site": ["age", "sex", "mean_fd", "site"],
}


@dataclass(frozen=True)
class Split:
    """One outer train/test split."""

    scheme: str
    index: int
    repeat: int
    fold: int
    test_group: str
    train: np.ndarray
    test: np.ndarray


# ----------------------------------------------------------------------------- splits


def make_splits(phenotypes: pd.DataFrame, cv: CVConfig, seed: int) -> list[Split]:
    """Repeated stratified K-fold (strata = site x diagnosis) and leave-one-site-out."""
    y = phenotypes["dx"].to_numpy(dtype=int)
    placeholder = np.zeros(len(y))
    splits: list[Split] = []
    if "stratified" in cv.schemes:
        strata = (phenotypes["site"].astype(str) + "|" + phenotypes["dx"].astype(str)).to_numpy()
        rskf = RepeatedStratifiedKFold(n_splits=cv.n_splits, n_repeats=cv.n_repeats,
                                       random_state=seed)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The least populated class")
            for k, (train, test) in enumerate(rskf.split(placeholder, strata)):
                splits.append(Split("stratified", k, k // cv.n_splits, k % cv.n_splits, "",
                                    train, test))
    if "loso" in cv.schemes:
        groups = phenotypes["institution"].astype(str).to_numpy()
        for k, (train, test) in enumerate(LeaveOneGroupOut().split(placeholder, y, groups)):
            splits.append(Split("loso", k, 0, k, str(groups[test][0]), train, test))
    return splits


def splits_to_records(splits: list[Split]) -> list[dict[str, Any]]:
    return [{"scheme": s.scheme, "index": s.index, "repeat": s.repeat, "fold": s.fold,
             "test_group": s.test_group, "test": s.test.tolist()} for s in splits]


# ----------------------------------------------------------------------------- metrics


def _counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def _rates(tp: Any, tn: Any, fp: Any, fn: Any) -> dict[str, Any]:
    """Accuracy-type metrics from confusion counts (scalars or arrays)."""
    tp, tn, fp, fn = (np.asarray(v, dtype=float) for v in (tp, tn, fp, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        both = np.stack([sensitivity, specificity])
        valid = np.isfinite(both)
        # mean of the recalls that are defined (a test set may lack one class)
        balanced = np.where(valid, both, 0.0).sum(axis=0) / valid.sum(axis=0)
    return {"balanced_accuracy": balanced, "accuracy": accuracy, "sensitivity": sensitivity,
            "specificity": specificity}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_score: np.ndarray) -> dict[str, float]:
    """Balanced accuracy, accuracy, ROC AUC, sensitivity (autism) and specificity (control)."""
    y_true = np.asarray(y_true, dtype=int)
    rates = _rates(*_counts(y_true, y_pred))
    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else np.nan
    out = {name: float(value) for name, value in rates.items()}
    out["roc_auc"] = float(auc)
    out["n_test"] = int(len(y_true))
    return out


def corrected_t_interval(scores: np.ndarray, test_train_ratio: float,
                         level: float = 0.95) -> tuple[float, float]:
    """Corrected resampled t interval for repeated K-fold CV (Nadeau & Bengio, 2003).

    Fold scores share training data, so their naive standard error is too small; the variance
    is inflated by ``n_test / n_train``.
    """
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    if s.size < 2:
        return np.nan, np.nan
    variance = s.var(ddof=1) * (1.0 / s.size + test_train_ratio)
    half = stats.t.ppf(0.5 + level / 2.0, df=s.size - 1) * np.sqrt(variance)
    return float(s.mean() - half), float(s.mean() + half)


def stratified_summary(folds: pd.DataFrame) -> dict[str, float]:
    """Mean fold metrics with corrected resampled-t 95% CIs (repeated K-fold)."""
    ratio = float((folds["n_test"] / folds["n_train"]).mean())
    out: dict[str, float] = {}
    for metric in METRICS:
        values = folds[metric].to_numpy(dtype=float)
        # every metric is a proportion, so the interval is clipped to [0, 1]
        low, high = np.clip(corrected_t_interval(values, ratio), 0.0, 1.0)
        out[f"{metric}_mean"] = float(np.nanmean(values))
        out[f"{metric}_ci_low"], out[f"{metric}_ci_high"] = float(low), float(high)
    out["n_folds"] = int(len(folds))
    out["n_subjects"] = int(round(folds["n_test"].sum() / max(1, folds["repeat"].nunique())))
    return out


def _site_rows(preds: pd.DataFrame) -> np.ndarray:
    rows = []
    for _, group in preds.groupby("institution", sort=True):
        y_true = group["y_true"].to_numpy(dtype=int)
        tp, tn, fp, fn = _counts(y_true, group["y_pred"].to_numpy(dtype=int))
        auc = (roc_auc_score(y_true, group["y_score"].to_numpy(dtype=float))
               if len(np.unique(y_true)) == 2 else np.nan)
        rows.append((tp, tn, fp, fn, len(y_true), auc))
    return np.asarray(rows, dtype=float)


def _loso_summary(preds: pd.DataFrame, n_boot: int, seed: int) -> dict[str, float]:
    """Pooled metrics over all held-out subjects; 95% CI by resampling sites (cluster bootstrap).

    AUC is the size-weighted mean of per-site AUCs, because decision scores of different fold
    models are not on a common scale.
    """
    sites = _site_rows(preds)
    counts, sizes, aucs = sites[:, :4], sites[:, 4], sites[:, 5]
    valid = np.isfinite(aucs)
    point = _rates(*counts.sum(axis=0))
    point["roc_auc"] = (float(np.average(aucs[valid], weights=sizes[valid]))
                        if valid.any() else np.nan)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sites), size=(n_boot, len(sites)))
    boot = _rates(*counts[draws].sum(axis=1).T)
    weights = np.where(valid, sizes, 0.0)[draws]
    with np.errstate(invalid="ignore", divide="ignore"):
        boot["roc_auc"] = (np.where(valid, aucs, 0.0)[draws] * weights).sum(1) / weights.sum(1)
    out: dict[str, float] = {}
    for metric in METRICS:
        low, high = np.nanpercentile(boot[metric], [2.5, 97.5])
        out[f"{metric}_mean"] = float(point[metric])
        out[f"{metric}_ci_low"], out[f"{metric}_ci_high"] = float(low), float(high)
    out["n_folds"] = int(len(sites))
    out["n_subjects"] = int(sizes.sum())
    return out


def summarize(folds: pd.DataFrame, preds: pd.DataFrame, n_boot: int, seed: int,
              keys: list[str] | None = None) -> pd.DataFrame:
    """One row per pipeline x scheme with mean metrics and 95% confidence intervals."""
    keys = list(keys or PIPELINE_KEYS)
    group_keys = keys + ["scheme"]
    pred_groups = dict(iter(preds.groupby(group_keys, sort=False)))
    rows = []
    for key, fold_group in folds.groupby(group_keys, sort=False):
        info = dict(zip(group_keys, key, strict=True))
        if info["scheme"] == "loso":
            summary = _loso_summary(pred_groups[key], n_boot, seed)
        else:
            summary = stratified_summary(fold_group)
        rows.append({**info, **summary})
    return pd.DataFrame(rows)


def per_site_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Per held-out site metrics for one pipeline under leave-one-site-out."""
    rows = []
    for site, group in preds.groupby("institution", sort=True):
        m = classification_metrics(group["y_true"].to_numpy(), group["y_pred"].to_numpy(),
                                   group["y_score"].to_numpy())
        rows.append({"site": site, "n": m["n_test"], "n_autism": int(group["y_true"].sum()),
                     "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"],
                     "roc_auc": m["roc_auc"]})
    return pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)


def mean_roc(preds: pd.DataFrame, points: int = 101) -> tuple[np.ndarray, np.ndarray, float]:
    """Vertically averaged ROC curve over outer folds, and the mean fold AUC."""
    grid = np.linspace(0.0, 1.0, points)
    tprs, aucs = [], []
    for _, group in preds.groupby("split"):
        y_true = group["y_true"].to_numpy(dtype=int)
        if len(np.unique(y_true)) < 2:
            continue
        y_score = group["y_score"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        curve = np.interp(grid, fpr, tpr)
        curve[0] = 0.0
        tprs.append(curve)
        aucs.append(roc_auc_score(y_true, y_score))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    return grid, mean_tpr, float(np.mean(aucs))


# ----------------------------------------------------------------------------- benchmark


def _fit_quietly(estimator: Any, X: Any, y: np.ndarray) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", message=".*unknown categories.*")
        return estimator.fit(X, y)


def _fold_task(packed: PackedSeries, y: np.ndarray, split: Split, kinds: list[str],
               classifiers: list[str], models: ModelConfig, cv: CVConfig,
               seed: int) -> tuple[list[dict], list[pd.DataFrame]]:
    """Fit every connectivity measure x classifier on one outer training fold."""
    train_ts, test_ts = packed.take(split.train), packed.take(split.test)
    y_train, y_test = y[split.train], y[split.test]
    rows, preds = [], []
    for kind in kinds:
        vectorizer = ConnectomeVectorizer(kind).fit(train_ts)
        f_train, f_test = vectorizer.transform(train_ts), vectorizer.transform(test_ts)
        for name in classifiers:
            estimator = _fit_quietly(make_search(name, models, cv, seed), f_train, y_train)
            scores = decision_scores(estimator, f_test)
            predicted = estimator.predict(f_test)
            rows.append({
                "kind": kind, "classifier": name, "scheme": split.scheme, "split": split.index,
                "repeat": split.repeat, "fold": split.fold, "test_group": split.test_group,
                "n_train": len(split.train), "params": json.dumps(selected_params(estimator)),
                **classification_metrics(y_test, predicted, scores),
            })
            preds.append(pd.DataFrame({
                "kind": kind, "classifier": name, "scheme": split.scheme, "split": split.index,
                "repeat": split.repeat, "subject": split.test, "y_true": y_test,
                "y_pred": predicted, "y_score": scores,
            }))
    return rows, preds


def _attach_subject_info(preds: pd.DataFrame, ds: Dataset) -> pd.DataFrame:
    subject = preds["subject"].to_numpy(dtype=int)
    preds["site"] = ds.sites[subject]
    preds["institution"] = ds.institutions[subject]
    return preds


def run_benchmark(ds: Dataset, splits: list[Split], cfg: RunConfig,
                  n_jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All atlases x connectivity measures x classifiers on all outer splits."""
    y = ds.y
    rows, preds = [], []
    for atlas in cfg.data.atlases:
        packed = PackedSeries.from_list(ds.timeseries[atlas])
        label = (f"Benchmark {atlas}: {len(splits)} outer folds x {len(cfg.models.kinds)} "
                 f"measures x {len(cfg.models.classifiers)} classifiers on {n_jobs} CPU(s)")
        with timed(label):
            results = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(_fold_task)(packed, y, split, cfg.models.kinds, cfg.models.classifiers,
                                    cfg.models, cfg.cv, cfg.seed)
                for split in splits
            )
        for fold_rows, fold_preds in results:
            rows.extend({"atlas": atlas, **row} for row in fold_rows)
            for frame in fold_preds:
                frame.insert(0, "atlas", atlas)
                preds.append(frame)
    pred_frame = _attach_subject_info(pd.concat(preds, ignore_index=True), ds)
    return pd.DataFrame(rows), pred_frame


def _baseline_model(features: list[str]) -> Any:
    if not features:
        return DummyClassifier(strategy="most_frequent")
    numeric = [f for f in features if f != "site"]
    steps = []
    if numeric:
        steps.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), numeric))
    if "site" in features:
        steps.append(("site", OneHotEncoder(handle_unknown="ignore"), ["site"]))
    return Pipeline([("prepare", ColumnTransformer(steps)),
                     ("clf", LogisticRegression(max_iter=1000))])


def run_baselines(ds: Dataset, splits: list[Split]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nuisance-only models: how far do motion, demographics or site alone get?"""
    X = ds.phenotypes[["age", "sex", "mean_fd"]].astype(float)
    X["site"] = ds.sites
    y = ds.y
    rows, preds = [], []
    for name, features in BASELINES.items():
        for split in splits:
            model = _fit_quietly(_baseline_model(features), X.iloc[split.train], y[split.train])
            x_test = X.iloc[split.test]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*unknown categories.*")
                scores, predicted = decision_scores(model, x_test), model.predict(x_test)
            rows.append({"atlas": "phenotypes", "kind": "nuisance", "classifier": name,
                         "scheme": split.scheme, "split": split.index, "repeat": split.repeat,
                         "fold": split.fold, "test_group": split.test_group,
                         "n_train": len(split.train), "params": "{}",
                         **classification_metrics(y[split.test], predicted, scores)})
            preds.append(pd.DataFrame({
                "atlas": "phenotypes", "kind": "nuisance", "classifier": name,
                "scheme": split.scheme, "split": split.index, "repeat": split.repeat,
                "subject": split.test, "y_true": y[split.test], "y_pred": predicted,
                "y_score": scores,
            }))
    return pd.DataFrame(rows), _attach_subject_info(pd.concat(preds, ignore_index=True), ds)


def select_best(summary: pd.DataFrame, metric: str = "balanced_accuracy") -> dict[str, str]:
    """Best pipeline by mean stratified-CV balanced accuracy (ties broken by AUC)."""
    scheme = "stratified" if (summary["scheme"] == "stratified").any() else "loso"
    candidates = summary[summary["scheme"] == scheme].sort_values(
        [f"{metric}_mean", "roc_auc_mean"], ascending=False, kind="stable")
    top = candidates.iloc[0]
    under = "stratified k-fold CV" if scheme == "stratified" else "leave-one-site-out CV"
    return {"atlas": str(top["atlas"]), "kind": str(top["kind"]),
            "classifier": str(top["classifier"]),
            "selected_on": f"highest mean {metric.replace('_', ' ')} under {under}"}


def modal_params(folds: pd.DataFrame, best: dict[str, str]) -> dict[str, float]:
    """Most frequently selected hyper-parameters of a pipeline across outer folds."""
    mask = np.ones(len(folds), dtype=bool)
    for key in PIPELINE_KEYS:
        mask &= folds[key].to_numpy() == best[key]
    params = folds.loc[mask, "params"]
    if params.empty:
        return {}
    return json.loads(params.value_counts().index[0])


# ----------------------------------------------------------------------------- permutation


def permute_labels(y: np.ndarray, groups: np.ndarray | None,
                   rng: np.random.Generator) -> np.ndarray:
    """Shuffle labels, optionally only within groups (sites) to keep site-label structure."""
    if groups is None:
        return rng.permutation(y)
    out = np.array(y, copy=True)
    for group in np.unique(groups):
        index = np.flatnonzero(groups == group)
        out[index] = y[rng.permutation(index)]
    return out


def _features_to_disk(packed: PackedSeries, split: Split, kind: str,
                      folder: str) -> tuple[str, str]:
    train_ts, test_ts = packed.take(split.train), packed.take(split.test)
    vectorizer = ConnectomeVectorizer(kind).fit(train_ts)
    train_path = Path(folder) / f"fold{split.index:03d}_train.npy"
    test_path = Path(folder) / f"fold{split.index:03d}_test.npy"
    np.save(train_path, vectorizer.transform(train_ts))
    np.save(test_path, vectorizer.transform(test_ts))
    return str(train_path), str(test_path)


def _cv_balanced_accuracy(files: list[tuple[str, str]], folds: list[tuple[np.ndarray, np.ndarray]],
                          labels: np.ndarray, name: str, params: dict[str, float],
                          models: ModelConfig, seed: int) -> float:
    scores = []
    for (train_path, test_path), (train, test) in zip(files, folds, strict=True):
        f_train = np.load(train_path, mmap_mode="r")
        f_test = np.load(test_path, mmap_mode="r")
        estimator = _fit_quietly(make_fixed(name, params, models, seed), f_train, labels[train])
        scores.append(_rates(*_counts(labels[test], estimator.predict(f_test)))
                      ["balanced_accuracy"])
    return float(np.mean(scores))


def _null_chunk(files: list[tuple[str, str]], folds: list[tuple[np.ndarray, np.ndarray]],
                permutations: list[np.ndarray], name: str, params: dict[str, float],
                models: ModelConfig, seed: int) -> np.ndarray:
    return np.array([_cv_balanced_accuracy(files, folds, labels, name, params, models, seed)
                     for labels in permutations])


def run_permutation_test(ds: Dataset, best: dict[str, str], params: dict[str, float],
                         splits: list[Split], cfg: RunConfig, n_jobs: int,
                         workdir: Path) -> tuple[dict[str, Any], np.ndarray]:
    """Is the best pipeline better than chance? Labels are permuted within site.

    The connectome does not use labels, so fold features are computed once and only the
    classifier (with the modal hyper-parameters of the main run) is refitted per permutation.
    """
    logger = get_logger()
    folds = [s for s in splits if s.scheme == "stratified" and s.repeat == 0]
    scheme = f"first repeat of stratified {cfg.cv.n_splits}-fold CV"
    if not folds:
        folds = [s for s in splits if s.scheme == "loso"]
        scheme = "leave-one-site-out"
    n_perm = cfg.permutation.n_permutations
    if best["classifier"] == "random_forest" and n_perm > 200:
        logger.info("Random forest is slow to refit: using 200 permutations instead of %d", n_perm)
        n_perm = 200
    groups = ds.sites if cfg.permutation.within_site else None
    packed = PackedSeries.from_list(ds.timeseries[best["atlas"]])
    workdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workdir, ignore_cleanup_errors=True) as tmp:
        files = Parallel(n_jobs=min(n_jobs, len(folds)))(
            delayed(_features_to_disk)(packed, split, best["kind"], tmp) for split in folds
        )
        fold_index = [(s.train, s.test) for s in folds]
        observed = _cv_balanced_accuracy(files, fold_index, ds.y, best["classifier"], params,
                                         cfg.models, cfg.seed)
        rng = np.random.default_rng(cfg.seed + 7)
        permutations = [permute_labels(ds.y, groups, rng) for _ in range(n_perm)]
        chunks = [c for c in np.array_split(np.arange(n_perm), min(n_perm, 4 * n_jobs)) if len(c)]
        with timed(f"Permutation test: {n_perm} permutations x {len(folds)} folds"):
            parts = Parallel(n_jobs=n_jobs, verbose=5)(
                delayed(_null_chunk)(files, fold_index, [permutations[i] for i in chunk],
                                     best["classifier"], params, cfg.models, cfg.seed)
                for chunk in chunks
            )
    null = np.concatenate(parts)
    p_value = (1 + int(np.sum(null >= observed))) / (1 + null.size)
    result = {**best, "params": params, "scheme": scheme, "n_folds": len(folds),
              "within_site": cfg.permutation.within_site, "n_permutations": int(null.size),
              "observed_balanced_accuracy": observed, "null_mean": float(null.mean()),
              "null_sd": float(null.std(ddof=1)) if null.size > 1 else np.nan,
              "null_95th_percentile": float(np.percentile(null, 95)), "p_value": p_value}
    return result, null


# ----------------------------------------------------------------------------- robustness


def _apply_variant(variant: str, f_train: np.ndarray, f_test: np.ndarray, split: Split,
                   sites: np.ndarray, confounds: np.ndarray,
                   covariates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train, test = split.train, split.test
    if variant == "none":
        return f_train, f_test
    if variant == "deconfound":
        model = ConfoundRegressor().fit(f_train, confounds[train])
        return model.transform(f_train, confounds[train]), model.transform(f_test, confounds[test])
    if variant == "combat":
        model = ComBat().fit(f_train, sites[train], covariates[train])
        return (model.transform(f_train, sites[train], covariates[train]),
                model.transform(f_test, sites[test], covariates[test]))
    raise ValueError(f"Unknown robustness variant {variant!r}")


def _robustness_task(packed: PackedSeries, y: np.ndarray, sites: np.ndarray,
                     confounds: np.ndarray, covariates: np.ndarray, split: Split,
                     best: dict[str, str], variants: list[str], models: ModelConfig,
                     cv: CVConfig, seed: int) -> list[dict]:
    train_ts, test_ts = packed.take(split.train), packed.take(split.test)
    vectorizer = ConnectomeVectorizer(best["kind"]).fit(train_ts)
    f_train, f_test = vectorizer.transform(train_ts), vectorizer.transform(test_ts)
    rows = []
    for variant in ["none", *variants]:
        base = {"variant": variant, "scheme": split.scheme, "split": split.index,
                "repeat": split.repeat, "fold": split.fold, "n_train": len(split.train)}
        try:
            a_train, a_test = _apply_variant(variant, f_train, f_test, split, sites, confounds,
                                             covariates)
        except ValueError as exc:
            rows.append({**base, **dict.fromkeys(METRICS, np.nan),
                         "n_test": len(split.test), "note": str(exc)})
            continue
        estimator = _fit_quietly(make_search(best["classifier"], models, cv, seed), a_train,
                                 y[split.train])
        rows.append({**base, **classification_metrics(y[split.test], estimator.predict(a_test),
                                                      decision_scores(estimator, a_test)),
                     "note": ""})
    return rows


def run_robustness(ds: Dataset, best: dict[str, str], splits: list[Split], cfg: RunConfig,
                   n_jobs: int) -> pd.DataFrame:
    """Re-evaluate the best pipeline after confound regression or ComBat (stratified CV)."""
    folds = [s for s in splits if s.scheme == "stratified"]
    if not folds:
        get_logger().info("Robustness checks need the stratified scheme; skipped.")
        return pd.DataFrame()
    pheno = ds.phenotypes
    confounds = pheno[["age", "sex", "mean_fd"]].to_numpy(dtype=float)
    covariates = pheno[["age", "sex"]].to_numpy(dtype=float)
    packed = PackedSeries.from_list(ds.timeseries[best["atlas"]])
    with timed(f"Robustness ({', '.join(cfg.robustness.variants)}) on {len(folds)} folds"):
        results = Parallel(n_jobs=n_jobs, verbose=5)(
            delayed(_robustness_task)(packed, ds.y, ds.sites, confounds, covariates, split,
                                      best, list(cfg.robustness.variants), cfg.models, cfg.cv,
                                      cfg.seed)
            for split in folds
        )
    return pd.DataFrame([row for rows in results for row in rows])
