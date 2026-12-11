"""Classifiers, their nested hyper-parameter search, and helpers to read them back."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, RidgeClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from abide_connectome.config import CVConfig, ModelConfig

CLASSIFIER_LABELS = {
    "logistic_l2": "Logistic (L2)",
    "linear_svm": "Linear SVM",
    "ridge": "Ridge",
    "random_forest": "Random forest",
}


def make_fixed(name: str, params: dict[str, float] | None, models: ModelConfig,
               seed: int) -> Any:
    """A classifier with fixed hyper-parameters (used for refits and permutations)."""
    params = params or {}
    if name == "logistic_l2":
        clf = LogisticRegression(C=params.get("C", 1.0), max_iter=5000)
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if name == "linear_svm":
        clf = LinearSVC(C=params.get("C", 1e-3), max_iter=20000)
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if name == "ridge":
        clf = RidgeClassifier(alpha=params.get("alpha", 1e3))
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=models.rf_n_estimators, max_features="sqrt",
                                      n_jobs=1, random_state=seed)
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(f"Unknown classifier {name!r}")


def make_search(name: str, models: ModelConfig, cv: CVConfig, seed: int) -> Any:
    """A classifier whose hyper-parameters are chosen by an inner CV on the training fold."""
    inner = StratifiedKFold(n_splits=cv.inner_splits, shuffle=True, random_state=seed)
    if name == "logistic_l2":
        return GridSearchCV(make_fixed(name, None, models, seed), {"clf__C": models.logistic_C},
                            cv=inner, scoring=cv.selection_metric, n_jobs=1)
    if name == "linear_svm":
        return GridSearchCV(make_fixed(name, None, models, seed), {"clf__C": models.svm_C},
                            cv=inner, scoring=cv.selection_metric, n_jobs=1)
    if name == "ridge":
        # efficient leave-one-out (generalised cross-validation) over the alpha grid
        clf = RidgeClassifierCV(alphas=np.asarray(models.ridge_alpha, dtype=float))
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    return make_fixed(name, None, models, seed)


def selected_params(estimator: Any) -> dict[str, float]:
    """Hyper-parameters chosen by the inner CV (empty for fixed models)."""
    if isinstance(estimator, GridSearchCV):
        return {key.split("__", 1)[-1]: float(value)
                for key, value in estimator.best_params_.items()}
    if isinstance(estimator, Pipeline) and isinstance(estimator[-1], RidgeClassifierCV):
        return {"alpha": float(estimator[-1].alpha_)}
    return {}


def decision_scores(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Continuous scores for ROC analysis (higher = more likely autism)."""
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float).ravel()
    return np.asarray(estimator.predict_proba(X), dtype=float)[:, 1]
