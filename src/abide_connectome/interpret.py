"""Which connections drive the best classifier?

Raw weights of a linear model trained on correlated features are not interpretable on their own
(a feature can get a large weight only to cancel noise in another). We therefore report
*activation patterns* (Haufe et al., 2014): the covariance between each feature and the model's
decision score. A positive pattern value means the connection is stronger (higher feature value)
in autism than in controls, as seen by the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from abide_connectome.atlases import AtlasInfo
from abide_connectome.config import RunConfig
from abide_connectome.connectome import ConnectomeVectorizer, edge_pairs
from abide_connectome.data import Dataset
from abide_connectome.models import make_fixed


def signed_importance(estimator: Any, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed importance per feature (positive = higher in autism)."""
    if isinstance(estimator, Pipeline) and hasattr(estimator[-1], "coef_"):
        x_std = estimator[:-1].transform(X)
        score = x_std @ np.ravel(estimator[-1].coef_)
        score = score - score.mean()
        centred = x_std - x_std.mean(axis=0)
        return centred.T @ score / (len(score) - 1) / max(float(score.var(ddof=1)), 1e-12)
    if hasattr(estimator, "feature_importances_"):
        direction = np.sign(X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0))
        return np.asarray(estimator.feature_importances_) * direction
    raise TypeError(f"Cannot interpret estimator of type {type(estimator).__name__}")


def cohens_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Standardised mean difference (a - b) per column, with pooled standard deviation."""
    n_a, n_b = len(a), len(b)
    pooled = ((n_a - 1) * a.var(axis=0, ddof=1) + (n_b - 1) * b.var(axis=0, ddof=1)) / (
        n_a + n_b - 2
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(pooled)


@dataclass
class Interpretation:
    edges: pd.DataFrame  # every connection, sorted by |weight| (rank 1 = most important)
    rois: pd.DataFrame  # node strength (summed |weight| of a region's connections), sorted


def interpret(ds: Dataset, best: dict[str, Any], params: dict[str, float], cfg: RunConfig,
              info: AtlasInfo) -> Interpretation:
    """Refit the best pipeline on all subjects and rank connections and regions."""
    atlas = best["atlas"]
    series = [np.asarray(s, dtype=np.float64) for s in ds.timeseries[atlas]]
    features = ConnectomeVectorizer(best["kind"]).fit_transform(series)
    y = ds.y
    estimator = make_fixed(best["classifier"], params, cfg.models, cfg.seed).fit(features, y)
    weight = signed_importance(estimator, features, y)

    n_rois = len(ds.roi_labels[atlas])
    rows, cols = edge_pairs(n_rois)
    labels = np.asarray(info.labels, dtype=object)
    names = np.asarray(info.names, dtype=object)
    edges = pd.DataFrame({
        "roi_a": rows, "roi_b": cols,
        "label_a": labels[rows], "label_b": labels[cols],
        "name_a": names[rows], "name_b": names[cols],
        "weight": weight,
        "cohens_d": cohens_d(features[y == 1], features[y == 0]),
        "mean_autism": features[y == 1].mean(axis=0),
        "mean_control": features[y == 0].mean(axis=0),
    })
    order = np.argsort(-np.abs(weight), kind="stable")
    edges = edges.iloc[order].reset_index(drop=True)
    edges.insert(0, "rank", np.arange(1, len(edges) + 1))

    strength = np.zeros(n_rois)
    np.add.at(strength, rows, np.abs(weight))
    np.add.at(strength, cols, np.abs(weight))
    rois = pd.DataFrame({"roi": np.arange(n_rois), "label": labels, "name": names,
                         "strength": strength})
    if info.coords is not None:
        rois[["x", "y", "z"]] = np.asarray(info.coords, dtype=float)
    rois = rois.sort_values("strength", ascending=False, kind="stable").reset_index(drop=True)
    rois.insert(0, "rank", np.arange(1, len(rois) + 1))
    return Interpretation(edges=edges, rois=rois)
