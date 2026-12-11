"""Connectivity features, always fitted on training subjects only."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from nilearn.connectome import ConnectivityMeasure
from sklearn.base import BaseEstimator, TransformerMixin

KIND_LABELS = {
    "correlation": "Correlation",
    "partial correlation": "Partial correlation",
    "tangent": "Tangent",
}


class ConnectomeVectorizer(TransformerMixin, BaseEstimator):
    """ROI time series -> vectorised connectome (lower triangle, no diagonal).

    Each subject's covariance is estimated with Ledoit-Wolf shrinkage on z-scored signals
    (nilearn defaults). For ``kind="tangent"`` the group reference (geometric mean of the
    training covariances) is learned in :meth:`fit`, so test subjects are projected onto a
    reference that never saw them. Correlation and partial correlation are per-subject
    transforms; fitting them inside the fold is harmless and keeps the code path identical.
    """

    def __init__(self, kind: str = "tangent"):
        self.kind = kind

    def fit(self, X: Sequence[np.ndarray], y: np.ndarray | None = None) -> ConnectomeVectorizer:
        self.measure_ = ConnectivityMeasure(
            kind=self.kind, vectorize=True, discard_diagonal=True, standardize="zscore_sample"
        )
        self.measure_.fit(list(X))
        return self

    def transform(self, X: Sequence[np.ndarray]) -> np.ndarray:
        return np.asarray(self.measure_.transform(list(X)), dtype=np.float64)


def edge_pairs(n_rois: int) -> tuple[np.ndarray, np.ndarray]:
    """ROI index pairs ``(i, j)`` with ``i > j`` in nilearn's vectorisation order."""
    return np.tril_indices(n_rois, k=-1)


def n_rois_from_edges(n_edges: int) -> int:
    n_rois = int(round((1 + np.sqrt(1 + 8 * n_edges)) / 2))
    if n_rois * (n_rois - 1) // 2 != n_edges:
        raise ValueError(f"{n_edges} is not a valid number of edges")
    return n_rois


def vector_to_matrix(vector: np.ndarray) -> np.ndarray:
    """Symmetric ROI x ROI matrix (zero diagonal) from a vectorised connectome."""
    vector = np.asarray(vector, dtype=float)
    n_rois = n_rois_from_edges(vector.size)
    matrix = np.zeros((n_rois, n_rois))
    rows, cols = edge_pairs(n_rois)
    matrix[rows, cols] = vector
    matrix[cols, rows] = vector
    return matrix
