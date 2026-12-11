from __future__ import annotations

import numpy as np
import pytest
from nilearn.connectome import ConnectivityMeasure, sym_matrix_to_vec
from sklearn.base import clone

from abide_connectome.connectome import (
    ConnectomeVectorizer,
    n_rois_from_edges,
    vector_to_matrix,
)


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    return [rng.normal(size=(60, 5)) for _ in range(8)]


@pytest.mark.parametrize("kind", ["correlation", "partial correlation", "tangent"])
def test_vectorizer_shapes(series, kind):
    features = ConnectomeVectorizer(kind).fit(series[:6]).transform(series)
    assert features.shape == (8, 10)  # 5 ROIs -> 10 edges
    assert features.dtype == np.float64 and np.isfinite(features).all()


def test_vectorizer_matches_nilearn(series):
    matrices = ConnectivityMeasure(kind="correlation",
                                   standardize="zscore_sample").fit_transform(series)
    expected = sym_matrix_to_vec(matrices, discard_diagonal=True)
    np.testing.assert_allclose(ConnectomeVectorizer("correlation").fit_transform(series),
                               expected)


def test_edge_order_matches_nilearn():
    rng = np.random.default_rng(1)
    matrix = rng.normal(size=(6, 6))
    matrix = matrix + matrix.T
    np.fill_diagonal(matrix, 0.0)
    vector = sym_matrix_to_vec(matrix, discard_diagonal=True)
    np.testing.assert_allclose(vector_to_matrix(vector), matrix)


def test_n_rois_from_edges():
    assert n_rois_from_edges(10) == 5
    assert n_rois_from_edges(19 * 18 // 2) == 19
    with pytest.raises(ValueError):
        n_rois_from_edges(11)


def test_tangent_reference_is_learned_on_training_subjects(series):
    a = ConnectomeVectorizer("tangent").fit(series[:4]).transform(series[6:])
    b = ConnectomeVectorizer("tangent").fit(series[2:6]).transform(series[6:])
    assert not np.allclose(a, b)  # the reference depends only on the fitted subjects
    assert clone(ConnectomeVectorizer("tangent")).kind == "tangent"
