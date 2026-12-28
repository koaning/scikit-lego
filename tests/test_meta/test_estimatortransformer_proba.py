"""Regression coverage for single-target classifier probabilities as features."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from sklego.meta import EstimatorTransformer


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("check_input", [False, True])
def test_predict_proba_keeps_rows_and_classes(n_classes, check_input):
    X = np.arange(24, dtype=float).reshape(-1, 2)
    y = np.arange(len(X)) % n_classes
    transformer = EstimatorTransformer(LogisticRegression(), predict_func="predict_proba", check_input=check_input).fit(
        X, y
    )
    expected = LogisticRegression().fit(X, y).predict_proba(X)
    transformed = transformer.transform(X)

    assert transformed.shape == (len(X), n_classes)
    np.testing.assert_allclose(transformed, expected)
    assert len(transformer.get_feature_names_out()) == n_classes
    np.testing.assert_allclose(transformed.sum(axis=1), 1)


@pytest.mark.parametrize("n_classes", [2, 3])
def test_predict_proba_in_feature_union(n_classes):
    X = np.arange(24, dtype=float).reshape(-1, 2)
    y = np.arange(len(X)) % n_classes
    union = FeatureUnion(
        [
            ("probs", EstimatorTransformer(LogisticRegression(), predict_func="predict_proba")),
            ("scaled", StandardScaler()),
        ]
    )
    result = union.fit_transform(X, y)
    expected_probs = LogisticRegression().fit(X, y).predict_proba(X)
    expected_scaled = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(result, np.column_stack([expected_probs, expected_scaled]))
    assert len(union.get_feature_names_out()) == n_classes + X.shape[1]


def test_predict_proba_pandas_output():
    X = pd.DataFrame({"a": np.arange(12), "b": np.arange(12)[::-1]}, index=np.arange(12) + 10)
    y = np.array(["dog", "cat", "bird"] * 4)
    transformer = EstimatorTransformer(LogisticRegression(), predict_func="predict_proba")
    transformer.set_output(transform="pandas")
    actual = transformer.fit_transform(X, y)
    expected = LogisticRegression().fit(X, y).predict_proba(X)

    assert actual.shape == (len(X), 3)
    pd.testing.assert_index_equal(actual.index, X.index)
    np.testing.assert_array_equal(actual.columns, transformer.get_feature_names_out())
    np.testing.assert_allclose(actual.to_numpy(), expected)
