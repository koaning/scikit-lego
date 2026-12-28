import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn_compat.utils.estimator_checks import parametrize_with_checks

from sklego.mixture import BayesianGMMClassifier, GMMClassifier
from tests.conftest import GAUSSIAN_MIXTURE_ARRAY_API_REASON, expect_array_api_failure


@parametrize_with_checks(
    [GMMClassifier(), BayesianGMMClassifier()],
    expected_failed_checks=expect_array_api_failure(GAUSSIAN_MIXTURE_ARRAY_API_REASON, applies_to=(GMMClassifier,)),
)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)


@pytest.mark.parametrize("clf", [GMMClassifier(max_iter=1000), BayesianGMMClassifier(max_iter=1000)])
def test_obvious_usecase(clf):
    X = np.concatenate([np.random.normal(-10, 1, (100, 2)), np.random.normal(10, 1, (100, 2))])
    y = np.concatenate([np.zeros(100), np.ones(100)])
    assert (clf.fit(X, y).predict(X) == y).all()


@pytest.fixture
def two_class_data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (60, 2)), rng.normal(-5, 1, (30, 2)), rng.normal(5, 1, (30, 2))])
    return X, np.array([0] * 60 + [1] * 60)


@pytest.mark.parametrize("clf_cls", [GMMClassifier, BayesianGMMClassifier])
@pytest.mark.parametrize(
    "labels, n_components, expected",
    [
        (["a", "b"], 2, {"a": 2, "b": 2}),
        (["a", "b"], {"a": 1, "b": 2}, {"a": 1, "b": 2}),
        ([3, 10], {3: 2, 10: np.int64(1)}, {3: 2, 10: 1}),
        (["a", "b"], {"a": 1, "b": 2, "unseen": 3}, {"a": 1, "b": 2}),
    ],
)
def test_n_components_per_class(two_class_data, clf_cls, labels, n_components, expected):
    X, y_idx = two_class_data
    y = np.array(labels)[y_idx]
    clf = clf_cls(n_components=n_components, random_state=0, max_iter=500).fit(X, y)

    assert {c: clf.gmms_[c].n_components for c in clf.classes_} == expected
    assert clf.get_params()["n_components"] is n_components
    assert set(clf.predict(X)) <= set(labels)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0)


@pytest.mark.parametrize("clf_cls", [GMMClassifier, BayesianGMMClassifier])
@pytest.mark.parametrize(
    "n_components, match",
    [
        ({0: 1}, r"no entry for these classes seen during fit: \[1\]"),
        ({0: 1, 1: True}, "integer >= 1"),
        ({0: 1, 1: False}, "integer >= 1"),
        ({0: 1, 1: 0}, "integer >= 1"),
        ({0: 1, 1: -1}, "integer >= 1"),
        ({0: 1, 1: 1.5}, "integer >= 1"),
        ({0: 1, 1: "2"}, "integer >= 1"),
        ({0: 1, 1: 2, 2: 0}, "integer >= 1"),
    ],
)
def test_n_components_mapping_invalid(two_class_data, clf_cls, n_components, match):
    X, y = two_class_data
    with pytest.raises(ValueError, match=match):
        clf_cls(n_components=n_components).fit(X, y)


@pytest.mark.parametrize("clf_cls", [GMMClassifier, BayesianGMMClassifier])
def test_n_components_mapping_clone_refit_and_grid_search(two_class_data, clf_cls):
    X, y = two_class_data
    clf = clf_cls(n_components={0: 1, 1: 2}, random_state=0, max_iter=500)
    assert clone(clf).get_params()["n_components"] == {0: 1, 1: 2}

    assert clf.fit(X, y).gmms_[1].n_components == 2
    assert clf.set_params(n_components=3).fit(X, y).gmms_[0].n_components == 3
    assert clf.set_params(n_components={0: 2, 1: 1}).fit(X, y).gmms_[0].n_components == 2

    grid = [{0: 1, 1: 1}, {0: 1, 1: 2}]
    search = GridSearchCV(clf_cls(random_state=0), {"n_components": grid}, cv=3).fit(X, y)
    assert search.best_params_["n_components"] in grid
    assert {c: m.n_components for c, m in search.best_estimator_.gmms_.items()} == search.best_params_["n_components"]
