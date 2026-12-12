import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn_compat.utils.estimator_checks import parametrize_with_checks

from sklego.naive_bayes import BayesianGaussianMixtureNB, GaussianMixtureNB
from tests.conftest import GAUSSIAN_MIXTURE_ARRAY_API_REASON, expect_array_api_failure


@parametrize_with_checks(
    [
        GaussianMixtureNB(),
        GaussianMixtureNB(n_components=2),
        BayesianGaussianMixtureNB(),
        BayesianGaussianMixtureNB(n_components=2),
    ],
    expected_failed_checks=expect_array_api_failure(GAUSSIAN_MIXTURE_ARRAY_API_REASON, applies_to=(GaussianMixtureNB,)),
)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)


@pytest.fixture
def dataset():
    np.random.seed(42)
    return np.concatenate([np.random.normal(0, 1, (2000, 2))])


@pytest.mark.parametrize("k", [1, 5, 10])
def test_obvious_usecase(k):
    X = np.concatenate([np.random.normal(-10, 1, (100, 2)), np.random.normal(10, 1, (100, 2))])
    y = np.concatenate([np.zeros(100), np.ones(100)])
    assert (GaussianMixtureNB(n_components=k, max_iter=1000).fit(X, y).predict(X) == y).all()
    assert (BayesianGaussianMixtureNB(n_components=k, max_iter=1000).fit(X, y).predict(X) == y).all()


def test_single_component_matches_gaussian_nb():
    """With one component per feature the model is a Gaussian naive Bayes, so class priors must be taken into account."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (900, 2)), rng.normal(1.5, 1, (100, 2))])
    y = np.concatenate([np.zeros(900), np.ones(100)])

    expected = GaussianNB().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(GaussianMixtureNB(n_components=1).fit(X, y).predict_proba(X), expected, atol=1e-3)


@pytest.mark.parametrize("estimator", [GaussianMixtureNB(), BayesianGaussianMixtureNB()])
def test_predict_proba_far_from_training_data(estimator):
    """Probabilities stay finite when all class likelihoods underflow."""
    X = np.concatenate([np.random.normal(-1, 1, (100, 2)), np.random.normal(1, 1, (100, 2))])
    y = np.concatenate([np.zeros(100), np.ones(100)])

    proba = estimator.fit(X, y).predict_proba(np.array([[50.0, 50.0], [-50.0, -50.0]]))
    assert np.isfinite(proba).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
