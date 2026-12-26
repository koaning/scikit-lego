"""Test the ZeroInflatedRegressor."""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.utils.estimator_checks import parametrize_with_checks

from sklego.meta import ZeroInflatedRegressor
from sklego.testing import check_shape_remains_same_regressor

params = dict(n_estimators=10, max_depth=3, random_state=0, n_jobs=-1)


@pytest.mark.parametrize("test_fn", [check_shape_remains_same_regressor])
def test_zir(test_fn):
    regr = ZeroInflatedRegressor(classifier=ExtraTreesClassifier(**params), regressor=ExtraTreesRegressor(**params))
    test_fn(ZeroInflatedRegressor.__name__, regr)


@parametrize_with_checks(
    [ZeroInflatedRegressor(classifier=ExtraTreesClassifier(**params), regressor=ExtraTreesRegressor(**params))]
)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)


def test_zero_inflated_example():
    from sklearn.model_selection import cross_val_score

    np.random.seed(0)
    X = np.random.randn(10_000, 4)
    y = ((X[:, 0] > 0) & (X[:, 1] > 0)) * np.abs(X[:, 2] * X[:, 3] ** 2)  # many zeroes here, in about 75% of the cases.

    zir = ZeroInflatedRegressor(
        classifier=ExtraTreesClassifier(max_depth=20, random_state=0, n_jobs=-1),
        regressor=ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
    )

    zir_score = cross_val_score(zir, X, y).mean()
    et_score = cross_val_score(ExtraTreesRegressor(), X, y).mean()

    assert zir_score > 0.85
    assert zir_score > et_score


@pytest.mark.parametrize(
    "classifier,regressor,performance",
    [
        (
            ExtraTreesClassifier(max_depth=20, random_state=0, n_jobs=-1),
            ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
            0.85,
        ),
        (KNeighborsClassifier(), KNeighborsRegressor(), 0.55),
    ],
)
def test_zero_inflated_with_sample_weights_example(classifier, regressor, performance):
    from sklearn.model_selection import cross_val_score

    np.random.seed(0)
    X = np.random.randn(10_000, 4)
    y = ((X[:, 0] > 0) & (X[:, 1] > 0)) * np.abs(X[:, 2] * X[:, 3] ** 2)  # many zeroes here, in about 75% of the cases.

    zir = ZeroInflatedRegressor(classifier=classifier, regressor=regressor)
    zir_score = cross_val_score(zir, X, y, params={"sample_weight": np.arange(len(y))}).mean()

    assert zir_score > performance


def test_zero_inflated_with_handle_zero_ignore_example():
    """Test that if handle_zero='ignore' and all y are 0, no Exception will be thrown"""

    np.random.seed(0)
    size = 1_000
    X = np.random.randn(size, 4)
    y = np.zeros(size)  # all outputs are 0

    zir = ZeroInflatedRegressor(
        classifier=ExtraTreesClassifier(max_depth=20, random_state=0, n_jobs=-1),
        regressor=ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
        handle_zero="ignore",
    ).fit(X, y)

    # The predicted values should all be 0
    assert (zir.predict(X) == np.zeros(size)).all()


def test_wrong_estimators_exceptions():
    X = np.array([[0.0]])
    y = np.array([0.0])

    with pytest.raises(ValueError, match="`classifier` has to be a classifier."):
        zir = ZeroInflatedRegressor(ExtraTreesRegressor(), ExtraTreesRegressor())
        zir.fit(X, y)

    with pytest.raises(ValueError, match="`regressor` has to be a regressor."):
        zir = ZeroInflatedRegressor(ExtraTreesClassifier(), ExtraTreesClassifier())
        zir.fit(X, y)

    with pytest.raises(
        ValueError, match="`handle_zero` has to be one of \('ignore', 'error'\). Received 'ignor' instead."
    ):
        zir = ZeroInflatedRegressor(
            classifier=ExtraTreesClassifier(max_depth=20, random_state=0, n_jobs=-1),
            regressor=ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
            handle_zero="ignor",
        )
        zir.fit(X, y)

    error_text = """The predicted training labels are all zero, making the regressor obsolete\. Change the classifier
                or use a plain regressor instead\. Alternatively, you can choose to ignore that predicted labels are
                all zero by setting flag handle_zero = 'ignore'"""

    with pytest.raises(ValueError, match=error_text):
        zir = ZeroInflatedRegressor(
            classifier=ExtraTreesClassifier(max_depth=20, random_state=0, n_jobs=-1),
            regressor=ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
        )
        zir.fit(X, y)  # default is handle_zero = 'error'


def approx_lte(x, y):
    return ((x <= y) | np.isclose(x, y)).all()


def approx_gte(x, y):
    return ((x >= y) | np.isclose(x, y)).all()


def test_score_samples():
    np.random.seed(0)
    X = np.random.randn(1_000, 4)
    y = ((X[:, 0] > 0) & (X[:, 1] > 0)) * np.abs(X[:, 2] * X[:, 3] ** 2)

    zir = ZeroInflatedRegressor(
        classifier=ExtraTreesClassifier(max_depth=20, random_state=0, n_jobs=-1),
        regressor=ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
    ).fit(X, y)

    scores = zir.score_samples(X)
    preds = zir.predict(X)

    pred_is_non_zero = zir.classifier_.predict(X)

    # Where the classifier prediction is non-zero, then the value is multiplied by something less than 1.
    assert approx_lte(scores[pred_is_non_zero], preds[pred_is_non_zero])
    # Where the classifier prediction is zero, then the score is by something greater than 0.
    assert approx_gte(scores[~pred_is_non_zero], preds[~pred_is_non_zero])


@pytest.mark.parametrize("target,handle_zero", [(0.0, "ignore"), (4.0, "error")])
def test_score_samples_single_class(target, handle_zero):
    X = np.arange(8, dtype=float).reshape(4, 2)
    y = np.full(len(X), target)
    zir = ZeroInflatedRegressor(
        classifier=DummyClassifier(strategy="prior"),
        regressor=DummyRegressor(strategy="mean"),
        handle_zero=handle_zero,
    ).fit(X, y)

    # A classifier trained on one class returns one probability column.
    assert zir.classifier_.predict_proba(X).shape == (len(X), 1)
    np.testing.assert_allclose(zir.score_samples(X), np.full(len(X), target))
    np.testing.assert_allclose(zir.score_samples(X), zir.predict(X))


@pytest.mark.parametrize("reverse_classes", [False, True])
def test_score_samples_respects_class_order(reverse_classes):
    X = np.arange(8, dtype=float).reshape(4, 2)
    y = np.array([0.0, 0.0, 0.0, 4.0])
    classifier = DummyClassifier(strategy="prior").fit(X, y != 0)
    if reverse_classes:
        # A prefitted classifier can expose probability columns in another
        # order as long as classes_ describes that order.
        classifier.classes_ = classifier.classes_[::-1]
        classifier.class_prior_ = classifier.class_prior_[::-1]

    zir = ZeroInflatedRegressor(
        classifier=classifier,
        regressor=DummyRegressor(strategy="mean"),
    ).fit(X, y)

    # P(y != 0) = 1/4 and the conditional regression prediction = 4.
    np.testing.assert_allclose(zir.score_samples(X), np.ones(len(X)))


def test_no_predict_proba():
    np.random.seed(0)
    X = np.random.randn(1_000, 4)
    y = ((X[:, 0] > 0) & (X[:, 1] > 0)) * np.abs(X[:, 2] * X[:, 3] ** 2)

    zir = ZeroInflatedRegressor(
        classifier=RidgeClassifier(),
        regressor=ExtraTreesRegressor(max_depth=20, random_state=0, n_jobs=-1),
    ).fit(X, y)

    with pytest.raises(AttributeError, match="This 'ZeroInflatedRegressor' has no attribute 'score_samples'"):
        zir.score_samples(X)
