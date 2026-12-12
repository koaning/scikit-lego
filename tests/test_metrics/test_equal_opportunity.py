import types
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from sklego.metrics import equal_opportunity_score
from sklego.preprocessing import ColumnSelector


def test_equal_opportunity_pandas():
    sensitive_classification_dataset = pd.DataFrame(
        {
            "x1": [1, 0, 1, 0, 1, 0, 1, 1],
            "x2": [0, 0, 0, 0, 0, 1, 1, 1],
            "y": [1, 1, 1, 0, 1, 0, 0, 1],
        }
    )

    X, y = (
        sensitive_classification_dataset.drop(columns="y"),
        sensitive_classification_dataset["y"],
    )

    mod_1 = types.SimpleNamespace()

    mod_1.predict = lambda X: np.array([1, 0, 1, 0, 1, 0, 1, 1])
    assert equal_opportunity_score(sensitive_column="x2")(mod_1, X, y) == 0.75

    mod_1.predict = lambda X: np.array([1, 0, 1, 0, 1, 0, 0, 1])
    assert equal_opportunity_score(sensitive_column="x2")(mod_1, X, y) == 0.75

    mod_1.predict = lambda X: np.array([1, 0, 1, 0, 1, 0, 0, 0])
    assert equal_opportunity_score(sensitive_column="x2")(mod_1, X, y) == 0


def test_equal_opportunity_pandas_multiclass():
    sensitive_classification_dataset = pd.DataFrame(
        {
            "x1": [1, 0, 1, 0, 1, 0, 1, 1],
            "x2": [0, 0, 0, 0, 0, 1, 1, 1],
            "y": [1, 1, 1, 0, 1, 0, 0, 2],
        }
    )

    X, y = (
        sensitive_classification_dataset.drop(columns="y"),
        sensitive_classification_dataset["y"],
    )

    mod_1 = types.SimpleNamespace()

    mod_1.predict = lambda X: np.array([2, 0, 1, 0, 1, 0, 1, 2])
    assert (
        equal_opportunity_score(sensitive_column="x2", pos_label=2)(mod_1, X, np.array([2, 0, 1, 0, 1, 0, 1, 2])) == 1
    )

    mod_1.predict = lambda X: np.array([1, 0, 1, 0, 1, 0, 0, 1])
    assert equal_opportunity_score(sensitive_column="x2", pos_label=2)(mod_1, X, y) == 0

    mod_1.predict = lambda X: np.array([1, 0, 1, 0, 1, 0, 0, 0])
    assert equal_opportunity_score(sensitive_column="x2", pos_label=2)(mod_1, X, y) == 0


def test_equal_opportunity_list_targets():
    X = np.array([[0], [0], [1], [1]])
    y = [1, 1, 1, 0]
    model = types.SimpleNamespace(predict=lambda X: np.array([1, 0, 1, 0]))

    assert equal_opportunity_score(0)(model, X, y) == 0.5


def test_positive_target_deprecation_alias():
    X = pd.DataFrame({"x1": [1, 0, 1, 0], "x2": [0, 0, 1, 1]})
    y = np.array([2, 0, 2, 0])
    model = types.SimpleNamespace(predict=lambda X: np.array([2, 0, 2, 0]))

    with pytest.deprecated_call(match="use `pos_label` instead"):
        scorer = equal_opportunity_score(sensitive_column="x2", positive_target=2)

    assert scorer(model, X, y) == 1


def test_pos_label_and_positive_target_cannot_both_be_set():
    with pytest.raises(ValueError, match="do not specify both"):
        equal_opportunity_score(sensitive_column="x2", pos_label=2, positive_target=1)


def test_p_percent_numpy(sensitive_classification_dataset):
    X, y = sensitive_classification_dataset
    X, y = X.to_numpy(), y.to_numpy()
    mod = LogisticRegression().fit(X, y)
    assert equal_opportunity_score(1)(mod, X, y) == 0


def test_warning_is_logged(sensitive_classification_dataset):
    X, y = sensitive_classification_dataset
    mod_fair = make_pipeline(ColumnSelector("x1"), LogisticRegression()).fit(X, y)
    with warnings.catch_warnings(record=True) as w:
        # Cause all warnings to always be triggered.
        warnings.simplefilter("always")
        # Trigger a warning.
        equal_opportunity_score("x2", pos_label=2)(mod_fair, X, y)
        assert issubclass(w[-1].category, RuntimeWarning)
        assert "y_true == 2 and y_hat == 2" in str(w[-1].message)
