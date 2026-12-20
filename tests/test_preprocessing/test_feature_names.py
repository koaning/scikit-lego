import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline

from sklego.preprocessing import ColumnCapper, DictMapper, IntervalEncoder


@pytest.mark.parametrize(
    "transformer, expected",
    [
        (ColumnCapper(quantile_range=(25, 75)), [[0.5, 1.5], [1.5, 1.0]]),
        (DictMapper(mapper={0: 5, 1: 6, 2: 7}, default=-1), [[5, 7], [7, 6]]),
        (IntervalEncoder(method="average", n_chunks=3, span=0.5), [[10.0, 20.0], [30.0, 30.0]]),
    ],
)
def test_pipeline_preserves_feature_names(transformer, expected):
    X = pd.DataFrame({"z": [0, 1, 2], "a": [0, 2, 1]})
    pipeline = make_pipeline(transformer)
    pipeline.fit(X, np.array([10, 20, 30]))
    np.testing.assert_array_equal(pipeline.get_feature_names_out(), X.columns)

    new = pd.DataFrame({"z": [0, 2], "a": [2, 1]}, index=[8, 1])
    result = pipeline.set_output(transform="pandas").transform(new)

    pd.testing.assert_frame_equal(result, pd.DataFrame(expected, columns=new.columns, index=new.index))
