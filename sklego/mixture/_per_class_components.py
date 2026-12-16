from collections.abc import Mapping
from numbers import Integral

import numpy as np


def resolve_n_components(n_components, classes):
    """Return the number of mixture components to use for each class.

    Parameters
    ----------
    n_components : int or Mapping[Hashable, int]
        Either one value shared by every class, or a mapping from class label to number of components. A mapping may
        hold extra keys for classes that are not in `classes`.
    classes : np.ndarray of shape (n_classes,)
        The classes seen during `fit`.

    Returns
    -------
    dict
        A mapping from each class in `classes` to its number of components. A non-mapping `n_components` is passed
        through unchanged, so the underlying mixture model keeps doing its own validation.

    Raises
    ------
    ValueError
        If `n_components` is a mapping that misses a class in `classes`, or that holds a value which is not an integer
        greater than or equal to 1.
    """
    if not isinstance(n_components, Mapping):
        return {c: n_components for c in classes}

    for key, value in n_components.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(
                f"Every value in the `n_components` mapping must be an integer >= 1. Got {value!r} for class {key!r}."
            )

    missing = [c for c in classes if c not in n_components]
    if missing:
        raise ValueError(
            "The `n_components` mapping has no entry for these classes seen during fit: "
            f"{np.asarray(missing).tolist()}."
        )

    return {c: int(n_components[c]) for c in classes}
