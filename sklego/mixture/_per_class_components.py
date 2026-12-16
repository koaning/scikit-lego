from collections.abc import Mapping
from numbers import Integral

import numpy as np


def resolve_n_components(n_components, classes):
    """Validate all mapping values and return component counts for the observed classes."""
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
