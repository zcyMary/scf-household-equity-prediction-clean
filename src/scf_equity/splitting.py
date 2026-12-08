"""Household-level train/test split helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from scf_equity.preprocessing import SEED, TEST_SIZE


def household_holdout_indices(
    groups: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices with whole household groups assigned to one side."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train, test = next(splitter.split(np.zeros(len(groups)), groups=groups))
    overlap = set(groups.iloc[train]) & set(groups.iloc[test])
    if overlap:
        raise AssertionError("Household IDs overlap between train and test")
    return train, test
