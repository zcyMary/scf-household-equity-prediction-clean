"""Cleaning and household split invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scf_equity.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, clean_data
from scf_equity.splitting import household_holdout_indices


def raw_frame() -> pd.DataFrame:
    """Construct a tiny SCF-like frame with all expected project columns."""
    columns = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    values: dict[str, list[float | int]] = {column: [1.0] * 5 for column in columns}
    values.update(
        {
            "YEAR": [2022] * 5,
            "HOUSEHOLD_ID": [101, 102, 103, 104, 105],
            "FAMILY_ID_RAW": [1, 2, 3, 4, 5],
            "IMPLICATE_ID_RAW": [1] * 5,
            "FIN": [100.0, 0.0, 100.0, 100.0, -1.0],
            "EQUITY": [25.0, 0.0, 125.0, 100.0, 0.0],
            "WGT": [1.0] * 5,
            "AGE": [40, 41, 42, 43, 44],
            "KIDS": [0, 1, 2, -1, 3],
            "EDCL": [-1, 1, 2, 3, 4],
            "YESFINRISK": [0, 0, 0, 0, 0],
            "NOFINRISK": [0, 0, 0, 0, 0],
        }
    )
    frame = pd.DataFrame(values)
    return frame


@pytest.mark.parametrize(
    ("fin", "equity", "keep"),
    [
        (100.0, 0.0, True),
        (100.0, 100.0, True),
        (0.0, 0.0, False),
        (-1.0, 0.0, False),
        (100.0, 101.0, False),
    ],
)
def test_clean_data_target_bounds_and_nonpositive_fin(
    fin: float, equity: float, keep: bool
) -> None:
    """Only defined equity shares in [0, 1] survive cleaning."""
    raw = raw_frame().iloc[[0]].copy()
    raw.loc[:, "FIN"] = fin
    raw.loc[:, "EQUITY"] = equity
    model, _ = clean_data(raw)
    assert len(model) == int(keep)
    if keep:
        assert model["EQ_SHARE"].between(0, 1).all()


@pytest.mark.parametrize("special_code", [-1, -2, -9, 98, 99, 999])
def test_clean_data_converts_special_codes_and_preserves_valid_negatives(
    special_code: int,
) -> None:
    """Coded nonresponse becomes missing while signed wealth values remain valid."""
    raw = raw_frame().iloc[[0]].copy()
    raw.loc[:, "EDCL"] = special_code
    raw.loc[:, "NETWORTH"] = -1234
    model, _ = clean_data(raw)
    assert model["EDCL"].iloc[0] == "Missing"
    assert model["NETWORTH"].iloc[0] == -1234


def test_clean_data_audit_raw_rows_sum_to_input_rows() -> None:
    """Wave audit counts every raw row once despite categorical YEAR casting."""
    raw = raw_frame()
    _, audit = clean_data(raw)
    assert int(audit["rows_raw"].sum()) == len(raw)
    assert int(audit.loc[audit["year"].eq(2022), "rows_raw"].iloc[0]) == len(raw)


def test_clean_data_drops_negative_kids_as_missing() -> None:
    """Negative child-count response codes are converted to missing."""
    raw = raw_frame().iloc[[3]].copy()
    model, _ = clean_data(raw)
    assert np.isnan(model["KIDS"].iloc[0])


def test_household_holdout_keeps_family_ids_disjoint() -> None:
    """Every family ID appears in either training or test, never both."""
    groups = pd.Series(np.repeat(np.arange(40), 5))
    train, test = household_holdout_indices(groups, test_size=0.2, random_state=11)
    assert set(groups.iloc[train]).isdisjoint(set(groups.iloc[test]))
    assert len(train) + len(test) == len(groups)
