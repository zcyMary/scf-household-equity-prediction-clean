"""Tests for household and pre-specified demographic-group evaluation."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from scf_equity.evaluation import weighted_r2
from scf_equity.group_evaluation import (
    GROUP_COLS,
    add_age_band,
    decile_evaluation_table,
    group_evaluation_table,
    household_evaluation_frame,
    plot_group_diagnostics,
    summarize_group_evaluation,
)
from scf_equity.plotting import plot_ice_profiles


def example_frame() -> pd.DataFrame:
    """Create ten families with two implicates in two fixed demographic groups."""
    rows: list[dict[str, float | int | str]] = []
    for household in range(10):
        outcome = household / 12
        for implicate in range(2):
            rows.append(
                {
                    "HOUSEHOLD_ID": household,
                    "EDCL": "1" if household < 5 else "2",
                    "AGE": 25 if household < 5 else 55,
                    "EQ_SHARE": outcome,
                    "prediction": min(0.95, outcome + 0.02),
                    "WGT": 1.0,
                    "implicate": implicate,
                }
            )
    frame = pd.DataFrame(rows)
    frame["AGE_BAND"] = add_age_band(frame["AGE"])
    return frame


def test_weighted_r2_matches_hand_calculation() -> None:
    """Weighted R² agrees with the standard weighted residual/total sum ratio."""
    result = weighted_r2(
        np.array([0.0, 1.0]), np.array([0.25, 0.75]), np.array([1.0, 3.0])
    )
    assert result == pytest.approx(2 / 3)


def test_household_evaluation_aggregates_implicates() -> None:
    """The table has one row per household and sums its implicate weights."""
    households = household_evaluation_frame(example_frame())
    assert len(households) == 10
    assert households["weight"].eq(2.0).all()
    assert households["n_rows"].eq(2).all()


def test_group_table_and_summary_use_fixed_group_columns() -> None:
    """Group cells follow the configured education-by-age cross-classification."""
    frame = example_frame()
    groups = group_evaluation_table(frame)
    summary = summarize_group_evaluation(frame, groups)
    assert GROUP_COLS == ("EDCL", "AGE_BAND")
    assert len(groups) == 2
    assert summary["n_groups"] == 2
    assert summary["n_households"] == 10
    assert np.isfinite(summary["group_weighted_r2"])


def test_decile_table_has_ten_household_bins() -> None:
    """Prediction deciles account for all families and preserve weighted means."""
    frame = example_frame()
    deciles = decile_evaluation_table(frame)
    assert len(deciles) == 10
    assert int(deciles["n_households"].sum()) == 10
    assert int(deciles["n_rows"].sum()) == len(frame)


def test_model_decile_tables_share_one_rank_and_observed_mean() -> None:
    """GLM and LGBM are compared on the same LGBM-ranked families in each bin."""
    frame = example_frame()
    frame["PRED_GLM"] = frame["prediction"]
    frame["PRED_LGBM"] = frame["prediction"] + 0.03
    tables = [
        decile_evaluation_table(
            frame,
            prediction_column=f"PRED_{model}",
            ranking_column="PRED_LGBM",
        ).assign(model=model)
        for model in ("GLM", "LGBM")
    ]
    combined = pd.concat(tables, ignore_index=True)
    means = combined.pivot(index="decile", columns="model", values="mean_actual")
    assert means["GLM"].equals(means["LGBM"])
    assert set(combined["decile_reference"]) == {"PRED_LGBM"}


def test_age_bands_include_missing_values() -> None:
    """Invalid or absent ages receive an explicit missing category."""
    bands = add_age_band(pd.Series([18, 30, 31, 95, np.nan]))
    assert bands.tolist() == ["18–30", "18–30", "31–40", "71–95", "Missing"]


def test_group_diagnostic_plot_writes_two_panel_figure(tmp_path) -> None:
    """Both group calibration and decile comparison render to one report figure."""
    frame = example_frame()
    group_tables = []
    decile_tables = []
    for model in ("GLM", "LGBM"):
        model_frame = frame.copy()
        model_frame["prediction"] += 0.01 if model == "LGBM" else 0.0
        groups = group_evaluation_table(model_frame)
        deciles = decile_evaluation_table(model_frame)
        groups["model"] = model
        deciles["model"] = model
        group_tables.append(groups)
        decile_tables.append(deciles)
    output = tmp_path / "group_diagnostics.png"
    plot_group_diagnostics(
        pd.concat(group_tables), pd.concat(decile_tables), output, "test figure"
    )
    assert output.exists()
    assert output.stat().st_size > 0


def test_ice_plot_draws_individual_household_curves(tmp_path) -> None:
    """ICE plotting accepts household covariates and saves a reproducible figure."""

    class HouseholdResponse:
        def __init__(self) -> None:
            self.seen_features: list[np.ndarray] = []

        def predict(self, frame: pd.DataFrame) -> np.ndarray:
            offset = frame["offset"].to_numpy(dtype=float)
            income = frame["INCOME"].to_numpy(dtype=float)
            self.seen_features.append(income)
            return np.asarray(
                np.clip(0.1 + offset + income / 1_000_000, 0, 1), dtype=float
            )

    households = pd.DataFrame(
        {"INCOME": [100_000, 250_000, 400_000], "offset": [0.0, 0.1, 0.2]}
    )
    output = tmp_path / "ice_profiles.png"
    estimator = HouseholdResponse()
    plot_ice_profiles(
        cast(Pipeline, estimator),
        households,
        "INCOME",
        output,
        n_grid_points=5,
        grid_reference=pd.Series(np.arange(0, 101, 10)),
    )
    assert len(estimator.seen_features) == len(households)
    np.testing.assert_allclose(
        np.unique(estimator.seen_features[0]), [5.0, 27.5, 50.0, 72.5, 95.0]
    )
    assert output.exists()
    assert output.stat().st_size > 0
