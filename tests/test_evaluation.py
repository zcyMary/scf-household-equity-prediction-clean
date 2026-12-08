"""Hand-checkable weighted metrics and household-cluster inference tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
import pytest

from scf_equity.evaluation import (
    binomial_deviance,
    grouped_permutation_importance,
    household_bootstrap_deviance_difference,
    normalized_weighted_gini,
    weighted_metrics,
)


class FeatureMeanModel:
    """Tiny estimator used to confirm permutation output shares one metric."""

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return cast(
            np.ndarray,
            np.clip(0.15 + 0.7 * frame["signal"].to_numpy(), 1e-3, 1 - 1e-3),
        )


def test_binomial_deviance_matches_two_row_hand_calculation() -> None:
    """For outcomes 0 and 1 predicted at .25 and .75, both rows agree."""
    expected = -2 * np.log(0.75)
    assert binomial_deviance(
        np.array([0.0, 1.0]), np.array([0.25, 0.75]), np.array([1.0, 3.0])
    ) == pytest.approx(expected)


def test_weighted_metrics_matches_weighted_mae_rmse_and_bias() -> None:
    """A two-row example has hand-computable weighted errors and calibration bias."""
    result = weighted_metrics(
        np.array([0.0, 1.0]),
        np.array([0.25, 0.75]),
        np.array([1.0, 3.0]),
        "hand check",
    )
    assert result["weighted_mae"] == pytest.approx(0.25)
    assert result["weighted_rmse"] == pytest.approx(0.25)
    assert result["calibration_bias_pred_minus_actual"] == pytest.approx(-0.125)


def test_normalized_weighted_gini_is_one_for_perfect_ranking() -> None:
    """Ranking every outcome in the correct order matches the oracle curve."""
    actual = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
    result = normalized_weighted_gini(actual, actual, np.ones(len(actual)))
    assert result == pytest.approx(1.0)


def test_normalized_weighted_gini_is_zero_for_constant_prediction() -> None:
    """Tied constant scores form the equality line and carry no ranking skill."""
    actual = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
    result = normalized_weighted_gini(actual, np.repeat(0.25, len(actual)), np.ones(5))
    assert result == pytest.approx(0.0, abs=1e-12)


def test_household_bootstrap_is_paired_deterministic_and_clustered() -> None:
    """Same predictions yield a zero difference and count households, not rows."""
    y = np.array([0.0, 1.0, 0.0, 1.0])
    pred = np.array([0.2, 0.8, 0.3, 0.7])
    groups = pd.Series([10, 10, 20, 20])
    result = household_bootstrap_deviance_difference(
        y, pred, pred, np.ones(4), groups, n_bootstrap=30, random_state=19
    )
    assert result["point_difference"] == pytest.approx(0.0)
    assert result["ci_2_5"] == pytest.approx(0.0)
    assert result["ci_97_5"] == pytest.approx(0.0)
    assert result["n_households"] == 2


def test_grouped_permutation_importance_reports_deviance_increase() -> None:
    """Family-block shuffles return an additive weighted-deviance score."""
    features = pd.DataFrame(
        {"signal": [0.0, 0.0, 1.0, 1.0], "noise": [1.0, 1.0, 0.0, 0.0]}
    )
    result = grouped_permutation_importance(
        FeatureMeanModel(),
        "GLM",
        features,
        np.array([0.1, 0.2, 0.8, 0.9]),
        np.ones(4),
        np.array([10, 10, 20, 20]),
        n_repeats=3,
        random_state=13,
    )
    assert set(result["model"]) == {"GLM"}
    assert set(result["feature"]) == {"signal", "noise"}
    assert result["importance"].notna().all()
