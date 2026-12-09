"""Weighted predictive metrics, split diagnostics, and model summaries."""

from __future__ import annotations

from typing import Protocol, cast

import numpy as np
import pandas as pd
from glum import BinomialDistribution

from scf_equity.preprocessing import SEED, WEIGHT


class FramePredictor(Protocol):
    """Minimal estimator interface used for holdout permutation importance."""

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


def binomial_deviance(
    actual: np.ndarray, predicted: np.ndarray, sample_weight: np.ndarray
) -> float:
    """Compute weighted mean fractional-binomial deviance per unit of survey weight."""
    y = np.asarray(actual, dtype=float)
    p = np.clip(np.asarray(predicted, dtype=float), 1e-8, 1 - 1e-8)
    weights = np.asarray(sample_weight, dtype=float)
    total = float(weights.sum())
    if total <= 0 or len(y) != len(p) or len(y) != len(weights):
        raise ValueError("Metric inputs must align and have positive total weight")
    return float(BinomialDistribution().deviance(y, p, sample_weight=weights) / total)


def weighted_lorenz_curve(
    actual: np.ndarray, ranking_score: np.ndarray, sample_weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return survey-weighted Lorenz coordinates, grouping tied ranking scores."""
    y = np.asarray(actual, dtype=float)
    score = np.asarray(ranking_score, dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    if not (len(y) == len(score) == len(weights)):
        raise ValueError("Lorenz inputs must align")
    if np.any(y < 0) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Lorenz requires non-negative outcomes and positive weights")
    total_outcome = float(np.sum(y * weights))
    if total_outcome <= 0:
        raise ValueError("Lorenz requires a positive weighted outcome total")
    order = np.argsort(score, kind="mergesort")
    weighted_outcome = (y * weights)[order]
    score = score[order]
    weights = weights[order]
    group_ends = np.r_[np.flatnonzero(score[1:] != score[:-1]) + 1, len(score)]
    group_weight = np.add.reduceat(weights, np.r_[0, group_ends[:-1]])
    group_outcome = np.add.reduceat(weighted_outcome, np.r_[0, group_ends[:-1]])
    population = np.r_[0.0, np.cumsum(group_weight) / group_weight.sum()]
    outcome = np.r_[0.0, np.cumsum(group_outcome) / total_outcome]
    return population, outcome


def normalized_weighted_gini(
    actual: np.ndarray, predicted: np.ndarray, sample_weight: np.ndarray
) -> float:
    """Compute weighted rank Gini normalized so perfect ranking equals one.

    Tied predictions are averaged as one rank group, so a constant prediction has
    a Gini of zero. A random ordering is expected to score approximately zero.
    """
    population, outcome = weighted_lorenz_curve(actual, predicted, sample_weight)
    oracle_population, oracle_outcome = weighted_lorenz_curve(
        actual, actual, sample_weight
    )
    model_gini = 1.0 - 2.0 * float(np.trapezoid(outcome, population))
    oracle_gini = 1.0 - 2.0 * float(np.trapezoid(oracle_outcome, oracle_population))
    return float(model_gini / oracle_gini) if oracle_gini > 0 else 0.0


def weighted_r2(
    actual: np.ndarray, predicted: np.ndarray, sample_weight: np.ndarray
) -> float:
    """Compute weighted coefficient of determination around the weighted mean."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    if not (len(y) == len(p) == len(weights)) or weights.sum() <= 0:
        raise ValueError("R-squared inputs must align and have positive total weight")
    mean = float(np.average(y, weights=weights))
    residual_sum = float(np.sum(weights * (y - p) ** 2))
    total_sum = float(np.sum(weights * (y - mean) ** 2))
    if total_sum <= 0:
        return 0.0
    return float(1.0 - residual_sum / total_sum)


def weighted_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    sample_weight: np.ndarray,
    label: str,
    n_households: int | None = None,
) -> dict[str, float | str]:
    """Return weighted deviance, MAE, RMSE, calibration bias, and means."""
    y = np.asarray(actual, dtype=float)
    p = np.clip(np.asarray(predicted, dtype=float), 0.0, 1.0)
    weights = np.asarray(sample_weight, dtype=float)
    return {
        "model": label,
        "weighted_binomial_deviance": binomial_deviance(y, p, weights),
        "weighted_normalized_gini": normalized_weighted_gini(y, p, weights),
        "weighted_r2": weighted_r2(y, p, weights),
        "weighted_mae": float(np.average(np.abs(y - p), weights=weights)),
        "weighted_rmse": float(np.sqrt(np.average((y - p) ** 2, weights=weights))),
        "calibration_bias_pred_minus_actual": float(np.average(p - y, weights=weights)),
        "weighted_actual_mean": float(np.average(y, weights=weights)),
        "weighted_predicted_mean": float(np.average(p, weights=weights)),
        "n_rows": int(len(y)),
        "n_households": int(n_households) if n_households is not None else np.nan,
    }


def calibration_table(
    actual: np.ndarray,
    predicted: np.ndarray,
    sample_weight: np.ndarray,
    bins: int = 20,
) -> pd.DataFrame:
    """Create approximately equal-count prediction bins and weighted means."""
    frame = pd.DataFrame(
        {
            "actual": actual,
            "predicted": predicted,
            "weight": sample_weight,
        }
    )
    frame["bin"] = pd.qcut(frame["predicted"], q=bins, labels=False, duplicates="drop")
    return (
        frame.groupby("bin", observed=True)
        .apply(
            lambda part: pd.Series(
                {
                    "n_rows": len(part),
                    "mean_predicted": np.average(
                        part["predicted"], weights=part["weight"]
                    ),
                    "mean_actual": np.average(part["actual"], weights=part["weight"]),
                    "weight_sum": part["weight"].sum(),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )


def grouped_metrics(
    frame: pd.DataFrame,
    group_column: str,
    actual_column: str,
    prediction_column: str,
    weight_column: str = WEIGHT,
) -> pd.DataFrame:
    """Compute weighted metrics for each non-missing group value."""
    rows: list[dict[str, float | int | str]] = []
    for group_value, group in frame.groupby(group_column, observed=True, dropna=False):
        if len(group) < 5:
            continue
        metric = weighted_metrics(
            group[actual_column].to_numpy(),
            group[prediction_column].to_numpy(),
            group[weight_column].to_numpy(),
            str(group_value),
            n_households=int(group["HOUSEHOLD_ID"].nunique())
            if "HOUSEHOLD_ID" in group
            else None,
        )
        # Keep the existing year/income breakdown schema stable; weighted R² is
        # added to the headline metrics table and the new group-evaluation outputs.
        metric.pop("weighted_r2")
        metric[group_column] = str(group_value)
        rows.append(metric)
    return pd.DataFrame(rows)


def _row_binomial_deviance(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Return unweighted fractional-binomial deviance contributions per row."""
    y = np.asarray(actual, dtype=float)
    p = np.clip(np.asarray(predicted, dtype=float), 1e-8, 1 - 1e-8)
    left = np.zeros_like(y)
    right = np.zeros_like(y)
    positive = y > 0
    below_one = y < 1
    left[positive] = y[positive] * np.log(y[positive] / p[positive])
    right[below_one] = (1 - y[below_one]) * np.log(
        (1 - y[below_one]) / (1 - p[below_one])
    )
    return cast(np.ndarray, 2 * (left + right))


def household_bootstrap_deviance_difference(
    actual: np.ndarray,
    glm_prediction: np.ndarray,
    lgbm_prediction: np.ndarray,
    weights: np.ndarray,
    groups: pd.Series | np.ndarray,
    n_bootstrap: int = 1000,
    random_state: int = SEED,
) -> dict[str, float | int | str]:
    """Paired cluster bootstrap CI for LGBM minus GLM weighted deviance.

    Whole households are resampled; each household's implicates remain together.
    Negative differences favour LightGBM. This is a holdout cluster bootstrap,
    not SCF replicate-weight/design-based inference.
    """
    y = np.asarray(actual, dtype=float)
    glm = np.asarray(glm_prediction, dtype=float)
    lgbm = np.asarray(lgbm_prediction, dtype=float)
    w = np.asarray(weights, dtype=float)
    group_values = np.asarray(groups)
    if not (len(y) == len(glm) == len(lgbm) == len(w) == len(group_values)):
        raise ValueError("Bootstrap inputs must have the same number of rows")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    unique, inverse = np.unique(group_values, return_inverse=True)
    glm_total = np.bincount(
        inverse, weights=w * _row_binomial_deviance(y, glm), minlength=len(unique)
    )
    lgbm_total = np.bincount(
        inverse, weights=w * _row_binomial_deviance(y, lgbm), minlength=len(unique)
    )
    weight_total = np.bincount(inverse, weights=w, minlength=len(unique))
    rng = np.random.default_rng(random_state)
    draws = rng.integers(0, len(unique), size=(n_bootstrap, len(unique)))
    sampled_glm = glm_total[draws].sum(axis=1) / weight_total[draws].sum(axis=1)
    sampled_lgbm = lgbm_total[draws].sum(axis=1) / weight_total[draws].sum(axis=1)
    differences = sampled_lgbm - sampled_glm
    point = binomial_deviance(y, lgbm, w) - binomial_deviance(y, glm, w)
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        "comparison": "LGBM - GLM weighted binomial deviance",
        "point_difference": float(point),
        "ci_2_5": float(lower),
        "ci_97_5": float(upper),
        "n_households": int(len(unique)),
        "n_bootstrap": int(n_bootstrap),
        "random_state": int(random_state),
    }


def grouped_permutation_importance(
    estimator: FramePredictor,
    model_name: str,
    X: pd.DataFrame,
    actual: np.ndarray,
    weights: np.ndarray,
    groups: pd.Series | np.ndarray,
    n_repeats: int = 5,
    random_state: int = SEED,
) -> pd.DataFrame:
    """Measure holdout deviance increase after permuting one feature by family."""
    y = np.asarray(actual, dtype=float)
    w = np.asarray(weights, dtype=float)
    group_values = np.asarray(groups)
    if not (len(X) == len(y) == len(w) == len(group_values)):
        raise ValueError("Permutation-importance inputs must align by row")
    unique, inverse = np.unique(group_values, return_inverse=True)
    row_buckets: list[list[int]] = [[] for _ in unique]
    for row, group_code in enumerate(inverse):
        row_buckets[int(group_code)].append(row)
    family_rows = [np.asarray(rows, dtype=int) for rows in row_buckets]
    size_buckets: dict[int, np.ndarray] = {}
    for size in {len(rows) for rows in family_rows}:
        size_buckets[size] = np.asarray(
            [index for index, rows in enumerate(family_rows) if len(rows) == size],
            dtype=int,
        )
    baseline = binomial_deviance(y, estimator.predict(X), w)
    rng = np.random.default_rng(random_state)
    rows: list[dict[str, float | int | str]] = []
    for feature in X.columns:
        base_values = X[feature].to_numpy()
        increases: list[float] = []
        for _ in range(n_repeats):
            permuted = X.copy()
            permuted_values = base_values.copy()
            for family_indices in size_buckets.values():
                donor_indices = rng.permutation(family_indices)
                for target_family, donor_family in zip(
                    family_indices, donor_indices, strict=True
                ):
                    target_rows = family_rows[target_family]
                    donor_rows = family_rows[donor_family]
                    permuted_values[target_rows] = base_values[donor_rows]
            permuted[feature] = permuted_values
            increases.append(
                binomial_deviance(y, estimator.predict(permuted), w) - baseline
            )
        rows.append(
            {
                "model": model_name,
                "feature": feature,
                "importance": float(np.mean(increases)),
                "importance_sd": float(np.std(increases, ddof=1))
                if n_repeats > 1
                else 0.0,
                "baseline_weighted_deviance": float(baseline),
                "n_repeats": int(n_repeats),
            }
        )
    return pd.DataFrame(rows).sort_values("importance", ascending=False)
