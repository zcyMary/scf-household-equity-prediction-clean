"""Weighted predictive metrics, split diagnostics, and model summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from glum import BinomialDistribution

from scf_equity.preprocessing import WEIGHT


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
        metric[group_column] = str(group_value)
        rows.append(metric)
    return pd.DataFrame(rows)
