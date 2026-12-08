"""Reproducible EDA and evaluation figures for the SCF project."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from scf_equity.evaluation import calibration_table
from scf_equity.preprocessing import (
    NUMERIC_FEATURES,
    TARGET,
    WEIGHT,
)


def _save(fig: plt.Figure, path: Path) -> None:
    """Save a figure consistently and close it to keep batch scripts lightweight."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_target_distribution(frame: pd.DataFrame, output: Path) -> None:
    """Plot equity-share distribution and the share of zero-equity families."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.hist(
        frame[TARGET],
        bins=np.linspace(0, 1, 41),
        weights=frame[WEIGHT],
        color="#2878B5",
        alpha=0.85,
    )
    zero_share = np.average(frame[TARGET].eq(0), weights=frame[WEIGHT])
    ax.set(
        title=(
            "Equity share among families with FIN > 0 "
            f"(weighted zero share: {zero_share:.1%})"
        ),
        xlabel="EQUITY / FIN",
        ylabel="Survey-weighted count",
    )
    ax.set_xlim(0, 1)
    _save(fig, output)


def plot_yearly_trends(frame: pd.DataFrame, output: Path) -> None:
    """Plot weighted mean equity share and direct-equity participation by wave."""
    yearly = (
        frame.assign(_equity_owner=frame[TARGET].gt(0))
        .groupby("YEAR", observed=True)
        .apply(
            lambda part: pd.Series(
                {
                    "mean_share": np.average(part[TARGET], weights=part[WEIGHT]),
                    "owner_share": np.average(
                        part["_equity_owner"], weights=part[WEIGHT]
                    ),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(yearly["YEAR"], yearly["mean_share"], marker="o", label="Mean equity share")
    ax.plot(
        yearly["YEAR"],
        yearly["owner_share"],
        marker="s",
        label="Share with positive equity",
    )
    ax.set(
        title="Equity participation and portfolio share across SCF waves",
        xlabel="Survey year",
        ylabel="Weighted share",
    )
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    _save(fig, output)


def plot_feature_relationships(frame: pd.DataFrame, output: Path) -> None:
    """Show weighted target means by age, education, income quintile, and risk group."""
    work = frame.copy()
    work["AGE_GROUP"] = pd.cut(work["AGE"], [17, 30, 40, 50, 60, 70, 96], right=True)
    work["INCOME_QUINTILE"] = pd.qcut(work["INCOME"], 5, duplicates="drop")
    group_specs = [
        ("AGE_GROUP", "Age group"),
        ("EDCL", "Education category"),
        ("INCOME_QUINTILE", "Income quintile"),
        ("RISK_TOLERANCE", "Risk tolerance"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for ax, (column, label) in zip(axes.flat, group_specs, strict=True):
        summary = (
            work.groupby(column, observed=True)
            .apply(
                lambda part: pd.Series(
                    {"mean": np.average(part[TARGET], weights=part[WEIGHT])}
                ),
                include_groups=False,
            )
            .reset_index()
        )
        ax.bar(summary[column].astype(str), summary["mean"], color="#2878B5")
        ax.set(title=label, ylabel="Weighted mean equity share")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Observed equity allocation differs across household groups")
    _save(fig, output)


def plot_calibration(
    actual: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray,
    model_name: str,
    output: Path,
) -> pd.DataFrame:
    """Create a 20-bin weighted calibration plot with a hexbin companion panel."""
    table = calibration_table(actual, predicted, weights, bins=20)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    ax = axes[0]
    ax.plot(
        [0, 1], [0, 1], linestyle="--", color="#555555", label="45-degree reference"
    )
    ax.plot(
        table["mean_predicted"],
        table["mean_actual"],
        marker="o",
        color="#C44E52",
        label="Weighted bin means",
    )
    ax.set(
        title=f"{model_name}: calibration by prediction ventile",
        xlabel="Weighted mean prediction",
        ylabel="Weighted mean actual",
    )
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    hb = axes[1].hexbin(
        predicted,
        actual,
        C=weights,
        reduce_C_function=np.sum,
        gridsize=35,
        mincnt=1,
        cmap="Blues",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#555555")
    axes[1].set(
        title=f"{model_name}: weighted observation density",
        xlabel="Predicted equity share",
        ylabel="Actual equity share",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    fig.colorbar(hb, ax=axes[1], label="Sum of survey weights")
    _save(fig, output)
    return table


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
    """Calculate weighted quantiles with a stable sorted cumulative-weight rule."""
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) / weights.sum()
    return np.interp(quantiles, cumulative, values)


def plot_pdp_and_ale(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    weights: np.ndarray,
    importance: pd.DataFrame,
    figure_dir: Path,
) -> tuple[list[str], str]:
    """Compare model PDPs for five leading LGBM features and draw a univariate ALE."""
    lgbm_rank = importance.loc[importance["model"].eq("LGBM")].sort_values(
        "importance", ascending=False
    )
    ranked = lgbm_rank["feature"].tolist()
    numeric = [feature for feature in ranked if feature in NUMERIC_FEATURES][:5]
    numeric += [feature for feature in NUMERIC_FEATURES if feature not in numeric]
    selected = numeric[:5]
    sample = X.sample(n=min(900, len(X)), random_state=42)
    sample_weights = pd.Series(weights, index=X.index).loc[sample.index].to_numpy()
    quantiles = np.linspace(0.05, 0.95, 19)
    fig, axes = plt.subplots(
        1, len(selected), figsize=(3.7 * len(selected), 3.5), squeeze=False
    )
    for ax, feature in zip(axes[0], selected, strict=True):
        grid = np.unique(
            _weighted_quantile(sample[feature].to_numpy(), sample_weights, quantiles)
        )
        for name, pipeline in models.items():
            means = []
            for value in grid:
                scenario = sample.copy()
                scenario[feature] = value
                prediction = pipeline.predict(scenario)
                means.append(np.average(prediction, weights=sample_weights))
            ax.plot(grid, means, label=name)
        ax.set(
            title=feature,
            xlabel="Observed feature value",
            ylabel="Average predicted share",
        )
        ax.grid(alpha=0.2)
    axes[0][0].legend(frameon=False)
    fig.suptitle("Partial dependence for the five leading numeric LGBM features")
    _save(fig, figure_dir / "partial_dependence.png")

    # ALE corrects the PDP extrapolation problem by averaging local changes only
    # over observations that occur in each adjacent feature interval.
    feature = selected[0]
    values = sample[feature].to_numpy()
    edges = np.unique(_weighted_quantile(values, sample_weights, np.linspace(0, 1, 21)))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for name, pipeline in models.items():
        local: list[float] = []
        midpoints: list[float] = []
        for lower, upper in zip(edges[:-1], edges[1:], strict=True):
            mask = (values >= lower) & (
                values <= upper if upper == edges[-1] else values < upper
            )
            if mask.sum() == 0:
                continue
            low = sample.loc[mask].copy()
            high = low.copy()
            low[feature], high[feature] = lower, upper
            delta = pipeline.predict(high) - pipeline.predict(low)
            local.append(float(np.average(delta, weights=sample_weights[mask])))
            midpoints.append(float((lower + upper) / 2))
        ale = np.cumsum(local)
        if len(ale):
            ale -= np.average(ale)
            ax.plot(midpoints, ale, marker="o", markersize=3, label=name)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set(
        title=f"Accumulated local effect: {feature}",
        xlabel="Observed feature value",
        ylabel="Centered change in predicted share",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    _save(fig, figure_dir / "ale_top_feature.png")
    return selected, feature


def plot_feature_importance(importance: pd.DataFrame, output: Path) -> None:
    """Plot top grouped feature importance for GLM and LGBM side by side."""
    top_features = (
        importance.groupby("feature", observed=True)["importance"]
        .max()
        .nlargest(12)
        .index
    )
    view = importance.loc[importance["feature"].isin(top_features)]
    pivot = view.pivot(index="feature", columns="model", values="importance").fillna(0)
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    pivot.sort_values("LGBM" if "LGBM" in pivot else pivot.columns[0]).plot.barh(
        ax=ax, color=["#4C72B0", "#DD8452"][: len(pivot.columns)]
    )
    ax.set(
        title="Grouped feature importance by model",
        xlabel="Absolute GLM coefficient sum / LGBM split gain",
        ylabel="Feature",
    )
    ax.grid(axis="x", alpha=0.2)
    _save(fig, output)
