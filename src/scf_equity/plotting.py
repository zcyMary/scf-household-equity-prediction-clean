"""Reproducible EDA and evaluation figures for the SCF project."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from scf_equity.evaluation import calibration_table
from scf_equity.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    WEIGHT,
)

OCCAT1_PDP_LABELS = {
    "1": "Employee",
    "2": "Self-employed",
    "3": "Retired / disabled / 65+",
    "4": "Other not working",
}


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
        bins=np.linspace(0, 1, 41).tolist(),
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


def plot_amount_transforms(frame: pd.DataFrame, output: Path) -> None:
    """Contrast raw monetary distributions with their signed-log transforms."""
    features = [
        feature
        for feature in ["INCOME", "NORMINC", "NETWORTH", "ASSET", "DEBT", "HOMEEQ"]
        if feature in frame
    ]
    fig, axes = plt.subplots(len(features), 2, figsize=(10, 2.0 * len(features)))
    if len(features) == 1:
        axes = np.asarray([axes])
    for row, feature in enumerate(features):
        values = (
            pd.to_numeric(frame[feature], errors="coerce")
            .dropna()
            .sample(n=min(5_000, frame[feature].notna().sum()), random_state=42)
            .to_numpy()
        )
        signed_log = np.sign(values) * np.log1p(np.abs(values))
        flier_style = {"marker": ".", "markersize": 1.2, "alpha": 0.18}
        axes[row, 0].boxplot(
            values, vert=False, showfliers=True, flierprops=flier_style
        )
        axes[row, 0].set_xscale("symlog", linthresh=1_000)
        minimum, maximum = float(np.min(values)), float(np.max(values))
        axes[row, 0].xaxis.set_major_locator(
            mticker.FixedLocator([minimum, 0.0, maximum])
        )
        axes[row, 0].xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda value, _: _compact_value(value))
        )
        axes[row, 0].set(
            title=f"{feature}: dollars (symlog axis)", xlabel="Dollar amount"
        )
        axes[row, 1].boxplot(
            signed_log, vert=False, showfliers=True, flierprops=flier_style
        )
        axes[row, 1].set(
            title=f"{feature}: signed log1p",
            xlabel="sign(x) × log1p(|x|)",
        )
    fig.suptitle("Monetary outliers before and after signed-log transformation")
    _save(fig, output)


def plot_glm_regularization_search(search: pd.DataFrame, output: Path) -> None:
    """Plot GLM grouped-CV deviance against the tested alpha values."""
    glm = search.loc[search["model"].eq("GLM")].copy()
    if glm.empty:
        raise ValueError("No GLM candidates are available to plot")
    glm["alpha"] = glm["parameters"].map(
        lambda value: json.loads(value)["model__alpha"]
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    points = ax.scatter(
        glm["alpha"],
        glm["weighted_cv_deviance"],
        c=glm["parameters"].map(lambda value: json.loads(value)["model__l1_ratio"]),
        cmap="viridis",
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_xscale("log")
    ax.set(
        title="Fractional-logit regularization search",
        xlabel="Alpha (log scale)",
        ylabel="Pooled household GroupKFold weighted deviance",
    )
    fig.colorbar(points, ax=ax, label="L1 ratio")
    ax.grid(alpha=0.2)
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
        bins="log",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#555555")
    axes[1].set(
        title=f"{model_name}: weighted observation density",
        xlabel="Predicted equity share",
        ylabel="Actual equity share",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    fig.colorbar(hb, ax=axes[1], label="Sum of survey weights (log scale)")
    _save(fig, output)
    return table


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantiles: np.ndarray
) -> np.ndarray:
    """Calculate weighted quantiles with a stable sorted cumulative-weight rule."""
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) / weights.sum()
    return np.asarray(np.interp(quantiles, cumulative, values), dtype=float)


def _compact_value(value: float) -> str:
    """Format large dollar features in readable K/M/B units."""
    absolute = abs(value)
    if absolute >= 1_000_000_000:
        return f"{value / 1_000_000_000:.1f}B"
    if absolute >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if absolute >= 10_000:
        return f"{value / 1_000:.0f}K"
    if absolute >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.2g}"


def plot_pdp_and_ale(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    weights: np.ndarray,
    importance: pd.DataFrame,
    figure_dir: Path,
) -> tuple[list[str], str]:
    """Plot PDPs for the five leading LGBM features and a numeric univariate ALE."""
    lgbm_rank = importance.loc[importance["model"].eq("LGBM")].sort_values(
        "importance", ascending=False
    )
    selected = lgbm_rank["feature"].head(5).tolist()
    if len(selected) < 5:
        raise ValueError("At least five LGBM feature-importance rows are required")
    sample = X.sample(n=min(900, len(X)), random_state=42)
    sample_weights = pd.Series(weights, index=X.index).loc[sample.index].to_numpy()
    quantiles = np.linspace(0.05, 0.95, 7)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False)
    for ax, feature in zip(axes.flat[: len(selected)], selected, strict=True):
        grid: list[object]
        if feature in CATEGORICAL_FEATURES:
            values = sample[feature].astype("string").fillna("Missing")
            weight_by_category = (
                pd.Series(sample_weights).groupby(values.to_numpy()).sum()
            )
            categories = weight_by_category.index.tolist()
            if feature == "RISK_TOLERANCE":
                preferred = ["none", "middle_or_missing", "higher", "inconsistent"]
                grid = [value for value in preferred if value in categories]
                grid += [value for value in categories if value not in grid]
            else:
                try:
                    grid = sorted(categories, key=lambda value: float(str(value)))
                except ValueError:
                    grid = weight_by_category.sort_values(
                        ascending=False
                    ).index.tolist()
        else:
            valid = sample[feature].notna().to_numpy()
            grid = np.unique(
                _weighted_quantile(
                    sample.loc[valid, feature].to_numpy(),
                    sample_weights[valid],
                    quantiles,
                )
            ).tolist()
        for name, pipeline in models.items():
            means = []
            for value in grid:
                scenario = sample.copy()
                scenario[feature] = value
                prediction = pipeline.predict(scenario)
                means.append(float(np.average(prediction, weights=sample_weights)))
            positions = np.arange(len(grid))
            if feature in CATEGORICAL_FEATURES:
                offset = (list(models).index(name) - (len(models) - 1) / 2) * 0.08
                ax.scatter(means, positions + offset, label=name, s=18)
            else:
                order = np.argsort(np.asarray(grid, dtype=float))
                positions = positions[order]
                ordered_means = np.asarray(means)[order]
                numeric_grid = np.asarray(grid, dtype=float)[order]
                ax.plot(
                    numeric_grid, ordered_means, marker="o", markersize=3, label=name
                )
        ax.set(title=feature)
        if feature in CATEGORICAL_FEATURES:
            labels = [
                OCCAT1_PDP_LABELS.get(str(value), str(value).replace("_", " "))
                if feature == "OCCAT1"
                else str(value).replace("_", " ")
                for value in grid
            ]
            ax.set_yticks(np.arange(len(grid)), labels)
            ax.set_ylim(len(grid) - 0.5, -0.5)
            ax.set_xlabel("Average predicted share")
            ax.set_ylabel("Observed category")
            ax.tick_params(axis="y", labelsize=6)
        else:
            ax.set_ylabel("Average predicted share")
            ax.set_xlabel("Feature value (actual scale)")
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
        ax.grid(alpha=0.2)
    axes.flat[0].legend(frameon=False, fontsize=8)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Partial dependence for the five leading LGBM features")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, figure_dir / "partial_dependence.png")

    # ALE is defined here for a continuous feature; choose the top-ranked numeric
    # feature even when the highest-ranked PDP feature is categorical.
    ale_feature = next(
        (feature for feature in lgbm_rank["feature"] if feature in NUMERIC_FEATURES),
        None,
    )
    if ale_feature is None:
        raise ValueError("No numeric LGBM feature is available for the ALE plot")
    valid = sample[ale_feature].notna().to_numpy()
    ale_sample = sample.loc[valid]
    ale_weights = sample_weights[valid]
    values = ale_sample[ale_feature].to_numpy()
    edges = np.unique(
        _weighted_quantile(values, ale_weights, np.linspace(0.05, 0.95, 11))
    )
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
            low = ale_sample.loc[mask].copy()
            high = low.copy()
            low[ale_feature], high[ale_feature] = lower, upper
            delta = pipeline.predict(high) - pipeline.predict(low)
            local.append(float(np.average(delta, weights=ale_weights[mask])))
            midpoints.append(float((lower + upper) / 2))
        ale = np.cumsum(local)
        if len(ale):
            ale -= np.average(ale)
            ax.plot(midpoints, ale, marker="o", markersize=3, label=name)
    ax.axhline(0, color="#555555", linewidth=0.8)
    ax.set(
        title=f"Accumulated local effect: {ale_feature} (5th-95th percentile)",
        xlabel="Observed feature value",
        ylabel="Centered change in predicted share",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    _save(fig, figure_dir / "ale_top_feature.png")
    return selected, ale_feature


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
        xlabel="Increase in holdout weighted binomial deviance after permutation",
        ylabel="Feature",
    )
    ax.grid(axis="x", alpha=0.2)
    _save(fig, output)
