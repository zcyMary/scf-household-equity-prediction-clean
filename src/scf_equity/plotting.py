"""Reproducible EDA and evaluation figures for the SCF project."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import dalex
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from scf_equity.evaluation import calibration_table
from scf_equity.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    WEIGHT,
)

MODEL_COLORS = {"GLM": "#4C72B0", "LGBM": "#DD8452"}
SYMMETRIC_LOG_FEATURES = {"ASSET", "NETWORTH", "HOMEEQ"}
SYMMETRIC_LOG_TICKS = {
    "ASSET": [0, 1e4, 1e5, 1e6, 1e7],
    "NETWORTH": [-1e6, -1e5, -1e4, 0, 1e4, 1e5, 1e6, 1e7],
    "HOMEEQ": [-1e5, 0, 1e4, 1e5, 1e6, 1e7],
}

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
            .sample(n=min(5_000, frame[feature].notna().sum()), random_state=SEED)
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
    title: str | None = None,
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
        title=title or f"{model_name}: calibration by prediction ventile",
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


def plot_calibration_comparison(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    weights: np.ndarray,
    output: Path,
    title: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Compare weighted calibration curves in one panel with direct labels."""
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1)
    tables: dict[str, pd.DataFrame] = {}
    for name, prediction in predictions.items():
        table = calibration_table(actual, prediction, weights, bins=20)
        tables[name] = table
        color = MODEL_COLORS.get(name, "#333333")
        ax.plot(
            table["mean_predicted"],
            table["mean_actual"],
            marker="o",
            markersize=3,
            color=color,
        )
        ax.annotate(
            name,
            (table["mean_predicted"].iloc[-1], table["mean_actual"].iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            color=color,
            va="center",
            fontsize=9,
        )
    ax.set(
        title=title or "Weighted calibration across prediction ranges",
        xlabel="Weighted mean prediction",
        ylabel="Weighted mean actual",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.2)
    _save(fig, output)
    return tables


def plot_lorenz(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    weights: np.ndarray,
    output: Path,
    title: str | None = None,
) -> None:
    """Plot model, ideal, and random weighted Lorenz curves with direct labels."""
    from scf_equity.evaluation import (
        normalized_weighted_gini,
        weighted_lorenz_curve,
    )

    y = np.asarray(actual, dtype=float)
    w = np.asarray(weights, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
    curves: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    for name, prediction in predictions.items():
        population, outcome = weighted_lorenz_curve(y, prediction, w)
        color = MODEL_COLORS.get(name, "#333333")
        ax.plot(population, outcome, color=color, linewidth=1.8)
        curves.append((name, population, outcome, color))
    oracle_x, oracle_y = weighted_lorenz_curve(y, y, w)
    ax.plot(oracle_x, oracle_y, color="#55A868", linewidth=1.8)
    curves.append(("Ideal ranking (Gini=1)", oracle_x, oracle_y, "#55A868"))
    curves.append(
        (
            "Random ranking (Gini=0)",
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            "#999999",
        )
    )
    offsets = (-16, 16, 0, 0)
    for offset, (label, population, outcome, color) in zip(
        offsets, curves, strict=True
    ):
        y_value = float(np.interp(0.82, population, outcome))
        if label in predictions:
            gini = normalized_weighted_gini(y, predictions[label], w)
            label = f"{label} (Gini={gini:.2f})"
        ax.annotate(
            label,
            (0.82, y_value),
            xytext=(-6, float(offset)),
            textcoords="offset points",
            color=color,
            fontsize=8,
            va="center",
            ha="right",
        )
    ax.set(
        title=title or "Model ranking concentrates equity holdings",
        xlabel="Cumulative share of households (survey-weighted)",
        ylabel="Cumulative share of equity holdings (survey-weighted)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.grid(alpha=0.2)
    _save(fig, output)


def plot_lgbm_learning_curve(
    history: dict,
    best_iteration: int,
    output: Path,
    title: str | None = None,
    final_iteration: int | None = None,
) -> None:
    """Plot LightGBM train and inner-validation cross-entropy by boosting round."""
    train = history.get("training", {}).get("cross_entropy", [])
    valid = history.get("valid_0", {}).get("cross_entropy", [])
    if not train or not valid:
        raise ValueError("LightGBM history must contain train and validation metrics")
    training_rounds = np.arange(1, len(train) + 1)
    validation_rounds = np.arange(1, len(valid) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(training_rounds, train, color="#4C72B0")
    ax.plot(validation_rounds, valid, color="#DD8452")
    ax.axvline(
        best_iteration,
        color="#555555",
        linestyle="--",
    )
    if final_iteration is not None:
        ax.axvline(final_iteration, color="#8172B2", linestyle="-.")
    stopped_iteration = len(valid)
    if stopped_iteration > best_iteration:
        ax.axvline(
            stopped_iteration,
            color="#777777",
            linestyle=":",
        )
    ax.set(
        title=title or "LightGBM early stopping on a household-grouped split",
        xlabel="Boosting round",
        ylabel="Weighted cross-entropy",
    )
    ax.annotate(
        "Training",
        (training_rounds[-1], train[-1]),
        xytext=(-5, 8),
        textcoords="offset points",
        ha="right",
        color="#4C72B0",
        fontsize=8,
    )
    ax.annotate(
        "Inner validation",
        (validation_rounds[-1], valid[-1]),
        xytext=(-6, -10),
        textcoords="offset points",
        ha="right",
        color="#DD8452",
        fontsize=8,
    )
    y_top = ax.get_ylim()[1]
    ax.annotate(
        f"Best: {best_iteration}",
        (best_iteration, y_top),
        xytext=(4, -4),
        textcoords="offset points",
        va="top",
        fontsize=8,
        color="#555555",
    )
    if final_iteration is not None:
        ax.annotate(
            f"Final (CV median): {final_iteration}",
            (final_iteration, y_top),
            xytext=(4, -28),
            textcoords="offset points",
            va="top",
            fontsize=8,
            color="#65528F",
        )
    if stopped_iteration > best_iteration:
        ax.annotate(
            f"Stop: {stopped_iteration}",
            (stopped_iteration, y_top),
            xytext=(-4, -28),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8,
            color="#777777",
        )
    ax.grid(alpha=0.2)
    _save(fig, output)


def plot_ice_profiles(
    estimator: Pipeline,
    households: pd.DataFrame,
    feature: str,
    output: Path,
    n_grid_points: int = 25,
    grid_reference: pd.Series | None = None,
) -> None:
    """Plot individual prediction curves while varying one feature per family."""
    if feature not in households:
        raise ValueError(f"ICE feature {feature!r} is missing from the input frame")
    if households.empty:
        raise ValueError("At least one household is required to plot ICE profiles")
    reference = households[feature] if grid_reference is None else grid_reference
    values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0:
        raise ValueError("ICE grid reference must contain numeric feature values")
    grid = np.unique(np.quantile(values, np.linspace(0.05, 0.95, n_grid_points)))
    if len(grid) < 2:
        raise ValueError("ICE grid needs at least two distinct feature values")
    curves: list[np.ndarray] = []
    for _, row in households.iterrows():
        varied = pd.DataFrame(
            np.repeat(row.to_numpy()[None, :], n_grid_points, axis=0),
            columns=households.columns,
        )
        varied[feature] = grid
        curves.append(np.asarray(estimator.predict(varied), dtype=float))
    curve_array = np.vstack(curves)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for curve in curve_array:
        ax.plot(grid, curve, color="#4C72B0", alpha=0.22, linewidth=0.9)
    ax.plot(
        grid,
        curve_array.mean(axis=0),
        color="#DD8452",
        linewidth=2.4,
        label="Average of displayed households",
    )
    if feature in SYMMETRIC_LOG_FEATURES:
        ax.set_xscale("symlog", linthresh=10_000)
    ax.set(
        title=f"Household-specific predictions vary across {feature.lower()} levels",
        xlabel=f"{feature} (2022 dollars; central 5th–95th percentile range)",
        ylabel="Predicted equity share",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    _save(fig, output)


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


def _format_dollar_tick(value: float, _position: int) -> str:
    """Format symlog dollar ticks compactly without crowding near zero."""
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:g}K"
    return f"{value:g}"


def plot_pdp_and_ale(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    weights: np.ndarray,
    importance: pd.DataFrame,
    figure_dir: Path,
    title: str | None = None,
) -> tuple[list[str], str]:
    """Plot DALEX PDPs for leading features and a numeric univariate ALE."""
    lgbm_rank = importance.loc[importance["model"].eq("LGBM")].sort_values(
        "importance", ascending=False
    )
    selected = lgbm_rank["feature"].head(5).tolist()
    if len(selected) < 5:
        raise ValueError("At least five LGBM feature-importance rows are required")
    rng = np.random.default_rng(SEED)
    probabilities = np.asarray(weights, dtype=float)
    probabilities = probabilities / probabilities.sum()
    sampled_rows = rng.choice(
        len(X), size=min(900, len(X)), replace=True, p=probabilities
    )
    sample = X.iloc[sampled_rows].reset_index(drop=True)
    # DALEX model_profile averages rows equally. Probability-proportional-to-weight
    # sampling makes this reference sample approximate the SCF weighted population.
    sample_weights = np.ones(len(sample), dtype=float)
    explainers = {
        name: dalex.Explainer(
            model=pipeline,
            data=sample,
            predict_function=lambda model, data: model.predict(data),
            verbose=False,
            precalculate=False,
            label=name,
        )
        for name, pipeline in models.items()
    }
    numerical_selected = [
        feature for feature in selected if feature in NUMERIC_FEATURES
    ]
    categorical_selected = [
        feature for feature in selected if feature in CATEGORICAL_FEATURES
    ]
    central_quantiles = np.linspace(0.05, 0.95, 25)
    numeric_splits = {
        feature: np.unique(
            sample[feature].dropna().quantile(central_quantiles).to_numpy()
        ).tolist()
        for feature in numerical_selected
    }
    profiles: dict[str, pd.DataFrame] = {}
    for name, explainer in explainers.items():
        parts: list[pd.DataFrame] = []
        for variable_type, variables in (
            ("numerical", numerical_selected),
            ("categorical", categorical_selected),
        ):
            if variables:
                profile_options: dict[str, Any] = (
                    {
                        "variable_splits": {
                            feature: numeric_splits[feature] for feature in variables
                        }
                    }
                    if variable_type == "numerical"
                    else {"variables": variables}
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Parameter `variable_splits` overrides `variables`.*",
                        category=UserWarning,
                    )
                    profile = explainer.model_profile(
                        type="partial",
                        variable_type=variable_type,
                        N=None,
                        grid_points=25,
                        random_state=SEED,
                        verbose=False,
                        **profile_options,
                    )
                parts.append(profile.result)
        profiles[name] = pd.concat(parts, ignore_index=True)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False)
    for ax, feature in zip(axes.flat[: len(selected)], selected, strict=True):
        if feature in CATEGORICAL_FEATURES:
            reference_profile = profiles[next(iter(models))]
            categories = reference_profile.loc[
                reference_profile["_vname_"].eq(feature), "_x_"
            ].tolist()
            labels = [
                OCCAT1_PDP_LABELS.get(str(value), str(value).replace("_", " "))
                if feature == "OCCAT1"
                else str(value).replace("_", " ")
                for value in categories
            ]
            positions = np.arange(len(categories))
            for name in models:
                part = profiles[name].loc[profiles[name]["_vname_"].eq(feature)]
                offset = (list(models).index(name) - (len(models) - 1) / 2) * 0.08
                ax.scatter(
                    part["_yhat_"],
                    positions + offset,
                    label=name,
                    s=18,
                    color=MODEL_COLORS.get(name, "#333333"),
                )
                if ax is axes.flat[0]:
                    ax.annotate(
                        name,
                        (float(part["_yhat_"].iloc[-1]), float(positions[-1] + offset)),
                        xytext=(5, 8 if name == "GLM" else -8),
                        textcoords="offset points",
                        color=MODEL_COLORS.get(name, "#333333"),
                        fontsize=8,
                    )
            ax.set_yticks(positions, labels)
            ax.set_ylim(len(categories) - 0.5, -0.5)
            ax.set_xlabel("Average predicted share")
            ax.set_ylabel("Observed category")
            ax.tick_params(axis="y", labelsize=6)
        else:
            for name in models:
                part = (
                    profiles[name]
                    .loc[profiles[name]["_vname_"].eq(feature)]
                    .sort_values("_x_")
                )
                ax.plot(
                    part["_x_"],
                    part["_yhat_"],
                    marker="o",
                    markersize=3,
                    label=name,
                    color=MODEL_COLORS.get(name, "#333333"),
                )
                if ax is axes.flat[0]:
                    ax.annotate(
                        name,
                        (float(part["_x_"].iloc[-1]), float(part["_yhat_"].iloc[-1])),
                        xytext=(5, 8 if name == "GLM" else -8),
                        textcoords="offset points",
                        color=MODEL_COLORS.get(name, "#333333"),
                        fontsize=8,
                    )
            if feature in SYMMETRIC_LOG_FEATURES:
                ax.set_xscale("symlog", linthresh=1_000.0)
                x_min = float(part["_x_"].min())
                x_max = float(part["_x_"].max())
                ax.set_xlim(x_min, x_max)
                ax.set_xticks(
                    [
                        tick
                        for tick in SYMMETRIC_LOG_TICKS[feature]
                        if x_min <= tick <= x_max
                    ]
                )
                ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_dollar_tick))
            else:
                ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
        ax.set(title=feature)
        if feature in NUMERIC_FEATURES:
            ax.set_ylabel("Average predicted share")
            ax.set_xlabel("Feature value (actual scale)")
        ax.grid(alpha=0.2)
    axes.flat[-1].set_visible(False)
    fig.suptitle(title or "Partial dependence for the five leading LightGBM features")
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
            ax.plot(
                midpoints,
                ale,
                marker="o",
                markersize=3,
                label=name,
                color=MODEL_COLORS.get(name, "#333333"),
            )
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


def plot_feature_importance(
    importance: pd.DataFrame, output: Path, title: str | None = None
) -> None:
    """Plot top grouped feature importance for GLM and LGBM side by side."""
    lgbm_rank = (
        importance.loc[importance["model"].eq("LGBM")]
        .sort_values("importance", ascending=False)["feature"]
        .head(12)
        .tolist()
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), sharex=True, sharey=True)
    for ax, model_name in zip(axes, ("GLM", "LGBM"), strict=True):
        values = (
            importance.loc[
                importance["model"].eq(model_name)
                & importance["feature"].isin(lgbm_rank)
            ]
            .set_index("feature")["importance"]
            .reindex(lgbm_rank)
            .fillna(0)
        )
        ax.barh(
            np.arange(len(lgbm_rank)),
            values,
            color=MODEL_COLORS[model_name],
        )
        ax.set_title(model_name)
        ax.set_xlabel("Increase in weighted deviance")
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(np.arange(len(lgbm_rank)), lgbm_rank)
    axes[0].invert_yaxis()
    fig.suptitle(title or "Household-block permutation importance on the test set")
    _save(fig, output)
