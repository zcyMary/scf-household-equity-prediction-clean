"""Household- and demographic-group-level model evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from scf_equity.evaluation import weighted_r2
from scf_equity.preprocessing import GROUP, TARGET, WEIGHT

GROUP_COLS = ("EDCL", "AGE_BAND")
AGE_BAND_EDGES = (17, 30, 40, 50, 60, 70, 96)
AGE_BAND_LABELS = ("18–30", "31–40", "41–50", "51–60", "61–70", "71–95")


def add_age_band(age: pd.Series) -> pd.Series:
    """Return fixed, interpretable age bands, including an explicit missing group."""
    bands = pd.cut(
        pd.to_numeric(age, errors="coerce"),
        bins=AGE_BAND_EDGES,
        labels=AGE_BAND_LABELS,
        right=True,
    )
    return bands.astype("string").fillna("Missing")


def household_evaluation_frame(
    frame: pd.DataFrame,
    actual_column: str = TARGET,
    prediction_column: str = "prediction",
    weight_column: str = WEIGHT,
    household_column: str = GROUP,
) -> pd.DataFrame:
    """Aggregate implicate rows to one weighted actual/prediction pair per family."""
    required = {actual_column, prediction_column, weight_column, household_column}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Missing columns required for household evaluation: {required}"
        )

    rows: list[dict[str, float | int | str]] = []
    for household, part in frame.groupby(household_column, sort=False, observed=True):
        weights = part[weight_column].to_numpy(dtype=float)
        if weights.sum() <= 0:
            continue
        rows.append(
            {
                household_column: str(household),
                "actual": float(np.average(part[actual_column], weights=weights)),
                "predicted": float(
                    np.average(part[prediction_column], weights=weights)
                ),
                "weight": float(weights.sum()),
                "n_rows": int(len(part)),
            }
        )
    return pd.DataFrame(rows)


def group_evaluation_table(
    frame: pd.DataFrame,
    group_columns: Sequence[str] = GROUP_COLS,
    actual_column: str = TARGET,
    prediction_column: str = "prediction",
    weight_column: str = WEIGHT,
    household_column: str = GROUP,
) -> pd.DataFrame:
    """Summarize weighted observed and predicted means for fixed group cells."""
    missing = set(group_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing grouping columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for keys, part in frame.groupby(
        list(group_columns), dropna=False, observed=True, sort=True
    ):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        weights = part[weight_column].to_numpy(dtype=float)
        if weights.sum() <= 0:
            continue
        row: dict[str, Any] = {
            name: value for name, value in zip(group_columns, key_values, strict=True)
        }
        row.update(
            {
                "mean_actual": float(np.average(part[actual_column], weights=weights)),
                "mean_predicted": float(
                    np.average(part[prediction_column], weights=weights)
                ),
                "weight_sum": float(weights.sum()),
                "n_rows": int(len(part)),
                "n_households": int(part[household_column].nunique()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def decile_evaluation_table(
    frame: pd.DataFrame,
    prediction_column: str = "prediction",
    ranking_column: str | None = None,
    actual_column: str = TARGET,
    weight_column: str = WEIGHT,
    household_column: str = GROUP,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Compare household means in deciles defined by one shared prediction rank."""
    households = household_evaluation_frame(
        frame,
        actual_column=actual_column,
        prediction_column=prediction_column,
        weight_column=weight_column,
        household_column=household_column,
    )
    if households.empty:
        return pd.DataFrame()
    ranking_column = ranking_column or prediction_column
    if ranking_column == prediction_column:
        households["rank_score"] = households["predicted"]
    else:
        ranking = household_evaluation_frame(
            frame,
            actual_column=actual_column,
            prediction_column=ranking_column,
            weight_column=weight_column,
            household_column=household_column,
        )
        households = households.merge(
            ranking[[household_column, "predicted"]].rename(
                columns={"predicted": "rank_score"}
            ),
            on=household_column,
            validate="one_to_one",
        )
    households["decile"] = (
        pd.qcut(households["rank_score"], q=n_deciles, labels=False, duplicates="drop")
        + 1
    )
    rows: list[dict[str, float | int | str]] = []
    for decile, part in households.groupby("decile", observed=True, sort=True):
        weights = part["weight"].to_numpy()
        rows.append(
            {
                "decile": int(decile),
                "mean_actual": float(np.average(part["actual"], weights=weights)),
                "mean_predicted": float(np.average(part["predicted"], weights=weights)),
                "weight_sum": float(weights.sum()),
                "n_households": int(len(part)),
                "n_rows": int(part["n_rows"].sum()),
                "decile_reference": ranking_column,
            }
        )
    return pd.DataFrame(rows)


def summarize_group_evaluation(
    frame: pd.DataFrame,
    groups: pd.DataFrame,
    actual_column: str = TARGET,
    prediction_column: str = "prediction",
    weight_column: str = WEIGHT,
    household_column: str = GROUP,
) -> dict[str, float | int]:
    """Return household-level R², group-level R², and group/household counts."""
    households = household_evaluation_frame(
        frame,
        actual_column=actual_column,
        prediction_column=prediction_column,
        weight_column=weight_column,
        household_column=household_column,
    )
    return {
        "household_weighted_r2": weighted_r2(
            households["actual"].to_numpy(),
            households["predicted"].to_numpy(),
            households["weight"].to_numpy(),
        ),
        "group_weighted_r2": weighted_r2(
            groups["mean_actual"].to_numpy(),
            groups["mean_predicted"].to_numpy(),
            groups["weight_sum"].to_numpy(),
        ),
        "n_groups": int(len(groups)),
        "n_households": int(len(households)),
    }


def plot_group_calibration(groups: pd.DataFrame, ax: Axes) -> None:
    """Compare observed and predicted means in demographic group cells."""
    lower = min(
        float(groups["mean_actual"].min()), float(groups["mean_predicted"].min())
    )
    upper = max(
        float(groups["mean_actual"].max()), float(groups["mean_predicted"].max())
    )
    padding = max((upper - lower) * 0.08, 0.01)
    limits = (max(0.0, lower - padding), min(1.0, upper + padding))
    ax.plot(
        limits, limits, linestyle="--", color="#666666", label="Perfect calibration"
    )
    colors = {"GLM": "#4C72B0", "LGBM": "#DD8452"}
    for model_name, part in groups.groupby("model", observed=True, sort=True):
        ax.scatter(
            part["mean_actual"],
            part["mean_predicted"],
            s=25 + 12 * np.sqrt(part["n_households"]),
            alpha=0.8,
            color=colors.get(str(model_name)),
            marker="o" if model_name == "GLM" else "s",
            label=str(model_name),
        )
    ax.set(
        title="Calibration across education × age groups",
        xlabel="Observed weighted mean equity share",
        ylabel="Predicted weighted mean equity share",
        xlim=limits,
        ylim=limits,
    )
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=7, ncol=2, markerscale=0.2)


def plot_decile_comparison(deciles: pd.DataFrame, ax: Axes) -> None:
    """Compare observed shares and both models' predictions in each decile."""
    pivot = deciles.pivot(index="decile", columns="model", values="mean_predicted")
    observed = (
        deciles.loc[deciles["model"].eq("LGBM"), ["decile", "mean_actual"]]
        .drop_duplicates("decile")
        .set_index("decile")["mean_actual"]
    )
    x = np.arange(len(pivot))
    width = 0.25
    ax.bar(
        x - width,
        observed.reindex(pivot.index),
        width,
        color="#777777",
        label="Observed",
    )
    ax.bar(
        x,
        pivot["GLM"],
        width,
        color="#4C72B0",
        label="GLM prediction",
    )
    ax.bar(
        x + width,
        pivot["LGBM"],
        width,
        color="#DD8452",
        label="LGBM prediction",
    )
    ax.set(
        title="Calibration by household prediction decile",
        xlabel="Household decile of LightGBM prediction",
        ylabel="Weighted mean equity share",
        xticks=x,
        xticklabels=pivot.index.astype(int),
        ylim=(
            0,
            min(
                1.0,
                max(
                    0.1,
                    float(deciles[["mean_actual", "mean_predicted"]].max().max())
                    * 1.15,
                ),
            ),
        ),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)


def plot_group_diagnostics(
    groups: pd.DataFrame, deciles: pd.DataFrame, output: Any, title: str
) -> None:
    """Save the two-panel group-calibration and decile comparison figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    plot_group_calibration(groups, axes[0])
    plot_decile_comparison(deciles, axes[1])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
