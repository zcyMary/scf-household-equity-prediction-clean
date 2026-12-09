"""Evaluate saved models once on the household holdout and create report figures."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from scf_equity.evaluation import (
    grouped_metrics,
    grouped_permutation_importance,
    household_bootstrap_deviance_difference,
    weighted_metrics,
)
from scf_equity.group_evaluation import (
    GROUP_COLS,
    add_age_band,
    decile_evaluation_table,
    group_evaluation_table,
    plot_group_diagnostics,
    summarize_group_evaluation,
)
from scf_equity.models import feature_columns
from scf_equity.paths import data_dir, models_dir, reports_dir
from scf_equity.plotting import (
    plot_calibration_comparison,
    plot_feature_importance,
    plot_ice_profiles,
    plot_lgbm_learning_curve,
    plot_lorenz,
    plot_pdp_and_ale,
)
from scf_equity.preprocessing import (
    GROUP,
    SEED,
    TARGET,
    TEST_SIZE,
    WEIGHT,
)
from scf_equity.settings import get_config
from scf_equity.splitting import household_holdout_indices

CONFIG = get_config()
EVALUATION_CONFIG = CONFIG["evaluation"]


def _income_groups(train: pd.Series, test: pd.Series) -> pd.Series:
    """Create test income quintiles using cut points estimated from training data."""
    _, edges = pd.qcut(train, q=5, retbins=True, duplicates="drop")
    edges[0], edges[-1] = -np.inf, np.inf
    labels = [f"Q{i + 1}" for i in range(len(edges) - 1)]
    return pd.cut(test, bins=edges, labels=labels, include_lowest=True).astype("string")


def main() -> None:
    """Compute final test metrics and reproducible calibration/explanation outputs."""
    frame = pd.read_parquet(data_dir() / "prepared_scf.parquet")
    numeric, categorical = feature_columns("main")
    X = frame[numeric + categorical]
    groups = frame[GROUP]
    weights = frame[WEIGHT].astype(float)
    train_idx, test_idx = household_holdout_indices(groups)
    if set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]):
        raise AssertionError("Evaluation split contains household leakage")
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    test = frame.iloc[test_idx].copy()
    pipelines = {
        name: joblib.load(models_dir() / f"{name.lower()}_main.joblib")
        for name in ("GLM", "LGBM")
    }
    # Some macOS OpenMP builds segfault during sparse LightGBM prediction when
    # they create an unrestricted worker pool; one worker is deterministic here.
    pipelines["LGBM"].named_steps["model"].set_params(n_jobs=1)
    test_predictions: dict[str, np.ndarray] = {
        name: pipeline.predict(X_test) for name, pipeline in pipelines.items()
    }
    training_households = frame.iloc[train_idx]
    rng = np.random.default_rng(SEED)
    household_ids = np.sort(training_households[GROUP].unique())
    selected_households = rng.choice(
        household_ids, size=min(30, len(household_ids)), replace=False
    )
    ice_rows = (
        training_households.loc[training_households[GROUP].isin(selected_households)]
        .groupby(GROUP, sort=True, observed=True)
        .head(1)
    )
    plot_ice_profiles(
        pipelines["LGBM"],
        X_train.loc[ice_rows.index],
        "ASSET",
        reports_dir() / "figures" / "ice_asset_lgbm.png",
        grid_reference=X_train["ASSET"],
    )
    metrics: list[dict[str, float | int | str]] = []
    for name, prediction in test_predictions.items():
        metrics.append(
            weighted_metrics(
                test[TARGET].to_numpy(),
                prediction,
                test[WEIGHT].to_numpy(),
                name,
                n_households=int(test[GROUP].nunique()),
            )
        )
    train_mean = np.average(
        frame.iloc[train_idx][TARGET], weights=weights.iloc[train_idx]
    )
    metrics.append(
        weighted_metrics(
            test[TARGET].to_numpy(),
            np.repeat(train_mean, len(test)),
            test[WEIGHT].to_numpy(),
            "Training weighted mean",
            n_households=int(test[GROUP].nunique()),
        )
    )
    year_means = (
        frame.iloc[train_idx]
        .groupby("YEAR", observed=True)
        .apply(
            lambda part: np.average(part[TARGET], weights=part[WEIGHT]),
            include_groups=False,
        )
    )
    year_prediction = test["YEAR"].map(year_means).fillna(train_mean).to_numpy()
    metrics.append(
        weighted_metrics(
            test[TARGET].to_numpy(),
            year_prediction,
            test[WEIGHT].to_numpy(),
            "Training year-specific mean",
            n_households=int(test[GROUP].nunique()),
        )
    )
    reports_dir().mkdir(parents=True, exist_ok=True)
    figure_dir = reports_dir() / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(reports_dir() / "metrics.csv", index=False)

    group_tables: list[pd.DataFrame] = []
    decile_tables: list[pd.DataFrame] = []
    group_summaries: list[dict[str, float | int | str]] = []
    group_base = test[[GROUP, "EDCL", "AGE", WEIGHT, TARGET]].copy()
    group_base["AGE_BAND"] = add_age_band(group_base["AGE"])
    decile_base = group_base.copy()
    for model_name, prediction in test_predictions.items():
        decile_base[f"PRED_{model_name}"] = prediction
    for model_name, prediction in test_predictions.items():
        group_frame = group_base.copy()
        group_frame["prediction"] = prediction
        group_table = group_evaluation_table(group_frame)
        decile_table = decile_evaluation_table(
            decile_base,
            prediction_column=f"PRED_{model_name}",
            ranking_column="PRED_LGBM",
        )
        summary: dict[str, float | int | str] = {
            "model": model_name,
            "group_columns": ",".join(GROUP_COLS),
            **summarize_group_evaluation(group_frame, group_table),
        }
        group_table.insert(0, "model", model_name)
        decile_table.insert(0, "model", model_name)
        group_tables.append(group_table)
        decile_tables.append(decile_table)
        group_summaries.append(summary)
    combined_groups = pd.concat(group_tables, ignore_index=True)
    combined_deciles = pd.concat(decile_tables, ignore_index=True)
    plot_group_diagnostics(
        combined_groups,
        combined_deciles,
        figure_dir / "group_diagnostics.png",
        title=(
            "Group predictions are close; the top decile is modestly underpredicted"
        ),
    )
    combined_groups.to_csv(reports_dir() / "group_metrics.csv", index=False)
    combined_deciles.to_csv(reports_dir() / "decile_metrics.csv", index=False)
    pd.DataFrame(group_summaries).to_csv(
        reports_dir() / "group_evaluation_summary.csv", index=False
    )

    plot_lorenz(
        test[TARGET].to_numpy(),
        test_predictions,
        test[WEIGHT].to_numpy(),
        figure_dir / "lorenz_gini.png",
        title="Both models rank households similarly, well above random",
    )

    test_frame = test[[GROUP, "YEAR", "INCOME", WEIGHT, TARGET]].copy()
    test_frame["INCOME_GROUP"] = _income_groups(
        frame.iloc[train_idx]["INCOME"], test["INCOME"]
    )
    calibration_tables = plot_calibration_comparison(
        test[TARGET].to_numpy(),
        test_predictions,
        test[WEIGHT].to_numpy(),
        figure_dir / "calibration_comparison.png",
        title="Both models are well calibrated across the prediction range",
    )
    for model_name, calibration in calibration_tables.items():
        prediction = test_predictions[model_name]
        test_frame[f"PRED_{model_name}"] = prediction
        calibration.to_csv(
            reports_dir() / f"calibration_{model_name.lower()}.csv", index=False
        )
    for model_name in test_predictions:
        prediction_column = f"PRED_{model_name}"
        yearly = grouped_metrics(
            test_frame,
            "YEAR",
            TARGET,
            prediction_column,
        )
        yearly["model"] = model_name
        yearly.to_csv(
            reports_dir() / f"yearly_metrics_{model_name.lower()}.csv", index=False
        )
        income = grouped_metrics(
            test_frame,
            "INCOME_GROUP",
            TARGET,
            prediction_column,
        )
        income["model"] = model_name
        income.to_csv(
            reports_dir() / f"income_group_metrics_{model_name.lower()}.csv",
            index=False,
        )

    importance_tables = [
        grouped_permutation_importance(
            pipeline,
            name,
            X_test,
            test[TARGET].to_numpy(),
            test[WEIGHT].to_numpy(),
            test[GROUP].to_numpy(),
            n_repeats=int(EVALUATION_CONFIG["permutation_repeats"]),
            random_state=SEED,
        )
        for name, pipeline in pipelines.items()
    ]
    importance = pd.concat(importance_tables, ignore_index=True).sort_values(
        ["model", "importance"], ascending=[True, False]
    )
    importance.to_csv(reports_dir() / "feature_importance.csv", index=False)
    plot_feature_importance(
        importance,
        figure_dir / "feature_importance.png",
        title="Assets rank highest under both models' permutation importance",
    )
    comparison = household_bootstrap_deviance_difference(
        test[TARGET].to_numpy(),
        test_predictions["GLM"],
        test_predictions["LGBM"],
        test[WEIGHT].to_numpy(),
        test[GROUP].to_numpy(),
        n_bootstrap=int(EVALUATION_CONFIG["household_bootstrap_replicates"]),
        random_state=SEED,
    )
    pd.DataFrame([comparison]).to_csv(
        reports_dir() / "model_comparison_bootstrap.csv", index=False
    )
    selected, ale_feature = plot_pdp_and_ale(
        pipelines,
        X_train,
        weights.iloc[train_idx].to_numpy(),
        importance,
        figure_dir,
        title=(
            "In the central wealth range GLM rises more; "
            "higher home equity lowers predictions"
        ),
    )
    history_path = reports_dir() / "lgbm_training_history.json"
    metadata_path = reports_dir() / "split_and_model_metadata.json"
    if history_path.exists() and metadata_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        training_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        monitor_best_round = int(
            training_metadata["lgbm_early_stopping"]["monitor_split_best_iteration"]
        )
        final_round = int(training_metadata["lgbm_final_estimators"])
        stopped_round = len(history["valid_0"]["cross_entropy"])
        plot_lgbm_learning_curve(
            history,
            monitor_best_round,
            figure_dir / "lgbm_learning_curve.png",
            title=(
                f"Monitor split best at {monitor_best_round}; final CV median "
                f"{final_round}; early stopping ends at {stopped_round}"
            ),
            final_iteration=final_round,
        )
    (reports_dir() / "evaluation_metadata.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "test_size_by_household": TEST_SIZE,
                "test_rows": int(len(test)),
                "test_households": int(test[GROUP].nunique()),
                "test_set_evaluated_once": True,
                "pdp_features_from_lgbm_importance": selected,
                "ale_feature": ale_feature,
                "weighted_metrics": True,
                "importance_method": "household-grouped test-set permutation",
                "importance_repeats": int(EVALUATION_CONFIG["permutation_repeats"]),
                "bootstrap_method": "paired household cluster bootstrap",
                "bootstrap_replicates": int(
                    EVALUATION_CONFIG["household_bootstrap_replicates"]
                ),
                "weighted_zero_share_full_sample": float(
                    np.average(frame[TARGET].eq(0), weights=frame[WEIGHT])
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
