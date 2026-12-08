"""Evaluate saved models once on the household holdout and create report figures."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from scf_equity.evaluation import grouped_metrics, weighted_metrics
from scf_equity.models import feature_columns, feature_names
from scf_equity.paths import data_dir, models_dir, reports_dir
from scf_equity.plotting import (
    plot_calibration,
    plot_feature_importance,
    plot_pdp_and_ale,
)
from scf_equity.preprocessing import (
    GROUP,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    TEST_SIZE,
    WEIGHT,
)


def _base_feature_name(transformed_name: str) -> str:
    """Map one-hot or numeric pipeline names back to their source column."""
    cleaned = transformed_name.split("__", maxsplit=1)[-1]
    candidates = sorted(
        NUMERIC_FEATURES
        + [
            "YEAR",
            "HHSEX",
            "EDCL",
            "MARRIED",
            "RACECL4",
            "OCCAT1",
            "OCCAT2",
            "INDCAT",
            "LF",
            "HOUSECL",
            "HBUS",
            "RISK_TOLERANCE",
            "TURNDOWN",
            "LATE",
        ],
        key=len,
        reverse=True,
    )
    for candidate in candidates:
        if cleaned == candidate or cleaned.startswith(f"{candidate}_"):
            return candidate
    return cleaned


def _feature_importance(pipelines: dict[str, object]) -> pd.DataFrame:
    """Return grouped GLM absolute coefficients and LGBM gain shares."""
    rows: list[dict[str, float | str]] = []
    for model_name, pipeline in pipelines.items():
        names = feature_names(pipeline)
        estimator = pipeline.named_steps["model"]
        if model_name == "GLM":
            raw_values = np.abs(np.asarray(estimator.coef_)).ravel()
        else:
            raw_values = estimator.booster_.feature_importance(importance_type="gain")
        if len(names) != len(raw_values):
            raise ValueError(
                f"Feature names do not match fitted {model_name} coefficients"
            )
        grouped: dict[str, float] = {}
        for name, value in zip(names, raw_values, strict=True):
            base = _base_feature_name(name)
            grouped[base] = grouped.get(base, 0.0) + float(value)
        total = sum(grouped.values())
        if total <= 0:
            raise ValueError(f"{model_name} feature importance has zero total")
        rows.extend(
            {"model": model_name, "feature": feature, "importance": 100 * value / total}
            for feature, value in grouped.items()
        )
    return pd.DataFrame(rows).sort_values(
        ["model", "importance"], ascending=[True, False]
    )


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
    y = frame[TARGET]
    groups = frame[GROUP]
    weights = frame[WEIGHT].astype(float)
    train_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED).split(
            X, y, groups=groups
        )
    )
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

    test_frame = test[[GROUP, "YEAR", "INCOME", WEIGHT, TARGET]].copy()
    test_frame["INCOME_GROUP"] = _income_groups(
        frame.iloc[train_idx]["INCOME"], test["INCOME"]
    )
    for model_name, prediction in test_predictions.items():
        test_frame[f"PRED_{model_name}"] = prediction
        calibration = plot_calibration(
            test[TARGET].to_numpy(),
            prediction,
            test[WEIGHT].to_numpy(),
            model_name,
            figure_dir / f"calibration_{model_name.lower()}.png",
        )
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

    importance = _feature_importance(pipelines)
    importance.to_csv(reports_dir() / "feature_importance.csv", index=False)
    plot_feature_importance(importance, figure_dir / "feature_importance.png")
    selected, ale_feature = plot_pdp_and_ale(
        pipelines,
        X_train,
        weights.iloc[train_idx].to_numpy(),
        importance,
        figure_dir,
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
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
