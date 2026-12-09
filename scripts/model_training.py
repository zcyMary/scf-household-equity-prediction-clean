"""Household-grouped model search, split diagnostics, and final pipeline fitting."""

from __future__ import annotations

import json
from typing import Any, Literal, cast

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from scipy.stats import loguniform
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    ParameterSampler,
)
from sklearn.pipeline import Pipeline

from scf_equity.evaluation import binomial_deviance, weighted_metrics
from scf_equity.models import feature_columns, make_estimator, make_preprocessor
from scf_equity.paths import data_dir, models_dir, reports_dir
from scf_equity.plotting import (
    plot_glm_regularization_search,
    plot_lgbm_learning_curve,
)
from scf_equity.preprocessing import (
    GROUP,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    TEST_SIZE,
    WEIGHT,
)
from scf_equity.settings import get_config
from scf_equity.splitting import household_holdout_indices
from scf_equity.tuning import tune_grouped_cv

CONFIG = get_config()
CV_FOLDS = int(CONFIG["cross_validation"]["folds"])
INNER_VALIDATION_SIZE = float(CONFIG["lightgbm"]["inner_validation_size"])
MAX_BOOSTING_ROUNDS = int(CONFIG["lightgbm"]["maximum_boosting_rounds"])
EARLY_STOPPING_ROUNDS = int(CONFIG["lightgbm"]["early_stopping_patience"])


def _candidate_sets() -> dict[str, list[dict[str, Any]]]:
    """Create seeded GLM and LGBM candidates within documented search ranges."""
    glm_config = CONFIG["search"]["glm"]
    lgbm_config = CONFIG["search"]["lightgbm"]
    glm = list(
        ParameterSampler(
            {
                "model__alpha": loguniform(*glm_config["alpha_loguniform"]),
                "model__l1_ratio": glm_config["l1_ratio"],
            },
            n_iter=int(glm_config["iterations"]),
            random_state=SEED,
        )
    )
    lgbm = list(
        ParameterSampler(
            {
                "learning_rate": lgbm_config["learning_rate"],
                "num_leaves": lgbm_config["num_leaves"],
                "min_child_weight": loguniform(
                    *lgbm_config["min_child_weight_loguniform"]
                ),
                "min_child_samples": lgbm_config["min_child_samples"],
                "colsample_bytree": lgbm_config["colsample_bytree"],
                "reg_lambda": loguniform(*lgbm_config["reg_lambda_loguniform"]),
            },
            n_iter=int(lgbm_config["iterations"]),
            random_state=SEED,
        )
    )
    return {"GLM": glm, "LGBM": lgbm}


def _search_glm(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    weights: pd.Series,
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Tune fractional-logit regularisation using shared household GroupKFold."""

    def fit_fold(
        parameters: dict[str, Any],
        features: pd.DataFrame,
        target: pd.Series,
        family: pd.Series,
        sample_weight: pd.Series,
        train_idx: np.ndarray,
        valid_idx: np.ndarray,
    ) -> tuple[np.ndarray, None]:
        estimator = make_estimator("GLM")
        estimator.set_params(**parameters)
        estimator.fit(
            features.iloc[train_idx],
            target.iloc[train_idx],
            model__sample_weight=sample_weight.iloc[train_idx].to_numpy(),
        )
        return estimator.predict(features.iloc[valid_idx]), None

    best, _, table = tune_grouped_cv(
        "GLM", X, y, groups, weights, candidates, fit_fold, n_splits=CV_FOLDS
    )
    return best, table


def _search_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    weights: pd.Series,
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], int, pd.DataFrame]:
    """Tune LightGBM with early stopping nested inside each outer CV fold."""

    def fit_fold(
        parameters: dict[str, Any],
        features: pd.DataFrame,
        target: pd.Series,
        family: pd.Series,
        sample_weight: pd.Series,
        outer_train: np.ndarray,
        outer_valid: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        X_outer = features.iloc[outer_train]
        y_outer = target.iloc[outer_train]
        family_outer = family.iloc[outer_train]
        weight_outer = sample_weight.iloc[outer_train]
        inner_split = GroupShuffleSplit(
            n_splits=1, test_size=INNER_VALIDATION_SIZE, random_state=SEED
        )
        inner_train, inner_valid = next(
            inner_split.split(X_outer, y_outer, groups=family_outer)
        )
        preprocessor = make_preprocessor("LGBM")
        X_inner_train = preprocessor.fit_transform(X_outer.iloc[inner_train])
        X_inner_valid = preprocessor.transform(X_outer.iloc[inner_valid])
        X_outer_valid = preprocessor.transform(features.iloc[outer_valid])
        estimator = LGBMRegressor(
            objective="cross_entropy",
            metric="cross_entropy",
            n_estimators=MAX_BOOSTING_ROUNDS,
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            **parameters,
        )
        estimator.fit(
            X_inner_train,
            y_outer.iloc[inner_train],
            sample_weight=weight_outer.iloc[inner_train],
            eval_X=(X_inner_valid,),
            eval_y=(y_outer.iloc[inner_valid],),
            eval_sample_weight=[weight_outer.iloc[inner_valid]],
            callbacks=[
                early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                log_evaluation(0),
            ],
        )
        return (
            cast(np.ndarray, estimator.predict(X_outer_valid)),
            int(estimator.best_iteration_ or estimator.n_estimators),
        )

    best, rounds, table = tune_grouped_cv(
        "LGBM", X, y, groups, weights, candidates, fit_fold, n_splits=CV_FOLDS
    )
    if rounds is None:
        raise AssertionError("LightGBM search did not record early-stopping rounds")
    return best, rounds, table


def _split_comparison(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    weights: pd.Series,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    """Compare row-wise and household-group CV using the same fixed GLM setup."""
    results: list[dict[str, float | int | str]] = []
    splitters = {
        "Random row KFold (implicates can overlap)": KFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=SEED
        ),
        "Household GroupKFold (family-separated)": GroupKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=SEED
        ),
    }
    for name, splitter in splitters.items():
        actual_parts: list[np.ndarray] = []
        prediction_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        fold_values: list[float] = []
        split_iter = (
            splitter.split(X, y, groups)
            if isinstance(splitter, GroupKFold)
            else splitter.split(X, y)
        )
        for train_idx, valid_idx in split_iter:
            estimator = make_estimator("GLM")
            estimator.set_params(**parameters)
            estimator.fit(
                X.iloc[train_idx],
                y.iloc[train_idx],
                model__sample_weight=weights.iloc[train_idx].to_numpy(),
            )
            actual = y.iloc[valid_idx].to_numpy()
            predicted = estimator.predict(X.iloc[valid_idx])
            fold_weights = weights.iloc[valid_idx].to_numpy()
            fold_values.append(binomial_deviance(actual, predicted, fold_weights))
            actual_parts.append(actual)
            prediction_parts.append(predicted)
            weight_parts.append(fold_weights)
        results.append(
            {
                "split": name,
                "pooled_weighted_deviance": binomial_deviance(
                    np.concatenate(actual_parts),
                    np.concatenate(prediction_parts),
                    np.concatenate(weight_parts),
                ),
                "mean_fold_deviance": float(np.mean(fold_values)),
                "fold_deviance_sd": float(np.std(fold_values, ddof=1)),
                "fold_scores": json.dumps(fold_values),
            }
        )
    return pd.DataFrame(results)


def _fit_and_save(
    model_name: Literal["GLM", "LGBM"],
    X: pd.DataFrame,
    y: pd.Series,
    weights: pd.Series,
    parameters: dict[str, Any],
    sample: str,
    iterations: int | None = None,
    feature_sample: str | None = None,
) -> Pipeline:
    """Fit a selected model pipeline to all permitted training rows and save it."""
    pipeline = make_estimator(model_name, sample=feature_sample or sample)
    # GLM search keys already target the nested pipeline step; LightGBM search
    # returns native estimator keys, so qualify those before setting parameters.
    qualified = {
        key if "__" in key else f"model__{key}": value
        for key, value in parameters.items()
    }
    pipeline.set_params(**qualified)
    if model_name == "LGBM" and iterations is not None:
        pipeline.set_params(model__n_estimators=iterations)
    pipeline.fit(X, y, model__sample_weight=weights.to_numpy())
    filename = f"{model_name.lower()}_{sample}.joblib"
    joblib.dump(pipeline, models_dir() / filename, compress=3)
    return pipeline


def _monitor_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    weights: pd.Series,
    parameters: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Select final boosting rounds and record metrics on a train-only group split."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=INNER_VALIDATION_SIZE, random_state=SEED
    )
    fit_idx, valid_idx = next(splitter.split(X, y, groups=groups))
    preprocessor = make_preprocessor("LGBM")
    fit_X = preprocessor.fit_transform(X.iloc[fit_idx])
    valid_X = preprocessor.transform(X.iloc[valid_idx])
    estimator = LGBMRegressor(
        objective="cross_entropy",
        metric="cross_entropy",
        n_estimators=MAX_BOOSTING_ROUNDS,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        **parameters,
    )
    estimator.fit(
        fit_X,
        y.iloc[fit_idx],
        sample_weight=weights.iloc[fit_idx],
        eval_X=(valid_X,),
        eval_y=(y.iloc[valid_idx],),
        eval_sample_weight=[weights.iloc[valid_idx]],
        callbacks=[
            early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            log_evaluation(0),
        ],
    )
    history = estimator.evals_result_
    best_iteration = int(estimator.best_iteration_ or estimator.n_estimators)
    fit_y = y.iloc[fit_idx].to_numpy(dtype=float)
    fit_weight = weights.iloc[fit_idx].to_numpy(dtype=float)
    training_curve: list[float] = []
    for iteration in range(1, best_iteration + 1):
        fit_prediction = np.clip(
            estimator.booster_.predict(fit_X, num_iteration=iteration),
            1e-8,
            1 - 1e-8,
        )
        loss = -(
            fit_y * np.log(fit_prediction) + (1 - fit_y) * np.log(1 - fit_prediction)
        )
        training_curve.append(float(np.average(loss, weights=fit_weight)))
    history = {
        "training": {"cross_entropy": training_curve},
        "valid_0": history["valid_0"],
    }
    return best_iteration, history


def main() -> None:
    """Tune on household training groups, refit, and save all model artifacts."""
    frame = pd.read_parquet(data_dir() / "prepared_scf.parquet")
    numeric, categorical = feature_columns("main")
    X = frame[numeric + categorical]
    y = frame[TARGET]
    groups = frame[GROUP]
    weights = frame[WEIGHT].astype(float)
    train_idx, test_idx = household_holdout_indices(groups)
    X_train, y_train = (
        X.iloc[train_idx].reset_index(drop=True),
        y.iloc[train_idx].reset_index(drop=True),
    )
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    weights_train = weights.iloc[train_idx].reset_index(drop=True)
    train_groups = set(groups_train.unique())
    test_groups = set(groups.iloc[test_idx].unique())
    if train_groups & test_groups:
        raise AssertionError("Household IDs overlap between train and test")

    models_dir().mkdir(parents=True, exist_ok=True)
    reports_dir().mkdir(parents=True, exist_ok=True)
    candidates = _candidate_sets()
    glm_parameters, glm_cv = _search_glm(
        X_train, y_train, groups_train, weights_train, candidates["GLM"]
    )
    lgbm_parameters, lgbm_rounds, lgbm_cv = _search_lgbm(
        X_train, y_train, groups_train, weights_train, candidates["LGBM"]
    )
    lgbm_monitor_rounds, lgbm_history = _monitor_lgbm(
        X_train, y_train, groups_train, weights_train, lgbm_parameters
    )
    # The outer household GroupKFold early-stopping median is more stable than
    # selecting the final round from one additional random 90/10 split.
    lgbm_final_rounds = lgbm_rounds
    (reports_dir() / "lgbm_training_history.json").write_text(
        json.dumps(lgbm_history, indent=2) + "\n", encoding="utf-8"
    )
    plot_lgbm_learning_curve(
        lgbm_history,
        lgbm_monitor_rounds,
        reports_dir() / "figures" / "lgbm_learning_curve.png",
        title=(
            f"Monitor split best at {lgbm_monitor_rounds}; final CV median "
            f"{lgbm_final_rounds}; early stopping ends at "
            f"{len(lgbm_history['valid_0']['cross_entropy'])}"
        ),
        final_iteration=lgbm_final_rounds,
    )
    search_results = pd.concat([glm_cv, lgbm_cv], ignore_index=True)
    search_results.to_csv(reports_dir() / "cv_search_results.csv", index=False)
    plot_glm_regularization_search(
        search_results, reports_dir() / "figures" / "glm_regularization_search.png"
    )
    cv_metrics = (
        search_results.sort_values("weighted_cv_deviance")
        .groupby("model", as_index=False)
        .first()[
            [
                "model",
                "weighted_cv_deviance",
                "fold_deviance_mean",
                "fold_deviance_sd",
                "parameters",
                "effective_iterations",
            ]
        ]
    )
    cv_metrics.to_csv(reports_dir() / "cv_metrics.csv", index=False)

    print(
        "Running the split-leakage comparison on the training sample only.", flush=True
    )
    split_comparison = _split_comparison(
        X_train, y_train, groups_train, weights_train, glm_parameters
    )
    split_comparison.to_csv(reports_dir() / "split_leakage_comparison.csv", index=False)

    selected_parameters = {"GLM": glm_parameters, "LGBM": lgbm_parameters}
    iterations_by_model = {"GLM": None, "LGBM": lgbm_final_rounds}
    for model_name in ("GLM", "LGBM"):
        print(f"Refitting {model_name} on all training households.", flush=True)
        _fit_and_save(
            model_name,
            X_train,
            y_train,
            weights_train,
            selected_parameters[model_name],
            sample="main",
            iterations=iterations_by_model[model_name],
        )

    # Financial literacy and self-rated knowledge are added only in the 2016-2022
    # extension sample, where the source documentation shows valid values.
    recent = frame.loc[frame["YEAR"].ge(2016)].copy().reset_index(drop=True)
    recent_numeric, recent_categorical = feature_columns("extension")
    X_recent = recent[recent_numeric + recent_categorical]
    recent_train = np.flatnonzero(recent[GROUP].isin(train_groups).to_numpy())
    recent_test = np.flatnonzero(recent[GROUP].isin(test_groups).to_numpy())
    if set(recent[GROUP].iloc[recent_train]) & set(recent[GROUP].iloc[recent_test]):
        raise AssertionError("Extension split contains household leakage")
    if len(recent_train) + len(recent_test) != len(recent):
        raise AssertionError("Extension rows do not match the main household split")
    extension_rows: list[dict[str, Any]] = []
    for model_name in ("GLM", "LGBM"):
        for sample_name, feature_frame in (
            ("base_2016_2022", recent[NUMERIC_FEATURES + categorical]),
            ("knowledge_2016_2022", X_recent),
        ):
            fit_X = feature_frame.iloc[recent_train]
            fit_y = recent[TARGET].iloc[recent_train]
            fit_w = recent[WEIGHT].iloc[recent_train]
            test_X = feature_frame.iloc[recent_test]
            model_parameters = selected_parameters[model_name]
            pipeline = _fit_and_save(
                cast(Literal["GLM", "LGBM"], model_name),
                fit_X,
                fit_y,
                fit_w,
                model_parameters,
                sample=sample_name,
                iterations=iterations_by_model[model_name],
                feature_sample="main"
                if sample_name == "base_2016_2022"
                else "extension",
            )
            prediction = pipeline.predict(test_X)
            metric = weighted_metrics(
                recent[TARGET].iloc[recent_test].to_numpy(),
                prediction,
                recent[WEIGHT].iloc[recent_test].to_numpy(),
                model_name,
                n_households=int(recent[GROUP].iloc[recent_test].nunique()),
            )
            metric["sample"] = sample_name
            metric["years"] = "2016-2022"
            extension_rows.append(metric)
    pd.DataFrame(extension_rows).to_csv(
        reports_dir() / "knowledge_extension_metrics.csv", index=False
    )

    metadata = {
        "seed": SEED,
        "test_size_by_household": TEST_SIZE,
        "cv_splitter": (
            f"GroupKFold(n_splits={CV_FOLDS}, shuffle=True, random_state=SEED)"
        ),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_households": int(len(train_groups)),
        "test_households": int(len(test_groups)),
        "train_test_household_intersection": 0,
        "main_model_parameters": selected_parameters,
        "config": CONFIG,
        "lgbm_cv_median_best_estimators": lgbm_rounds,
        "lgbm_final_estimators": lgbm_final_rounds,
        "lgbm_final_iteration_selection": (
            "median of the five outer household GroupKFold early-stopping rounds"
        ),
        "lgbm_early_stopping": {
            "maximum_rounds": MAX_BOOSTING_ROUNDS,
            "patience": EARLY_STOPPING_ROUNDS,
            "validation_groups_fraction_of_outer_train": INNER_VALIDATION_SIZE,
            "validation_source": (
                "inner household-group split within training households; "
                "test households excluded"
            ),
            "monitor_split_best_iteration": lgbm_monitor_rounds,
            "stopped_round": len(lgbm_history["valid_0"]["cross_entropy"]),
        },
        "test_set_used_for_tuning": False,
    }
    (reports_dir() / "split_and_model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Done. Main training rows={len(train_idx):,}; "
        f"held-out rows={len(test_idx):,}; "
        f"households={len(train_groups):,}/{len(test_groups):,}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
