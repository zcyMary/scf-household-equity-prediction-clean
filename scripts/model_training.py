"""Household-grouped model search, split diagnostics, and final pipeline fitting."""

from __future__ import annotations

import json
from statistics import median
from typing import Any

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

from scf_equity.evaluation import binomial_deviance
from scf_equity.models import feature_columns, make_estimator, make_preprocessor
from scf_equity.paths import data_dir, models_dir, reports_dir
from scf_equity.preprocessing import (
    GROUP,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    TEST_SIZE,
    WEIGHT,
)

N_SPLITS = 5
INNER_VALIDATION_SIZE = 0.10
MAX_BOOSTING_ROUNDS = 1_500
EARLY_STOPPING_ROUNDS = 100
GLM_SEARCH_ITERATIONS = 12
LGBM_SEARCH_ITERATIONS = 12


def _candidate_sets() -> dict[str, list[dict[str, Any]]]:
    """Create seeded GLM and LGBM tuning candidates within guide ranges."""
    glm = list(
        ParameterSampler(
            {
                "model__alpha": loguniform(1e-4, 1.0),
                "model__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
            },
            n_iter=GLM_SEARCH_ITERATIONS,
            random_state=SEED,
        )
    )
    lgbm = list(
        ParameterSampler(
            {
                "learning_rate": [0.03, 0.05, 0.08, 0.1],
                "num_leaves": [15, 31, 63, 127],
                "min_child_weight": loguniform(1e-3, 10.0),
                "min_child_samples": [30, 60, 100, 150],
                "colsample_bytree": [0.75, 0.9, 1.0],
                "reg_lambda": loguniform(1e-3, 10.0),
            },
            n_iter=LGBM_SEARCH_ITERATIONS,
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
    """Tune fractional-logit regularisation using weighted household GroupKFold."""
    splitter = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    records: list[dict[str, Any]] = []
    for candidate_id, parameters in enumerate(candidates, start=1):
        actual_parts: list[np.ndarray] = []
        prediction_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        fold_scores: list[float] = []
        for fold, (train_idx, valid_idx) in enumerate(
            splitter.split(X, y, groups), start=1
        ):
            estimator = make_estimator("GLM")
            estimator.set_params(**parameters)
            estimator.fit(
                X.iloc[train_idx],
                y.iloc[train_idx],
                model__sample_weight=weights.iloc[train_idx].to_numpy(),
            )
            actual = y.iloc[valid_idx].to_numpy()
            predicted = estimator.predict(X.iloc[valid_idx])
            fold_weight = weights.iloc[valid_idx].to_numpy()
            fold_score = binomial_deviance(actual, predicted, fold_weight)
            actual_parts.append(actual)
            prediction_parts.append(predicted)
            weight_parts.append(fold_weight)
            fold_scores.append(fold_score)
            print(
                f"GLM candidate {candidate_id}/{len(candidates)} "
                f"fold {fold}/{N_SPLITS}: "
                f"weighted deviance {fold_score:.5f}",
                flush=True,
            )
        pooled = binomial_deviance(
            np.concatenate(actual_parts),
            np.concatenate(prediction_parts),
            np.concatenate(weight_parts),
        )
        records.append(
            {
                "model": "GLM",
                "candidate": candidate_id,
                "weighted_cv_deviance": pooled,
                "fold_deviance_mean": float(np.mean(fold_scores)),
                "fold_deviance_sd": float(np.std(fold_scores, ddof=1)),
                "fold_scores": json.dumps(fold_scores),
                "effective_iterations": "",
                "parameters": json.dumps(parameters, sort_keys=True),
            }
        )
    table = pd.DataFrame(records).sort_values("weighted_cv_deviance")
    best = json.loads(table.iloc[0]["parameters"])
    return best, table


def _search_lgbm(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    weights: pd.Series,
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], int, pd.DataFrame]:
    """Tune LightGBM while keeping early stopping inside each outer training fold."""
    splitter = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    records: list[dict[str, Any]] = []
    for candidate_id, parameters in enumerate(candidates, start=1):
        actual_parts: list[np.ndarray] = []
        prediction_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        fold_scores: list[float] = []
        best_iterations: list[int] = []
        for fold, (outer_train, outer_valid) in enumerate(
            splitter.split(X, y, groups), start=1
        ):
            X_outer = X.iloc[outer_train]
            y_outer = y.iloc[outer_train]
            group_outer = groups.iloc[outer_train]
            w_outer = weights.iloc[outer_train]
            inner_split = GroupShuffleSplit(
                n_splits=1, test_size=INNER_VALIDATION_SIZE, random_state=SEED
            )
            inner_train, inner_valid = next(
                inner_split.split(X_outer, y_outer, groups=group_outer)
            )
            preprocessor = make_preprocessor("LGBM")
            X_inner_train = preprocessor.fit_transform(X_outer.iloc[inner_train])
            X_inner_valid = preprocessor.transform(X_outer.iloc[inner_valid])
            X_outer_valid = preprocessor.transform(X.iloc[outer_valid])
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
                sample_weight=w_outer.iloc[inner_train],
                eval_set=[(X_inner_valid, y_outer.iloc[inner_valid])],
                eval_sample_weight=[w_outer.iloc[inner_valid]],
                callbacks=[
                    early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                    log_evaluation(0),
                ],
            )
            actual = y.iloc[outer_valid].to_numpy()
            predicted = estimator.predict(X_outer_valid)
            fold_weight = weights.iloc[outer_valid].to_numpy()
            fold_score = binomial_deviance(actual, predicted, fold_weight)
            actual_parts.append(actual)
            prediction_parts.append(predicted)
            weight_parts.append(fold_weight)
            fold_scores.append(fold_score)
            best_iterations.append(
                int(estimator.best_iteration_ or estimator.n_estimators)
            )
            print(
                f"LGBM candidate {candidate_id}/{len(candidates)} "
                f"fold {fold}/{N_SPLITS}: "
                f"weighted deviance {fold_score:.5f}; "
                f"early-stop round {best_iterations[-1]}",
                flush=True,
            )
        pooled = binomial_deviance(
            np.concatenate(actual_parts),
            np.concatenate(prediction_parts),
            np.concatenate(weight_parts),
        )
        records.append(
            {
                "model": "LGBM",
                "candidate": candidate_id,
                "weighted_cv_deviance": pooled,
                "fold_deviance_mean": float(np.mean(fold_scores)),
                "fold_deviance_sd": float(np.std(fold_scores, ddof=1)),
                "fold_scores": json.dumps(fold_scores),
                "effective_iterations": json.dumps(best_iterations),
                "parameters": json.dumps(parameters, sort_keys=True),
            }
        )
    table = pd.DataFrame(records).sort_values("weighted_cv_deviance")
    winner = table.iloc[0]
    best_parameters = json.loads(winner["parameters"])
    selected_rounds = int(median(json.loads(winner["effective_iterations"])))
    return best_parameters, selected_rounds, table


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
            n_splits=N_SPLITS, shuffle=True, random_state=SEED
        ),
        "Household GroupKFold (family-separated)": GroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=SEED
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
    model_name: str,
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


def main() -> None:
    """Tune on household training groups, refit, and save all model artifacts."""
    frame = pd.read_parquet(data_dir() / "prepared_scf.parquet")
    numeric, categorical = feature_columns("main")
    X = frame[numeric + categorical]
    y = frame[TARGET]
    groups = frame[GROUP]
    weights = frame[WEIGHT].astype(float)
    holdout_splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=SEED
    )
    train_idx, test_idx = next(holdout_splitter.split(X, y, groups=groups))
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
    search_results = pd.concat([glm_cv, lgbm_cv], ignore_index=True)
    search_results.to_csv(reports_dir() / "cv_search_results.csv", index=False)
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
    iterations_by_model = {"GLM": None, "LGBM": lgbm_rounds}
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
                model_name,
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
            from scf_equity.evaluation import weighted_metrics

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
        "cv_splitter": "GroupKFold(n_splits=5, shuffle=True, random_state=SEED)",
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_households": int(len(train_groups)),
        "test_households": int(len(test_groups)),
        "train_test_household_intersection": 0,
        "main_model_parameters": selected_parameters,
        "lgbm_final_estimators": lgbm_rounds,
        "lgbm_early_stopping": {
            "maximum_rounds": MAX_BOOSTING_ROUNDS,
            "patience": EARLY_STOPPING_ROUNDS,
            "validation_groups_fraction_of_outer_train": INNER_VALIDATION_SIZE,
            "validation_source": (
                "inner household-group split within each CV training fold"
            ),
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
