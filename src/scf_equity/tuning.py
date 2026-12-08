"""Shared grouped cross-validation machinery for model hyperparameter search."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from scf_equity.evaluation import binomial_deviance
from scf_equity.preprocessing import SEED
from scf_equity.settings import get_config

CV_FOLDS = int(get_config()["cross_validation"]["folds"])

FoldFit = Callable[
    [
        dict[str, Any],
        pd.DataFrame,
        pd.Series,
        pd.Series,
        pd.Series,
        np.ndarray,
        np.ndarray,
    ],
    tuple[np.ndarray, int | None],
]


def tune_grouped_cv(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    weights: pd.Series,
    candidates: list[dict[str, Any]],
    fit_fold: FoldFit,
    n_splits: int = CV_FOLDS,
    random_state: int = SEED,
) -> tuple[dict[str, Any], int | None, pd.DataFrame]:
    """Score candidate parameters with pooled out-of-fold weighted deviance.

    ``fit_fold`` owns model-specific fitting (including nested early stopping),
    while this function owns the repeated GroupKFold bookkeeping and reporting.
    """
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    records: list[dict[str, Any]] = []
    for candidate_id, parameters in enumerate(candidates, start=1):
        actual_parts: list[np.ndarray] = []
        prediction_parts: list[np.ndarray] = []
        weight_parts: list[np.ndarray] = []
        fold_scores: list[float] = []
        effective_iterations: list[int] = []
        for fold, (train_idx, valid_idx) in enumerate(
            splitter.split(X, y, groups), start=1
        ):
            prediction, iterations = fit_fold(
                parameters, X, y, groups, weights, train_idx, valid_idx
            )
            actual = y.iloc[valid_idx].to_numpy()
            fold_weight = weights.iloc[valid_idx].to_numpy()
            if len(prediction) != len(valid_idx):
                raise ValueError("Fold predictor returned the wrong number of rows")
            score = binomial_deviance(actual, prediction, fold_weight)
            actual_parts.append(actual)
            prediction_parts.append(prediction)
            weight_parts.append(fold_weight)
            fold_scores.append(score)
            if iterations is not None:
                effective_iterations.append(iterations)
            details = f"weighted deviance {score:.5f}"
            if iterations is not None:
                details += f"; early-stop round {iterations}"
            print(
                f"{model_name} candidate {candidate_id}/{len(candidates)} "
                f"fold {fold}/{n_splits}: {details}",
                flush=True,
            )
        pooled = binomial_deviance(
            np.concatenate(actual_parts),
            np.concatenate(prediction_parts),
            np.concatenate(weight_parts),
        )
        records.append(
            {
                "model": model_name,
                "candidate": candidate_id,
                "weighted_cv_deviance": pooled,
                "fold_deviance_mean": float(np.mean(fold_scores)),
                "fold_deviance_sd": float(np.std(fold_scores, ddof=1)),
                "fold_scores": json.dumps(fold_scores),
                "effective_iterations": json.dumps(effective_iterations)
                if effective_iterations
                else "",
                "parameters": json.dumps(parameters, sort_keys=True),
            }
        )
    table = pd.DataFrame(records).sort_values("weighted_cv_deviance")
    winner = table.iloc[0]
    best_parameters = json.loads(winner["parameters"])
    rounds = json.loads(winner["effective_iterations"] or "[]")
    selected_rounds = int(np.median(rounds)) if rounds else None
    return best_parameters, selected_rounds, table
