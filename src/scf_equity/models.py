"""Leakage-safe preprocessors and score-logit model specifications."""

from __future__ import annotations

from typing import Literal, cast

from glum import GeneralizedLinearRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from scf_equity.feature_engineering import QuantileClipper, SignedLogTransformer
from scf_equity.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OPTIONAL_FEATURES,
    SEED,
)


def feature_columns(sample: str = "main") -> tuple[list[str], list[str]]:
    """Return numeric and categorical columns for the main or extension sample."""
    if sample not in {"main", "extension"}:
        raise ValueError("sample must be 'main' or 'extension'")
    numeric = list(NUMERIC_FEATURES)
    if sample == "extension":
        numeric += OPTIONAL_FEATURES
    return numeric, list(CATEGORICAL_FEATURES)


def make_preprocessor(
    model: Literal["GLM", "LGBM"], sample: str = "main"
) -> ColumnTransformer:
    """Build fold-fitted clipping, imputing, scaling, and one-hot preprocessing."""
    if model not in {"GLM", "LGBM"}:
        raise ValueError("model must be 'GLM' or 'LGBM'")
    numeric_features, categorical_features = feature_columns(sample)
    numeric_steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("signed_log", SignedLogTransformer()),
        ("clip", QuantileClipper(lower=0.005, upper=0.995)),
    ]
    if model == "GLM":
        numeric_steps.extend(
            [
                (
                    "splines",
                    SplineTransformer(
                        n_knots=5,
                        degree=3,
                        knots="quantile",
                        include_bias=False,
                        extrapolation="linear",
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant", fill_value="Missing", keep_empty_features=True
                ),
            ),
            (
                "encode",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


def make_estimator(model: Literal["GLM", "LGBM"], sample: str = "main") -> Pipeline:
    """Create a GLM or LightGBM score-logit pipeline with the common features."""
    preprocessor = make_preprocessor(model, sample)
    if model == "GLM":
        estimator = GeneralizedLinearRegressor(
            family="binomial",
            link="logit",
            alpha=0.01,
            l1_ratio=0.0,
            max_iter=250,
            random_state=SEED,
        )
    else:
        estimator = LGBMRegressor(
            objective="cross_entropy",
            metric="cross_entropy",
            n_estimators=1200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_weight=0.01,
            random_state=SEED,
            n_jobs=-1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def feature_names(pipeline: Pipeline) -> list[str]:
    """Return transformed model-feature names from a fitted pipeline."""
    transformer = pipeline.named_steps["preprocessor"]
    return cast(list[str], transformer.get_feature_names_out().tolist())
