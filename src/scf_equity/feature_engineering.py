"""Train-fitted scikit-learn transformers for SCF model feature processing."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class SignedLogTransformer(BaseEstimator, TransformerMixin):
    """Apply sign(x) * log(1 + abs(x)) while preserving shape and missing values."""

    def fit(
        self, X: np.ndarray | pd.DataFrame, y: object = None
    ) -> SignedLogTransformer:
        """Record feature names and width without estimating from validation data."""
        array = np.asarray(X, dtype=float)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2:
            raise ValueError("X must be a one- or two-dimensional array")
        self.n_features_in_ = array.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return signed log values; NaNs remain NaNs for later pipeline imputation."""
        check_is_fitted(self, "n_features_in_")
        array = np.asarray(X, dtype=float)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("X must be two-dimensional with the fitted feature width")
        return np.sign(array) * np.log1p(np.abs(array))

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return input column names, or generated names for array-only input."""
        check_is_fitted(self, "n_features_in_")
        if input_features is not None:
            names = np.asarray(input_features, dtype=object)
            if len(names) != self.n_features_in_:
                raise ValueError("input_features width does not match fitted input")
            return names
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_.copy()
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each numeric column to quantiles learned on the current training fold."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X: np.ndarray, y: object = None) -> QuantileClipper:
        """Learn column-wise limits using only the data passed to ``fit``."""
        if not 0 <= self.lower < self.upper <= 1:
            raise ValueError("Require 0 <= lower < upper <= 1")
        array = np.asarray(X, dtype=float)
        if array.ndim != 2:
            raise ValueError("X must be two-dimensional")
        self.n_features_in_ = array.shape[1]
        if np.isnan(array).all(axis=0).any():
            raise ValueError("Cannot fit the clipper on a fully missing feature")
        self.lower_bounds_ = np.nanquantile(array, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(array, self.upper, axis=0)
        if (
            not np.isfinite(self.lower_bounds_).all()
            or not np.isfinite(self.upper_bounds_).all()
        ):
            raise ValueError("Cannot fit the clipper on a fully missing feature")
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted limits and preserve the array shape."""
        check_is_fitted(self, ("lower_bounds_", "upper_bounds_"))
        array = np.asarray(X, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("X must be two-dimensional with the fitted feature width")
        return cast(np.ndarray, np.clip(array, self.lower_bounds_, self.upper_bounds_))

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Pass through input names for use in a ColumnTransformer pipeline."""
        check_is_fitted(self, "lower_bounds_")
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_.copy()
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
