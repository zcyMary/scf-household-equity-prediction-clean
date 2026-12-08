"""Edge-case and pipeline checks for the custom SCF feature transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scf_equity.feature_engineering import QuantileClipper, SignedLogTransformer


@pytest.mark.parametrize(
    ("value", "expected"),
    [(9.0, np.log1p(9.0)), (-9.0, -np.log1p(9.0)), (0.0, 0.0), (1.0, np.log(2.0))],
)
def test_signed_log_handles_positive_negative_zero_and_constant(
    value: float, expected: float
) -> None:
    """The signed-log map is odd, finite for constants, and zero preserving."""
    transformer = SignedLogTransformer().fit(np.array([[value], [value]]))
    result = transformer.transform(np.array([[value], [value]]))
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result[:, 0], [expected, expected])


def test_signed_log_preserves_missing_values_and_dataframe_feature_names() -> None:
    """NaNs remain available for a later imputer, and DataFrame names pass through."""
    data = pd.DataFrame({"wealth": [-10.0, np.nan, 10.0]})
    transformer = SignedLogTransformer().fit(data)
    transformed = transformer.transform(data)
    assert transformed.shape == data.shape
    assert np.isnan(transformed[1, 0])
    assert transformer.get_feature_names_out().tolist() == ["wealth"]


def test_signed_log_requires_fit_and_rejects_changed_width() -> None:
    """The transformer reports misuse clearly instead of silently changing shape."""
    with pytest.raises(NotFittedError):
        SignedLogTransformer().transform(np.ones((2, 1)))
    fitted = SignedLogTransformer().fit(np.ones((3, 2)))
    with pytest.raises(ValueError, match="feature width"):
        fitted.transform(np.ones((3, 1)))


def test_quantile_clipper_learns_only_training_limits() -> None:
    """An extreme holdout value is clipped using training-fold quantiles."""
    train = np.arange(101, dtype=float).reshape(-1, 1)
    test = np.array([[-1_000.0], [1_000.0]])
    clipper = QuantileClipper(lower=0.1, upper=0.9).fit(train)
    result = clipper.transform(test)
    assert result[0, 0] == pytest.approx(np.quantile(train[:, 0], 0.1))
    assert result[1, 0] == pytest.approx(np.quantile(train[:, 0], 0.9))


def test_transformers_clone_and_work_inside_pipeline() -> None:
    """Both estimators satisfy sklearn cloning and ordinary Pipeline behaviour."""
    pipeline = Pipeline(
        [
            ("log", SignedLogTransformer()),
            ("clip", QuantileClipper()),
            ("scale", StandardScaler()),
        ]
    )
    cloned = clone(pipeline)
    values = pd.DataFrame({"assets": [0.0, 1.0, 10.0, 1_000.0]})
    actual = cloned.fit_transform(values)
    assert actual.shape == (4, 1)
    assert np.isfinite(actual).all()


def test_quantile_clipper_rejects_invalid_bounds_and_all_missing_column() -> None:
    """Invalid quantile settings and an unlearnable feature fail early."""
    with pytest.raises(ValueError, match="Require"):
        QuantileClipper(lower=0.8, upper=0.2).fit(np.ones((4, 1)))
    with pytest.raises(ValueError, match="fully missing"):
        QuantileClipper().fit(np.full((4, 1), np.nan))
