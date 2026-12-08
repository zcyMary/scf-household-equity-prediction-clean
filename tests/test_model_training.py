"""Smoke tests for the nested LightGBM grouped-CV fitting path."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scf_equity.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@pytest.mark.filterwarnings("ignore:.*categorical.*:UserWarning")
def run_lgbm_fold_smoke() -> None:
    """Run a real tiny fold fit to check sparse one-hot eval inputs."""
    script_path = Path(__file__).parents[1] / "scripts" / "model_training.py"
    spec = importlib.util.spec_from_file_location("scf_model_training", script_path)
    assert spec is not None and spec.loader is not None
    model_training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model_training
    spec.loader.exec_module(model_training)

    model_training.N_SPLITS = 2
    model_training.MAX_BOOSTING_ROUNDS = 8
    model_training.EARLY_STOPPING_ROUNDS = 2

    n_households = 12
    groups = pd.Series(np.repeat(np.arange(n_households), 2))
    row = np.arange(len(groups))
    features = pd.DataFrame(
        {
            **{
                column: (row + offset).astype(float)
                for offset, column in enumerate(NUMERIC_FEATURES)
            },
            **{
                column: np.where(row % 2, "category_b", "category_a")
                for column in CATEGORICAL_FEATURES
            },
        }
    )
    target = pd.Series(np.where(row % 3 == 0, 0.0, np.where(row % 3 == 1, 0.4, 0.8)))
    weights = pd.Series(np.ones(len(groups), dtype=float))
    candidates = [
        {
            "learning_rate": 0.1,
            "num_leaves": 3,
            "min_child_weight": 0.001,
            "min_child_samples": 1,
            "colsample_bytree": 1.0,
            "reg_lambda": 0.1,
        }
    ]

    best, rounds, results = model_training._search_lgbm(
        features, target, groups, weights, candidates
    )

    assert best == candidates[0]
    assert rounds >= 1
    assert len(results) == 1
    assert np.isfinite(results["weighted_cv_deviance"].iloc[0])


def test_lgbm_grouped_search_fits_sparse_eval_data() -> None:
    """Run native LightGBM in a clean process to isolate its OpenMP runtime."""
    tests_dir = Path(__file__).parent
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_model_training import run_lgbm_fold_smoke; "
            "run_lgbm_fold_smoke()",
        ],
        cwd=tests_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, f"LightGBM smoke test failed:\n{result.stderr}"
