# Household equity allocation in the Survey of Consumer Finances

This project examines which household characteristics are associated with the share of financial assets invested in equity. It compares a fractional-response binomial-logit GLM with LightGBM using the Federal Reserve Board's SCF summary extract.

## Results

The final models were evaluated once on the held-out 20% of household groups: 55,628 implicate rows from 11,134 households. Lower weighted binomial deviance is better. Both fitted models outperform the training-mean baselines on the held-out sample.

| Model | Weighted binomial deviance | Weighted MAE | Weighted RMSE | Calibration bias |
| --- | ---: | ---: | ---: | ---: |
| Fractional-logit GLM | 0.9140 | 0.1901 | 0.2555 | 0.0031 |
| LightGBM | **0.9054** | **0.1871** | **0.2526** | 0.0027 |
| Training weighted-mean baseline | 1.0813 | 0.2594 | 0.3048 | 0.0000 |
| Training year-specific-mean baseline | 1.0664 | 0.2539 | 0.3007 | 0.0001 |

A paired household-cluster bootstrap estimates the LightGBM-minus-GLM deviance difference as **−0.0086**, with a 95% interval **[−0.0114, −0.0060]** over 1,000 replicates. The model comparison and all metric columns are in [`reports/metrics.csv`](reports/metrics.csv) and [`reports/model_comparison_bootstrap.csv`](reports/model_comparison_bootstrap.csv). To regenerate the test metrics and figures, run `python scripts/evaluate.py` after training.

### Calibration on the held-out households

| Fractional-logit GLM | LightGBM |
| --- | --- |
| ![GLM calibration plot comparing predicted and observed equity shares on held-out households](reports/figures/calibration_glm.png) | ![LightGBM calibration plot comparing predicted and observed equity shares on held-out households](reports/figures/calibration_lgbm.png) |

### Shared test-set feature importance

![Household-block permutation importance for GLM and LightGBM, measured by the increase in weighted binomial deviance](reports/figures/feature_importance.png)

### Partial dependence

![Partial dependence for the five leading LightGBM features, with category labels and numerical feature values](reports/figures/partial_dependence.png)

## Repository structure

```text
scf-household-equity-prediction/
├── data/raw/                     # pinned Federal Reserve source ZIP archives
├── data/                         # prepared parquet is generated locally
├── models/                       # fitted pipelines are ignored
├── notebooks/eda_cleaning.ipynb  # EDA and documented cleaning decisions
├── reports/                      # audit, CV, test metrics, figures, report outputs
├── scripts/                      # preparation, fitting, evaluation, report build
├── src/scf_equity/               # installable package
├── tests/                        # cleaning, metrics, loading, split, and transformer tests
├── .pre-commit-config.yaml
├── .github/workflows/ci.yml      # pre-commit and pytest on pushes and pull requests
├── environment.yml
└── pyproject.toml
```

All project paths are resolved from `pyproject.toml`; no machine-specific absolute paths are embedded in the package.

## Quick start

Python 3.12, Git, `curl`, and Conda/Mamba are required. From the repository root:

```bash
conda env create -f environment.yml
conda activate scf-household-equity
python -m pip install -e ".[dev]"
python scripts/prepare_data.py
jupyter lab notebooks/eda_cleaning.ipynb
jupyter nbconvert --to html --execute notebooks/eda_cleaning.ipynb \
  --output eda_cleaning.html --output-dir reports
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python scripts/model_training.py
python scripts/evaluate.py
pytest
pre-commit run --all-files
```

The 12 public summary-extract ZIP files and their SHA-256 manifest are included under `data/raw/`, so `prepare_data.py` uses the pinned local files without network access. The loader checks each archive against the manifest and checks its annual row count against the archived snapshot. If an archive is missing, the loader can download it from the Federal Reserve; a newly downloaded file that does not match the pinned manifest must be reviewed as a new data snapshot before use. `data/prepared_scf.parquet` is regenerated locally by `prepare_data.py`. The pipeline stores trained model files in `models/`; the prepared table, model binaries, and row-level test predictions are excluded from Git. Summary audit, tuning, evaluation tables, and figures are retained under `reports/`.

## Data and scale

Source: [Federal Reserve Board, Survey of Consumer Finances](https://www.federalreserve.gov/econres/scfindex.htm). The repository pins the annual public summary-extract ZIP archives for the 12 triennial survey waves from 1989 through 2022; they are also published at `https://www.federalreserve.gov/econres/files/scfp{year}excel.zip`. The archived snapshot has 290,740 implicate rows across 58,148 families. Family IDs are `XX1` in 1989 and `YY1` in subsequent waves; `X1`/`Y1` distinguish implicate records. A year-prefixed family ID creates a unique household group.

The dollar scale is identified from the Federal Reserve's [historical SCF chart documentation for 1989–2022](https://www.federalreserve.gov/econres/scf/dataviz/scf/chart/index.html), which states that dollar estimates are in 2022 dollars. The current SCF index describes newer summary extracts in 2025 dollars; those are a different data vintage. `reports/data_metadata.json` records the pinned archive hashes and a 1989 weighted-median diagnostic computed from the raw file. The diagnostic is not used to establish the dollar scale. The 18–95 age cleaning interval is an analyst-defined plausibility filter, not a range prescribed by a course document. Hashes detect local changes and identify this project's snapshot; they are not Federal Reserve digital signatures.

SCF has five implicates per family and the supplied `WGT` already reflects the implicate adjustment. The code uses `WGT` as supplied in model fitting and weighted metrics. It does not divide weights by five a second time. These predictive metrics do not reproduce the SCF's replicate-weight variance estimates; this analysis is not a survey-design standard-error study.

## Target, features, and leakage control

The target is `EQ_SHARE = EQUITY / FIN` where `FIN > 0` and the observed ratio lies in [0, 1]. Households with zero financial assets have no defined portfolio share and are excluded from the modelling table. The cleaning audit reports removed rows by survey wave.

The main features are `AGE`, `KIDS`, `INCOME`, `NORMINC`, `NETWORTH`, `DEBT`, `ASSET`, `HOMEEQ`, `LEVRATIO`, `DEBT2INC`, `YEAR`, `HHSEX`, `EDCL`, `MARRIED`, `RACECL4`, `OCCAT1`, `OCCAT2`, `INDCAT`, `LF`, `HOUSECL`, `HBUS`, `RISK_TOLERANCE`, `TURNDOWN`, and `LATE`. `FINLIT` and `KNOWL` are held for a 2016–2022 extension because earlier waves do not provide comparable values. `INTERNET`, `IFINPRO`, `ISELF`, `SAVED`, and `WSAVED` remain descriptive-only because their availability is partial across survey years. The target `EQUITY / FIN`, its components, stock ownership/trading proxies, and equity-related investment income are excluded to avoid leakage. Special nonresponse codes in categorical fields are converted to missing; valid negative net worth and home-equity observations are preserved. Dollar features use signed `log1p`, followed by fold-fitted 0.5th/99.5th percentile clipping. The GLM uses fold-fitted spline bases and standardizes their outputs to represent nonlinear relationships. All learned steps are fitted inside cross-validation folds.

The leakage audit excludes `EQUITY`, `FIN`, their component holdings (`STOCKS`, `HSTOCKS`, `NSTOCKS`, `DEQ`, `RETEQ`, `STMUTF`, `COMUTF`, `NMMF`, `HEQUITY`, `EQUITINC`, `KGSTMF`), stock-account/trading proxies (`HBROK`, `HTRAD`, `NTRAD`, `WILSH`), and equity-related income (`INTDIVINC`, `KGINC`).

## Modelling protocol

The reproducible seed is `SEED = 42`. The final holdout contains 20% of household groups, with all implicates for any one household confined to one side of the split. Five shuffled `GroupKFold` folds tune models using the training households only. A nested 10% household split inside each LightGBM training fold supplies early stopping; the final holdout is never used to choose parameters or iterations. A separate training-only comparison shows how ordinary row-wise KFold can mix implicates across folds and differs from family-grouped validation.

Both models use a score-logit objective for the fractional outcome. GLM regularization searches alpha on a log scale from 1e-4 to 1 and `l1_ratio` in {0, .25, .5, .75, 1}; pooled grouped-CV deviance over alpha is plotted in `reports/figures/glm_regularization_search.png`. LightGBM uses `objective="cross_entropy"`, early stopping (up to 1,500 rounds), and randomized search over learning rate, leaves, child weight, child count, feature sampling, and L2 regularization. Shared GroupKFold bookkeeping is in `src/scf_equity/tuning.py`; model-specific fold fitting remains in the training script. All search objects and estimators receive the same `SEED`. SCF weights are supplied consistently to fitting, validation scoring, and the final metrics.

The final test set is evaluated once. Metrics include weighted binomial deviance, MAE, RMSE, calibration bias, training weighted-mean and year-specific-mean baselines, and breakdowns by year and training-defined income quintile. Both models use the same household-block permutation importance on the test set; importance is the increase in weighted binomial deviance after permutation. Permutations are restricted to households with the same retained implicate count so each family block remains intact. A paired household-cluster bootstrap reports a 95% interval for the test-set deviance difference; it is not SCF replicate-weight design-based inference. The target has a mass at zero, representing nonparticipation as well as portfolio allocation; a two-part model is discussed as an extension but is not fitted here. The 2016–2022 knowledge extension reuses the main analysis household split. Figures include calibration plots, raw/signed-log amount boxplots, target/EDA charts, the GLM alpha search plot, common-scale permutation importance, PDPs for the five leading LightGBM features, and an ALE plot. `OCCAT1` PDP values use the SCF occupation labels; categorical PDPs use points and numerical PDP axes show actual feature values. Hyperparameter search tries 12 randomized LightGBM configurations.

The package and development dependencies are pinned to the versions recorded from the verified Conda environment in `environment.yml` and `pyproject.toml`. GitHub Actions runs `pre-commit` and `pytest` on pushes and pull requests.

## AI use and limitations

Codex was used to implement and check this practice project after the user confirmed it is a prior-year exercise and will not be submitted as their own assessed work. The analysis is predictive, not causal. Five implicates are grouped to avoid train/validation leakage, but the model metrics are not combined with SCF replicate weights to estimate design-based uncertainty. Results should be interpreted as predictive comparisons for this archived extract, not investment advice or causal effects.
