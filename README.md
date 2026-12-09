# Household equity allocation in the Survey of Consumer Finances

This project examines which household characteristics are associated with the share of financial assets invested in equity. It compares a fractional-response binomial-logit GLM with LightGBM using the Federal Reserve Board's SCF summary extract.

## Results

The final models were evaluated once on the held-out 20% of household groups: 55,628 implicate rows from 11,134 households. Lower weighted binomial deviance is better. Both fitted models outperform the training-mean baselines on the held-out sample. Their normalized weighted Gini scores are close (0.6079 for GLM and 0.6208 for LightGBM), so their ranking performance is similar; both are well above the constant-score baseline. A normalized Gini of 1 is ideal ranking, while 0 indicates no ranking skill.

| Model | Weighted binomial deviance | Normalized weighted Gini | Weighted R² | Weighted MAE | Weighted RMSE | Calibration bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fractional-logit GLM | 0.9140 | 0.6079 | 0.2975 | 0.1901 | 0.2555 | 0.0031 |
| LightGBM | **0.9059** | **0.6208** | **0.3126** | **0.1878** | **0.2527** | 0.0029 |
| Training weighted-mean baseline | 1.0813 | 0.0000 | 0.0000 | 0.2594 | 0.3048 | 0.0000 |
| Training year-specific-mean baseline | 1.0664 | 0.1615 | 0.0265 | 0.2539 | 0.3007 | 0.0001 |

A paired household-cluster bootstrap estimates the LightGBM-minus-GLM deviance difference as **−0.0081**, with a 95% interval **[−0.0108, −0.0056]** over 1,000 replicates. The model comparison and all metric columns are in [`reports/metrics.csv`](reports/metrics.csv) and [`reports/model_comparison_bootstrap.csv`](reports/model_comparison_bootstrap.csv). To regenerate the test metrics and figures, run `pixi run evaluate` after training.

The table's `weighted_r2` is computed across test implicate rows using `WGT`.

### Household and group-level fit

For LightGBM, weighted R² is **0.335** after aggregating each family's implicates to one weighted mean, while weighted R² across **24** pre-specified education-by-age groups is **0.982**. The groups are the cross-classification `GROUP_COLS = ("EDCL", "AGE_BAND")`, with age bands 18–30, 31–40, 41–50, 51–60, 61–70, and 71–95. The gap reflects substantial differences between families within the same demographic group; good group-mean calibration supports group-level comparisons, not precise predictions for every household. Across household prediction deciles, LightGBM slightly underpredicts the highest decile (0.574 versus an observed 0.598), while GLM overpredicts it (0.596 versus 0.558). Group R² changes mechanically with group granularity and is therefore supplementary. The summary values come from [`reports/group_evaluation_summary.csv`](reports/group_evaluation_summary.csv), with cell and decile results in [`reports/group_metrics.csv`](reports/group_metrics.csv) and [`reports/decile_metrics.csv`](reports/decile_metrics.csv). `pixi run evaluate` regenerates these outputs.

![GLM and LightGBM group calibration and household prediction-decile comparison](reports/figures/group_diagnostics.png)

### Calibration on the held-out households

![Weighted calibration curves for GLM and LightGBM on held-out households](reports/figures/calibration_comparison.png)

### Ranking ability

![Weighted Lorenz curves for GLM, LightGBM, the ideal ranking, and random ranking](reports/figures/lorenz_gini.png)

### Shared test-set feature importance

![Side-by-side household-block permutation importance for GLM and LightGBM in a shared LGBM feature order](reports/figures/feature_importance.png)

### Partial dependence

![DALEX partial dependence profiles for the five leading LightGBM features, with direct model labels](reports/figures/partial_dependence.png)

### LightGBM early stopping

![Training and household-grouped validation cross-entropy by boosting round](reports/figures/lgbm_learning_curve.png)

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
├── config.yaml                 # seed, split, search, early-stopping and evaluation settings
├── .github/workflows/ci.yml      # pre-commit and pytest on pushes and pull requests
├── pixi.toml                   # Pixi package and task manifest
├── pixi.lock                   # locked cross-platform environment
└── pyproject.toml
```

All project paths are resolved from `pyproject.toml`; no machine-specific absolute paths are embedded in the package.

## Quick start

Git, Pixi, and `curl` are required. Install Pixi using the [official installation instructions](https://pixi.prefix.dev/latest/installation/). From the repository root:

```bash
pixi install --locked
pixi run install-project
pixi run prepare-data
pixi run jupyter lab notebooks/eda_cleaning.ipynb
pixi run jupyter nbconvert --to html --execute notebooks/eda_cleaning.ipynb \
  --output eda_cleaning.html --output-dir reports
pixi run train-models
pixi run evaluate
pixi run test
pixi run check
```

Reproducibility and modelling settings are kept in [`config.yaml`](config.yaml):
the random seed, household holdout fraction, grouped CV folds, parameter-search
spaces, LightGBM early-stopping settings, and evaluation resampling counts. The
training and evaluation scripts read these values from that file.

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

The reproducible seed and split/search settings are stored in `config.yaml`. The final holdout contains 20% of household groups, with all implicates for any one household confined to one side of the split. Five shuffled `GroupKFold` folds tune models using the training households only. A nested 10% household split inside each LightGBM training fold supplies early stopping; a separate 10% household-grouped validation split, also drawn only from the training sample, selects the final boosting round. That final split selects 126 rounds; the median of the five CV-fold early-stopping rounds is 197 and is retained in the metadata for comparison, while the final model uses 126. The learning curve shows training loss through round 126 and validation loss through the patience stop at round 226. The final holdout is never used to choose parameters or iterations. A separate training-only comparison shows how ordinary row-wise KFold can mix implicates across folds and differs from family-grouped validation.

Both models use a score-logit objective for the fractional outcome. GLM regularization searches alpha on a log scale from 1e-4 to 1 and `l1_ratio` in {0, .25, .5, .75, 1}; pooled grouped-CV deviance over alpha is plotted in `reports/figures/glm_regularization_search.png`. LightGBM uses `objective="cross_entropy"`, early stopping (up to 1,500 rounds), and randomized search over learning rate, leaves, child weight, child count, feature sampling, and L2 regularization. Shared GroupKFold bookkeeping is in `src/scf_equity/tuning.py`; model-specific fold fitting remains in the training script. All search objects and estimators receive the same `SEED`. SCF weights are supplied consistently to fitting, validation scoring, and the final metrics.

The final test set is evaluated once. Metrics include weighted binomial deviance, normalized weighted Gini, MAE, RMSE, calibration bias, training weighted-mean and year-specific-mean baselines, and breakdowns by year and training-defined income quintile. The normalized Gini compares model ranking with the ideal outcome ranking; it is 1 for a perfect ranking and 0 for constant scores. Both models use the same household-block permutation importance on the test set; importance is the increase in weighted binomial deviance after permutation. Permutations are restricted to households with the same retained implicate count so each family block remains intact. A paired household-cluster bootstrap reports a 95% interval for the test-set deviance difference; it is not SCF replicate-weight design-based inference. The target has a mass at zero, representing nonparticipation as well as portfolio allocation; a two-part model is discussed as an extension but is not fitted here. The 2016–2022 knowledge extension reuses the main analysis household split. Report figures include a single calibration comparison, a four-curve weighted Lorenz plot, side-by-side permutation importance in a shared LightGBM rank order, DALEX model profiles for the five leading LightGBM features, an ALE plot, and the LightGBM training/validation learning curve. Numerical DALEX PDP grids use the weighted reference sample's central 5th–95th percentiles, so the most extreme wealth values do not set the horizontal scales; ASSET, NETWORTH, and HOMEEQ use symmetric-log axes to clarify their lower ranges. The learning curve labels its lines and early-stopping markers in place. Exploratory notebook figures are unchanged. `OCCAT1` model profiles use SCF occupation labels; categorical features use points and numeric axes show observed feature scales. Hyperparameter search tries the number of randomized LightGBM configurations recorded in `config.yaml`.

The Pixi manifest (`pixi.toml`) declares direct Conda and PyPI dependencies; `pixi.lock` resolves exact packages for Apple Silicon, Intel macOS, Linux, and 64-bit Windows. Use `pixi install --locked` to install from the committed lock without changing it. `pyproject.toml` remains the Python package metadata and standalone dependency declaration. GitHub Actions runs the locked Pixi environment, `pre-commit`, and `pytest` on pushes and pull requests.

## AI use and limitations

Codex was used to implement and check this practice project after the user confirmed it is a prior-year exercise and will not be submitted as their own assessed work. The analysis is predictive, not causal. Five implicates are grouped to avoid train/validation leakage, but the model metrics are not combined with SCF replicate weights to estimate design-based uncertainty. Results should be interpreted as predictive comparisons for this archived extract, not investment advice or causal effects.
