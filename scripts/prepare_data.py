"""Create the cleaned modelling table and data-quality audit outputs."""

from __future__ import annotations

import json

import numpy as np

from scf_equity.data import YEARS, load_data, sha256_file
from scf_equity.paths import data_dir, reports_dir
from scf_equity.preprocessing import clean_data, feature_dictionary


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Return a survey-weighted median for a non-missing numeric feature."""
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    return float(values[np.searchsorted(np.cumsum(weights), weights.sum() / 2)])


def main() -> None:
    """Load the 12 public waves, clean them, and save reproducibility metadata."""
    raw = load_data()
    frame, audit = clean_data(raw)
    data_dir().mkdir(parents=True, exist_ok=True)
    reports_dir().mkdir(parents=True, exist_ok=True)
    target_path = data_dir() / "prepared_scf.parquet"
    frame.to_parquet(target_path, index=False)
    audit.to_csv(reports_dir() / "data_audit.csv", index=False)
    feature_dictionary().to_csv(reports_dir() / "feature_dictionary.csv", index=False)
    source_medians: dict[str, float] = {}
    for year in YEARS:
        wave = raw.loc[raw["YEAR"].eq(year)]
        if year == 1989:
            source_medians["1989_weighted_median_income_diagnostic"] = _weighted_median(
                wave["INCOME"].to_numpy(dtype=float), wave["WGT"].to_numpy(dtype=float)
            )
    metadata = {
        "source": "Federal Reserve SCF annual summary-extract ZIP files",
        "years": list(YEARS),
        "raw_rows": int(len(raw)),
        "model_rows": int(len(frame)),
        "raw_households": int(raw["HOUSEHOLD_ID"].nunique()),
        "model_households": int(frame["HOUSEHOLD_ID"].nunique()),
        "dollar_scale": (
            "2022 dollars, based on the Federal Reserve's archived 1989-2022 "
            "SCF summary-extract snapshot"
        ),
        "dollar_scale_source": (
            "Federal Reserve SCF 1989-2022 historical chart documentation; "
            "the weighted median below is a computed diagnostic, not the source "
            "of the dollar-scale claim."
        ),
        "1989_weighted_median_income_diagnostic": source_medians[
            "1989_weighted_median_income_diagnostic"
        ],
        "data_sha256": {
            f"scfp{year}excel.zip": sha256_file(
                data_dir() / "raw" / f"scfp{year}excel.zip"
            )
            for year in YEARS
        },
        "weight_note": (
            "Use WGT as supplied; the SCF implicate weight is already divided by five."
        ),
    }
    (reports_dir() / "data_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    leakage = {
        "excluded_from_features": [
            "EQUITY",
            "FIN",
            "STOCKS",
            "HSTOCKS",
            "NSTOCKS",
            "DEQ",
            "RETEQ",
            "STMUTF",
            "COMUTF",
            "NMMF",
            "HEQUITY",
            "EQUITINC",
            "KGSTMF",
            "HBROK",
            "HTRAD",
            "NTRAD",
            "WILSH",
            "INTDIVINC",
            "KGINC",
        ],
        "reason": (
            "Direct target components, ownership/trading proxies, "
            "or equity-related income."
        ),
    }
    (reports_dir() / "leakage_audit.json").write_text(
        json.dumps(leakage, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Rows: {len(raw):,} raw -> {len(frame):,} modelled")
    print(
        f"Household groups after target filtering: {frame['HOUSEHOLD_ID'].nunique():,}"
    )
    print(
        "1989 weighted-median diagnostic: "
        f"${metadata['1989_weighted_median_income_diagnostic']:,.0f}"
    )


if __name__ == "__main__":
    main()
