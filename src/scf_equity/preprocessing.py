"""Target construction, leakage controls, feature lists, and SCF cleaning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scf_equity.data import YEARS
from scf_equity.settings import get_config

SEED = int(get_config()["random_state"])
TEST_SIZE = float(get_config()["test_size_by_household"])
TARGET = "EQ_SHARE"
WEIGHT = "WGT"
GROUP = "HOUSEHOLD_ID"
NUMERIC_FEATURES = [
    "AGE",
    "KIDS",
    "INCOME",
    "NORMINC",
    "NETWORTH",
    "DEBT",
    "ASSET",
    "HOMEEQ",
    "LEVRATIO",
    "DEBT2INC",
]
CATEGORICAL_FEATURES = [
    "YEAR",
    "HHSEX",
    "EDCL",
    "MARRIED",
    "RACECL4",
    "OCCAT1",
    "OCCAT2",
    "INDCAT",
    "LF",
    "HOUSECL",
    "HBUS",
    "RISK_TOLERANCE",
    "TURNDOWN",
    "LATE",
]
OPTIONAL_FEATURES = ["FINLIT", "KNOWL"]
PARTIAL_WAVE_FEATURES = ["INTERNET", "IFINPRO", "ISELF", "SAVED", "WSAVED"]
LEAKAGE_COLUMNS = [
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
    "EQUITY",
    "FIN",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the equity share, clean survey codes, and return a wave audit table.

    Args:
        raw: Long SCF summary-extract table returned by ``load_data``.

    Returns:
        A modelling table and an audit table with counts before and after cleaning.
    """
    data = raw.copy()
    data.columns = data.columns.str.strip().str.upper()
    if not set(("YEAR", "HOUSEHOLD_ID", "FIN", "EQUITY", "WGT")).issubset(data.columns):
        raise ValueError("Raw data is missing one or more required SCF columns")
    audit_rows: list[dict[str, int | float]] = []
    survey_year = pd.to_numeric(data["YEAR"], errors="raise")
    data["AGE"] = pd.to_numeric(data["AGE"], errors="coerce")
    invalid_age = ~data["AGE"].between(18, 95)
    data.loc[invalid_age, "AGE"] = np.nan
    data["KIDS"] = pd.to_numeric(data["KIDS"], errors="coerce")
    data.loc[data["KIDS"].lt(0), "KIDS"] = np.nan

    for column in CATEGORICAL_FEATURES:
        if column in {"YEAR", "RISK_TOLERANCE"} or column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce")
        data[column] = values.mask(values.isin([-1, -2, -9, 98, 99, 999]))

    for column in OPTIONAL_FEATURES:
        if column not in data:
            data[column] = np.nan
        else:
            values = pd.to_numeric(data[column], errors="coerce")
            data[column] = values.mask(
                values.isin([-1, -2, -9]) | data["YEAR"].lt(2016)
            )

    yes_risk = pd.to_numeric(data["YESFINRISK"], errors="coerce").eq(1)
    no_risk = pd.to_numeric(data["NOFINRISK"], errors="coerce").eq(1)
    data["RISK_TOLERANCE"] = np.select(
        [yes_risk & ~no_risk, no_risk & ~yes_risk, yes_risk & no_risk],
        ["higher", "none", "inconsistent"],
        default="middle_or_missing",
    )
    for column in CATEGORICAL_FEATURES:
        if column != "RISK_TOLERANCE":
            data[column] = data[column].astype("string").fillna("Missing")
        else:
            data[column] = pd.Series(data[column], index=data.index, dtype="string")

    data["FIN"] = pd.to_numeric(data["FIN"], errors="coerce")
    data["EQUITY"] = pd.to_numeric(data["EQUITY"], errors="coerce")
    data["WGT"] = pd.to_numeric(data["WGT"], errors="coerce")
    target = data["EQUITY"].div(data["FIN"].where(data["FIN"].gt(0)))
    target_valid = target.between(0, 1, inclusive="both") & data["WGT"].gt(0)
    data[TARGET] = target

    for year in YEARS:
        wave = data.loc[survey_year.eq(year)]
        kept = target_valid.loc[wave.index]
        audit_rows.append(
            {
                "year": year,
                "rows_raw": len(wave),
                "households_raw": wave[GROUP].nunique(),
                "rows_fin_zero_or_negative": int(wave["FIN"].le(0).sum()),
                "rows_target_outside_0_1": int(
                    (wave["FIN"].gt(0) & ~target.loc[wave.index].between(0, 1)).sum()
                ),
                "rows_missing_or_nonpositive_weight": int((~wave["WGT"].gt(0)).sum()),
                "rows_modelled": int(kept.sum()),
                "households_modelled": int(wave.loc[kept, GROUP].nunique()),
            }
        )
    audit = pd.DataFrame(audit_rows)
    model = data.loc[target_valid].copy()
    for column in OPTIONAL_FEATURES + PARTIAL_WAVE_FEATURES:
        if column not in model:
            model[column] = np.nan
    model["YEAR"] = model["YEAR"].astype("int16")
    model["FAMILY_ID_RAW"] = pd.to_numeric(
        model["FAMILY_ID_RAW"], errors="coerce"
    ).astype("int64")
    model["IMPLICATE_ID_RAW"] = pd.to_numeric(
        model["IMPLICATE_ID_RAW"], errors="coerce"
    ).astype("int64")
    columns = [
        GROUP,
        "FAMILY_ID_RAW",
        "IMPLICATE_ID_RAW",
        "YEAR",
        WEIGHT,
        TARGET,
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
        *OPTIONAL_FEATURES,
        *PARTIAL_WAVE_FEATURES,
    ]
    model = model.loc[:, list(dict.fromkeys(columns))].copy()
    if model[TARGET].isna().any() or not model[TARGET].between(0, 1).all():
        raise AssertionError("Target must be defined and in [0, 1]")
    if model[WEIGHT].le(0).any():
        raise AssertionError("Survey weights must be positive in the modelling data")
    if set(LEAKAGE_COLUMNS) & set(FEATURES):
        raise AssertionError("Leakage variables must not appear in the feature list")
    return model, audit


def feature_dictionary() -> pd.DataFrame:
    """Return variable-level descriptions for the selected modelling features."""
    descriptions = {
        "AGE": (
            "Reference person's age; values outside the analyst-defined 18-95 "
            "plausibility range are set to missing."
        ),
        "KIDS": "Number of children in the family.",
        "INCOME": "Family income in the archived SCF extract dollar scale.",
        "NORMINC": "SCF-normalized income; unavailable in the earliest waves.",
        "NETWORTH": "Net worth; negative values are valid and retained.",
        "DEBT": "Total debt.",
        "ASSET": "Total assets.",
        "HOMEEQ": "Home equity; negative values are retained if present in source.",
        "LEVRATIO": "Leverage ratio.",
        "DEBT2INC": "Debt-to-income ratio.",
        "YEAR": "SCF survey wave, used as a categorical period feature.",
        "HHSEX": "Sex classification for the reference person.",
        "EDCL": "Four-category education classification.",
        "MARRIED": "Marital status category.",
        "RACECL4": "Four-category race classification.",
        "OCCAT1": "Occupation category.",
        "OCCAT2": "Alternative occupation category.",
        "INDCAT": "Industry category.",
        "LF": "Labour-force status.",
        "HOUSECL": "Homeownership classification.",
        "HBUS": "Indicator for owning a business.",
        "RISK_TOLERANCE": (
            "Combined higher, no, or middle/missing risk tolerance response."
        ),
        "TURNDOWN": "Credit application turned down indicator.",
        "LATE": "Late credit payment indicator.",
        "FINLIT": "Financial literacy score; used only in the 2016-2022 extension.",
        "KNOWL": "Self-rated financial knowledge; used only in the extension.",
    }
    rows = [
        {"variable": key, "role": "main feature", "description": descriptions[key]}
        for key in FEATURES
    ]
    rows += [
        {"variable": key, "role": "extension only", "description": descriptions[key]}
        for key in OPTIONAL_FEATURES
    ]
    rows += [
        {
            "variable": key,
            "role": "excluded partial-wave feature",
            "description": "Not included in the main model because availability begins "
            "after the first SCF waves; retained in the prepared table for EDA.",
        }
        for key in PARTIAL_WAVE_FEATURES
    ]
    rows += [
        {
            "variable": key,
            "role": "target leakage excluded",
            "description": "Direct equity component, ownership proxy, trading measure, "
            "or investment income that would reveal the target.",
        }
        for key in LEAKAGE_COLUMNS
    ]
    rows += [
        {
            "variable": TARGET,
            "role": "target",
            "description": "EQUITY divided by FIN, for FIN > 0.",
        },
        {
            "variable": WEIGHT,
            "role": "survey weight",
            "description": "SCF WGT; retained at its supplied implicate-level scale.",
        },
        {
            "variable": GROUP,
            "role": "split group",
            "description": "Year-specific family ID shared by all five implicates.",
        },
    ]
    return pd.DataFrame(rows)
