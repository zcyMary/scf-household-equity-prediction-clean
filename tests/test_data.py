"""Offline tests for the SCF ZIP loader."""

from __future__ import annotations

import zipfile

import pandas as pd

from scf_equity.data import load_data


def test_load_data_reads_small_cached_zip_without_network(tmp_path) -> None:
    """A minimal annual archive loads and receives a year-prefixed family ID."""
    archive = tmp_path / "scfp2022excel.zip"
    table = pd.DataFrame(
        {
            "YY1": [1001, 1002],
            "Y1": [1, 2],
            "WGT": [1.0, 2.0],
            "FIN": [100.0, 200.0],
        }
    )
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("scf2022.csv", table.to_csv(index=False))

    loaded = load_data(
        years=(2022,), raw_dir=tmp_path, verify_expected_rows=False
    )

    assert loaded["HOUSEHOLD_ID"].tolist() == [2_022_001_001, 2_022_001_002]
    assert loaded["IMPLICATE_ID_RAW"].tolist() == [1, 2]
    assert (tmp_path / "SHA256SUMS.json").exists()
