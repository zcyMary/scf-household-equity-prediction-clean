"""Download and load Federal Reserve SCF summary-extract annual ZIP files."""

from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from scf_equity.paths import data_dir

YEARS = tuple(range(1989, 2023, 3))
EXPECTED_ROWS = {
    1989: 15_715,
    1992: 19_530,
    1995: 21_495,
    1998: 21_525,
    2001: 22_210,
    2004: 22_595,
    2007: 22_085,
    2010: 32_410,
    2013: 30_075,
    2016: 31_240,
    2019: 28_885,
    2022: 22_975,
}
EXPECTED_TOTAL_ROWS = 290_740

RAW_COLUMNS = (
    "WGT",
    "AGE",
    "HHSEX",
    "EDCL",
    "MARRIED",
    "KIDS",
    "RACECL4",
    "OCCAT1",
    "OCCAT2",
    "INDCAT",
    "LF",
    "INCOME",
    "NORMINC",
    "NETWORTH",
    "DEBT",
    "ASSET",
    "HOUSECL",
    "HOMEEQ",
    "HBUS",
    "YESFINRISK",
    "NOFINRISK",
    "TURNDOWN",
    "LATE",
    "LEVRATIO",
    "DEBT2INC",
    "FIN",
    "EQUITY",
    "FINLIT",
    "KNOWL",
    "INTERNET",
    "IFINPRO",
    "ISELF",
    "SAVED",
    "WSAVED",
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
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, reading it in fixed-size blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _update_manifest(raw_dir: Path, year: int, archive: Path) -> None:
    """Record local archive hashes to detect accidental changes to cached inputs."""
    manifest_path = raw_dir / "SHA256SUMS.json"
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[archive.name] = sha256_file(archive)
    manifest_path.write_text(
        json.dumps(dict(sorted(manifest.items())), indent=2) + "\n",
        encoding="utf-8",
    )


def _download_year(year: int, raw_dir: Path, force_download: bool) -> Path:
    """Return a cached annual ZIP or download it from the Federal Reserve."""
    archive = raw_dir / f"scfp{year}excel.zip"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "SHA256SUMS.json"
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not archive.exists() or force_download:
        url = f"https://www.federalreserve.gov/econres/files/scfp{year}excel.zip"
        archive.unlink(missing_ok=True)
        try:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    url,
                    "--output",
                    str(archive),
                ],
                check=True,
                timeout=180,
            )
        except (
            OSError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as exc:
            archive.unlink(missing_ok=True)
            raise RuntimeError(
                f"Could not download SCF {year}. Download {url} manually and "
                f"save it as {archive}."
            ) from exc
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Cached file is not a valid ZIP archive: {archive}")
    expected_hash = manifest.get(archive.name)
    if expected_hash and not force_download:
        actual_hash = sha256_file(archive)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {archive}: expected {expected_hash}, "
                f"found {actual_hash}. Restore the archived input or explicitly "
                "download a new snapshot."
            )
    _update_manifest(raw_dir, year, archive)
    return archive


def _csv_member(archive: Path) -> str:
    """Find the CSV member in an annual SCF archive."""
    with zipfile.ZipFile(archive) as zipped:
        members = [name for name in zipped.namelist() if name.lower().endswith(".csv")]
    if len(members) != 1:
        raise ValueError(f"Expected one CSV in {archive}; found {members}")
    return members[0]


def load_data(
    years: tuple[int, ...] = YEARS,
    raw_dir: Path | None = None,
    force_download: bool = False,
    verify_expected_rows: bool = True,
) -> pd.DataFrame:
    """Load selected SCF variables, harmonise identifiers, and stack survey waves.

    Args:
        years: Triennial survey years to load.
        raw_dir: Directory used to cache official annual ZIP files.
        force_download: Replace cached archives before loading.
        verify_expected_rows: Check counts against the archived source snapshot.

    Returns:
        A long DataFrame with one row per family implicate and unique household IDs.
    """
    invalid_years = sorted(set(years) - set(YEARS))
    if invalid_years:
        raise ValueError(f"Unsupported survey years: {invalid_years}")
    cache = raw_dir or data_dir() / "raw"
    frames: list[pd.DataFrame] = []
    for year in years:
        archive = _download_year(year, cache, force_download)
        member = _csv_member(archive)
        with zipfile.ZipFile(archive) as zipped, zipped.open(member) as stream:
            header = pd.read_csv(stream, nrows=0).columns.str.strip().str.upper()
        available = set(header)
        family_column = "XX1" if year == 1989 else "YY1"
        implicate_column = "X1" if year == 1989 else "Y1"
        if family_column not in available:
            raise ValueError(
                f"Expected family ID {family_column} is absent from SCF {year}"
            )
        selected = (set(RAW_COLUMNS) & available) | {family_column, implicate_column}
        with zipfile.ZipFile(archive) as zipped, zipped.open(member) as stream:
            frame = pd.read_csv(
                stream,
                usecols=lambda name, columns=selected: name.strip().upper() in columns,
            )
        frame.columns = frame.columns.str.strip().str.upper()
        if verify_expected_rows and year in EXPECTED_ROWS:
            expected = EXPECTED_ROWS[year]
            if len(frame) != expected:
                raise ValueError(
                    f"SCF {year} contains {len(frame):,} rows; expected {expected:,}. "
                    "Check that the cached ZIP matches the pinned SCF summary-extract "
                    "snapshot included with this project."
                )
        frame = frame.rename(
            columns={
                family_column: "FAMILY_ID_RAW",
                implicate_column: "IMPLICATE_ID_RAW",
            }
        )
        frame["YEAR"] = year
        frame["HOUSEHOLD_ID"] = (
            year * 1_000_000 + pd.to_numeric(frame["FAMILY_ID_RAW"], errors="raise")
        ).astype("int64")
        frame["FAMILY_ID_RAW"] = pd.to_numeric(
            frame["FAMILY_ID_RAW"], errors="raise"
        ).astype("int64")
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True, sort=False)
    if (
        verify_expected_rows
        and tuple(years) == YEARS
        and len(result) != EXPECTED_TOTAL_ROWS
    ):
        raise ValueError(
            f"Stacked data has {len(result):,} rows; expected {EXPECTED_TOTAL_ROWS:,}"
        )
    return result
