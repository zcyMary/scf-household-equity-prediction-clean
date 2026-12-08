"""Project-relative paths used by notebooks and command-line scripts."""

from __future__ import annotations

from pathlib import Path


def project_root(start: Path | None = None) -> Path:
    """Find the repository root by walking upward to ``pyproject.toml``."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Could not find pyproject.toml above the starting path")


def data_dir() -> Path:
    """Return the repository's data directory."""
    return project_root() / "data"


def reports_dir() -> Path:
    """Return the repository's reports directory."""
    return project_root() / "reports"


def models_dir() -> Path:
    """Return the repository's models directory."""
    return project_root() / "models"
