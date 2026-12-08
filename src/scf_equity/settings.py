"""Load project settings from the root YAML configuration."""

from __future__ import annotations

from typing import Any, cast

import yaml

from scf_equity.paths import project_root

CONFIG_PATH = project_root() / "config.yaml"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    CONFIG = cast(dict[str, Any], yaml.safe_load(config_file))


def get_config() -> dict[str, Any]:
    """Return the parsed project configuration."""
    return CONFIG
