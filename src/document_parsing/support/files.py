from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml

from ..errors import MissingInputError


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise MissingInputError(f"Configuration file not found: {path}")

    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {path}: {exc}") from exc

    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML object: {path}")

    return cast(dict[str, Any], value)
