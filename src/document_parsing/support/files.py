from __future__ import annotations

import hashlib
import json
import os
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


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[tuple[int, object]]:
    rows: list[tuple[int, object]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            value: object = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {path}:{line_number}: {exc.msg} "
                f"(column {exc.colno})"
            ) from exc
        rows.append((line_number, value))
    return rows


def stable_fingerprint(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
