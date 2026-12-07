from __future__ import annotations

from pathlib import Path
from typing import Any

from ..support.files import dump_json


def write_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    path = output_dir / "manifest.json"
    dump_json(path, manifest)
    return path
