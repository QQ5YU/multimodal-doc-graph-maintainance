from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from ..models import ParsedDocument
from ..support.files import dump_json


def write_document(document: ParsedDocument, output_dir: Path) -> Path:
    path = output_dir / f"{document.document_id}.json"
    dump_json(path, document.to_dict())
    return path


def manifest_fingerprint_matches(output_dir: Path, fingerprint: str | None) -> bool:
    if fingerprint is None:
        return False
    try:
        manifest: object = json.loads(
            (output_dir / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    stored: object = cast(dict[str, object], manifest).get("config_fingerprint")
    return isinstance(stored, str) and stored == fingerprint


def document_written(document_id: str, output_dir: Path) -> bool:
    if not document_id:
        return False
    path = output_dir / f"{document_id}.json"
    if not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        json.loads(text)
    except (OSError, json.JSONDecodeError):
        return False
    return '"extraction_error"' not in text
