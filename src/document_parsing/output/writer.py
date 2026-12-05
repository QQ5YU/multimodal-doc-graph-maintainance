from __future__ import annotations

import json
from pathlib import Path

from ..models import ParsedDocument


def write_document(document: ParsedDocument, output_dir: Path) -> Path:
    path = output_dir / f"{document.document_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path
