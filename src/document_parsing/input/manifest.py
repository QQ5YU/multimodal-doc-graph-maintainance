from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from ..models import DatasetManifestEntry
from ..support.files import load_jsonl


def manifest_entries(
    manifest_path: Path, images_dir: Path
) -> Iterator[tuple[DatasetManifestEntry, list[Path]]]:
    for line_number, value in load_jsonl(manifest_path):
        try:
            entry = DatasetManifestEntry.model_validate(value)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid dataset manifest entry: {manifest_path}:{line_number}: {exc}"
            ) from exc

        yield entry, [images_dir / f"{page_id}.jpg" for page_id in entry.page_ids]
