from __future__ import annotations

from enum import StrEnum


class InputType(StrEnum):
    AUTO = "auto"
    DATASET_MANIFEST = "dataset_manifest"
    PDF = "pdf"
    IMAGES = "images"


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
