from __future__ import annotations

from pathlib import Path

from .types import InputType
from ..errors import MissingInputError

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def resolve_input_type(path: Path, requested: InputType) -> InputType:
    if requested is not InputType.AUTO:
        _validate_path(path, requested)
        return requested

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return InputType.PDF
        if suffix == ".jsonl":
            return InputType.DATASET_MANIFEST
        if suffix in _IMAGE_SUFFIXES:
            return InputType.IMAGES

    if path.is_dir() and any(
        candidate.suffix.lower() in _IMAGE_SUFFIXES
        for candidate in path.iterdir()
        if candidate.is_file()
    ):
        return InputType.IMAGES

    raise MissingInputError(
        f"Cannot determine input type for {path}; expected a PDF file, "
        "a JSONL dataset manifest, an image file, or an image directory"
    )


def _validate_path(path: Path, input_type: InputType) -> None:
    if input_type is InputType.PDF and (
        not path.is_file() or path.suffix.lower() != ".pdf"
    ):
        raise ValueError(f"Input must be a PDF file: {path}")

    if input_type is InputType.DATASET_MANIFEST and (
        not path.is_file() or path.suffix.lower() != ".jsonl"
    ):
        raise ValueError(f"Input must be a JSONL dataset manifest: {path}")

    if input_type is InputType.IMAGES:
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
            return
        if path.is_dir():
            return
        raise ValueError(f"Input must be an image file or directory: {path}")
