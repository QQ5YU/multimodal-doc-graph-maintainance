from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from PIL import Image

from ...models import BBox


@dataclass(frozen=True)
class OCRBlock:
    text: str
    bbox: BBox
    confidence: float | None = None


@dataclass(frozen=True)
class OCRBoundingBoxInput:
    left: float
    top: float
    width: float
    height: float

    @classmethod
    def from_value(cls, value: object) -> OCRBoundingBoxInput | None:
        if not isinstance(value, dict):
            return None
        box = cast(dict[str, object], value)
        coordinates = (
            box.get("Left"), box.get("Top"),
            box.get("Width"), box.get("Height"),
        )
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float))
            for item in coordinates
        ):
            return None
        left, top, width, height = (
            float(item) for item in coordinates if isinstance(item, (int, float))
        )
        return cls(left, top, width, height)

    def to_pixels(self, image_width: int, image_height: int) -> BBox:
        return (
            self.left * image_width,
            self.top * image_height,
            (self.left + self.width) * image_width,
            (self.top + self.height) * image_height,
        )


@dataclass(frozen=True)
class OCRLineInput:
    text: str
    bbox: OCRBoundingBoxInput
    confidence: float | None

    @classmethod
    def from_value(cls, value: object) -> OCRLineInput | None:
        if not isinstance(value, dict):
            return None
        line = cast(dict[str, object], value)
        text = line.get("Text")
        geometry = line.get("Geometry")
        if not isinstance(text, str) or not text.strip() or not isinstance(geometry, dict):
            return None
        box = cast(dict[str, object], geometry).get("BoundingBox")
        bbox = OCRBoundingBoxInput.from_value(box)
        if bbox is None:
            return None
        confidence_value = line.get("Confidence")
        confidence = (
            float(confidence_value)
            if isinstance(confidence_value, (int, float))
            and not isinstance(confidence_value, bool)
            else None
        )
        return cls(text.strip(), bbox, confidence)


class OCRReader:
    def __init__(self, ocr_dir: Path) -> None:
        self.ocr_dir = ocr_dir

    def read(self, page_id: str, image_path: Path) -> list[OCRBlock]:
        ocr_path = self.ocr_dir / f"{page_id}.json"
        if not ocr_path.is_file():
            raise FileNotFoundError(f"OCR file not found: {ocr_path}")
        raw_text = ocr_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return []
        try:
            payload: object = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid OCR JSON: {ocr_path}: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(f"OCR document must be an object: {ocr_path}")
        payload_data = cast(dict[str, object], payload)
        lines: object = payload_data.get("LINE")
        if lines is None and isinstance(payload_data.get("PAGE"), list):
            lines = []
        if not isinstance(lines, list):
            raise ValueError(f"OCR document has no LINE list: {ocr_path}")
        lines = cast(list[object], lines)
        width, height = _image_size(image_path)
        blocks: list[OCRBlock] = []
        for raw_line in lines:
            line = OCRLineInput.from_value(raw_line)
            if line is None:
                continue
            blocks.append(OCRBlock(
                text=line.text,
                bbox=line.bbox.to_pixels(width, height),
                confidence=line.confidence,
            ))
        return blocks


def _image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.width, image.height


