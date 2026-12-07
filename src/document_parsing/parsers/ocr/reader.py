from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from ...support.geometry import image_size
from .models import OCRBlock, OCRLineInput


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
        width, height = image_size(image_path)
        blocks: list[OCRBlock] = []
        for index, raw_line in enumerate(lines):
            try:
                line = OCRLineInput.model_validate(raw_line)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid OCR line {index} in {ocr_path}: {exc}"
                ) from exc
            blocks.append(OCRBlock(
                text=line.text,
                bbox=line.geometry.bounding_box.to_pixels(width, height),
                confidence=line.confidence,
            ))
        return blocks


