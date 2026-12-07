from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol, TypeAlias

from .models import OCRBlock

OCREngine: TypeAlias = Literal["rapidocr", "paddleocr", "easyocr", "tesseract"]


class OCRProvider(Protocol):
    def read(self, page_id: str, image_path: Path) -> list[OCRBlock]: ...
