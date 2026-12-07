from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..models import ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock
from .models import FineExtraction


class FineExtractor(Protocol):
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction: ...


class FineDispatcher(Protocol):
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
        safe: bool = False,
    ) -> ParsedComponent: ...
