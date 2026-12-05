from __future__ import annotations

from collections.abc import Sequence

from ..models import ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock
from .base import FineExtractor
from .image import ImageVLMExtractor
from .paragraph import ParagraphFineExtractor
from .table import TableFineExtractor


class FineComponentDispatcher:
    def __init__(self, image_extractor: ImageVLMExtractor) -> None:
        self._extractors: dict[str, FineExtractor] = {
            "paragraph": ParagraphFineExtractor(),
            "table": TableFineExtractor(),
            "image": image_extractor,
        }

    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
        safe: bool = False,
    ) -> ParsedComponent:
        extractor = self._extractors.get(component.type)
        metadata = component.metadata
        content = component.content
        image_summary: str | None = None
        if extractor is None:
            children: list[ParsedComponent] = []
        else:
            try:
                if component.type == "image" and hasattr(extractor, "extract_with_summary"):
                    image_summary, children = extractor.extract_with_summary(
                        component, page, ocr_blocks
                    )
                else:
                    children = list(extractor.extract(component, page, ocr_blocks))
            except ValueError as exc:
                if not safe:
                    raise
                children = []
                if component.type == "image":
                    metadata = {
                        **component.metadata,
                        "vlm_error": f"{type(exc).__name__}: {exc}",
                    }
        if component.type == "image" and image_summary:
            content = image_summary
        return ParsedComponent(
            type=component.type,
            component_id=component.component_id,
            level=component.level,
            bbox=component.bbox,
            order=component.order,
            content=content,
            source_path=component.source_path,
            children=children,
            metadata=metadata,
        )
