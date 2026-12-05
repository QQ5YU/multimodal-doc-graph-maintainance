from __future__ import annotations

from collections.abc import Sequence

from ..models import ParsedComponent, ParsedPage
from ..parsers.doclayout.roles import image_role
from ..parsers.ocr import OCRBlock
from .base import FineExtractor
from .paragraph import ParagraphFineExtractor
from .table import TableFineExtractor


class FineComponentDispatcher:
    def __init__(self, image_extractor: FineExtractor) -> None:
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
        if extractor is None:
            raise ValueError(f"Unsupported coarse component type: {component.type!r}")
        metadata = component.metadata
        content = component.content
        children: list[ParsedComponent] = []
        try:
            result = extractor.extract(component, page, ocr_blocks)
            children = result.children
            if result.summary:
                content = result.summary
        except ValueError as exc:
            if not safe:
                raise
            if component.type == "image":
                metadata = {
                    **component.metadata,
                    "vlm_error": f"{type(exc).__name__}: {exc}",
                }

        extracted = ParsedComponent(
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

        if extracted.type == "image":
            role, reason = image_role(
                has_children=bool(extracted.children),
                bbox=extracted.bbox,
                page_width=page.width,
                page_height=page.height,
            )
            extracted.metadata["role"] = role
            if reason is not None:
                extracted.metadata["discard_reason"] = reason
        return extracted
