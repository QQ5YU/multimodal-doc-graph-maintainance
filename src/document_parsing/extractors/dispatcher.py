from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..errors import ExtractionError, ProviderError
from ..models import ParsedComponent, ParsedDocument, ParsedPage
from ..parsers.doclayout.roles import image_role
from ..parsers.ocr import OCRBlock
from ..parsers.ocr.base import OCRProvider
from .base import FineDispatcher, FineExtractor


class FineComponentDispatcher:
    def __init__(
        self,
        paragraph_extractor: FineExtractor,
        table_extractor: FineExtractor,
        image_extractor: FineExtractor,
    ) -> None:
        self._extractors: dict[str, FineExtractor] = {
            "paragraph": paragraph_extractor,
            "table": table_extractor,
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
        except (ExtractionError, ProviderError) as exc:
            if not safe:
                raise
            detail = f"{type(exc).__name__}: {exc}"
            if component.type == "image":
                detail = f"vlm_error: {detail}"
            metadata = {**component.metadata, "extraction_error": detail}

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


def extract_fine_components(
    document: ParsedDocument,
    dispatcher: FineDispatcher,
    ocr_provider: OCRProvider | None,
) -> ParsedDocument:
    pages: list[ParsedPage] = []

    for page in document.pages:
        ocr_blocks = _page_ocr_blocks(page, ocr_provider)
        components: list[ParsedComponent] = []
        for component in page.components:
            if (
                component.type == "image"
                and not component.source_path
                and not page.image_path
            ):
                continue
            components.append(
                dispatcher.extract(component, page, ocr_blocks, safe=True)
            )
        pages.append(replace(page, components=components))

    return replace(document, pages=pages)


def _page_ocr_blocks(
    page: ParsedPage,
    ocr_provider: OCRProvider | None,
) -> list[OCRBlock]:
    if ocr_provider is not None:
        if not page.image_path:
            raise FileNotFoundError(
                f"Page image path is required to read OCR for {page.page_id}"
            )
        return ocr_provider.read(page.page_id, Path(page.image_path))

    blocks: list[OCRBlock] = []
    for component in page.components:
        if not component.content or not component.bbox:
            continue
        for line in component.content.splitlines():
            text = line.strip()
            if text:
                blocks.append(OCRBlock(text, component.bbox))

    return blocks
