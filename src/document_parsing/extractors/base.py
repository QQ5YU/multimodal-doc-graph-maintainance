from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Iterable, Protocol

from ..models import BBox, ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock


@dataclass(frozen=True)
class FineExtraction:
    children: list[ParsedComponent]
    summary: str | None = None


class FineExtractor(Protocol):
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction: ...


def contained_blocks(
    component_bbox: BBox | None,
    blocks: Sequence[OCRBlock],
) -> list[OCRBlock]:
    if component_bbox is None:
        return []
    return [
        block
        for block in blocks
        if (
            component_bbox[0]
            <= (block.bbox[0] + block.bbox[2]) / 2
            <= component_bbox[2]
            and component_bbox[1]
            <= (block.bbox[1] + block.bbox[3]) / 2
            <= component_bbox[3]
        )
    ]


def union_bbox(boxes: Iterable[BBox]) -> BBox | None:
    values = list(boxes)
    if not values:
        return None
    return (
        min(box[0] for box in values),
        min(box[1] for box in values),
        max(box[2] for box in values),
        max(box[3] for box in values),
    )
