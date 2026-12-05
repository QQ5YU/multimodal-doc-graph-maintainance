from __future__ import annotations

from collections.abc import Sequence

from ...models import BBox
from .reader import OCRBlock


def match_text_to_components(
    component_bbox: BBox | None,
    blocks: Sequence[OCRBlock],
) -> list[OCRBlock]:
    if component_bbox is None:
        return []
    matched = [
        block for block in blocks
        if _contains_center(component_bbox, block.bbox)
    ]
    return sorted(matched, key=lambda block: (block.bbox[1], block.bbox[0]))


def _contains_center(outer: BBox, inner: BBox) -> bool:
    center_x = (inner[0] + inner[2]) / 2
    center_y = (inner[1] + inner[3]) / 2
    return (
        outer[0] <= center_x <= outer[2]
        and outer[1] <= center_y <= outer[3]
    )
