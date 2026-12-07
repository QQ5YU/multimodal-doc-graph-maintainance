from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

from ..models import BBox


def parse_bbox(value: object, *, allow_strings: bool = False) -> BBox | None:
    if not isinstance(value, (list, tuple)):
        return None
    values = list(cast(list[object] | tuple[object, ...], value))
    if len(values) != 4:
        return None
    numbers: list[float] = []
    for item in values:
        if isinstance(item, bool):
            return None
        if isinstance(item, (int, float)):
            numbers.append(float(item))
        elif allow_strings and isinstance(item, str):
            try:
                numbers.append(float(item))
            except ValueError:
                return None
        else:
            return None
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def contains_center(outer: BBox, inner: BBox) -> bool:
    center_x = (inner[0] + inner[2]) / 2
    center_y = (inner[1] + inner[3]) / 2
    return outer[0] <= center_x <= outer[2] and outer[1] <= center_y <= outer[3]


class _BBoxBlock(Protocol):
    @property
    def bbox(self) -> BBox: ...


def contained_blocks[T: _BBoxBlock](
    component_bbox: BBox | None, blocks: Sequence[T]
) -> list[T]:
    """Blocks whose center lies in component_bbox, in reading order (y, then x)."""
    if component_bbox is None:
        return []
    matched = [block for block in blocks if contains_center(component_bbox, block.bbox)]
    return sorted(matched, key=lambda block: (block.bbox[1], block.bbox[0]))


def image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.width, image.height
