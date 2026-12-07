from __future__ import annotations

from ...models import BBox
from ...support.geometry import parse_bbox


def validated_bbox(value: object) -> BBox | None:
    if value is None:
        return None
    bbox = parse_bbox(value)
    if bbox is None:
        raise ValueError("expected four numbers")
    return bbox
