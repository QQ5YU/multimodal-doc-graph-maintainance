from __future__ import annotations

from ...models import BBox
from ...support.geometry import parse_bbox


def normalized_bbox(value: object) -> BBox | None:
    bbox = parse_bbox(value)
    if bbox is None:
        return None
    left, top, right, bottom = bbox
    if max(left, top, right, bottom) <= 1.0:
        return None
    if not (0.0 <= left < right <= 1000.0):
        return None
    if not (0.0 <= top < bottom <= 1000.0):
        return None

    return (
        left / 1000.0,
        top / 1000.0,
        right / 1000.0,
        bottom / 1000.0,
    )
