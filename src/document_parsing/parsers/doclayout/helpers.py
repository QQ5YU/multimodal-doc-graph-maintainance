from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from ...models import BBox
from ...support.geometry import parse_bbox


def component_bbox(value: Mapping[str, object]) -> BBox | None:
    bbox_value = value.get("bbox")
    bbox = parse_bbox(bbox_value, allow_strings=True)
    if (
        bbox is None
        and isinstance(bbox_value, list)
        and len(cast(list[object], bbox_value)) == 4
    ):
        raise ValueError("DocLayout bbox must contain four numbers")
    return bbox
