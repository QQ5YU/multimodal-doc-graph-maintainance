from __future__ import annotations

from typing import Literal, TypeAlias

BBox: TypeAlias = tuple[float, float, float, float]
ParsedComponentType: TypeAlias = Literal[
    "paragraph", "table", "image", "sentence", "row", "visual_object"
]
ParsedComponentLevel: TypeAlias = Literal["coarse", "fine"]
