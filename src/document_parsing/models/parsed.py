from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

BBox = tuple[float, float, float, float]
ParsedComponentType = Literal[
    "paragraph", "table", "image", "sentence", "row", "visual_object"
]
ParsedComponentLevel = Literal["coarse", "fine"]


@dataclass(frozen=True)
class ParsedComponent:
    type: ParsedComponentType
    component_id: str | None = None
    level: ParsedComponentLevel = "coarse"
    bbox: BBox | None = None
    order: int | None = None
    content: str | None = None
    source_path: str | None = None
    children: list["ParsedComponent"] = field(
        default_factory=lambda: list[ParsedComponent]()
    )
    metadata: dict[str, Any] = field(
        default_factory=lambda: dict[str, Any]()
    )

    def __post_init__(self) -> None:
        if self.level == "fine" and self.children:
            raise ValueError("Fine components cannot have children")

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "type": self.type,
            "component_id": self.component_id,
            "level": self.level,
            "bbox": self.bbox,
            "order": self.order,
            "content": self.content,
            "source_path": self.source_path,
            "metadata": self.metadata,
        }
        if self.level == "coarse":
            value["children"] = [child.to_dict() for child in self.children]
        return value


@dataclass(frozen=True)
class ParsedPage:
    page_id: str
    image_path: str | None = None
    width: int | None = None
    height: int | None = None
    components: list[ParsedComponent] = field(
        default_factory=lambda: list[ParsedComponent]()
    )
    metadata: dict[str, Any] = field(
        default_factory=lambda: dict[str, Any]()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "components": [component.to_dict() for component in self.components],
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ParsedDocument:
    document_id: str
    pages: list[ParsedPage] = field(
        default_factory=lambda: list[ParsedPage]()
    )
    metadata: dict[str, Any] = field(
        default_factory=lambda: dict[str, Any]()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "pages": [page.to_dict() for page in self.pages],
            "metadata": self.metadata,
        }
