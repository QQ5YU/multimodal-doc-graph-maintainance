from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from ._types import BBox, ParsedComponentLevel, ParsedComponentType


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedComponent":
        bbox = data.get("bbox")
        return cls(
            type=data["type"],
            component_id=data.get("component_id"),
            level=data.get("level", "coarse"),
            bbox=cast(BBox, tuple(bbox)) if bbox is not None else None,
            order=data.get("order"),
            content=data.get("content"),
            source_path=data.get("source_path"),
            children=[cls.from_dict(c) for c in data.get("children") or []],
            metadata=data.get("metadata") or {},
        )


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedPage":
        return cls(
            page_id=data["page_id"],
            image_path=data.get("image_path"),
            width=data.get("width"),
            height=data.get("height"),
            components=[
                ParsedComponent.from_dict(c) for c in data.get("components") or []
            ],
            metadata=data.get("metadata") or {},
        )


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedDocument":
        return cls(
            document_id=data["document_id"],
            pages=[ParsedPage.from_dict(p) for p in data.get("pages") or []],
            metadata=data.get("metadata") or {},
        )
