from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from ._types import BBox, ParsedComponentLevel, ParsedComponentType


class _ComponentData(BaseModel):
    type: ParsedComponentType
    component_id: str | None = None
    level: ParsedComponentLevel = "coarse"
    bbox: BBox | None = None
    order: int | None = None
    content: str | None = None
    source_path: str | None = None
    children: list["_ComponentData"] = Field(
        default_factory=lambda: list[_ComponentData]()
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class _PageData(BaseModel):
    page_id: str
    image_path: str | None = None
    width: int | None = None
    height: int | None = None
    components: list[_ComponentData] = Field(
        default_factory=lambda: list[_ComponentData]()
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class _DocumentData(BaseModel):
    document_id: str
    pages: list[_PageData] = Field(default_factory=lambda: list[_PageData]())
    metadata: dict[str, Any] = Field(default_factory=dict)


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
        return _component_from_data(_ComponentData.model_validate(data))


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
        return _page_from_data(_PageData.model_validate(data))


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
        return _document_from_data(_DocumentData.model_validate(data))


def _component_from_data(data: _ComponentData) -> ParsedComponent:
    return ParsedComponent(
        type=data.type,
        component_id=data.component_id,
        level=data.level,
        bbox=data.bbox,
        order=data.order,
        content=data.content,
        source_path=data.source_path,
        children=[_component_from_data(c) for c in data.children],
        metadata=data.metadata,
    )


def _page_from_data(data: _PageData) -> ParsedPage:
    return ParsedPage(
        page_id=data.page_id,
        image_path=data.image_path,
        width=data.width,
        height=data.height,
        components=[_component_from_data(c) for c in data.components],
        metadata=data.metadata,
    )


def _document_from_data(data: _DocumentData) -> ParsedDocument:
    return ParsedDocument(
        document_id=data.document_id,
        pages=[_page_from_data(p) for p in data.pages],
        metadata=data.metadata,
    )
