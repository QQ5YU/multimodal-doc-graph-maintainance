from collections.abc import Mapping
from typing import cast

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from ...models import ParsedComponentType
from .roles import role_for_label


class DocLayoutObjectInput(BaseModel):
    label: str
    bbox: tuple[float, float, float, float] | None = None
    order: int | None = None
    metadata: dict[str, object] = Field(default_factory=dict, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _prepare(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ValueError("DocLayout object must be a mapping")
        fields = cast(dict[str, object], value)
        data = dict(fields)
        data["bbox"] = _component_bbox(fields)
        data["metadata"] = dict(fields)
        return data

    @field_validator("label", mode="before")
    @classmethod
    def _normalize_label(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("DocLayout object must contain a non-empty string 'label'")
        return value.strip().lower()

    @field_validator("order", mode="before")
    @classmethod
    def _normalize_order(cls, value: object) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @property
    def component_type(self) -> ParsedComponentType:
        return (
            "table" if self.label == "table"
            else "image" if self.label in {"figure", "image", "picture"}
            else "paragraph"
        )

    @property
    def role(self) -> str | None:
        return role_for_label(self.label)


def _component_bbox(value: Mapping[str, object]) -> tuple[float, float, float, float] | None:
    bbox_value = value.get("bbox")
    if not isinstance(bbox_value, list):
        return None
    bbox = cast(list[object], bbox_value)
    if len(bbox) != 4:
        return None
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float, str))
        for item in bbox
    ):
        raise ValueError("DocLayout bbox must contain four numbers")
    values = tuple(
        float(item) for item in bbox
        if isinstance(item, (int, float, str)) and not isinstance(item, bool)
    )
    if len(values) != 4:
        return None
    return values
