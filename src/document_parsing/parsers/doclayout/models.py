from typing import cast

from pydantic import (
    BaseModel,
    field_validator,
    model_validator,
)

from ...models import BBox, ParsedComponentType
from .helpers import component_bbox
from .roles import role_for_label


class DocLayoutObjectInput(BaseModel):
    label: str
    bbox: BBox | None = None
    order: int | None = None
    confidence: float | None = None

    @model_validator(mode="before")
    @classmethod
    def _prepare(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ValueError("DocLayout object must be a mapping")
        fields = cast(dict[str, object], value)
        data = dict(fields)
        data["bbox"] = component_bbox(fields)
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

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    @property
    def component_type(self) -> ParsedComponentType:
        return (
            "table"
            if self.label == "table"
            else "image"
            if self.label in {"figure", "image", "picture"}
            else "paragraph"
        )

    @property
    def role(self) -> str | None:
        return role_for_label(self.label)
