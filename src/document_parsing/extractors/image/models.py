from typing import cast

from pydantic import BaseModel, ValidationError, field_validator

from ...models import BBox
from .helpers import normalized_bbox

VLM_RESPONSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "maxLength": 500, "minLength": 1},
        "objects": {
            "type": "array",
            "maxItems": 32,
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "bbox": {
                        "type": "array",
                        "items": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 1000,
                        },
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "description": {"type": "string", "maxLength": 80},
                    "confidence": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
                "required": ["label", "bbox", "description"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "objects"],
    "additionalProperties": False,
}


class VLMObject(BaseModel):
    label: str
    bbox: BBox
    description: str | None = None
    confidence: float | None = None

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("label must not be empty")
        return value

    @field_validator("bbox", mode="before")
    @classmethod
    def _validate_bbox(cls, value: object) -> BBox:
        bbox = normalized_bbox(value)
        if bbox is None:
            raise ValueError("bbox is outside the Qwen grid")
        return bbox

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: object) -> object:
        if value is not None and not isinstance(value, str):
            raise ValueError("description must be a string")
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: object) -> object:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError("confidence must be between 0 and 1")
        return float(value)


class VLMResponse(BaseModel):
    summary: str
    objects: tuple[VLMObject, ...]

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        summary = value.strip()
        if not summary:
            raise ValueError("summary must not be empty")
        return summary

    @field_validator("objects", mode="before")
    @classmethod
    def _validate_objects(cls, value: object) -> object:
        if not isinstance(value, list):
            raise ValueError("objects must be a list")
        objects: list[VLMObject] = []
        for index, raw_item in enumerate(cast(list[object], value)):
            if not isinstance(raw_item, dict):
                raise ValueError(f"VLM object {index} must be a JSON object")
            try:
                obj = VLMObject.model_validate(raw_item)
            except ValidationError as exc:
                raise ValueError(f"VLM object {index}: {exc}") from exc
            objects.append(obj)
        return objects
