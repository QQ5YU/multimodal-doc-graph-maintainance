import logging
from typing import cast

from pydantic import BaseModel, ValidationError, field_validator

logger = logging.getLogger(__name__)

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
    bbox: tuple[float, float, float, float]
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
    def _validate_bbox(cls, value: object) -> tuple[float, float, float, float]:
        bbox = _normalized_bbox(value)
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


_ERROR_ORDER = {
    "label": 0,
    "bbox": 1,
    "description": 2,
    "confidence": 3,
}


def _first_error_field(error: ValidationError) -> str | None:
    locations = [
        item["loc"][0]
        for item in error.errors()
        if item["loc"] and isinstance(item["loc"][0], str)
    ]
    if not locations:
        return None
    return min(locations, key=lambda name: _ERROR_ORDER.get(name, len(_ERROR_ORDER)))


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
                field = _first_error_field(exc)
                if field == "bbox":
                    logger.warning(
                        "Dropping VLM object %d due to invalid bbox: %s",
                        index,
                        exc,
                    )
                    continue
                raise ValueError(f"VLM object {index}: {exc}") from exc
            objects.append(obj)
        return objects


def _normalized_bbox(value: object) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list):
        return None
    values = cast(list[object], value)
    if len(values) != 4:
        return None
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float)) for item in values
    ):
        return None
    numbers = [float(item) for item in values if isinstance(item, (int, float))]
    if len(numbers) != 4:
        return None
    left, top, right, bottom = numbers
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
