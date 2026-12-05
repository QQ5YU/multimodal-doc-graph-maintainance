from dataclasses import dataclass
from typing import Annotated

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    field_validator,
)

from ...models import BBox


@dataclass(frozen=True)
class OCRBlock:
    text: str
    bbox: BBox
    confidence: float | None = None


def _coordinate(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("coordinate must be a number")
    return float(value)


Coordinate = Annotated[float, BeforeValidator(_coordinate)]


class OCRBoundingBoxInput(BaseModel):
    left: Coordinate = Field(alias="Left")
    top: Coordinate = Field(alias="Top")
    width: Coordinate = Field(alias="Width")
    height: Coordinate = Field(alias="Height")

    def to_pixels(self, image_width: int, image_height: int) -> BBox:
        return (
            self.left * image_width,
            self.top * image_height,
            (self.left + self.width) * image_width,
            (self.top + self.height) * image_height,
        )


class OCRGeometryInput(BaseModel):
    bounding_box: OCRBoundingBoxInput = Field(alias="BoundingBox")


class OCRLineInput(BaseModel):
    text: str = Field(alias="Text")
    geometry: OCRGeometryInput = Field(alias="Geometry")
    confidence: float | None = Field(default=None, alias="Confidence")

    @field_validator("text")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("text must not be empty")
        return text

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)
