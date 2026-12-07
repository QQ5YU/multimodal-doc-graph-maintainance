from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ...errors import ExtractionError
from ...models import BBox, ParsedComponent, ParsedPage
from ...parsers.ocr import OCRBlock
from ..models import FineExtraction
from .models import VLMResponse
from .base import VLMProvider


class ImageFineExtractor:
    def __init__(
        self,
        provider: VLMProvider,
        prompt: str,
        max_image_size: int = 1024,
        jpeg_quality: int = 85,
    ) -> None:
        self.provider = provider
        self.prompt = prompt
        self.max_image_size = max_image_size
        self.jpeg_quality = jpeg_quality

    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction:
        if not component.component_id:
            raise ExtractionError("Image component is missing component_id")
        if not component.bbox:
            raise ExtractionError("Image component is missing bbox")
        from PIL import Image

        if component.source_path:
            image_path = Path(component.source_path)
            if not image_path.is_file():
                raise FileNotFoundError(f"Component image not found: {image_path}")
            with Image.open(image_path) as image:
                pixel_crop_box = (0, 0, image.width, image.height)
                page_bounds = component.bbox
                image_bytes = _encode_crop(
                    image,
                    pixel_crop_box,
                    self.max_image_size,
                    self.jpeg_quality,
                )
        else:
            if not page.image_path:
                raise FileNotFoundError(
                    "Image component requires a page image or source_path"
                )
            image_path = Path(page.image_path)
            if not image_path.is_file():
                raise FileNotFoundError(f"Page image not found: {image_path}")
            with Image.open(image_path) as image:
                clipped = _clip_box(component.bbox, image.width, image.height)
                if clipped is None:
                    raise ExtractionError(
                        "Image component bbox does not intersect the page image"
                    )
                pixel_crop_box = clipped
                page_bounds = clipped
                image_bytes = _encode_crop(
                    image,
                    pixel_crop_box,
                    self.max_image_size,
                    self.jpeg_quality,
                )
        parsed_response = self.provider.describe(image_bytes, self.prompt)
        return FineExtraction(
            children=_parse_objects(parsed_response, component, page_bounds),
            summary=parsed_response.summary,
        )


class UnconfiguredImageExtractor:
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction:
        raise ExtractionError("parsing.image_vlm.model must be configured")


def _encode_crop(
    image: object,
    crop_box: tuple[int, int, int, int],
    max_image_size: int,
    jpeg_quality: int,
) -> bytes:
    from io import BytesIO

    from PIL import Image

    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    crop = image.crop(crop_box)
    crop.thumbnail(
        (max_image_size, max_image_size),
        Image.Resampling.LANCZOS,
    )
    buffer = BytesIO()
    crop.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=jpeg_quality,
    )
    return buffer.getvalue()


def _parse_objects(
    parsed_response: VLMResponse,
    component: ParsedComponent,
    crop_box: BBox,
) -> list[ParsedComponent]:
    children: list[ParsedComponent] = []

    for index, value in enumerate(parsed_response.objects):
        label = value.label
        children.append(
            ParsedComponent(
                type="visual_object",
                component_id=f"{component.component_id}_o{index:02d}",
                level="fine",
                bbox=_crop_bbox_to_page(value.bbox, crop_box),
                order=index,
                content=value.description or label,
                metadata={
                    "extractor": "vlm",
                    "label": label,
                    **(
                        {"confidence": value.confidence}
                        if value.confidence is not None
                        else {}
                    ),
                },
            )
        )
    return children


def _clip_box(
    bbox: BBox,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    left, top, right, bottom = (
        max(0, min(width, round(bbox[0]))),
        max(0, min(height, round(bbox[1]))),
        max(0, min(width, round(bbox[2]))),
        max(0, min(height, round(bbox[3]))),
    )
    return (left, top, right, bottom) if right > left and bottom > top else None


def _crop_bbox_to_page(
    bbox: BBox,
    crop_box: BBox,
) -> BBox:
    left, top, right, bottom = crop_box
    return (
        left + bbox[0] * (right - left),
        top + bbox[1] * (bottom - top),
        left + bbox[2] * (right - left),
        top + bbox[3] * (bottom - top),
    )
