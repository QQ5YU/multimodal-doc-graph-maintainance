from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Literal, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib import request

from ..config import ImageVLMConfig
from ..models import BBox, ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock

_MAX_VLM_DIAGNOSTIC_LENGTH = 4000


class _FatalVLMError(RuntimeError):
    """Marks a VLM request error that retrying cannot fix."""


class VLMTruncatedError(ValueError):
    """Model hit the output token cap; retrying the same request cannot help."""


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


def _print_vlm_response_diagnostic(content: object, reason: str) -> None:
    text = repr(content)
    print(
        f"[vlm] {reason}; message content: "
        f"{text[:_MAX_VLM_DIAGNOSTIC_LENGTH]}"
        f"{'... [truncated]' if len(text) > _MAX_VLM_DIAGNOSTIC_LENGTH else ''}",
        file=sys.stderr,
        flush=True,
    )


class ImageVLMExtractor(Protocol):
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> Sequence[ParsedComponent]:
        ...


class VLMProvider(Protocol):
    def describe(self, image: bytes, prompt: str) -> object:
        ...


@dataclass(frozen=True)
class VLMObject:
    label: str
    bbox: tuple[float, float, float, float]
    description: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class VLMResponse:
    summary: str
    objects: tuple[VLMObject, ...]

    @classmethod
    def from_dict(cls, value: object) -> VLMResponse:
        if not isinstance(value, dict):
            raise ValueError("VLM response must contain an objects list")
        response_data = cast(dict[str, object], value)
        summary = response_data.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("VLM response summary must be a non-empty string")
        raw_objects: object = response_data.get("objects")
        if not isinstance(raw_objects, list):
            raise ValueError("VLM response must contain an objects list")
        raw_objects = cast(list[object], raw_objects)
        objects: list[VLMObject] = []
        for index, raw_item in enumerate(raw_objects):
            item: object = raw_item
            if not isinstance(item, dict):
                raise ValueError(f"VLM object {index} must be a JSON object")
            item_data = cast(dict[str, object], item)
            label = item_data.get("label")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"VLM object {index} requires a non-empty label")
            bbox = _normalized_bbox(item_data.get("bbox"))
            if bbox is None:
                # The model occasionally wraps a box (left=1000, right=110).
                # Drop that object instead of the whole crop's objects.
                continue
            description = item_data.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError(f"VLM object {index} description must be a string")
            confidence = item_data.get("confidence")
            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not 0 <= confidence <= 1
            ):
                raise ValueError(f"VLM object {index} confidence must be between 0 and 1")
            objects.append(VLMObject(
                label=label,
                bbox=bbox,
                description=description,
                confidence=float(confidence) if confidence is not None else None,
            ))
        return cls(summary=summary.strip(), objects=tuple(objects))


class OpenAICompatibleVLMProvider:
    """Calls any provider implementing the OpenAI chat-completions shape."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        extra_body: dict[str, object] | None = None,
        response_format: Literal["json_schema", "json_object"] = "json_schema",
        max_retries: int = 2,
        retry_backoff: float = 1.0,
    ) -> None:
        if response_format not in ("json_schema", "json_object"):
            raise ValueError(
                "response_format must be 'json_schema' or 'json_object'"
            )
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_backoff < 0:
            raise ValueError("retry_backoff must be non-negative")
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.extra_body = extra_body or {}
        self.response_format = response_format
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff

    def describe(self, image: bytes, prompt: str) -> object:
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            try:
                return self._describe_once(image, prompt)
            except _FatalVLMError:
                raise
            except VLMTruncatedError:
                raise
            except (ValueError, RuntimeError) as exc:
                if attempt == attempts - 1:
                    raise
                delay = self.retry_backoff * (2 ** attempt)
                print(
                    f"[vlm] retry {attempt + 1}/{self.max_retries} in "
                    f"{delay:.0f}s after {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _describe_once(self, image: bytes, prompt: str) -> object:
        if self.response_format == "json_schema":
            response_format: dict[str, object] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "vlm_objects",
                    "schema": VLM_RESPONSE_SCHEMA,
                },
            }
        else:
            response_format = {"type": "json_object"}
        payload = {
            **self.extra_body,
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(image).decode("ascii"),
                        },
                    },
                ],
            }],
            "response_format": response_format,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request_data = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            self.endpoint, data=request_data, headers=headers, method="POST"
        )

        raw_response = ""
        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                raw_response = response.read().decode("utf-8", errors="replace")
                body = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            text = repr(raw_response)
            print(
                f"[vlm] response is not valid JSON; raw response: "
                f"{text[:_MAX_VLM_DIAGNOSTIC_LENGTH]}"
                f"{'... [truncated]' if len(text) > _MAX_VLM_DIAGNOSTIC_LENGTH else ''}",
                file=sys.stderr,
                flush=True,
            )
            raise RuntimeError(f"VLM request failed: {self.endpoint}") from exc
        except HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            print(
                f"[vlm] HTTP {exc.code} from {self.endpoint}; body: "
                f"{body_text[:_MAX_VLM_DIAGNOSTIC_LENGTH]}"
                f"{'... [truncated]' if len(body_text) > _MAX_VLM_DIAGNOSTIC_LENGTH else ''}",
                file=sys.stderr,
                flush=True,
            )
            hint = ""
            if self.response_format == "json_schema":
                hint = (
                    "; this endpoint may not support response_format=json_schema, "
                    "try parsing.image_vlm.response_format: json_object"
                )
            error_type = _FatalVLMError if (
                exc.code != 429 and exc.code < 500
            ) else RuntimeError
            raise error_type(
                f"VLM request failed: {self.endpoint} (HTTP {exc.code}){hint}"
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"VLM request failed: {self.endpoint}") from exc
        finish_reason = None
        try:
            finish_reason = body["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            pass
        if finish_reason == "length":
            raise VLMTruncatedError(
                "VLM output was truncated at the token limit; "
                "the object list did not fit in max_tokens"
            )
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            text = repr(body)
            print(
                f"[vlm] response has no message content; raw response: "
                f"{text[:_MAX_VLM_DIAGNOSTIC_LENGTH]}"
                f"{'... [truncated]' if len(text) > _MAX_VLM_DIAGNOSTIC_LENGTH else ''}",
                file=sys.stderr,
                flush=True,
            )
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            ) from exc
        if not isinstance(content, str):
            _print_vlm_response_diagnostic(
                content,
                "message content is not a JSON string",
            )
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            )
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            _print_vlm_response_diagnostic(
                content,
                "message content is not valid JSON",
            )
            raise ValueError(
                "VLM response has no valid JSON message content; "
                "raw response was printed above"
            ) from exc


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
    ) -> list[ParsedComponent]:
        return self.extract_with_summary(component, page, ocr_blocks)[1]

    def extract_with_summary(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> tuple[str, list[ParsedComponent]]:
        if not component.component_id:
            raise ValueError("Image component is missing component_id")
        if not component.bbox:
            raise ValueError("Image component is missing bbox")
        from PIL import Image

        if component.source_path:
            image_path = Path(component.source_path)
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Component image not found: {image_path}"
                )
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
                    raise ValueError(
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
        response = self.provider.describe(image_bytes, self.prompt)
        parsed_response = VLMResponse.from_dict(response)
        return parsed_response.summary, _parse_objects(
            parsed_response, component, page_bounds
        )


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


def provider_from_config(config: ImageVLMConfig) -> ImageFineExtractor:
    endpoint = config.endpoint
    model = config.model
    api_key_env = config.api_key_env
    api_key = os.environ.get(api_key_env) if api_key_env else None
    return ImageFineExtractor(
        OpenAICompatibleVLMProvider(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            timeout=config.timeout,
            extra_body=config.extra_body,
            response_format=config.response_format,
            max_retries=config.max_retries,
            retry_backoff=config.retry_backoff,
        ),
        prompt=config.prompt,
        max_image_size=config.max_image_size,
        jpeg_quality=config.jpeg_quality,
    )


def _parse_objects(
    parsed_response: VLMResponse,
    component: ParsedComponent,
    crop_box: tuple[float, float, float, float],
) -> list[ParsedComponent]:
    children: list[ParsedComponent] = []

    for index, value in enumerate(parsed_response.objects):
        label = value.label
        children.append(ParsedComponent(
            type="visual_object",
            component_id=f"{component.component_id}_o{index:02d}",
            level="fine",
            bbox=_crop_bbox_to_page(value.bbox, crop_box),
            order=index,
            content=value.description or label,
            metadata={
                "extractor": "vlm",
                "label": label,
                **({"confidence": value.confidence}
                   if value.confidence is not None else {}),
            },
        ))
    return children


def _normalized_bbox(value: object) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list):
        return None
    values = cast(list[object], value)
    if len(values) != 4:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in values):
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
    bbox: tuple[float, float, float, float],
    crop_box: tuple[float, float, float, float],
) -> BBox:
    left, top, right, bottom = crop_box
    return (
        left + bbox[0] * (right - left),
        top + bbox[1] * (bottom - top),
        left + bbox[2] * (right - left),
        top + bbox[3] * (bottom - top),
    )
