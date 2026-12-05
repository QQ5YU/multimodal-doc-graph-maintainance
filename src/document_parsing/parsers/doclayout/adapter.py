from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from PIL import Image

from ...models import (
    ParsedComponent,
    ParsedComponentType,
    ParsedDocument,
    ParsedPage,
)
from ..ocr import OCRBlock, OCRReader, match_text_to_components
from ...extractors import FineComponentDispatcher
from .dedupe import dedupe_components
from .roles import (
    DISCARD_LABELS,
    caption_target_role,
    image_role,
    nearest_target,
    role_for_label,
)


@dataclass(frozen=True)
class DocLayoutObjectInput:
    label: str
    bbox: tuple[float, float, float, float] | None
    order: int | None
    metadata: dict[str, object]

    @classmethod
    def from_value(cls, value: object) -> DocLayoutObjectInput:
        if not isinstance(value, dict):
            raise ValueError("DocLayout object must be a mapping")
        fields = cast(dict[str, object], value)
        raw_label = fields.get("label", "paragraph")
        label = raw_label.lower() if isinstance(raw_label, str) else str(raw_label).lower()
        bbox = _component_bbox(fields)
        raw_order = fields.get("order")
        order = raw_order if isinstance(raw_order, int) and not isinstance(raw_order, bool) else None
        return cls(label, bbox, order, dict(fields))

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


class DocLayoutAdapter:
    def parse(
        self,
        detections_path: Path,
        images_dir: Path | None = None,
    ) -> list[ParsedDocument]:
        value = json.loads(detections_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"DocLayout detections must be an object: {detections_path}")
        value = cast(dict[str, object], value)
        documents: list[ParsedDocument] = []
        for image_name, raw_components in value.items():
            if not isinstance(raw_components, list):
                raise ValueError(f"DocLayout components must be a list: {image_name}")
            raw_components = cast(list[object], raw_components)
            page_id = Path(image_name).stem
            image_path = images_dir / image_name if images_dir is not None else None
            width, height = _image_size(image_path)
            components = _components(
                [
                    cast(dict[str, Any], item)
                    for item in raw_components
                    if isinstance(item, dict)
                ],
                document_id=page_id,
                page_id=page_id,
                ocr_blocks=[],
            )
            documents.append(ParsedDocument(
                document_id=page_id,
                pages=[ParsedPage(
                    page_id=page_id,
                    image_path=str(image_path) if image_path is not None else None,
                    width=width,
                    height=height,
                    components=components,
                )],
                metadata={"source": "doclayout", "detections": str(detections_path)},
            ))
        return documents

    def parse_dataset_manifest(
        self,
        manifest_path: Path,
        images_dir: Path,
        detections_path: Path,
        ocr_reader: OCRReader | None = None,
    ) -> list[ParsedDocument]:
        raw_detections: object = json.loads(
            detections_path.read_text(encoding="utf-8")
        )
        if not isinstance(raw_detections, dict):
            raise ValueError(f"DocLayout detections must be an object: {detections_path}")
        detections: dict[str, object] = cast(dict[str, object], raw_detections)
        documents: list[ParsedDocument] = []
        with manifest_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                raw_value: object = json.loads(line)
                if not isinstance(raw_value, dict):
                    raise ValueError(f"Manifest entry must be an object: {manifest_path}:{line_number}")
                value: dict[str, object] = cast(dict[str, object], raw_value)
                document_id = value.get("doc_id")
                page_ids = value.get("page_ids")
                if not isinstance(document_id, str) or not isinstance(page_ids, list):
                    raise ValueError(f"Invalid document manifest entry: {manifest_path}:{line_number}")
                page_ids = cast(list[object], page_ids)
                pages: list[ParsedPage] = []
                for page_id in page_ids:
                    if not isinstance(page_id, str):
                        raise ValueError(f"Invalid page_id: {manifest_path}:{line_number}")
                    image_path = images_dir / f"{page_id}.jpg"
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Page image not found: {image_path}")
                    raw_components: object = detections.get(image_path.name, [])
                    if not isinstance(raw_components, list):
                        raise ValueError(f"Invalid detections for {image_path.name}")
                    raw_components = cast(list[object], raw_components)
                    ocr_blocks = (
                        ocr_reader.read(page_id, image_path)
                        if ocr_reader is not None
                        else []
                    )
                    width, height = _image_size(image_path)
                    pages.append(ParsedPage(
                        page_id=page_id,
                        image_path=str(image_path),
                        width=width,
                        height=height,
                        components=_components(
                            [
                                cast(dict[str, Any], item)
                                for item in raw_components
                                if isinstance(item, dict)
                            ],
                            document_id=document_id,
                            page_id=page_id,
                            ocr_blocks=ocr_blocks,
                        ),
                    ))
                documents.append(ParsedDocument(
                    document_id=document_id,
                    pages=pages,
                    metadata={"source": "doclayout", "manifest": str(manifest_path)},
                ))
        return documents

    def parse_dataset_entry(
        self,
        value: dict[str, object],
        images_dir: Path,
        detections: dict[str, list[dict[str, Any]]],
        manifest_path: Path,
        ocr_reader: OCRReader | None = None,
        fine_dispatcher: FineComponentDispatcher | None = None,
    ) -> ParsedDocument:
        document_id = value.get("doc_id")
        page_ids = value.get("page_ids")
        if not isinstance(document_id, str) or not isinstance(page_ids, list):
            raise ValueError(f"Invalid document manifest entry: {manifest_path}")
        page_ids = cast(list[object], page_ids)
        pages: list[ParsedPage] = []
        for page_id in page_ids:
            if not isinstance(page_id, str):
                raise ValueError(f"Invalid page_id: {manifest_path}")
            image_path = images_dir / f"{page_id}.jpg"
            if not image_path.is_file():
                raise FileNotFoundError(f"Page image not found: {image_path}")
            ocr_blocks = (
                ocr_reader.read(page_id, image_path)
                if ocr_reader is not None
                else []
            )
            width, height = _image_size(image_path)
            page = ParsedPage(
                page_id=page_id,
                image_path=str(image_path),
                width=width,
                height=height,
                components=_components(
                    detections.get(image_path.name, []),
                    document_id=document_id,
                    page_id=page_id,
                    ocr_blocks=ocr_blocks,
                ),
            )
            if fine_dispatcher is not None:
                page = replace(
                    page,
                    components=[
                        _with_image_role(
                            fine_dispatcher.extract(
                                component, page, ocr_blocks, safe=True
                            ),
                            width,
                            height,
                        )
                        for component in page.components
                    ],
                )
            pages.append(page)
        return ParsedDocument(
            document_id=document_id,
            pages=pages,
            metadata={"source": "doclayout", "manifest": str(manifest_path)},
        )


def _component(
    value: DocLayoutObjectInput,
    ocr_blocks: list[OCRBlock] | None = None,
    component_id: str | None = None,
) -> ParsedComponent:
    metadata = dict(value.metadata)
    if value.role is not None:
        metadata["role"] = value.role
    if ocr_blocks:
        metadata["ocr_confidence"] = _average_confidence(ocr_blocks)
    return ParsedComponent(
        type=value.component_type,
        component_id=component_id,
        level="coarse",
        bbox=value.bbox,
        order=value.order,
        content=(
            "\n".join(block.text for block in ocr_blocks)
            if ocr_blocks
            else None
        ),
        metadata=metadata,
    )


def _components(
    items: list[dict[str, Any]],
    document_id: str,
    page_id: str,
    ocr_blocks: list[OCRBlock],
) -> list[ParsedComponent]:
    components: list[ParsedComponent] = []
    for index, item in enumerate(items):
        parsed_item = DocLayoutObjectInput.from_value(item)
        if parsed_item.label in DISCARD_LABELS:
            continue
        matched_blocks = (
            []
            if parsed_item.component_type == "image"
            else match_text_to_components(parsed_item.bbox, ocr_blocks)
        )
        components.append(_component(
            parsed_item,
            matched_blocks,
            component_id=f"{document_id}_{page_id}_c{index:02d}",
        ))
    components, _ = dedupe_components(components)
    return _attach_captions(components)


def _attach_captions(components: list[ParsedComponent]) -> list[ParsedComponent]:
    """Merge caption/footnote text into the nearest target and drop the node."""
    kept: list[ParsedComponent] = []
    for component in components:
        label = str(component.metadata.get("label") or "")
        expected_role = caption_target_role(label)
        if expected_role is None:
            kept.append(component)
            continue
        target_id = nearest_target(
            component.bbox,
            [
                (other.component_id, other.bbox)
                for other in components
                if other.component_id is not None
                and other.metadata.get("role") == expected_role
            ],
        )
        target = next(
            (
                other for other in components
                if other.component_id is not None
                and other.component_id == target_id
            ),
            None,
        )
        if target is None:
            component.metadata["role"] = "caption_unmatched"
            kept.append(component)
            continue
        content = (component.content or "").strip()
        if content:
            previous = target.metadata.get("caption")
            target.metadata["caption"] = (
                f"{previous}\n{content}" if previous else content
            )
    return kept


def _with_image_role(
    component: ParsedComponent,
    page_width: int | None,
    page_height: int | None,
) -> ParsedComponent:
    if component.type != "image":
        return component
    role, reason = image_role(
        has_children=bool(component.children),
        bbox=component.bbox,
        page_width=page_width,
        page_height=page_height,
    )
    component.metadata["role"] = role
    if reason is not None:
        component.metadata["discard_reason"] = reason
    return component


def _image_size(path: Path | None) -> tuple[int | None, int | None]:
    if path is None or not path.is_file():
        return None, None
    try:
        with Image.open(path) as image:
            width, height = image.size
    except OSError:
        return None, None
    return int(width), int(height)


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


def _average_confidence(blocks: list[OCRBlock]) -> float | None:
    confidences = [
        block.confidence for block in blocks
        if isinstance(block.confidence, (int, float))
    ]
    return sum(confidences) / len(confidences) if confidences else None
