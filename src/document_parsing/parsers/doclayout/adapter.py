from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from PIL import Image
from pydantic import ValidationError

from ...models import (
    DatasetManifestEntry,
    ParsedComponent,
    ParsedDocument,
    ParsedPage,
)
from ..ocr import OCRBlock, OCRReader, match_text_to_components
from .dedupe import dedupe_components
from .models import DocLayoutObjectInput
from .roles import (
    DISCARD_LABELS,
    caption_target_role,
    nearest_target,
)


class DocLayoutAdapter:
    def parse(
        self,
        detections_path: Path,
        images_dir: Path | None = None,
        ocr_reader: OCRReader | None = None,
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
            ocr_blocks = (
                ocr_reader.read(page_id, image_path)
                if ocr_reader is not None and image_path is not None
                else []
            )
            components = _components(
                [
                    cast(dict[str, Any], item)
                    for item in raw_components
                    if isinstance(item, dict)
                ],
                document_id=page_id,
                page_id=page_id,
                ocr_blocks=ocr_blocks,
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
                try:
                    raw_value: object = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in dataset manifest {manifest_path}:{line_number}: {exc}"
                    ) from exc
                try:
                    entry = DatasetManifestEntry.model_validate(raw_value)
                except ValidationError as exc:
                    raise ValueError(
                        f"Invalid document manifest entry: {manifest_path}:{line_number}: {exc}"
                    ) from exc
                document_id = entry.doc_id
                pages: list[ParsedPage] = []
                for page_id in entry.page_ids:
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
        value: DatasetManifestEntry,
        images_dir: Path,
        detections: dict[str, list[dict[str, Any]]],
        manifest_path: Path,
        ocr_reader: OCRReader | None = None,
    ) -> ParsedDocument:
        document_id = value.doc_id
        pages: list[ParsedPage] = []
        for page_id in value.page_ids:
            image_path = images_dir / f"{page_id}.jpg"
            if not image_path.is_file():
                raise FileNotFoundError(f"Page image not found: {image_path}")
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
                    detections.get(image_path.name, []),
                    document_id=document_id,
                    page_id=page_id,
                    ocr_blocks=ocr_blocks,
                ),
            ))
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
        try:
            parsed_item = DocLayoutObjectInput.model_validate(item)
        except ValidationError as exc:
            raise ValueError(f"Invalid DocLayout object: {exc}") from exc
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


def _image_size(path: Path | None) -> tuple[int | None, int | None]:
    if path is None or not path.is_file():
        return None, None
    try:
        with Image.open(path) as image:
            width, height = image.size
    except OSError:
        return None, None
    return int(width), int(height)


def _average_confidence(blocks: list[OCRBlock]) -> float | None:
    confidences = [
        block.confidence for block in blocks
        if isinstance(block.confidence, (int, float))
    ]
    return sum(confidences) / len(confidences) if confidences else None
