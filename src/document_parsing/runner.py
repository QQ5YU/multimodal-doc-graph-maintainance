from __future__ import annotations

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .input import InputType, resolve_input_type
from .models import (
    DatasetManifestEntry,
    ParsedComponent,
    ParsedDocument,
    ParsedPage,
)
from .output import write_document, write_manifest
from .parsers.doclayout import DocLayoutAdapter, DocLayoutDetector
from .parsers.ocr import OCRBlock, OCRReader
from .parsers.mineru import MineruAdapter, MineruParser
from .extractors import FineComponentDispatcher, provider_from_config
from .config import ParsingConfig


_WORKERS = 4


class ParsingSummary(BaseModel):
    input_type: str
    documents: int = 0
    pages: int = 0
    output_files: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump()


def run_parsing(config: ParsingConfig) -> ParsingSummary:
    input_type = resolve_input_type(config.input_path, config.input_type)
    summary = ParsingSummary(input_type=input_type.value)

    if input_type is InputType.DATASET_MANIFEST:
        _parse_dataset_manifest_stream(config, summary)
    else:
        _parse_standard_stream(config, input_type, summary)

    write_manifest(config.output_dir, summary.to_dict())

    return summary


def _parse_standard_stream(
    config: ParsingConfig,
    input_type: InputType,
    summary: ParsingSummary,
) -> None:
    documents = _run_coarse_parsing(config, input_type)
    pending_documents = [
        document
        for document in documents
        if not _document_output_exists(
            document.document_id,
            config.output_dir,
        )
    ]
    skipped = len(documents) - len(pending_documents)

    if skipped:
        print(
            f"[parser] resuming, skipped {skipped} already-written documents",
            flush=True,
        )
    if not pending_documents:
        print("[parser] all documents already written", flush=True)
        return

    dispatcher = _fine_components_dispatcher(config)
    ocr_reader = _ocr_reader(config)

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        pending: deque[Future[ParsedDocument]] = deque()
        for document in pending_documents:
            pending.append(
                pool.submit(
                    _extract_fine_components,
                    document,
                    dispatcher,
                    ocr_reader,
                )
            )
            if len(pending) >= _WORKERS * 2:
                _write_parsed(pending.popleft(), config.output_dir, summary)
        while pending:
            _write_parsed(pending.popleft(), config.output_dir, summary)


def _parse_dataset_manifest_stream(
    config: ParsingConfig,
    summary: ParsingSummary,
) -> None:
    entries = list(_manifest_entries(config.manifest_path, config.images_dir))
    output_dir = config.output_dir
    pending_entries = [
        entry
        for entry in entries
        if not _document_output_exists(entry[0].doc_id, output_dir)
    ]
    skipped = len(entries) - len(pending_entries)

    if skipped:
        print(
            f"[parser] resuming, skipped {skipped} already-written documents",
            flush=True,
        )

    if not pending_entries:
        print("[parser] all documents already written", flush=True)
        return

    detector = _doclayout_detector(config)
    adapter = DocLayoutAdapter()
    dispatcher = _fine_components_dispatcher(config)
    ocr_reader = _ocr_reader(config)

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        pending: deque[Future[ParsedDocument]] = deque()
        for (value, _), document_detections in zip(
            pending_entries,
            detector.detect_documents(
                (value.doc_id, paths) for value, paths in pending_entries
            ),
        ):
            pending.append(
                pool.submit(
                    _parse_and_extract_entry,
                    adapter,
                    value,
                    config.images_dir,
                    document_detections,
                    config.manifest_path,
                    ocr_reader,
                    dispatcher,
                )
            )
            if len(pending) >= _WORKERS * 2:
                _write_parsed(pending.popleft(), output_dir, summary)
        while pending:
            _write_parsed(pending.popleft(), output_dir, summary)


def _parse_and_extract_entry(
    adapter: DocLayoutAdapter,
    value: DatasetManifestEntry,
    images_dir: Path,
    detections: dict[str, list[dict[str, Any]]],
    manifest_path: Path,
    ocr_reader: OCRReader | None,
    dispatcher: FineComponentDispatcher,
) -> ParsedDocument:
    document = adapter.parse_dataset_entry(
        value, images_dir, detections, manifest_path, ocr_reader
    )
    return _extract_fine_components(document, dispatcher, ocr_reader)


def _fine_components_dispatcher(config: ParsingConfig) -> FineComponentDispatcher:
    return FineComponentDispatcher(provider_from_config(config.image_vlm))


def _doclayout_detector(config: ParsingConfig) -> DocLayoutDetector:
    return DocLayoutDetector(
        model_path=config.doclayout_model_path,
        output_dir=config.doclayout_output_dir,
        confidence=config.doclayout_confidence,
        device=config.doclayout_device,
    )


def _ocr_reader(config: ParsingConfig) -> OCRReader | None:
    return OCRReader(config.ocr_dir) if config.ocr_dir.is_dir() else None


def _extract_fine_components(
    document: ParsedDocument,
    dispatcher: FineComponentDispatcher,
    ocr_reader: OCRReader | None,
) -> ParsedDocument:
    pages: list[ParsedPage] = []

    for page in document.pages:
        ocr_blocks = _extract_page_ocr_blocks(page, ocr_reader)
        components: list[ParsedComponent] = []
        for component in page.components:
            if (
                component.type == "image"
                and not component.source_path
                and not page.image_path
            ):
                continue
            components.append(
                dispatcher.extract(component, page, ocr_blocks, safe=True)
            )
        pages.append(replace(page, components=components))

    return replace(document, pages=pages)


def _extract_page_ocr_blocks(
    page: ParsedPage,
    ocr_reader: OCRReader | None,
) -> list[OCRBlock]:
    if ocr_reader is not None:
        if not page.image_path:
            raise FileNotFoundError(
                f"Page image path is required to read OCR for {page.page_id}"
            )
        return ocr_reader.read(page.page_id, Path(page.image_path))

    blocks: list[OCRBlock] = []
    for component in page.components:
        if not component.content or not component.bbox:
            continue
        for line in component.content.splitlines():
            text = line.strip()
            if text:
                blocks.append(OCRBlock(text, component.bbox))

    return blocks


def _write_parsed(
    future: Future[ParsedDocument],
    output_dir: Path,
    summary: ParsingSummary,
) -> None:
    document = future.result()
    output_path = write_document(document, output_dir)
    summary.documents += 1
    summary.pages += len(document.pages)
    summary.output_files.append(str(output_path))

    if summary.documents == 1 or summary.documents % 10 == 0:
        print(
            f"[parser] {summary.documents} documents written",
            flush=True,
        )


def _document_output_exists(
    document_id: object,
    *output_dirs: Path,
) -> bool:
    if not isinstance(document_id, str) or not document_id:
        return False

    for directory in output_dirs:
        path = directory / f"{document_id}.json"
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False

        return '"vlm_error"' not in text
    return False


def _run_coarse_parsing(
    config: ParsingConfig, input_type: InputType
) -> list[ParsedDocument]:
    if input_type is InputType.PDF:
        content_list = MineruParser(
            command=config.mineru_command,
            output_dir=config.mineru_output_dir,
        ).parse(config.input_path)
        return MineruAdapter().parse(content_list, document_id=config.input_path.stem)

    if input_type is InputType.IMAGES:
        detector = _doclayout_detector(config)
        if config.input_path.is_dir():
            detections = detector.detect_images(config.input_path)
            images_dir = config.input_path
        else:
            detections = detector.detect_images([config.input_path])
            images_dir = config.input_path.parent
        return DocLayoutAdapter().parse(
            detections,
            images_dir,
            ocr_reader=_ocr_reader(config),
        )

    raise ValueError(f"Unsupported input type: {input_type}")


def _manifest_entries(
    manifest_path: Path, images_dir: Path
) -> Iterator[tuple[DatasetManifestEntry, list[Path]]]:
    with manifest_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "Invalid JSON in dataset manifest "
                    f"{manifest_path}:{line_number}: {exc.msg} "
                    f"(column {exc.colno})"
                ) from exc

            try:
                entry = DatasetManifestEntry.model_validate(value)
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid dataset manifest entry: {manifest_path}:{line_number}: {exc}"
                ) from exc

            yield entry, [images_dir / f"{page_id}.jpg" for page_id in entry.page_ids]
