from __future__ import annotations

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from collections.abc import Iterator
from typing import cast

from pydantic import BaseModel, Field

from .input import InputType, resolve_input_type
from .models import ParsedComponent, ParsedDocument, ParsedPage
from .output import write_document, write_manifest
from .parsers.doclayout import DocLayoutAdapter, DocLayoutDetector
from .parsers.ocr import OCRBlock, OCRReader
from .parsers.mineru import MineruAdapter, MineruParser
from .extractors import FineComponentDispatcher, provider_from_config
from .config import ParsingConfig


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
        documents = _parse_documents(config, input_type)
        dispatcher = _fine_dispatcher(config)
        ocr_reader = _input_ocr_reader(config)
        documents = [
            _apply_fine_extraction(document, dispatcher, ocr_reader)
            for document in documents
        ]
        _write_documents(documents, config.output_dir, summary)

    write_manifest(config.output_dir, summary.to_dict())

    return summary


def _fine_dispatcher(config: ParsingConfig) -> FineComponentDispatcher:
    return FineComponentDispatcher(provider_from_config(config.image_vlm))


def _input_ocr_reader(config: ParsingConfig) -> OCRReader | None:
    return OCRReader(config.ocr_dir) if config.ocr_dir.is_dir() else None


def _apply_fine_extraction(
    document: ParsedDocument,
    dispatcher: FineComponentDispatcher,
    ocr_reader: OCRReader | None,
) -> ParsedDocument:
    pages: list[ParsedPage] = []

    for page in document.pages:
        ocr_blocks = _page_ocr_blocks(page, ocr_reader)
        components: list[ParsedComponent] = []
        for component in page.components:
            if component.type == "image" and not component.source_path and not page.image_path:
                # MinerU v4 parse output does not carry image sources; skip
                # image components until a source is resolved.
                continue
            components.append(dispatcher.extract(component, page, ocr_blocks, safe=True))
        pages.append(replace(page, components=components))

    return replace(document, pages=pages)


def _page_ocr_blocks(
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


def _write_documents(
    documents: list[ParsedDocument],
    output_dir: Path,
    summary: ParsingSummary,
) -> None:
    for document in documents:
        output_path = write_document(document, output_dir)
        summary.documents += 1
        summary.pages += len(document.pages)
        summary.output_files.append(str(output_path))


def _parse_dataset_manifest_stream(
    config: ParsingConfig,
    summary: ParsingSummary,
) -> None:
    entries = list(_manifest_entries(config.manifest_path, config.images_dir))
    output_dir = config.output_dir
    pending_entries = [
        entry
        for entry in entries
        if not _document_output_exists(entry[0], output_dir)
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

    detector = DocLayoutDetector(
        model_path=config.doclayout_model_path,
        output_dir=config.doclayout_output_dir,
        confidence=config.doclayout_confidence,
        device=config.doclayout_device,
    )
    adapter = DocLayoutAdapter()
    fine_dispatcher = _fine_dispatcher(config)
    ocr_reader = OCRReader(config.ocr_dir) if config.ocr_dir.is_dir() else None

    workers = 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: deque[Future[ParsedDocument]] = deque()
        for (value, _), document_detections in zip(
            pending_entries,
            detector.detect_documents(
                (cast(str, value["doc_id"]), paths)
                for value, paths in pending_entries
            ),
        ):
            pending.append(pool.submit(
                adapter.parse_dataset_entry,
                value,
                config.images_dir,
                document_detections,
                config.manifest_path,
                ocr_reader,
                fine_dispatcher,
            ))
            if len(pending) >= workers * 2:
                _write_parsed(pending.popleft(), output_dir, summary)
        while pending:
            _write_parsed(pending.popleft(), output_dir, summary)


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

    if summary.documents == 1 or summary.documents % 25 == 0:
        print(
            f"[parser] {summary.documents} documents written",
            flush=True,
        )


def _document_output_exists(
    value: dict[str, object],
    *output_dirs: Path,
) -> bool:
    document_id = value.get("doc_id")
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


def _parse_documents(
    config: ParsingConfig, input_type: InputType
) -> list[ParsedDocument]:
    if input_type is InputType.PDF:
        content_list = MineruParser(
            command=config.mineru_command,
            output_dir=config.mineru_output_dir,
        ).parse(config.input_path)
        return MineruAdapter().parse(content_list, document_id=config.input_path.stem)

    if input_type is InputType.IMAGES:
        detector = DocLayoutDetector(
            model_path=config.doclayout_model_path,
            output_dir=config.doclayout_output_dir,
            confidence=config.doclayout_confidence,
            device=config.doclayout_device,
        )
        if config.input_path.is_dir():
            detections = detector.detect_images(config.input_path)
            images_dir = config.input_path
        else:
            detections = detector.detect_images([config.input_path])
            images_dir = config.input_path.parent
        return DocLayoutAdapter().parse(detections, images_dir)

    raise ValueError(f"Unsupported input type: {input_type}")


def _manifest_entries(
    manifest_path: Path, images_dir: Path
) -> Iterator[tuple[dict[str, object], list[Path]]]:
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

            if not isinstance(value, dict):
                raise ValueError(
                    f"Invalid dataset manifest entry: {manifest_path}:{line_number}"
                )

            value = cast(dict[str, object], value)
            document_id = value.get("doc_id")
            page_ids = value.get("page_ids")

            if not isinstance(document_id, str) or not isinstance(page_ids, list):
                raise ValueError(
                    f"Invalid dataset manifest entry: {manifest_path}:{line_number}"
                )

            page_ids = cast(list[object], page_ids)
            paths: list[Path] = []

            for page_id in page_ids:
                if not isinstance(page_id, str):
                    raise ValueError(f"Invalid page_id: {manifest_path}:{line_number}")
                paths.append(images_dir / f"{page_id}.jpg")

            yield {"doc_id": document_id, "page_ids": page_ids}, paths
