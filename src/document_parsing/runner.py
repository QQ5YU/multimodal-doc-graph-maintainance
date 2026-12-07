from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Protocol

from .extractors.base import FineDispatcher
from .extractors.dispatcher import extract_fine_components
from .input import InputType, manifest_entries
from .models import DatasetManifestEntry, ParsedDocument
from .output import (
    ParsingSummary,
    document_written,
    manifest_fingerprint_matches,
    write_document,
    write_manifest,
)
from .parsers.ocr import OCRProvider
from .config import ParsingConfig
from .support.files import stable_fingerprint


logger = logging.getLogger(__name__)

_WORKERS = 4


class DocumentDetector(Protocol):
    def detect_images(self, input_paths: Path | Sequence[Path]) -> Path: ...
    def detect_documents(
        self, documents: Iterable[tuple[str, Sequence[Path]]]
    ) -> Iterator[dict[str, list[dict[str, Any]]]]: ...


class DetectionAdapter(Protocol):
    def parse(
        self,
        detections_path: Path,
        images_dir: Path | None = None,
        ocr_provider: OCRProvider | None = None,
    ) -> list[ParsedDocument]: ...
    def parse_dataset_entry(
        self,
        value: DatasetManifestEntry,
        images_dir: Path,
        detections: dict[str, list[dict[str, Any]]],
        manifest_path: Path,
        ocr_provider: OCRProvider | None = None,
    ) -> ParsedDocument: ...


class ContentListParser(Protocol):
    def parse(self, input_path: Path) -> Path: ...


class ContentListAdapter(Protocol):
    def parse(
        self, content_list_path: Path, document_id: str | None = None
    ) -> list[ParsedDocument]: ...


@dataclass(frozen=True)
class PipelineDeps:
    ocr_provider: OCRProvider | None
    dispatcher: FineDispatcher
    detector: DocumentDetector | None
    doclayout_adapter: DetectionAdapter
    mineru_parser: ContentListParser | None
    mineru_adapter: ContentListAdapter | None


def _config_fingerprint(config: ParsingConfig) -> str:
    image_vlm = config.image_vlm.model_dump(mode="json")
    image_vlm.pop("api_key_env", None)
    return stable_fingerprint(
        {
            "image_vlm": image_vlm,
            "paragraph_lang": config.paragraph_lang,
            "doclayout_model_path": str(config.doclayout_model_path.resolve()),
            "doclayout_confidence": config.doclayout_confidence,
            "doclayout_device": config.doclayout_device,
            "ocr_engine": config.ocr_engine,
            "ocr_lang": config.ocr_lang,
            "ocr_device": config.ocr_device,
            "ocr_engine_options": config.ocr_engine_options,
            "mineru_command": config.mineru_command,
        }
    )


def run_parsing(
    config: ParsingConfig, input_type: InputType, deps: PipelineDeps
) -> ParsingSummary:
    summary = ParsingSummary(
        input_type=input_type,
        config_fingerprint=_config_fingerprint(config),
    )

    if input_type is InputType.DATASET_MANIFEST:
        _parse_dataset_manifest_stream(config, summary, deps)
    else:
        _parse_standard_stream(config, input_type, summary, deps)

    write_manifest(config.output_dir, summary.to_dict())

    return summary


def _parse_standard_stream(
    config: ParsingConfig,
    input_type: InputType,
    summary: ParsingSummary,
    deps: PipelineDeps,
) -> None:
    documents = _run_coarse_parsing(config, input_type, deps)
    resumable = manifest_fingerprint_matches(
        config.output_dir, summary.config_fingerprint
    )
    pending_documents = [
        document
        for document in documents
        if not (
            resumable and document_written(document.document_id, config.output_dir)
        )
    ]
    skipped = len(documents) - len(pending_documents)

    if skipped:
        logger.info("resuming, skipped %d already-written documents", skipped)
    if not pending_documents:
        logger.info("all documents already written")
        return

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        _drain_and_write_bounded(
            (
                pool.submit(
                    extract_fine_components,
                    document,
                    deps.dispatcher,
                    deps.ocr_provider,
                )
                for document in pending_documents
            ),
            config.output_dir,
            summary,
        )


def _parse_dataset_manifest_stream(
    config: ParsingConfig,
    summary: ParsingSummary,
    deps: PipelineDeps,
) -> None:
    entries = list(manifest_entries(config.manifest_path, config.images_dir))
    output_dir = config.output_dir
    resumable = manifest_fingerprint_matches(output_dir, summary.config_fingerprint)
    pending_entries = [
        entry
        for entry in entries
        if not (resumable and document_written(entry[0].doc_id, output_dir))
    ]
    skipped = len(entries) - len(pending_entries)

    if skipped:
        logger.info("resuming, skipped %d already-written documents", skipped)

    if not pending_entries:
        logger.info("all documents already written")
        return

    detector = deps.detector
    if detector is None:
        raise RuntimeError("manifest parsing requires a DocLayout detector")

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        _drain_and_write_bounded(
            (
                pool.submit(
                    _parse_and_extract_entry,
                    deps,
                    value,
                    config.images_dir,
                    document_detections,
                    config.manifest_path,
                )
                for (value, _), document_detections in zip(
                    pending_entries,
                    detector.detect_documents(
                        (value.doc_id, paths) for value, paths in pending_entries
                    ),
                    strict=False,
                )
            ),
            output_dir,
            summary,
        )


def _parse_and_extract_entry(
    deps: PipelineDeps,
    value: DatasetManifestEntry,
    images_dir: Path,
    detections: dict[str, list[dict[str, Any]]],
    manifest_path: Path,
) -> ParsedDocument:
    document = deps.doclayout_adapter.parse_dataset_entry(
        value, images_dir, detections, manifest_path, deps.ocr_provider
    )
    return extract_fine_components(document, deps.dispatcher, deps.ocr_provider)


def _drain_and_write_bounded(
    futures: Iterable[Future[ParsedDocument]],
    output_dir: Path,
    summary: ParsingSummary,
) -> None:
    pending: deque[Future[ParsedDocument]] = deque()
    for future in futures:
        pending.append(future)
        if len(pending) >= _WORKERS * 2:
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

    if summary.documents == 1 or summary.documents % 10 == 0:
        logger.info("%d documents written", summary.documents)


def _run_coarse_parsing(
    config: ParsingConfig,
    input_type: InputType,
    deps: PipelineDeps,
) -> list[ParsedDocument]:
    if input_type is InputType.PDF:
        if deps.mineru_parser is None or deps.mineru_adapter is None:
            raise RuntimeError("PDF parsing requires the MinerU parser and adapter")
        content_list = deps.mineru_parser.parse(config.input_path)
        return deps.mineru_adapter.parse(
            content_list, document_id=config.input_path.stem
        )

    if input_type is InputType.IMAGES:
        if deps.detector is None:
            raise RuntimeError("image parsing requires a DocLayout detector")
        if config.input_path.is_dir():
            detections = deps.detector.detect_images(config.input_path)
            images_dir = config.input_path
        else:
            detections = deps.detector.detect_images([config.input_path])
            images_dir = config.input_path.parent
        return deps.doclayout_adapter.parse(
            detections,
            images_dir,
            ocr_provider=deps.ocr_provider,
        )

    raise ValueError(f"Unsupported input type: {input_type}")
