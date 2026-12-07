from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Sequence

from .config import ImageVLMConfig, ParsingConfig
from .errors import MissingInputError
from .extractors import (
    FineComponentDispatcher,
    FineExtractor,
    ImageFineExtractor,
    ParagraphFineExtractor,
    SpacySentenceSplitter,
    TableFineExtractor,
    UnconfiguredImageExtractor,
)
from .extractors.image import OpenAICompatibleVLMProvider
from .input import InputType, resolve_input_type
from .parsers.doclayout import DocLayoutAdapter, DocLayoutDetector, load_yolo_model
from .parsers.mineru import MineruAdapter, MineruParser
from .parsers.ocr import EngineOCRProvider, OCRProvider, OCRReader
from .runner import PipelineDeps, run_parsing
from .support.files import stable_fingerprint

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse documents into normalized JSON."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/document_parsing.yaml"),
    )

    for name in ("dataset", "input_path", "output_dir"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)

    return parser


def build_pipeline(config: ParsingConfig, input_type: InputType) -> PipelineDeps:
    api_key = (
        os.environ.get(config.image_vlm.api_key_env)
        if config.image_vlm.api_key_env
        else None
    )
    mineru_home = os.environ.get("MINERU_HOME")
    return PipelineDeps(
        ocr_provider=_build_ocr_provider(
            config,
            required=input_type in (InputType.IMAGES, InputType.DATASET_MANIFEST),
        ),
        dispatcher=FineComponentDispatcher(
            ParagraphFineExtractor(SpacySentenceSplitter(lang=config.paragraph_lang)),
            TableFineExtractor(),
            _build_image_extractor(config.image_vlm, api_key),
        ),
        detector=_build_detector(config) if input_type is not InputType.PDF else None,
        doclayout_adapter=DocLayoutAdapter(),
        mineru_parser=(
            MineruParser(
                command=config.mineru_command,
                output_dir=config.mineru_output_dir,
                home=Path(mineru_home).expanduser() if mineru_home else None,
            )
            if input_type is InputType.PDF
            else None
        ),
        mineru_adapter=MineruAdapter() if input_type is InputType.PDF else None,
    )


def _build_image_extractor(
    config: ImageVLMConfig, api_key: str | None
) -> FineExtractor:
    if config.model is None:
        return UnconfiguredImageExtractor()
    return ImageFineExtractor(
        OpenAICompatibleVLMProvider(
            endpoint=config.endpoint,
            model=config.model,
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


def _build_detector(config: ParsingConfig) -> DocLayoutDetector:
    model_path = config.doclayout_model_path
    try:
        model_stat = model_path.stat()
        model_size: int | None = model_stat.st_size
        model_mtime_ns: int | None = model_stat.st_mtime_ns
    except OSError:
        model_size = None
        model_mtime_ns = None
    return DocLayoutDetector(
        output_dir=config.doclayout_output_dir,
        model_factory=lambda: load_yolo_model(model_path),
        fingerprint=stable_fingerprint(
            {
                "model_path": str(model_path.resolve()),
                "model_size": model_size,
                "model_mtime_ns": model_mtime_ns,
                "confidence": config.doclayout_confidence,
                "device": config.doclayout_device,
            }
        ),
        confidence=config.doclayout_confidence,
        device=config.doclayout_device,
    )


def _build_ocr_provider(
    config: ParsingConfig, required: bool
) -> OCRProvider | None:
    if config.ocr_dir.is_dir():
        return OCRReader(config.ocr_dir)
    if required and config.ocr_engine:
        return EngineOCRProvider(
            config.ocr_output_dir,
            config.ocr_engine,
            lang=config.ocr_lang,
            device=config.ocr_device,
            engine_options=config.ocr_engine_options,
        )
    if required:
        raise MissingInputError(
            f"No OCR source available: precomputed OCR not found at {config.ocr_dir} "
            "and ocr.engine is not configured. Provide OCR files there "
            "or set parsing.ocr.engine in the config."
        )
    return None


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        args = vars(build_parser().parse_args(argv))
        config_path = args.pop("config")
        config = ParsingConfig.load(config_path, args)
        input_type = resolve_input_type(config.input_path, config.input_type)
        deps = build_pipeline(config, input_type)
        summary = run_parsing(config, input_type, deps)
    except (MissingInputError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
    print(json.dumps(summary.to_dict(), ensure_ascii=False), flush=True)
