from __future__ import annotations

import json
import importlib
import logging
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, cast

from ...input.models import IMAGE_SUFFIXES
from ...support.files import dump_json
from ._types import DocLayoutModel

logger = logging.getLogger(__name__)


def load_yolo_model(model_path: Path) -> DocLayoutModel:
    try:
        module = importlib.import_module("doclayout_yolo")
    except ImportError as exc:
        raise RuntimeError(
            "DocLayout-YOLO is required for image parsing. "
            "Install it with: pip install .[doclayout]"
        ) from exc
    return cast(DocLayoutModel, module.YOLOv10(str(model_path)))


def _load_detection_cache(
    path: Path,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load cached detections, truncating a partial tail line.

    An interrupted append can leave a half-written last line; everything from
    the first unreadable line on is dropped (those docs recompute) so the
    next append starts on a clean line boundary.
    """
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8")
    cached: dict[str, dict[str, list[dict[str, Any]]]] = {}
    valid_prefix = ""
    for line in text.splitlines(keepends=True):
        if not line.strip():
            valid_prefix += line
            continue
        try:
            row = json.loads(line)
            cached[row["doc_id"]] = row["detections"]
        except (json.JSONDecodeError, KeyError, TypeError):
            break
        valid_prefix += line
    if valid_prefix != text:
        path.write_text(valid_prefix, encoding="utf-8")
    return cached


class DocLayoutDetector:
    def __init__(
        self,
        output_dir: Path,
        model_factory: Callable[[], DocLayoutModel],
        fingerprint: str,
        confidence: float = 0.2,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.output_dir = output_dir
        self._model_factory = model_factory
        self._fingerprint = fingerprint
        self._model: DocLayoutModel | None = None
        self.confidence = confidence
        self.device = device
        self.batch_size = batch_size

    def _get_model(self) -> DocLayoutModel:
        if self._model is None:
            self._model = self._model_factory()
        return self._model

    @staticmethod
    def _chunk_paths(
        paths: Sequence[Path], batch_size: int
    ) -> Iterator[Sequence[Path]]:
        for i in range(0, len(paths), batch_size):
            yield paths[i : i + batch_size]

    def _detect_batch(
        self, model: DocLayoutModel, batch: Sequence[Path]
    ) -> dict[str, list[dict[str, Any]]]:
        results = model.predict(
            [str(p) for p in batch],
            conf=self.confidence,
            device=self.device,
            verbose=False,
            batch=len(batch),
        )

        detections: dict[str, list[dict[str, Any]]] = {}
        for image_path, result in zip(batch, results, strict=False):
            components: list[dict[str, Any]] = []
            for order, (box, confidence, class_id) in enumerate(
                zip(
                    result.boxes.xyxy.tolist(),
                    result.boxes.conf.tolist(),
                    result.boxes.cls.tolist(),
                    strict=False,
                )
            ):
                label = result.names[int(class_id)]
                components.append(
                    {
                        "label": label,
                        "bbox": box,
                        "confidence": float(confidence),
                        "order": order,
                    }
                )
            detections[image_path.name] = components
        return detections

    def detect_images(self, input_paths: Path | Sequence[Path]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model = self._get_model()
        detections: dict[str, list[dict[str, Any]]] = {}

        if isinstance(input_paths, Path):
            image_paths = sorted(
                path
                for path in input_paths.iterdir()
                if path.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            image_paths = sorted(input_paths)
        total_images = len(image_paths)
        logger.info("processing %d images on %s", total_images, self.device)

        processed_images = 0
        for batch in self._chunk_paths(image_paths, self.batch_size):
            detections.update(self._detect_batch(model, batch))
            processed_images += len(batch)
            if (
                processed_images == 1
                or processed_images % 10 == 0
                or processed_images == total_images
            ):
                logger.info(
                    "processed %d/%d images", processed_images, total_images
                )

        detections_path = self.output_dir / "detections.json"
        dump_json(detections_path, detections)

        return detections_path

    def detect_documents(
        self,
        documents: Iterable[tuple[str, Sequence[Path]]],
    ) -> Iterator[dict[str, list[dict[str, Any]]]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        groups = list(documents)
        total_images = sum(len(paths) for _, paths in groups)
        processed_images = 0
        logger.info("processing %d images on %s", total_images, self.device)

        detections_path = self.output_dir / f"detections-{self._fingerprint}.jsonl"
        cached = _load_detection_cache(detections_path)
        written = set(cached)

        model: DocLayoutModel | None = None
        with detections_path.open("a", encoding="utf-8") as handle:
            for doc_id, image_paths in groups:
                if doc_id in cached:
                    yield cached[doc_id]
                    continue
                if model is None:
                    model = self._get_model()
                document_detections: dict[str, list[dict[str, Any]]] = {}
                for batch in self._chunk_paths(image_paths, self.batch_size):
                    document_detections.update(self._detect_batch(model, batch))
                    processed_images += len(batch)
                    if (
                        processed_images == 1
                        or processed_images % 10 == 0
                        or processed_images == total_images
                    ):
                        logger.info(
                            "processed %d/%d images", processed_images, total_images
                        )
                if doc_id not in written:
                    handle.write(
                        json.dumps(
                            {
                                "doc_id": doc_id,
                                "detections": document_detections,
                            }
                        )
                        + "\n"
                    )
                    handle.flush()
                    written.add(doc_id)
                yield document_detections
