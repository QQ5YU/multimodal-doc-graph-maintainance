from __future__ import annotations

import json
import importlib
from pathlib import Path
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Protocol


class DocLayoutModel(Protocol):
    def predict(
        self,
        source: Sequence[str],
        conf: float = 0.25,
        device: str = "cpu",
        verbose: bool = False,
        batch: int = 1,
    ) -> list[Any]: ...


class DocLayoutDetector:
    def __init__(
        self,
        model_path: Path,
        output_dir: Path,
        confidence: float = 0.2,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self.model_path = model_path
        self.output_dir = output_dir
        self.confidence = confidence
        self.device = device
        self.batch_size = batch_size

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
        for image_path, result in zip(batch, results):
            components: list[dict[str, Any]] = []
            for box, confidence, class_id in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.cls.tolist(),
            ):
                label = result.names[int(class_id)]
                components.append(
                    {
                        "label": label,
                        "bbox": box,
                        "confidence": float(confidence),
                    }
                )
            detections[image_path.name] = components
        return detections

    def detect_images(self, input_paths: Path | Sequence[Path]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            module = importlib.import_module("doclayout_yolo")
        except ImportError as exc:
            raise RuntimeError(
                "DocLayout-YOLO is required for image parsing. "
                "Install requirements-document-parsing.txt."
            ) from exc

        model_class = getattr(module, "YOLOv10")
        model = model_class(str(self.model_path))
        detections: dict[str, list[dict[str, Any]]] = {}

        if isinstance(input_paths, Path):
            image_paths = sorted(
                path
                for path in input_paths.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
        else:
            image_paths = sorted(input_paths)
        total_images = len(image_paths)
        print(
            f"[doclayout] processing {total_images} images on {self.device}", flush=True
        )

        processed_images = 0
        for batch in self._chunk_paths(image_paths, self.batch_size):
            detections.update(self._detect_batch(model, batch))
            processed_images += len(batch)
            if (
                processed_images == 1
                or processed_images % 25 == 0
                or processed_images == total_images
            ):
                print(
                    f"[doclayout] {processed_images}/{total_images} images processed",
                    flush=True,
                )

        detections_path = self.output_dir / "detections.json"
        detections_path.write_text(
            json.dumps(detections, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        return detections_path

    def detect_documents(
        self,
        documents: Iterable[tuple[str, Sequence[Path]]],
    ) -> Iterator[dict[str, list[dict[str, Any]]]]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            module = importlib.import_module("doclayout_yolo")
        except ImportError as exc:
            raise RuntimeError(
                "DocLayout-YOLO is required for image parsing. "
                "Install requirements-document-parsing.txt."
            ) from exc

        groups = list(documents)
        total_images = sum(len(paths) for _, paths in groups)
        processed_images = 0
        print(
            f"[doclayout] processing {total_images} images on {self.device}",
            flush=True,
        )

        detections_path = self.output_dir / "detections.jsonl"
        cached: dict[str, dict[str, list[dict[str, Any]]]] = {}
        written: set[str] = set()
        if detections_path.exists():
            with detections_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    cached[row["doc_id"]] = row["detections"]
                    written.add(row["doc_id"])

        model: Any = None
        with detections_path.open("a", encoding="utf-8") as handle:
            for doc_id, image_paths in groups:
                if doc_id in cached:
                    yield cached[doc_id]
                    continue
                if model is None:
                    model = getattr(module, "YOLOv10")(str(self.model_path))
                document_detections: dict[str, list[dict[str, Any]]] = {}
                for batch in self._chunk_paths(image_paths, self.batch_size):
                    document_detections.update(self._detect_batch(model, batch))
                    processed_images += len(batch)
                    if (
                        processed_images == 1
                        or processed_images % 25 == 0
                        or processed_images == total_images
                    ):
                        print(
                            f"[doclayout] {processed_images}/{total_images} images processed",
                            flush=True,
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
