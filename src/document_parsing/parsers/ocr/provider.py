from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Mapping, cast

from PIL import Image

from ._types import (
    OCRRow,
    OCROutput,
    OCRRunner,
    EasyEngine,
    PaddleV2Engine,
    PaddleV3Engine,
    RapidEngine,
    SupportsImageToData,
    SupportsToList,
    TesseractLine,
)
from ...support.files import dump_json, stable_fingerprint
from ...support.geometry import image_size
from .base import OCREngine, OCRProvider
from .models import OCRBlock
from .reader import OCRReader


class EngineOCRProvider:
    def __init__(
        self,
        output_dir: Path,
        engine: OCREngine,
        lang: str | None = None,
        device: str = "cpu",
        engine_options: dict[str, object] | None = None,
        runner: OCRRunner | None = None,
        reader: OCRProvider | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.engine = engine
        self._fingerprint = stable_fingerprint(
            {
                "engine": engine,
                "lang": lang,
                "device": device,
                "engine_options": engine_options or {},
            }
        )
        self._reader = reader or OCRReader(output_dir / engine / self._fingerprint)
        self._lock = threading.Lock()
        self._run: OCRRunner
        if runner is not None:
            self._run = runner
            return
        match engine:
            case "rapidocr":
                try:
                    from rapidocr_onnxruntime import RapidOCR  # pyright: ignore[reportMissingImports, reportUnknownVariableType, reportMissingTypeStubs]
                except ImportError as exc:
                    raise RuntimeError(
                        "RapidOCR is required for ocr.engine='rapidocr'. "
                        "Install it locally: pip install rapidocr-onnxruntime"
                    ) from exc
                rapid = cast(RapidEngine, RapidOCR(**(engine_options or {})))  # pyright: ignore[reportArgumentType]
                self._run = lambda path: _run_rapidocr(rapid, path)
            case "paddleocr":
                try:
                    from paddleocr import PaddleOCR  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
                except ImportError as exc:
                    raise RuntimeError(
                        "PaddleOCR is required for ocr.engine='paddleocr'. "
                        "Install it locally: pip install paddleocr"
                    ) from exc
                options = dict(engine_options or {})
                if lang:
                    options.setdefault("lang", lang)
                paddle = cast(PaddleV2Engine, PaddleOCR(**options))
                self._run = lambda path: _run_paddleocr(paddle, path)
            case "easyocr":
                try:
                    import easyocr  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
                except ImportError as exc:
                    raise RuntimeError(
                        "EasyOCR is required for ocr.engine='easyocr'. "
                        "Install it locally: pip install easyocr"
                    ) from exc
                langs = lang.split("+") if lang else ["en"]
                easy_engine = cast(
                    EasyEngine,
                    easyocr.Reader(  # pyright: ignore[reportUnknownMemberType]
                        lang_list=langs, gpu=device == "cuda", **(engine_options or {})
                    ),
                )
                self._run = lambda path: _run_easyocr(easy_engine, path)
            case "tesseract":
                try:
                    import pytesseract  # pyright: ignore[reportMissingImports, reportUnknownVariableType]
                except ImportError as exc:
                    raise RuntimeError(
                        "pytesseract is required for ocr.engine='tesseract'. "
                        "Install it locally: pip install pytesseract "
                        "and the tesseract system binary"
                    ) from exc

                tesseract = cast(SupportsImageToData, pytesseract)
                self._run = lambda path: _run_tesseract(tesseract, path)

    def read(self, page_id: str, image_path: Path) -> list[OCRBlock]:
        cache_path = (
            self.output_dir / self.engine / self._fingerprint / f"{page_id}.json"
        )
        if cache_path.is_file():
            return self._reader.read(page_id, image_path)
        with self._lock:
            if cache_path.is_file():
                return self._reader.read(page_id, image_path)
            blocks = self._run_engine(image_path)
            self._write_cache(cache_path, image_path, blocks)
            return blocks

    def _run_engine(self, image_path: Path) -> list[OCRBlock]:
        output: OCROutput = self._run(str(image_path))
        rows: Sequence[OCRRow] | None
        if isinstance(output, tuple):
            rows = output[0]
        else:
            rows = output
        blocks: list[OCRBlock] = []
        for box, text, score in rows or []:
            text = text.strip()
            if not text:
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            confidence: float | None = float(score) if score is not None else None
            blocks.append(
                OCRBlock(text, (min(xs), min(ys), max(xs), max(ys)), confidence)
            )
        return blocks

    def _write_cache(
        self, cache_path: Path, image_path: Path, blocks: list[OCRBlock]
    ) -> None:
        width, height = image_size(image_path)
        lines = [
            {
                "Text": block.text,
                "Geometry": {
                    "BoundingBox": {
                        "Left": block.bbox[0] / width,
                        "Top": block.bbox[1] / height,
                        "Width": (block.bbox[2] - block.bbox[0]) / width,
                        "Height": (block.bbox[3] - block.bbox[1]) / height,
                    }
                },
                "Confidence": block.confidence,
            }
            for block in blocks
        ]
        dump_json(cache_path, {"LINE": lines})


def _run_rapidocr(rapid: RapidEngine, path: str) -> list[OCRRow]:
    return rapid(path)[0] or []


def _run_paddleocr(paddle: PaddleV2Engine | PaddleV3Engine, path: str) -> list[OCRRow]:
    if hasattr(paddle, "predict"):
        predict_paddle = cast(PaddleV3Engine, paddle)
        result = predict_paddle.predict(path)
        item: Mapping[str, Sequence[object]]
        if isinstance(result, Sequence):
            if not result:
                return []
            item = result[0]
        else:
            item = result
        boxes: Sequence[object] = item.get("rec_boxes", [])
        texts: Sequence[object] = item.get("rec_texts", [])
        scores: Sequence[object] = item.get("rec_scores", [])
        rows: list[OCRRow] = []
        for box, text, score in zip(boxes, texts, scores, strict=False):
            raw_points: object = (
                box.tolist() if isinstance(box, SupportsToList) else box
            )
            points = cast(Sequence[object], raw_points)
            quad: Sequence[Sequence[float]]
            if points and not isinstance(points[0], Sequence):
                coords = [float(str(value)) for value in points]
                x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
                quad = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            else:
                quad_points: list[list[float]] = []
                for point in points:
                    point_seq = cast(Sequence[object], point)
                    quad_points.append([float(str(value)) for value in point_seq])
                quad = quad_points
            rows.append((quad, str(text), float(str(score))))
        return rows
    ocr_paddle = cast(PaddleV2Engine, paddle)
    ocr_rows = ocr_paddle.ocr(path, cls=True)
    if not ocr_rows:
        return []
    first = ocr_rows[0]
    return list(first) if first is not None else []


def _run_easyocr(reader: EasyEngine, path: str) -> list[OCRRow]:
    return reader.readtext(path)


def _run_tesseract(tesseract: SupportsImageToData, path: str) -> list[OCRRow]:
    data = tesseract.image_to_data(Image.open(path), output_type=tesseract.Output.DICT)
    grouped: dict[tuple[int, int, int], TesseractLine] = {}
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        entry = grouped.setdefault(
            key,
            {"texts": [], "confs": [], "bounds": (10**9, 10**9, 0, 0)},
        )
        entry["texts"].append(text)
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf >= 0:
            entry["confs"].append(conf / 100)
        left, top = int(data["left"][i]), int(data["top"][i])
        entry["bounds"] = (
            min(entry["bounds"][0], left),
            min(entry["bounds"][1], top),
            max(entry["bounds"][2], left + int(data["width"][i])),
            max(entry["bounds"][3], top + int(data["height"][i])),
        )
    rows: list[OCRRow] = []
    for key in sorted(grouped):
        entry = grouped[key]
        x1, y1, x2, y2 = entry["bounds"]
        confs = entry["confs"]
        rows.append(
            (
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                " ".join(entry["texts"]),
                sum(confs) / len(confs) if confs else None,
            )
        )
    return rows
