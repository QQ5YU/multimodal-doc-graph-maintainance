from __future__ import annotations

from pathlib import Path
from typing import Literal, Mapping, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .input import InputType
from .parsers.ocr.base import OCREngine
from .support.files import load_config

_DEFAULT_IMAGE_VLM_PROMPT = """\
You extract visual objects from a cropped document-image region.

Return ONLY a JSON object with exactly two top-level keys: "summary" and "objects".
"summary" is a concise, self-contained description of the crop's overall visual
meaning, including its subject and key takeaway when visible. Do not list every
small object in the summary; those belong in "objects". The value of "summary" MUST
be a non-empty string.
The value of "objects" MUST be an array, even when it is empty.

Hard format rules:
- Return only the JSON object. No markdown, code fences, comments, or extra text.
- Do not add any top-level keys other than "summary" and "objects".
- Do not add any keys inside an object other than:
  "label", "bbox", "description", and optional "confidence".
- "bbox" MUST be an array of exactly four INTEGER values:
  [left, top, right, bottom].
- bbox values MUST be integers, not decimals and not 0..1 normalized values.
- bbox uses a 0..1000 integer grid relative to this crop:
  (0, 0) is the top-left corner and (1000, 1000) is the bottom-right corner.
- bbox MUST satisfy:
  0 <= left < right <= 1000
  0 <= top < bottom <= 1000
- Before returning, verify EVERY bbox satisfies left < right AND top < bottom.
  Invalid example: [480, 970, 920, 102] is wrong because top (970) > bottom (102).
- "label" MUST be a non-empty short string naming the object.
- "description" MUST be a short string, at most 80 characters and at most
  12 words. Describe only what is distinctive.
- "confidence" is optional and, when present, MUST be a number from 0 to 1.

Content rules:
- Only include objects that are actually visible in the crop.
- Return only distinct, clearly visible objects. Fewer is expected. Never
  add objects just to reach a limit.
- Do not return the whole crop as one object unless it is genuinely a single object.
- If the crop contains only text or no distinct visual object,
  return a summary of the visible text's overall purpose when clear and
  set "objects" to [].

Examples:

One object:
{"summary": "A signed approval form with a handwritten signature.",
 "objects": [{"label": "signature", "bbox": [120, 540, 480, 620],
              "description": "Handwritten signature in blue ink.",
              "confidence": 0.93}]}

No objects:
{"summary": "A paragraph explaining the warranty conditions.", "objects": []}
{"objects": []}
"""


class MineruSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    command: str = "mineru"
    output_dir: Path = Path("artifacts/mineru")


class DocLayoutSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    command: str = "doclayout-yolo"
    model_path: Path = Path(
        "models/DocLayout-YOLO-DocStructBench/doclayout_yolo_docstructbench_imgsz1024.pt"
    )
    confidence: float = 0.2
    device: str = "cpu"
    output_dir: Path = Path("artifacts/doclayout")


class OCRSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    engine: OCREngine | None = None
    output_dir: Path = Path("artifacts/ocr")
    lang: str | None = None
    device: str = "cpu"
    engine_options: dict[str, object] = Field(default_factory=dict)


class ParagraphSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lang: str = "en"


ResponseFormat: TypeAlias = Literal["json_schema", "json_object", "none"]


class ImageVLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    endpoint: str = "http://127.0.0.1:11434/v1/chat/completions"
    model: str | None = None
    api_key_env: str | None = None
    timeout: float = 120.0
    max_image_size: int = 1024
    jpeg_quality: int = 85
    prompt: str = _DEFAULT_IMAGE_VLM_PROMPT
    response_format: ResponseFormat = "json_schema"
    max_retries: int = 2
    retry_backoff: float = 1.0
    extra_body: dict[str, object] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def _require_model(cls, value: str | None) -> str:
        if value is None or not value.strip():
            raise ValueError("parsing.image_vlm.model must be configured")
        return value


class ParsingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    mineru: MineruSettings = Field(default_factory=MineruSettings)
    doclayout: DocLayoutSettings = Field(default_factory=DocLayoutSettings)
    ocr: OCRSettings = Field(default_factory=OCRSettings)
    paragraph: ParagraphSettings = Field(default_factory=ParagraphSettings)
    image_vlm: ImageVLMConfig = Field(default_factory=ImageVLMConfig)


class ParsingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_dir: Path
    input_path_override: Path | None = None
    output_dir_override: Path | None = None
    mineru_command: str = "mineru"
    mineru_output_dir: Path = Path("artifacts/mineru")
    doclayout_command: str = "doclayout-yolo"
    doclayout_model_path: Path = Path(
        "models/DocLayout-YOLO-DocStructBench/doclayout_yolo_docstructbench_imgsz1024.pt"
    )
    doclayout_confidence: float = 0.2
    doclayout_device: str = "cpu"
    doclayout_output_dir: Path = Path("artifacts/doclayout")
    ocr_engine: OCREngine | None = None
    ocr_output_dir: Path = Path("artifacts/ocr")
    ocr_lang: str | None = None
    ocr_device: str = "cpu"
    ocr_engine_options: dict[str, object] = Field(default_factory=dict)
    paragraph_lang: str = "en"
    image_vlm: ImageVLMConfig = Field(default_factory=ImageVLMConfig)

    @property
    def source_dir(self) -> Path:
        return self.dataset_dir / "source"

    @property
    def images_dir(self) -> Path:
        return self.source_dir / "images"

    @property
    def pdfs_dir(self) -> Path:
        return self.source_dir / "pdfs"

    @property
    def ocr_dir(self) -> Path:
        return self.source_dir / "ocr"

    @property
    def manifest_path(self) -> Path:
        return self.source_dir / "documents.jsonl"

    @property
    def output_dir(self) -> Path:
        if self.output_dir_override is not None:
            return self.output_dir_override
        return self.dataset_dir / "prepared" / "documents"

    @property
    def input_path(self) -> Path:
        if self.input_path_override is not None:
            return self.input_path_override
        if self.manifest_path.exists():
            return self.manifest_path
        if self.images_dir.exists():
            return self.images_dir
        if self.pdfs_dir.exists():
            return self.pdfs_dir
        return self.source_dir

    @property
    def input_type(self) -> InputType:
        if self.input_path_override is not None:
            return InputType.AUTO
        if self.manifest_path.exists():
            return InputType.DATASET_MANIFEST
        if self.images_dir.exists():
            return InputType.IMAGES
        if self.pdfs_dir.exists():
            return InputType.PDF
        return InputType.AUTO

    @classmethod
    def load(
        cls,
        path: Path,
        overrides: Mapping[str, Path | str | None] | None = None,
    ) -> ParsingConfig:
        raw_values = load_config(path)
        dataset_override = overrides.get("dataset") if overrides else None
        input_override = overrides.get("input_path") if overrides else None
        output_override = overrides.get("output_dir") if overrides else None
        dataset_raw = dataset_override or raw_values.get("dataset_dir")
        if dataset_raw is None:
            raise ValueError("Missing required 'dataset_dir' in config or --dataset")

        parsing = ParsingSettings.model_validate(raw_values.get("parsing") or {})
        return cls(
            dataset_dir=Path(str(dataset_raw)),
            mineru_command=parsing.mineru.command,
            mineru_output_dir=parsing.mineru.output_dir,
            doclayout_command=parsing.doclayout.command,
            doclayout_model_path=parsing.doclayout.model_path,
            doclayout_confidence=parsing.doclayout.confidence,
            doclayout_device=parsing.doclayout.device,
            doclayout_output_dir=parsing.doclayout.output_dir,
            ocr_engine=parsing.ocr.engine,
            ocr_output_dir=parsing.ocr.output_dir,
            ocr_lang=parsing.ocr.lang,
            ocr_device=parsing.ocr.device,
            ocr_engine_options=parsing.ocr.engine_options,
            paragraph_lang=parsing.paragraph.lang,
            image_vlm=parsing.image_vlm,
            input_path_override=Path(str(input_override))
            if input_override is not None
            else None,
            output_dir_override=Path(str(output_override))
            if output_override is not None
            else None,
        )
