import json
import sys
import types
from collections.abc import Sequence
from email.message import Message
from io import BytesIO
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.request import Request

from PIL import Image
import pytest

from document_parsing.config import (
    DatasetManifestConfig,
    ImageVLMConfig,
    ParsingConfig,
)
from document_parsing.input import InputType, resolve_input_type
from document_parsing.models import ParsedComponent, ParsedPage
from document_parsing.extractors import FineComponentDispatcher, FineExtraction
from document_parsing.extractors.image import (
    ImageFineExtractor,
    OpenAICompatibleVLMProvider,
    VLM_RESPONSE_SCHEMA,
    VLMResponse,
    VLMTruncatedError,
)
from document_parsing.extractors.image.extractor import (
    _clip_box,  # pyright: ignore[reportPrivateUsage]
)
from document_parsing.extractors.image.models import (
    _normalized_bbox,  # pyright: ignore[reportPrivateUsage]
)
from document_parsing.parsers.doclayout import DocLayoutAdapter, DocLayoutDetector
from document_parsing.parsers.doclayout.dedupe import (
    dedupe_components,
    dedupe_dicts,
)
from document_parsing.parsers.doclayout.adapter import (
    _attach_captions,  # pyright: ignore[reportPrivateUsage]
)
from document_parsing.parsers.doclayout.roles import (
    image_role,
    nearest_target,
    role_for_label,
)
from document_parsing.parsers.mineru import MineruAdapter
from document_parsing.parsers.ocr import OCRReader
from document_parsing.parsers.ocr.reader import OCRBlock


class _EmptyImageExtractor:
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction:
        return FineExtraction(children=[])


def _dispatcher() -> FineComponentDispatcher:
    return FineComponentDispatcher(_EmptyImageExtractor())


def test_vlm_provider_prints_raw_content_when_json_parsing_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "choices": [{
                    "message": {"content": "not-json from the model"},
                }],
            }).encode()

    def fake_urlopen(*args: object, **kwargs: object) -> FakeResponse:
        return FakeResponse()

    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.request.urlopen",
        fake_urlopen,
    )
    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.time.sleep",
        lambda _: None,
    )

    with pytest.raises(ValueError, match="raw response was printed above"):
        OpenAICompatibleVLMProvider(
            "http://vlm.test/v1/chat/completions",
            "test-model",
        ).describe(b"image", "prompt")

    assert "not-json from the model" in capsys.readouterr().err


def _install_sequenced_vlm_content(
    monkeypatch: pytest.MonkeyPatch,
    contents: list[str],
) -> dict[str, int]:
    calls = {"count": 0}

    class FakeResponse:
        def __init__(self, content: str) -> None:
            self._content = content

        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "choices": [{"message": {"content": self._content}}],
            }).encode()

    def fake_urlopen(*args: object, **kwargs: object) -> FakeResponse:
        index = min(calls["count"], len(contents) - 1)
        calls["count"] += 1
        return FakeResponse(contents[index])

    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.request.urlopen",
        fake_urlopen,
    )
    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.time.sleep",
        lambda _: None,
    )
    return calls


def test_vlm_provider_retries_invalid_json_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_sequenced_vlm_content(
        monkeypatch,
        ["not-json", '{"summary": "A signed approval form.", "objects": []}'],
    )

    result = OpenAICompatibleVLMProvider(
        "http://vlm.test/v1/chat/completions",
        "test-model",
    ).describe(b"image", "prompt")

    assert result == {
        "summary": "A signed approval form.",
        "objects": [],
    }
    assert calls["count"] == 2


def test_vlm_provider_raises_after_retries_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_sequenced_vlm_content(monkeypatch, ["not-json"])

    with pytest.raises(ValueError, match="raw response was printed above"):
        OpenAICompatibleVLMProvider(
            "http://vlm.test/v1/chat/completions",
            "test-model",
        ).describe(b"image", "prompt")

    assert calls["count"] == 3


def test_vlm_provider_does_not_retry_http_4xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}

    def fake_urlopen(*args: object, **kwargs: object) -> object:
        calls["count"] += 1
        raise HTTPError(
            "http://vlm.test/v1/chat/completions",
            400,
            "Bad Request",
            Message(),
            BytesIO(b'{"error":"unsupported response_format"}'),
        )

    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.request.urlopen",
        fake_urlopen,
    )
    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.time.sleep",
        lambda _: None,
    )

    with pytest.raises(RuntimeError):
        OpenAICompatibleVLMProvider(
            "http://vlm.test/v1/chat/completions",
            "test-model",
        ).describe(b"image", "prompt")

    assert calls["count"] == 1


def _install_fake_vlm_response(
    monkeypatch: pytest.MonkeyPatch,
    content: str = '{"summary": "A signed approval form.", "objects": []}',
) -> dict[str, object]:
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "choices": [{"message": {"content": content}}],
            }).encode()

    def fake_urlopen(http_request: Request, timeout: float) -> FakeResponse:
        assert timeout > 0
        data = http_request.data
        assert isinstance(data, (bytes, bytearray))
        captured["payload"] = json.loads(data)
        return FakeResponse()

    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.request.urlopen",
        fake_urlopen,
    )
    return captured


def test_vlm_provider_sends_json_schema_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_vlm_response(monkeypatch)

    result = OpenAICompatibleVLMProvider(
        "http://vlm.test/v1/chat/completions",
        "test-model",
        extra_body={"temperature": 0},
    ).describe(b"image", "prompt")

    assert result == {
        "summary": "A signed approval form.",
        "objects": [],
    }
    payload = cast(dict[str, object], captured["payload"])
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "vlm_objects",
            "schema": VLM_RESPONSE_SCHEMA,
        },
    }
    assert payload["temperature"] == 0


def test_vlm_response_schema_has_output_caps() -> None:
    properties = cast(dict[str, object], VLM_RESPONSE_SCHEMA["properties"])
    summary = cast(dict[str, object], properties["summary"])
    objects = cast(dict[str, object], properties["objects"])
    items = cast(dict[str, object], objects["items"])
    item_properties = cast(dict[str, object], items["properties"])
    description = cast(dict[str, object], item_properties["description"])

    assert summary["minLength"] == 1
    assert objects["maxItems"] == 32
    assert description["maxLength"] == 80


def test_default_image_vlm_prompt_has_description_cap() -> None:
    prompt = ImageVLMConfig().prompt

    assert "at most 80 characters" in prompt
    assert "at most 12 words" in prompt
    assert "Return at most 12 objects" not in prompt


def test_vlm_provider_sends_json_object_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _install_fake_vlm_response(monkeypatch)

    OpenAICompatibleVLMProvider(
        "http://vlm.test/v1/chat/completions",
        "test-model",
        response_format="json_object",
    ).describe(b"image", "prompt")

    payload = cast(dict[str, object], captured["payload"])
    assert payload["response_format"] == {"type": "json_object"}


def test_vlm_provider_reports_http_error_with_schema_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_urlopen(*args: object, **kwargs: object) -> object:
        raise HTTPError(
            "http://vlm.test/v1/chat/completions",
            400,
            "Bad Request",
            Message(),
            BytesIO(b'{"error":"unsupported response_format"}'),
        )

    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.request.urlopen",
        fake_urlopen,
    )

    with pytest.raises(RuntimeError) as excinfo:
        OpenAICompatibleVLMProvider(
            "http://vlm.test/v1/chat/completions",
            "test-model",
        ).describe(b"image", "prompt")

    message = str(excinfo.value)
    assert "HTTP 400" in message
    assert "response_format: json_object" in message
    assert "unsupported response_format" in capsys.readouterr().err


def test_image_vlm_config_rejects_unknown_response_format(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
        "    response_format: yaml\n"
    )

    with pytest.raises(ValueError, match="response_format"):
        ParsingConfig.load(config)


def test_image_vlm_config_rejects_response_format_in_extra_body(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
        "    extra_body:\n"
        "      response_format: json_object\n"
    )

    with pytest.raises(ValueError, match="must not set response_format"):
        ParsingConfig.load(config)


def test_image_vlm_config_accepts_json_object(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
        "    response_format: json_object\n"
    )

    loaded = ParsingConfig.load(config)

    assert loaded.image_vlm.response_format == "json_object"


def test_image_vlm_config_parses_retry_settings(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
        "    max_retries: 1\n"
        "    retry_backoff: 0.5\n"
    )

    loaded = ParsingConfig.load(config)

    assert loaded.image_vlm.max_retries == 1
    assert loaded.image_vlm.retry_backoff == 0.5


def test_image_vlm_config_rejects_negative_max_retries(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
        "    max_retries: -1\n"
    )

    with pytest.raises(ValueError, match="max_retries"):
        ParsingConfig.load(config)


def test_image_vlm_config_requires_endpoint(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    model: test-model\n"
    )

    with pytest.raises(ValueError, match="endpoint must be a non-empty string"):
        ParsingConfig.load(config)


def test_image_vlm_config_requires_model(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
    )

    with pytest.raises(ValueError, match="model must be a non-empty string"):
        ParsingConfig.load(config)


def test_resolve_input_type(tmp_path: Path) -> None:
    pdf = tmp_path / "document.pdf"
    pdf.touch()
    image = tmp_path / "page.png"
    image.touch()
    images = tmp_path / "images"
    images.mkdir()
    (images / "page.png").touch()

    assert resolve_input_type(pdf, InputType.AUTO) is InputType.PDF
    assert resolve_input_type(image, InputType.AUTO) is InputType.IMAGES
    assert resolve_input_type(images, InputType.AUTO) is InputType.IMAGES


def test_load_parsing_config(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
    )

    loaded = ParsingConfig.load(config)

    assert loaded.input_path == Path("input")
    assert loaded.output_dir == Path("output")
    assert loaded.flat_output is False


def test_load_parsing_config_flat_output(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "input:\n  type: auto\n  path: input\n"
        "output:\n  directory: output\n  flat: true\n"
        "parsing:\n"
        "  image_vlm:\n"
        "    endpoint: http://vlm.test/v1/chat/completions\n"
        "    model: test-model\n"
    )

    assert ParsingConfig.load(config).flat_output is True


def test_read_ocr_lines_and_convert_bbox_to_pixels(tmp_path: Path) -> None:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (100, 200)).save(image_path)
    ocr_path = tmp_path / "page.json"
    ocr_path.write_text(json.dumps({
        "LINE": [{
            "Text": "Hello world",
            "Confidence": 98.5,
            "Geometry": {
                "BoundingBox": {
                    "Left": 0.1,
                    "Top": 0.2,
                    "Width": 0.5,
                    "Height": 0.1,
                }
            },
        }]
    }))

    block = OCRReader(tmp_path).read("page", image_path)[0]

    assert block.text == "Hello world"
    assert block.bbox == pytest.approx((10.0, 40.0, 60.0, 60.0))
    assert block.confidence == 98.5


def test_read_page_only_ocr_document_as_empty(tmp_path: Path) -> None:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (100, 200)).save(image_path)
    ocr_path = tmp_path / "page.json"
    ocr_path.write_text(json.dumps({
        "PAGE": [{
            "BlockType": "PAGE",
            "Geometry": {
                "BoundingBox": {
                    "Left": 0.0,
                    "Top": 0.0,
                    "Width": 1.0,
                    "Height": 1.0,
                }
            },
        }]
    }))

    assert OCRReader(tmp_path).read("page", image_path) == []


def test_read_empty_ocr_file_as_empty(tmp_path: Path) -> None:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (100, 200)).save(image_path)
    (tmp_path / "page.json").write_text("")

    assert OCRReader(tmp_path).read("page", image_path) == []


def test_fine_pipeline_extracts_sentence_children() -> None:
    component = ParsedComponent(
        type="paragraph",
        component_id="doc_page_c00",
        bbox=(0, 0, 200, 100),
        content="First sentence. Second sentence!",
    )
    blocks = [
        OCRBlock("First sentence.", (0, 0, 80, 20)),
        OCRBlock("Second sentence!", (0, 30, 100, 50)),
    ]

    parsed = _dispatcher().extract(
        component,
        ParsedPage(page_id="page"),
        blocks,
    )

    assert [child.component_id for child in parsed.children] == [
        "doc_page_c00_s00",
        "doc_page_c00_s01",
    ]
    assert [child.content for child in parsed.children] == [
        "First sentence.",
        "Second sentence!",
    ]
    assert parsed.children[0].bbox == (0, 0, 80, 20)
    assert parsed.children[1].bbox == (0, 30, 100, 50)


def test_fine_pipeline_groups_table_rows_by_geometry() -> None:
    component = ParsedComponent(
        type="table",
        component_id="doc_page_c01",
        bbox=(0, 0, 300, 100),
    )
    blocks = [
        OCRBlock("A", (10, 10, 30, 20)),
        OCRBlock("B", (100, 11, 120, 21)),
        OCRBlock("C", (10, 50, 30, 60)),
    ]

    parsed = _dispatcher().extract(
        component,
        ParsedPage(page_id="page"),
        blocks,
    )

    assert [child.component_id for child in parsed.children] == [
        "doc_page_c01_r00",
        "doc_page_c01_r01",
    ]
    assert [child.content for child in parsed.children] == ["A B", "C"]


def test_image_fine_extractor_validates_and_maps_vlm_boxes(tmp_path: Path) -> None:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (200, 100)).save(image_path)

    class FakeProvider:
        def describe(self, image: bytes, prompt: str) -> object:
            assert image
            assert prompt == "test"
            return {
                "summary": "The page includes a logo and signature.",
                "objects": [{
                    "label": "logo",
                    "bbox": [250, 250, 750, 750],
                    "description": "brand mark",
                    "confidence": 0.9,
                }]
            }

    children = ImageFineExtractor(FakeProvider(), "test").extract(
        ParsedComponent(
            type="image",
            component_id="doc_page_c02",
            bbox=(20, 10, 180, 90),
        ),
        ParsedPage(page_id="page", image_path=str(image_path)),
        [],
    ).children

    assert children[0].type == "visual_object"
    assert children[0].bbox == (60.0, 30.0, 140.0, 70.0)
    assert children[0].content == "brand mark"


@pytest.mark.parametrize(
    ("bbox", "size", "expected"),
    [
        # Real failing case: y extends past the page width on a portrait page.
        ((1005.84, 1789.18, 1524.16, 1999.79), (1695, 2159), (1006, 1789, 1524, 2000)),
        ((-10, -10, 9999, 9999), (1695, 2159), (0, 0, 1695, 2159)),
        ((0, 120, 100, 180), (100, 200), (0, 120, 100, 180)),
        ((0, 0, 0, 10), (100, 200), None),
    ],
)
def test_clip_box_clamps_each_axis_with_its_own_dimension(
    bbox: tuple[float, float, float, float],
    size: tuple[int, int],
    expected: tuple[int, int, int, int] | None,
) -> None:
    assert _clip_box(bbox, *size) == expected


def test_image_fine_extractor_crops_images_below_page_width(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (100, 200)).save(image_path)

    class FakeProvider:
        def describe(self, image: bytes, prompt: str) -> object:
            return {
                "summary": "A logo on a white background.",
                "objects": [{
                    "label": "logo",
                    "bbox": [250, 250, 750, 750],
                    "description": "brand mark",
                }],
            }

    children = ImageFineExtractor(FakeProvider(), "test").extract(
        ParsedComponent(
            type="image",
            component_id="doc_page_c03",
            bbox=(0, 120, 100, 180),
        ),
        ParsedPage(page_id="page", image_path=str(image_path)),
        [],
    ).children

    assert len(children) == 1
    assert children[0].bbox == (25.0, 135.0, 75.0, 165.0)


def test_normalized_bbox_converts_qwen_grid() -> None:
    assert _normalized_bbox([250, 250, 750, 750]) == (
        0.25,
        0.25,
        0.75,
        0.75,
    )


@pytest.mark.parametrize(
    "bbox",
    [
        [0.25, 0.25, 0.75, 0.75],
        [-1, 0, 1000, 1000],
        [0, 0, 1001, 1000],
        [500, 500, 400, 600],
        [0, 0, 1000],
        [True, 0, 1000, 1000],
    ],
)
def test_normalized_bbox_rejects_non_qwen_grid(bbox: object) -> None:
    assert _normalized_bbox(bbox) is None


def test_vlm_response_drops_object_with_wrapped_bbox() -> None:
    response = VLMResponse.model_validate({
        "summary": "Diagrams D and E.",
        "objects": [
            {"label": "diagram D", "bbox": [800, 240, 880, 430], "description": "d"},
            {"label": "diagram E", "bbox": [1000, 240, 110, 430], "description": "e"},
        ],
    })

    assert [obj.label for obj in response.objects] == ["diagram D"]


def test_image_fine_extractor_resizes_crop_without_changing_page_bbox(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "page.jpg"
    Image.new("RGB", (2000, 1000)).save(image_path)
    observed_sizes: list[tuple[int, int]] = []

    class FakeProvider:
        def describe(self, image: bytes, prompt: str) -> object:
            from io import BytesIO

            with Image.open(BytesIO(image)) as crop:
                observed_sizes.append(crop.size)
            return {
                "summary": "A logo on a white background.",
                "objects": [],
            }

    ImageFineExtractor(
        FakeProvider(),
        "test",
        max_image_size=500,
        jpeg_quality=85,
    ).extract(
        ParsedComponent(
            type="image",
            component_id="doc_page_c03",
            bbox=(0, 0, 2000, 1000),
        ),
        ParsedPage(page_id="page", image_path=str(image_path)),
        [],
    )

    assert observed_sizes == [(500, 250)]


def test_paragraph_fine_extractor_raises_without_content() -> None:
    with pytest.raises(ValueError, match="missing content"):
        _dispatcher().extract(
            ParsedComponent(
                type="paragraph",
                component_id="doc_page_c00",
                bbox=(0, 0, 10, 10),
            ),
            ParsedPage(page_id="page"),
            [],
        )


def test_table_fine_extractor_raises_without_ocr_blocks() -> None:
    with pytest.raises(ValueError, match="No OCR blocks"):
        _dispatcher().extract(
            ParsedComponent(
                type="table",
                component_id="doc_page_c00",
                bbox=(0, 0, 10, 10),
            ),
            ParsedPage(page_id="page"),
            [],
        )


def test_dispatcher_safe_mode_tolerates_missing_ocr() -> None:
    extracted_para = _dispatcher().extract(
        ParsedComponent(
            type="paragraph",
            component_id="doc_page_c00",
            bbox=(0, 0, 10, 10),
        ),
        ParsedPage(page_id="page"),
        [],
        safe=True,
    )
    assert extracted_para.children == []
    assert extracted_para.component_id == "doc_page_c00"

    extracted_table = _dispatcher().extract(
        ParsedComponent(
            type="table",
            component_id="doc_page_c01",
            bbox=(0, 0, 10, 10),
        ),
        ParsedPage(page_id="page"),
        [],
        safe=True,
    )
    assert extracted_table.children == []
    assert extracted_table.component_id == "doc_page_c01"


def test_dispatcher_safe_mode_records_vlm_error() -> None:
    class FailingImageExtractor:
        def extract(
            self,
            component: ParsedComponent,
            page: ParsedPage,
            ocr_blocks: Sequence[OCRBlock],
        ) -> FineExtraction:
            raise ValueError("VLM response is not valid JSON")

    dispatcher = FineComponentDispatcher(FailingImageExtractor())
    parsed = dispatcher.extract(
        ParsedComponent(
            type="image",
            component_id="doc_page_c02",
            bbox=(0, 0, 10, 10),
            metadata={"source": "doclayout"},
        ),
        ParsedPage(page_id="page"),
        [],
        safe=True,
    )

    assert parsed.children == []
    assert parsed.metadata["source"] == "doclayout"
    assert "VLM response is not valid JSON" in parsed.metadata["vlm_error"]


def test_vlm_provider_does_not_retry_truncated_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            calls["count"] += 1
            return json.dumps({
                "choices": [{
                    "message": {"content": '{"objects": [{"label": "map"'},
                    "finish_reason": "length",
                }],
            }).encode()

    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.request.urlopen",
        lambda *args, **kwargs: FakeResponse(),
    )
    monkeypatch.setattr(
        "document_parsing.extractors.image.provider.time.sleep",
        lambda _: None,
    )

    with pytest.raises(VLMTruncatedError):
        OpenAICompatibleVLMProvider(
            "http://vlm.test/v1/chat/completions",
            "test-model",
            max_retries=2,
        ).describe(b"image", "prompt")

    assert calls["count"] == 1


def test_dispatcher_safe_mode_records_truncated_vlm_output() -> None:
    class TruncatingImageExtractor:
        def extract(
            self,
            component: ParsedComponent,
            page: ParsedPage,
            ocr_blocks: Sequence[OCRBlock],
        ) -> FineExtraction:
            raise VLMTruncatedError("truncated at max_tokens")

    parsed = FineComponentDispatcher(TruncatingImageExtractor()).extract(
        ParsedComponent(
            type="image",
            component_id="doc_page_c03",
            bbox=(0, 0, 10, 10),
            metadata={"source": "doclayout"},
        ),
        ParsedPage(page_id="page"),
        [],
        safe=True,
    )

    assert parsed.children == []
    assert parsed.metadata["source"] == "doclayout"
    assert "VLMTruncatedError" in parsed.metadata["vlm_error"]


def test_document_output_exists_reruns_docs_with_vlm_error(
    tmp_path: Path,
) -> None:
    from document_parsing.runner import _document_output_exists  # pyright: ignore[reportPrivateUsage]

    (tmp_path / "good.json").write_text(
        json.dumps({"doc_id": "good", "pages": []}),
        encoding="utf-8",
    )
    (tmp_path / "bad.json").write_text(
        json.dumps({
            "doc_id": "bad",
            "pages": [{
                "components": [{"metadata": {"vlm_error": "boom"}}],
            }],
        }),
        encoding="utf-8",
    )

    assert _document_output_exists({"doc_id": "good"}, tmp_path) is True
    assert _document_output_exists({"doc_id": "bad"}, tmp_path) is False
    assert _document_output_exists({"doc_id": "missing"}, tmp_path) is False


def test_image_fine_extractor_raises_without_image_source() -> None:
    class FakeProvider:
        def describe(self, image: bytes, prompt: str) -> object:
            return {"objects": []}

    with pytest.raises(FileNotFoundError, match="page image or source_path"):
        ImageFineExtractor(FakeProvider(), "test").extract(
            ParsedComponent(
                type="image",
                component_id="doc_page_c00",
                bbox=(0, 0, 10, 10),
            ),
            ParsedPage(page_id="page"),
            [],
        )


def test_doclayout_adapter_assigns_ids_and_page_image(tmp_path: Path) -> None:
    detections_path = tmp_path / "detections.json"
    detections_path.write_text(json.dumps({
        "page.jpg": [{"label": "text", "bbox": [0, 0, 10, 10]}],
    }))

    document = DocLayoutAdapter().parse(detections_path, tmp_path)[0]

    assert document.document_id == "page"
    assert document.pages[0].image_path == str(tmp_path / "page.jpg")
    assert document.pages[0].components[0].component_id == "page_page_c00"


def test_detect_documents_appends_doc_id_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tensor(values: list[object]) -> object:
        return types.SimpleNamespace(tolist=lambda: values)

    class FakeModel:
        def __init__(self, _path: str) -> None:
            pass

        def predict(self, source: Sequence[str], **_kwargs: object) -> list[object]:
            result = types.SimpleNamespace(
                boxes=types.SimpleNamespace(
                    xyxy=tensor([[0.0, 0.0, 1.0, 1.0]]),
                    conf=tensor([0.9]),
                    cls=tensor([0]),
                ),
                names={0: "plain text"},
            )
            return [result for _ in source]

    monkeypatch.setitem(
        sys.modules, "doclayout_yolo", types.SimpleNamespace(YOLOv10=FakeModel)
    )
    detections_path = tmp_path / "detections.jsonl"
    detections_path.write_text(
        '{"doc_id": "old", "detections": {}}\n', encoding="utf-8"
    )

    detector = DocLayoutDetector(Path("model.pt"), tmp_path)
    pages = [Path("page.jpg")]

    assert list(detector.detect_documents([("new", pages)]))
    assert list(detector.detect_documents([("new", pages)]))

    rows = [
        json.loads(line)
        for line in detections_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["doc_id"] for row in rows] == ["old", "new"]
    assert "document_index" not in rows[1]


def test_detect_documents_reuses_cached_detections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictions: list[int] = []

    class FakeModel:
        def __init__(self, _path: str) -> None:
            pass

        def predict(self, source: Sequence[str], **_kwargs: object) -> list[object]:
            predictions.append(len(source))
            return []

    monkeypatch.setitem(
        sys.modules, "doclayout_yolo", types.SimpleNamespace(YOLOv10=FakeModel)
    )
    detections_path = tmp_path / "detections.jsonl"
    detections_path.write_text(
        json.dumps(
            {
                "doc_id": "cached",
                "detections": {
                    "page.jpg": [
                        {"label": "plain text", "bbox": [0, 0, 1, 1], "confidence": 0.9}
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    detector = DocLayoutDetector(Path("model.pt"), tmp_path)
    result = list(detector.detect_documents([("cached", [Path("page.jpg")])]))

    assert predictions == []
    assert result[0]["page.jpg"][0]["label"] == "plain text"


def test_mineru_adapter_groups_pages_and_maps_images(tmp_path: Path) -> None:
    output_dir = tmp_path / "doc"
    output_dir.mkdir()
    content_list_path = output_dir / "content_list.json"
    content_list_path.write_text(json.dumps([
        {
            "type": "text",
            "text": "hello",
            "bbox": [0, 0, 100, 20],
            "page_idx": 0,
        },
        {
            "type": "image",
            "img_path": "images/figure.jpg",
            "bbox": [0, 30, 100, 80],
            "page_idx": 1,
        },
    ]))

    document = MineruAdapter().parse(content_list_path)[0]

    assert document.document_id == "doc"
    assert [page.page_id for page in document.pages] == ["page_0", "page_1"]
    first = document.pages[0].components[0]
    assert first.component_id == "doc_page_0_c00"
    assert first.bbox == (0.0, 0.0, 100.0, 20.0)
    second = document.pages[1].components[0]
    assert second.component_id == "doc_page_1_c00"
    assert second.source_path == str(output_dir / "images/figure.jpg")


def test_role_for_label_drops_abandon_and_maps_known_labels() -> None:
    assert role_for_label("abandon") is None
    assert role_for_label("plain text") == "text"
    assert role_for_label("title") == "heading"
    assert role_for_label("isolate_formula") == "formula"
    assert role_for_label("table") == "table"
    assert role_for_label("figure") == "figure"
    assert role_for_label("figure_caption") is None


def test_nearest_target_requires_overlap_and_picks_smallest_gap() -> None:
    box = (0.0, 100.0, 100.0, 120.0)

    assert nearest_target(
        box,
        [
            ("far", (0.0, 400.0, 100.0, 500.0)),
            ("side", (300.0, 0.0, 400.0, 100.0)),
            ("near", (0.0, 125.0, 100.0, 200.0)),
        ],
    ) == "near"
    assert nearest_target(box, [("far", (0.0, 400.0, 100.0, 500.0))]) is None
    assert nearest_target(None, [("near", (0.0, 125.0, 100.0, 200.0))]) is None


@pytest.mark.parametrize(
    ("has_children", "bbox", "page_width", "page_height", "expected"),
    [
        (True, (0, 0, 10, 10), 200, 200, ("figure", None)),
        (False, (0, 0, 100, 100), 150, 150, ("discarded", "page_image")),
        (False, (0, 0, 100, 10), 200, 200, ("discarded", "decoration")),
        (False, (0, 0, 100, 100), 500, 500, ("discarded", "no_visual_objects")),
        (False, None, 500, 500, ("discarded", "no_visual_objects")),
    ],
)
def test_image_role_classifies_figures(
    has_children: bool,
    bbox: tuple[float, float, float, float] | None,
    page_width: int,
    page_height: int,
    expected: tuple[str, str | None],
) -> None:
    assert image_role(
        has_children=has_children,
        bbox=bbox,
        page_width=page_width,
        page_height=page_height,
    ) == expected


def test_doclayout_adapter_drops_abandon_and_attaches_caption(tmp_path: Path) -> None:
    detections_path = tmp_path / "detections.json"
    detections_path.write_text(json.dumps({
        "page.jpg": [
            {"label": "abandon", "bbox": [0, 0, 100, 10]},
            {"label": "table", "bbox": [0, 100, 100, 200]},
            {"label": "table_caption", "bbox": [0, 205, 100, 215]},
            {"label": "title", "bbox": [0, 300, 100, 320]},
        ],
    }))

    components = DocLayoutAdapter().parse(detections_path, tmp_path)[0].pages[0].components

    assert [component.component_id for component in components] == [
        "page_page_c01",
        "page_page_c03",
    ]
    table = components[0]
    assert table.metadata["role"] == "table"
    assert components[1].metadata["role"] == "heading"


def test_attach_captions_merges_text_into_nearest_table() -> None:
    table = ParsedComponent(
        type="table",
        component_id="doc_page_c00",
        bbox=(0, 100, 100, 200),
        metadata={"label": "table", "role": "table"},
    )
    caption = ParsedComponent(
        type="paragraph",
        component_id="doc_page_c01",
        bbox=(0, 205, 100, 215),
        content="Table 1: results",
        metadata={"label": "table_caption"},
    )

    components = _attach_captions([table, caption])

    assert [component.component_id for component in components] == ["doc_page_c00"]
    assert components[0].metadata["caption"] == "Table 1: results"


def test_doclayout_adapter_keeps_unmatched_caption(tmp_path: Path) -> None:
    detections_path = tmp_path / "detections.json"
    detections_path.write_text(json.dumps({
        "page.jpg": [
            {"label": "table", "bbox": [0, 0, 100, 100]},
            {"label": "figure_caption", "bbox": [0, 300, 100, 320]},
        ],
    }))

    components = DocLayoutAdapter().parse(detections_path, tmp_path)[0].pages[0].components

    assert [component.component_id for component in components] == [
        "page_page_c00",
        "page_page_c01",
    ]
    assert components[1].metadata["role"] == "caption_unmatched"


def test_doclayout_adapter_fills_page_size(tmp_path: Path) -> None:
    Image.new("RGB", (200, 100)).save(tmp_path / "page.jpg")
    detections_path = tmp_path / "detections.json"
    detections_path.write_text(json.dumps({
        "page.jpg": [{"label": "plain text", "bbox": [0, 0, 200, 100]}],
    }))

    page = DocLayoutAdapter().parse(detections_path, tmp_path)[0].pages[0]

    assert (page.width, page.height) == (200, 100)
    assert page.components[0].metadata["role"] == "text"


def _coarse(
    component_id: str,
    bbox: tuple[float, float, float, float],
    *,
    role: str,
    confidence: float,
    children: list[ParsedComponent] | None = None,
) -> ParsedComponent:
    return ParsedComponent(
        type="table" if role == "table" else "image" if role == "figure" else "paragraph",
        component_id=component_id,
        bbox=bbox,
        children=children or [],
        metadata={"role": role, "confidence": confidence},
    )


def test_dedupe_keeps_higher_confidence_on_same_bbox() -> None:
    low = _coarse("c0", (0, 0, 100, 100), role="text", confidence=0.4)
    high = _coarse("c1", (0, 0, 100, 100), role="heading", confidence=0.9)

    kept, removed = dedupe_components([low, high])

    assert [component.component_id for component in kept] == ["c1"]
    assert [component.component_id for component in removed] == ["c0"]


def test_dedupe_prefers_component_with_children() -> None:
    plain = _coarse("c0", (0, 0, 100, 100), role="figure", confidence=0.95)
    extracted = _coarse(
        "c1",
        (0, 0, 100, 100),
        role="figure",
        confidence=0.3,
        children=[ParsedComponent(type="visual_object", component_id="c1_o00")],
    )

    kept, _ = dedupe_components([plain, extracted])

    assert [component.component_id for component in kept] == ["c1"]


def test_dedupe_collapses_chained_overlaps() -> None:
    first = _coarse("c0", (0, 0, 100, 100), role="text", confidence=0.9)
    second = _coarse("c1", (0, 10, 100, 110), role="text", confidence=0.5)
    third = _coarse("c2", (0, 20, 100, 120), role="text", confidence=0.5)

    kept, removed = dedupe_components([first, second, third])

    assert [component.component_id for component in kept] == ["c0"]
    assert len(removed) == 2


def test_dedupe_drops_text_inside_table() -> None:
    table = _coarse("c0", (0, 0, 300, 300), role="table", confidence=0.9)
    text = _coarse("c1", (10, 10, 290, 290), role="text", confidence=0.95)

    kept, removed = dedupe_components([table, text])

    assert [component.component_id for component in kept] == ["c0"]
    assert [component.component_id for component in removed] == ["c1"]


def test_dedupe_keeps_table_inside_text_box() -> None:
    text = _coarse("c0", (0, 0, 300, 300), role="text", confidence=0.9)
    table = _coarse("c1", (10, 10, 290, 290), role="table", confidence=0.9)

    kept, removed = dedupe_components([text, table])

    assert [component.component_id for component in kept] == ["c0", "c1"]
    assert removed == []


def test_dedupe_dicts_matches_component_rule() -> None:
    components = [
        {
            "type": "table",
            "component_id": "c0",
            "bbox": [0, 0, 100, 100],
            "metadata": {"role": "table", "confidence": 0.9},
        },
        {
            "type": "paragraph",
            "component_id": "c1",
            "bbox": [0, 0, 100, 100],
            "metadata": {"role": "text", "confidence": 0.9},
        },
    ]

    kept, removed = dedupe_dicts(components)

    assert [component["component_id"] for component in kept] == ["c0"]
    assert [component["component_id"] for component in removed] == ["c1"]


def test_parse_manifest_stream_writes_every_document(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from document_parsing import runner

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    entries = []
    for index in range(5):
        page_id = f"doc{index}_p0"
        Image.new("RGB", (50, 50)).save(images_dir / f"{page_id}.jpg")
        entries.append({"doc_id": f"doc{index}", "page_ids": [page_id]})
    manifest_path = tmp_path / "documents.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(entry) + "\n" for entry in entries),
        encoding="utf-8",
    )

    class FakeDetector:
        def __init__(self, **kwargs: object) -> None:
            pass

        def detect_documents(
            self, documents: Sequence[tuple[str, list[Path]]]
        ) -> Sequence[dict[str, list[dict[str, object]]]]:
            return [
                {
                    path.name: [
                        {"label": "plain text", "bbox": [0, 0, 50, 50], "confidence": 0.9}
                    ]
                    for path in paths
                }
                for _, paths in documents
            ]

    monkeypatch.setattr(runner, "DocLayoutDetector", FakeDetector)
    monkeypatch.setattr(runner, "_fine_dispatcher", lambda config: _dispatcher())

    config = ParsingConfig(
        input_path=manifest_path,
        input_type=InputType.DATASET_MANIFEST,
        output_dir=tmp_path / "out",
        dataset_manifests=(
            DatasetManifestConfig(
                name="unit",
                manifest_path=manifest_path,
                images_dir=images_dir,
            ),
        ),
    )

    summary = runner.run_parsing(config)

    assert summary.documents == 5
    written = sorted((tmp_path / "out" / "unit").glob("*.json"))
    assert len(written) == 5
    assert all(
        json.loads(path.read_text(encoding="utf-8"))["pages"][0]["components"]
        for path in written
    )
