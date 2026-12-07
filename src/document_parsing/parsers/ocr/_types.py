from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Mapping, Protocol, TypeAlias, TypedDict, runtime_checkable

from PIL import Image

Point: TypeAlias = Sequence[float]
QuadBox: TypeAlias = Sequence[Point]
OCRRow: TypeAlias = tuple[QuadBox, str, float | None]
OCROutput: TypeAlias = list[OCRRow] | tuple[list[OCRRow] | None, object] | None
OCRRunner: TypeAlias = Callable[[str], OCROutput]


class RapidEngine(Protocol):
    def __call__(self, img_path: str) -> tuple[list[OCRRow] | None, object]: ...


class PaddleV2Engine(Protocol):
    def ocr(
        self, img: str, *, cls: bool
    ) -> Sequence[Sequence[OCRRow] | None] | None: ...


class PaddleV3Engine(Protocol):
    def predict(
        self, input: str
    ) -> Sequence[Mapping[str, Sequence[object]]] | Mapping[str, Sequence[object]]: ...


class EasyEngine(Protocol):
    def readtext(self, image: str) -> list[OCRRow]: ...


@runtime_checkable
class SupportsToList(Protocol):
    def tolist(self) -> object: ...


class TesseractData(TypedDict):
    text: list[str]
    block_num: list[str]
    par_num: list[str]
    line_num: list[str]
    conf: list[str]
    left: list[str]
    top: list[str]
    width: list[str]
    height: list[str]


class TesseractLine(TypedDict):
    texts: list[str]
    confs: list[float]
    bounds: tuple[int, int, int, int]


class TesseractOutputEnum(Protocol):
    DICT: object


class SupportsImageToData(Protocol):
    Output: type[TesseractOutputEnum]

    def image_to_data(
        self, image: Image.Image, *, output_type: object
    ) -> TesseractData: ...
