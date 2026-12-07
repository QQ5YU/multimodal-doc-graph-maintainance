from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ..errors import ExtractionError
from ..models import ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock
from ..support.geometry import contained_blocks
from .helpers import union_bbox
from .models import FineExtraction


class SentenceSplitter(Protocol):
    name: str

    def split(self, text: str) -> list[tuple[int, int]]: ...


class SpacySentenceSplitter:
    name = "spacy_sentencizer"

    def __init__(self, lang: str = "en") -> None:
        # Deferred so importing this module (or injecting a fake splitter in
        # tests) does not require spaCy or build an NLP model.
        import spacy

        self.lang = lang
        self._nlp = spacy.blank(lang)
        self._nlp.add_pipe("sentencizer")

    def split(self, text: str) -> list[tuple[int, int]]:
        doc = self._nlp(text)
        return [(sentence.start_char, sentence.end_char) for sentence in doc.sents]


class ParagraphFineExtractor:
    def __init__(self, sentence_splitter: SentenceSplitter) -> None:
        self.sentence_splitter = sentence_splitter

    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction:
        if not component.component_id:
            raise ExtractionError("Paragraph component is missing component_id")
        if not component.content:
            raise ExtractionError("Paragraph component is missing content")
        if not component.bbox:
            raise ExtractionError("Paragraph component is missing bbox")
        matched = contained_blocks(component.bbox, ocr_blocks)
        if not matched:
            raise ExtractionError(
                f"No OCR blocks found inside paragraph {component.component_id}"
            )
        sentence_spans = self.sentence_splitter.split(component.content)
        children: list[ParsedComponent] = []
        for index, (start, end) in enumerate(sentence_spans):
            content = component.content[start:end].strip()
            if not content:
                continue
            sentence_blocks = _blocks_for_span(matched, start, end, component.content)
            if not sentence_blocks:
                raise ExtractionError(
                    "No OCR blocks found for sentence "
                    f"{component.component_id}_s{index:02d}"
                )
            sentence_bbox = union_bbox(block.bbox for block in sentence_blocks)
            if sentence_bbox is None:
                raise ExtractionError(
                    "No OCR bbox found for sentence "
                    f"{component.component_id}_s{index:02d}"
                )
            children.append(
                ParsedComponent(
                    type="sentence",
                    component_id=f"{component.component_id}_s{index:02d}",
                    level="fine",
                    bbox=sentence_bbox,
                    order=index,
                    content=content,
                    metadata={"extractor": self.sentence_splitter.name},
                )
            )
        return FineExtraction(children=children)


def _blocks_for_span(
    blocks: Sequence[OCRBlock],
    start: int,
    end: int,
    text: str,
) -> list[OCRBlock]:
    position = 0
    selected: list[OCRBlock] = []
    for block in blocks:
        block_start = text.find(block.text, position)
        if block_start < 0:
            continue
        block_end = block_start + len(block.text)
        if block_end > start and block_start < end:
            selected.append(block)
        position = block_end
    return selected
