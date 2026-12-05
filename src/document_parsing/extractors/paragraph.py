from __future__ import annotations

from collections.abc import Sequence
import spacy

from ..models import ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock
from .base import FineExtraction, contained_blocks, union_bbox

_NLP = spacy.blank("en")
_NLP.add_pipe("sentencizer")


class ParagraphFineExtractor:
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction:
        if not component.component_id:
            raise ValueError("Paragraph component is missing component_id")
        if not component.content:
            raise ValueError("Paragraph component is missing content")
        if not component.bbox:
            raise ValueError("Paragraph component is missing bbox")
        matched = sorted(
            contained_blocks(component.bbox, ocr_blocks),
            key=lambda block: (block.bbox[1], block.bbox[0]),
        )
        if not matched:
            raise ValueError(
                f"No OCR blocks found inside paragraph {component.component_id}"
            )
        sentence_spans, extractor_name = _sentence_spans(component.content)
        children: list[ParsedComponent] = []
        for index, (start, end) in enumerate(sentence_spans):
            content = component.content[start:end].strip()
            if not content:
                continue
            sentence_blocks = _blocks_for_span(matched, start, end, component.content)
            if not sentence_blocks:
                raise ValueError(
                    "No OCR blocks found for sentence "
                    f"{component.component_id}_s{index:02d}"
                )
            sentence_bbox = union_bbox(block.bbox for block in sentence_blocks)
            if sentence_bbox is None:
                raise ValueError(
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
                    metadata={"extractor": extractor_name},
                )
            )
        return FineExtraction(children=children)


def _sentence_spans(text: str) -> tuple[list[tuple[int, int]], str]:
    doc = _NLP(text)
    return (
        [(sentence.start_char, sentence.end_char) for sentence in doc.sents],
        "spacy_sentencizer",
    )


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
