from __future__ import annotations

from collections.abc import Sequence

from ..errors import ExtractionError
from ..models import ParsedComponent, ParsedPage
from ..parsers.ocr import OCRBlock
from ..support.geometry import contained_blocks
from .helpers import union_bbox
from .models import FineExtraction


class TableFineExtractor:
    def extract(
        self,
        component: ParsedComponent,
        page: ParsedPage,
        ocr_blocks: Sequence[OCRBlock],
    ) -> FineExtraction:
        if not component.component_id:
            raise ExtractionError("Table component is missing component_id")
        if not component.bbox:
            raise ExtractionError("Table component is missing bbox")
        matched = contained_blocks(component.bbox, ocr_blocks)
        if not matched:
            raise ExtractionError(
                f"No OCR blocks found inside table {component.component_id}"
            )
        rows: list[list[OCRBlock]] = []
        for block in matched:
            if not rows or not _same_row(rows[-1], block):
                rows.append([block])
            else:
                rows[-1].append(block)
        return FineExtraction(
            children=[
                ParsedComponent(
                    type="row",
                    component_id=f"{component.component_id}_r{index:02d}",
                    level="fine",
                    bbox=union_bbox(block.bbox for block in row),
                    order=index,
                    content=" ".join(
                        block.text
                        for block in sorted(row, key=lambda item: item.bbox[0])
                    ),
                    metadata={"extractor": "ocr_geometry", "block_count": len(row)},
                )
                for index, row in enumerate(rows)
            ]
        )


def _same_row(row: Sequence[OCRBlock], block: OCRBlock) -> bool:
    previous = row[-1]
    previous_height = previous.bbox[3] - previous.bbox[1]
    current_center = (block.bbox[1] + block.bbox[3]) / 2
    previous_center = (previous.bbox[1] + previous.bbox[3]) / 2
    tolerance = max(previous_height, block.bbox[3] - block.bbox[1]) * 0.6
    return abs(current_center - previous_center) <= tolerance
