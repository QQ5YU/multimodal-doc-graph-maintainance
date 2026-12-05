from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from ...models import BBox, ParsedComponent, ParsedDocument, ParsedPage


class MineruAdapter:
    def parse(
        self,
        content_list_path: Path,
        document_id: str | None = None,
    ) -> list[ParsedDocument]:
        value = json.loads(content_list_path.read_text(encoding="utf-8"))
        items = value if isinstance(value, list) else self._content_list_items(value)
        pages_by_index: dict[int, list[ParsedComponent]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            item_data = cast(dict[str, Any], item)
            page_index = item_data.get("page_idx")
            if not isinstance(page_index, int) or isinstance(page_index, bool):
                raise ValueError(
                    "MinerU content list item is missing an integer page_idx: "
                    f"{content_list_path}"
                )
            pages_by_index.setdefault(page_index, []).append(
                _component(
                    item_data,
                    content_list_path,
                    page_index=page_index,
                    order=len(pages_by_index[page_index]),
                    document_id=document_id or content_list_path.parent.name,
                )
            )
        if not pages_by_index:
            raise ValueError(f"MinerU content list is empty: {content_list_path}")
        resolved_document_id = document_id or content_list_path.parent.name
        pages = [
            ParsedPage(
                page_id=f"page_{page_index}",
                components=components,
            )
            for page_index, components in sorted(pages_by_index.items())
        ]
        return [ParsedDocument(
            document_id=resolved_document_id,
            pages=pages,
            metadata={"source": "mineru", "content_list": str(content_list_path)},
        )]

    @staticmethod
    def _content_list_items(value: dict[str, Any]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for page in value.get("pages") or []:
            page_index = page.get("page_idx")
            for block in page.get("blocks") or []:
                if not isinstance(block, dict):
                    continue
                item: dict[str, Any] = {
                    "type": block.get("type"),
                    "bbox": block.get("bbox"),
                    "page_idx": page_index,
                }
                text = _block_text(block)
                if text is not None:
                    item["text"] = text
                items.append(item)
        return items


def _component(
    value: dict[str, Any],
    content_list_path: Path,
    page_index: int,
    order: int,
    document_id: str,
) -> ParsedComponent:
    component_type = value.get("type")
    normalized_type = (
        "table" if component_type == "table"
        else "image" if component_type in {"image", "figure"}
        else "paragraph"
    )
    bbox = _bbox(value.get("bbox"))
    if bbox is None:
        raise ValueError(
            f"MinerU {normalized_type} block on page {page_index} is missing bbox"
        )
    content = _content(value, normalized_type)
    source_path = _source_path(value.get("img_path"), content_list_path)
    page_id = f"page_{page_index}"
    return ParsedComponent(
        type=normalized_type,
        component_id=f"{document_id}_{page_id}_c{order:02d}",
        level="coarse",
        bbox=bbox,
        order=order,
        content=content,
        source_path=source_path,
        metadata=dict(value),
    )


def _content(value: dict[str, Any], component_type: str) -> str | None:
    if component_type == "table":
        table_body = value.get("table_body")
        if isinstance(table_body, str) and table_body.strip():
            return table_body
    raw_text = value.get("text")
    return raw_text if isinstance(raw_text, str) and raw_text.strip() else None


def _block_text(block: dict[str, Any]) -> str | None:
    text = ""
    for sub in block.get("content") or []:
        if isinstance(sub, dict) and isinstance(sub.get("content"), str) and sub["content"].strip():
            text = sub["content"]
            break
    return text or None


def _bbox(value: object) -> BBox | None:
    if not isinstance(value, (list, tuple)):
        return None
    values = list(cast(list[object] | tuple[object, ...], value))
    if len(values) != 4:
        return None
    numbers: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    return (numbers[0], numbers[1], numbers[2], numbers[3])


def _source_path(value: object, content_list_path: Path) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = content_list_path.parent / path
    return str(path)
