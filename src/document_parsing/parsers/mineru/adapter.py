from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from ...models import ParsedComponent, ParsedDocument, ParsedPage
from ...support.files import load_json
from .models import MineruBlock, MineruItem, MineruPages


class MineruAdapter:
    def parse(
        self,
        content_list_path: Path,
        document_id: str | None = None,
    ) -> list[ParsedDocument]:
        try:
            value = load_json(content_list_path)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in MinerU content list {content_list_path}: {exc.msg}"
            ) from exc

        try:
            items = self._items(value, content_list_path)
        except ValidationError as exc:
            raise ValueError(
                f"Invalid MinerU content list {content_list_path}: {exc}"
            ) from exc

        resolved_document_id = document_id or content_list_path.parent.name
        pages_by_index: dict[int, list[ParsedComponent]] = {}
        for item in items:
            components = pages_by_index.setdefault(item.page_idx, [])
            components.append(
                _component(
                    item,
                    content_list_path,
                    page_index=item.page_idx,
                    order=len(components),
                    document_id=resolved_document_id,
                )
            )
        if not pages_by_index:
            raise ValueError(f"MinerU content list is empty: {content_list_path}")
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
    def _items(value: object, content_list_path: Path) -> list[MineruItem]:
        if isinstance(value, list):
            items: list[MineruItem] = []
            for index, raw in enumerate(cast(list[object], value)):
                if not isinstance(raw, dict):
                    raise ValueError(
                        f"MinerU content list item {index} in {content_list_path} "
                        "must be an object"
                    )
                items.append(MineruItem.model_validate(raw))
            return items

        items = []
        for page in MineruPages.model_validate(value).pages:
            for block in page.blocks:
                data: dict[str, object] = {
                    "type": block.type,
                    "bbox": block.bbox,
                    "page_idx": page.page_idx,
                }
                text = _block_text(block)
                if text is not None:
                    data["text"] = text
                items.append(MineruItem.model_validate(data))
        return items


def _component(
    item: MineruItem,
    content_list_path: Path,
    page_index: int,
    order: int,
    document_id: str,
) -> ParsedComponent:
    component_type = item.type
    normalized_type = (
        "table" if component_type == "table"
        else "image" if component_type in {"image", "figure"}
        else "paragraph"
    )
    bbox = item.bbox
    if bbox is None:
        raise ValueError(
            f"MinerU {normalized_type} block on page {page_index} is missing bbox"
        )
    page_id = f"page_{page_index}"
    return ParsedComponent(
        type=normalized_type,
        component_id=f"{document_id}_{page_id}_c{order:02d}",
        level="coarse",
        bbox=bbox,
        order=order,
        content=_content(item, normalized_type),
        source_path=_source_path(item.img_path, content_list_path),
        metadata=item.metadata(),
    )


def _content(item: MineruItem, component_type: str) -> str | None:
    if component_type == "table" and item.table_body and item.table_body.strip():
        return item.table_body
    return item.text if item.text and item.text.strip() else None


def _block_text(block: MineruBlock) -> str | None:
    content = block.content
    if not isinstance(content, list):
        return None
    for sub in content:
        if not isinstance(sub, dict):
            continue
        text = cast(dict[str, object], sub).get("content")
        if isinstance(text, str) and text.strip():
            return text
    return None


def _source_path(value: str | None, content_list_path: Path) -> str | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = content_list_path.parent / path
    return str(path)
