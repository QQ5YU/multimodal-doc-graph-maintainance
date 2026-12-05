"""Label -> role classification for DocLayout components.

Pure functions shared by the adapter, the fine dispatcher, and the one-off
reclassify migration.
"""
from __future__ import annotations

BBox = tuple[float, float, float, float]

DISCARD_LABELS = frozenset({"abandon"})
PAGE_IMAGE_AREA_RATIO = 0.30
DECORATION_AREA_RATIO = 0.01
DECORATION_MIN_HEIGHT = 40.0
CAPTION_MAX_GAP = 100.0

_ROLE_BY_LABEL = {
    "plain text": "text",
    "title": "heading",
    "isolate_formula": "formula",
    "table": "table",
    "figure": "figure",
    "image": "figure",
    "picture": "figure",
}

_CAPTION_TARGET = {
    "figure_caption": "figure",
    "table_caption": "table",
    "table_footnote": "table",
    "formula_caption": "formula",
}


def role_for_label(label: str) -> str | None:
    """Return the metadata role for a DocLayout label (None = no node)."""
    return _ROLE_BY_LABEL.get(label)


def caption_target_role(label: str) -> str | None:
    """Return the role a caption label attaches to, or None if not a caption."""
    return _CAPTION_TARGET.get(label)


def nearest_target(
    box: BBox | None,
    candidates: list[tuple[str, BBox | None]],
    max_gap: float = CAPTION_MAX_GAP,
) -> str | None:
    """Closest candidate horizontally overlapping and within max_gap vertically."""
    if box is None:
        return None
    best_id: str | None = None
    best_gap: float | None = None
    for component_id, candidate_box in candidates:
        if candidate_box is None:
            continue
        overlap = min(box[2], candidate_box[2]) - max(box[0], candidate_box[0])
        if overlap <= 0:
            continue
        gap = max(
            0.0,
            candidate_box[1] - box[3],
            box[1] - candidate_box[3],
        )
        if gap > max_gap:
            continue
        if best_gap is None or gap < best_gap:
            best_id, best_gap = component_id, gap
    return best_id


def image_role(
    *,
    has_children: bool,
    bbox: BBox | None,
    page_width: int | None,
    page_height: int | None,
) -> tuple[str, str | None]:
    """Return (role, discard_reason) for a figure component."""
    if has_children:
        return "figure", None
    if bbox is not None and page_width and page_height:
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height / (page_width * page_height)
        if area >= PAGE_IMAGE_AREA_RATIO:
            return "discarded", "page_image"
        if area < DECORATION_AREA_RATIO or height < DECORATION_MIN_HEIGHT:
            return "discarded", "decoration"
    return "discarded", "no_visual_objects"
