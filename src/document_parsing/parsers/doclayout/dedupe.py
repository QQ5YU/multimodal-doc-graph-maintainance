"""Collapse DocLayout's overlapping detections into one node per region."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any, cast

from ...models import ParsedComponent

IOU_THRESHOLD = 0.8
CONTAIN_THRESHOLD = 0.9
SAME_SIZE_RATIO = 0.9
STRUCTURAL_ROLES = frozenset({"table", "figure", "formula"})

BBox = tuple[float, float, float, float]


def area(bbox: BBox) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def iou(a: BBox, b: BBox) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    if intersection <= 0:
        return 0.0
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


def coverage(inner: BBox, outer: BBox) -> float:
    """Fraction of the inner box that lies inside the outer box."""
    width = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    inner_area = area(inner)
    return (width * height) / inner_area if inner_area else 0.0


def _size_ratio(a: BBox, b: BBox) -> float:
    smaller, larger = sorted((area(a), area(b)))
    return smaller / larger if larger else 1.0


def dedupe_components(
    components: Sequence[ParsedComponent],
) -> tuple[list[ParsedComponent], list[ParsedComponent]]:
    return _dedupe(
        list(components),
        bbox=lambda c: c.bbox,
        rank=lambda c: (
            bool(c.children),
            _confidence(c.metadata),
            c.metadata.get("role") in STRUCTURAL_ROLES,
            area(c.bbox) if c.bbox else 0.0,
        ),
        structural=lambda c: c.metadata.get("role") in STRUCTURAL_ROLES,
        has_children=lambda c: bool(c.children),
    )


def dedupe_dicts(
    components: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return _dedupe(
        list(components),
        bbox=_dict_bbox,
        rank=lambda c: (
            bool(c.get("children")),
            _confidence(_metadata(c)),
            _metadata(c).get("role") in STRUCTURAL_ROLES,
            _dict_area(c),
        ),
        structural=lambda c: _metadata(c).get("role") in STRUCTURAL_ROLES,
        has_children=lambda c: bool(c.get("children")),
    )


def _dedupe[T](
    items: list[T],
    *,
    bbox: Callable[[T], BBox | None],
    rank: Callable[[T], tuple[object, ...]],
    structural: Callable[[T], bool],
    has_children: Callable[[T], bool],
) -> tuple[list[T], list[T]]:
    survivors, removed = _drop_overlaps(items, bbox, rank)
    survivors, contained = _drop_contained(
        survivors, bbox, structural, has_children
    )
    return survivors, removed + contained


def _drop_overlaps[T](
    items: list[T],
    bbox: Callable[[T], BBox | None],
    rank: Callable[[T], tuple[object, ...]],
) -> tuple[list[T], list[T]]:
    boxes = [bbox(item) for item in items]
    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(items)):
        first = boxes[i]
        if first is None:
            continue
        for j in range(i + 1, len(items)):
            second = boxes[j]
            if (
                second is not None
                and iou(first, second) > IOU_THRESHOLD
                and _size_ratio(first, second) >= SAME_SIZE_RATIO
            ):
                parent[find(j)] = find(i)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(items)):
        groups[find(index)].append(index)

    keep: set[int] = set()
    removed: list[T] = []
    for indexes in groups.values():
        best = max(indexes, key=lambda index: rank(items[index]))
        keep.add(best)
        removed.extend(items[index] for index in indexes if index != best)

    return [item for index, item in enumerate(items) if index in keep], removed


def _drop_contained[T](
    items: list[T],
    bbox: Callable[[T], BBox | None],
    structural: Callable[[T], bool],
    has_children: Callable[[T], bool],
) -> tuple[list[T], list[T]]:
    boxes = [bbox(item) for item in items]

    def box_area(index: int) -> float:
        box = boxes[index]
        return area(box) if box else 0.0

    order = sorted(range(len(items)), key=box_area, reverse=True)
    kept: set[int] = set()
    removed: list[T] = []
    for index in order:
        box = boxes[index]
        if box is None:
            kept.add(index)
        elif any(
            (other_box := boxes[other]) is not None
            and coverage(box, other_box) > CONTAIN_THRESHOLD
            and _size_ratio(box, other_box) < SAME_SIZE_RATIO
            and not (structural(items[index]) and not structural(items[other]))
            and not (has_children(items[index]) and not has_children(items[other]))
            for other in kept
        ):
            removed.append(items[index])
        else:
            kept.add(index)
    return [item for index, item in enumerate(items) if index in kept], removed


def _metadata(component: dict[str, Any]) -> dict[str, Any]:
    metadata = component.get("metadata")
    return cast(dict[str, Any], metadata) if isinstance(metadata, dict) else {}


def _confidence(metadata: dict[str, Any]) -> float:
    value = metadata.get("confidence")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _dict_bbox(component: dict[str, Any]) -> BBox | None:
    value = component.get("bbox")
    if not isinstance(value, list):
        return None
    coordinates = cast(list[Any], value)
    if len(coordinates) != 4:
        return None
    try:
        return (
            float(coordinates[0]),
            float(coordinates[1]),
            float(coordinates[2]),
            float(coordinates[3]),
        )
    except (TypeError, ValueError):
        return None


def _dict_area(component: dict[str, Any]) -> float:
    bbox = _dict_bbox(component)
    return area(bbox) if bbox else 0.0
