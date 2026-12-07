from __future__ import annotations

from dataclasses import dataclass

from ..models import ParsedComponent


@dataclass(frozen=True)
class FineExtraction:
    children: list[ParsedComponent]
    summary: str | None = None
