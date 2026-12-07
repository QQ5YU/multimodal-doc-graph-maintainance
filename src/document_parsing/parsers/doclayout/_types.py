from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class DocLayoutModel(Protocol):
    def predict(
        self,
        source: Sequence[str],
        conf: float = 0.25,
        device: str = "cpu",
        verbose: bool = False,
        batch: int = 1,
    ) -> list[Any]: ...
