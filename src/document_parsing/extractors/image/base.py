from __future__ import annotations

from typing import Protocol

from .models import VLMResponse


class VLMProvider(Protocol):
    def describe(self, image: bytes, prompt: str) -> VLMResponse: ...
