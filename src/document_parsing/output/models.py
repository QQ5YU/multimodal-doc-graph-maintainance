from __future__ import annotations

from pydantic import BaseModel, Field

from ..input.models import InputType


class ParsingSummary(BaseModel):
    input_type: InputType
    config_fingerprint: str | None = None
    documents: int = 0
    pages: int = 0
    output_files: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {**self.model_dump(), "input_type": self.input_type.value}
