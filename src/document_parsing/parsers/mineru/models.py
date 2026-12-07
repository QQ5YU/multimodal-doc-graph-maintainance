from typing import Annotated, Any

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    StrictInt,
)

from ...models import BBox
from .helpers import validated_bbox

BBoxField = Annotated[BBox | None, BeforeValidator(validated_bbox)]


class MineruItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str | None = None
    bbox: BBoxField = None
    page_idx: StrictInt
    text: str | None = None
    table_body: str | None = None
    img_path: str | None = None

    def metadata(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_unset=True)


class MineruBlock(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str | None = None
    bbox: BBoxField = None
    content: list[object] | str | None = None


class MineruPage(BaseModel):
    model_config = ConfigDict(extra="allow")

    page_idx: StrictInt
    blocks: list[MineruBlock] = []


class MineruPages(BaseModel):
    model_config = ConfigDict(extra="allow")

    pages: list[MineruPage] = []
