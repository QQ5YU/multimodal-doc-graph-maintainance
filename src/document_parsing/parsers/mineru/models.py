from typing import Annotated, Any, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    StrictInt,
)

from ...models import BBox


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


def _validated_bbox(value: object) -> BBox | None:
    if value is None:
        return None
    bbox = _bbox(value)
    if bbox is None:
        raise ValueError("expected four numbers")
    return bbox


BBoxField = Annotated[BBox | None, BeforeValidator(_validated_bbox)]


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
