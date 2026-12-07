from pydantic import BaseModel, field_validator


def _check_id(value: str) -> str:
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or chr(0) in value
    ):
        raise ValueError(f"invalid id: {value!r}")
    return value


class DatasetManifestEntry(BaseModel):
    doc_id: str
    page_ids: list[str]

    @field_validator("doc_id")
    @classmethod
    def _doc_id_ok(cls, v: str) -> str:
        return _check_id(v)

    @field_validator("page_ids")
    @classmethod
    def _page_ids_ok(cls, v: list[str]) -> list[str]:
        return [_check_id(x) for x in v]
