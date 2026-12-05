from pydantic import BaseModel


class DatasetManifestEntry(BaseModel):
    doc_id: str
    page_ids: list[str]
