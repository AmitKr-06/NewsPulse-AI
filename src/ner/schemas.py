"""Standard output structure for extracted entities."""

from typing import TypedDict

class EntityRecord(TypedDict):
    mention: str
    start: int
    end: int
    type: str
    entity_id: str | None
    canonical_name: str | None
    link_score: float | None
    link_method: str | None
    extractor: str
    extractor_score: float | None