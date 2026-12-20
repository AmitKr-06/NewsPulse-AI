"""Entity extraction and entity resolution components."""

from src.ner.extractor import NewsPulseEntityExtractor
from src.ner.artifacts import load_entity_extractor

__all__ = ["NewsPulseEntityExtractor", "load_entity_extractor"]