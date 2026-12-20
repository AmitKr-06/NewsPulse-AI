"""NewsPulse-AI production entity extraction pipeline."""

import re
from src.ner.rules import rule_extract
from src.ner.schemas import EntityRecord


TICKER_SHAPE = re.compile(r"^[A-Z0-9\-]{1,8}\.[A-Z]{1,3}$")

FIN_MISC = {"MONEY", "PERCENT", "QUANTITY", "CARDINAL"}

LOCATION_LABELS = {"GPE", "LOC", "FAC"}


class NewsPulseEntityExtractor:
    """
    Extract and resolve structured entities from cleaned news text.

    Input:
        NB02-cleaned text.

    Output:
        List of structured entity records.
    """

    def __init__(self, ner_pipeline, spacy_nlp, entity_linker):
        self.ner = ner_pipeline
        self.nlp = spacy_nlp
        self.linker = entity_linker

    def __call__(self, text: str) -> list[EntityRecord]:
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        if not text.strip():
            return []

        output = []

        # 1. Organization extraction using fine-tuned BERT
        predictions = self.ner(text)

        for entity in predictions:
            start = entity["start"]
            end = entity["end"]

            mention = text[start:end].strip()

            if not mention:
                continue

            # Avoid classifying a RIC as an organization.
            if TICKER_SHAPE.fullmatch(mention):
                continue

            linked = self.linker.link(mention=mention, document=text, start=start, end=end)

            output.append({
                "mention": mention,
                "start": start,
                "end": end,
                "type": "ORGANIZATION",
                "entity_id": linked["entity_id"],
                "canonical_name": linked["canonical"],
                "link_score": round(linked["score"], 4),
                "link_method": linked["method"],
                "extractor": "hf",
                "extractor_score": round(
                    float(entity["score"]), 4
                ),
            })

        # 2. Rule-based ticker and business-aspect extraction
        for start, end, label, score in rule_extract(text):
            if label not in {"TICKER", "BUSINESS_ASPECT"}:
                continue

            output.append({
                "mention": text[start:end],
                "start": start,
                "end": end,
                "type": label,
                "entity_id": None,
                "canonical_name": None,
                "link_score": None,
                "link_method": None,
                "extractor": "rules",
                "extractor_score": float(score),
            })

        # 3. spaCy extraction for other entity categories
        spacy_doc = self.nlp(text)

        for entity in spacy_doc.ents:
            if entity.label_ == "PERSON":
                entity_type = "PERSON"

            elif entity.label_ in LOCATION_LABELS:
                entity_type = "LOCATION"

            elif entity.label_ in FIN_MISC:
                entity_type = "FINANCIAL_VALUE"

            else:
                continue

            output.append({
                "mention": entity.text,
                "start": entity.start_char,
                "end": entity.end_char,
                "type": entity_type,
                "entity_id": None,
                "canonical_name": None,
                "link_score": None,
                "link_method": None,
                "extractor": "spacy",
                "extractor_score": None,
            })

        return sorted(output, key=lambda record: (record["start"], record["end"]))
