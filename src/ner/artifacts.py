"""Load saved NER and entity-linking artifacts."""

import json, spacy
from pathlib import Path

from src.ner.entity_linker import EntityLinker
from src.ner.extractor import NewsPulseEntityExtractor
from src.ner.ner_model import load_ner_pipeline


ROOT = Path(__file__).resolve().parents[2]

NER_DIR = ROOT / "models" / "ner"
LINK_DIR = ROOT / "models" / "entity_linking"


def load_entity_extractor(device=None) -> NewsPulseEntityExtractor:
    """Load all saved NB03 components."""

    config_path = LINK_DIR / "extractor_config.json"
    alias_path = LINK_DIR / "alias_dictionary.json"
    profiles_path = LINK_DIR / "linker_profiles.joblib"

    for path in (config_path, alias_path, profiles_path):
        if not path.exists():
            raise FileNotFoundError(f"Required NB03 artifact not found: {path}")
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    model_name = config["best_hf_model"]
    model_path = NER_DIR / model_name

    if not model_path.exists():
        raise FileNotFoundError(f"Trained NER model not found: {model_path}")

    spacy_name = config.get("spacy_model", "en_core_web_sm")

    ner_pipeline = load_ner_pipeline(model_path=model_path, device=device)

    spacy_nlp = spacy.load(spacy_name)

    linker = EntityLinker.from_artifacts(alias_path=alias_path, profiles_path=profiles_path)

    return NewsPulseEntityExtractor(ner_pipeline=ner_pipeline, spacy_nlp=spacy_nlp, entity_linker=linker)