"""Load saved preprocessing artifacts."""

import json, joblib
from pathlib import Path
from transformers import AutoTokenizer
from src.preprocessing.text_preprocessor import TextPreprocessor


ROOT = Path(__file__).resolve().parents[2]
PREP_DIR = ROOT / "models" / "preprocessing"

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)

def load_preprocessing_config() -> dict:
    return load_json(PREP_DIR / "preprocessing_config.json")

def load_safe_stopwords() -> list[str]:
    data = load_json(PREP_DIR / "stopwords_safe.json")
    return data["safe_stopwords"]


def load_preprocessor() -> TextPreprocessor:
    config = load_preprocessing_config()
    stopwords = load_safe_stopwords()

    return TextPreprocessor(config=config, safe_stopwords=stopwords)


def load_tokenizer():
    tokenizer_path = PREP_DIR / "tokenizer_finbert"

    return AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)


def load_tfidf_vectorizer(dataset: str):
    allowed = {"nosible", "news", "finentity"}

    if dataset not in allowed:
        raise ValueError(f"Unsupported dataset: {dataset}")

    path = PREP_DIR / f"tfidf_{dataset}.joblib"

    if not path.exists():
        raise FileNotFoundError(path)

    return joblib.load(path)
