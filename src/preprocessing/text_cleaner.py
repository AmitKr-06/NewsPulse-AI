"""Meaning-preserving text normalization utilities."""

import html, re, unicodedata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


URL_RE = re.compile(r"https?://\S+|www\.\S+")
TAG_RE = re.compile(r"<[^>]+>")
RIC_RE = re.compile(r"<([A-Z0-9]{1,6}\.[A-Z]{1,2})>")
WS_RE = re.compile(r"\s+")

ID_RE = re.compile(r"\b(?=[a-z0-9]*\d)(?=[a-z0-9]*[a-z])[a-z0-9]{8,}\b", re.I)

PUNCT_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
}

NEGATIONS = {
    "not", "no", "nor", "never", "none", "nothing",
    "neither", "cannot", "without", "n't", "hardly",
    "barely", "against",
}

FIN_DIRECTION = {
    "up", "down", "over", "under", "above", "below",
    "more", "less", "most", "least", "very", "than",
    "off", "out", "before", "after",
}

FIN_KEEP = {
    "inc", "co", "interest", "amount", "bill", "top",
    "bottom", "full", "front", "back", "part", "move",
}

PROTECTED = NEGATIONS | FIN_DIRECTION | FIN_KEEP

STOP_STANDARD = set(ENGLISH_STOP_WORDS)
STOP_SAFE = sorted(STOP_STANDARD - PROTECTED)

TOKEN_PATTERN = r"(?u)\b\w[\w'&.\-]*\w\b|\b\w\b"

def extract_rics(text: str) -> list[str]:
    """Extract RIC codes from raw text."""
    if not isinstance(text, str):
        return []

    return RIC_RE.findall(text)


def clean_text(text: str, lowercase: bool = False, replace_urls: bool = True, ric: str = "keep") -> str:
    """
    Normalize text for transformer inputs.

    ric='keep': <AAPL.O> becomes AAPL.O
    ric='drop': removes the RIC code.
    """
    if not isinstance(text, str):
        return ""

    if ric not in {"keep", "drop"}:
        raise ValueError("ric must be either 'keep' or 'drop'")

    text = html.unescape(html.unescape(text))

    replacement = r" \1 " if ric == "keep" else " "
    text = RIC_RE.sub(replacement, text)

    text = TAG_RE.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)

    for old, new in PUNCT_MAP.items():
        text = text.replace(old, new)

    if replace_urls:
        text = URL_RE.sub(" URL ", text)

    text = WS_RE.sub(" ", text).strip()
    return text.lower() if lowercase else text


def tfidf_text(text: str) -> str:
    """Normalize text for classical TF-IDF models."""
    text = clean_text(
        text,
        lowercase=True,
        replace_urls=True,
        ric="drop",
    )

    text = ID_RE.sub(" idtoken ", text)
    text = re.sub(r"%", " pct ", text)
    text = re.sub(r"[$]\s?", " usd ", text)
    text = re.sub(r"[€]\s?", " eur ", text)
    text = re.sub(r"[£]\s?", " gbp ", text)

    return WS_RE.sub(" ", text).strip()