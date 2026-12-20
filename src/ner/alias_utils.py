"""Alias normalization utilities."""

import re

LEGAL_SUFFIX = {
    "inc", "corp", "corporation", "co", "company", "ltd", "limited", 
    "plc", "llc", "ag", "sa", "nv", "the", "holdings", "holding",
}


def alias_key(value: str) -> str:
    """Normalize an entity name for alias matching."""

    if not isinstance(value, str):
        return ""

    value = value.lower().replace("&amp;", "&")
    value = re.sub(r"[^a-z0-9& ]+", " ", value)

    tokens = value.split()

    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIX:
        tokens.pop()

    if tokens and tokens[0] == "the" and len(tokens) > 1:
        tokens = tokens[1:]

    return " ".join(tokens)