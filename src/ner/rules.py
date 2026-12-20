"""Rule-based extraction of tickers and business aspects."""

import re

CAP = r"[A-Z][\w&'\-]*"

CORP_SUFFIX = (
    r"(?:Inc\.?|Corp\.?|Corporation|Co\.?|Company|Ltd\.?|Limited|"
    r"PLC|Plc|LLC|AG|SA|NV|Group|Holdings|Bank|Motors|Technologies|"
    r"Pharmaceuticals|Airlines|Energy|Industries|Systems)"
)

PAT_CORP = re.compile(rf"\b(?:{CAP}\s){{1,4}}{CORP_SUFFIX}(?=\W|$)")

PAT_RIC_CONTEXT = re.compile(rf"((?:{CAP}[\s]?){{1,4}}?)\s*<[A-Z0-9\-]{{1,8}}\.[A-Z]{{1,3}}>")

PAT_RIC_BRACKETED = re.compile(r"<[A-Z0-9\-]{1,8}\.[A-Z]{1,3}>")

# NB02 cleaning removes the angle brackets around RICs.
# Support the resulting bare form as well.
PAT_RIC_BARE = re.compile(r"\b[A-Z0-9\-]{1,8}\.[A-Z]{1,3}\b")

PAT_EXCHANGE = re.compile(r"\((?:NYSE|NASDAQ|NSE|BSE|LSE|HKEX)[:\s]+([A-Z\.]{1,8})\)")

PAT_CASH = re.compile(r"(?<![\w$])\$([A-Z]{1,5})\b")

PAT_ASPECT = re.compile(
    r"\b(?:[A-Za-z][\w\-]*\s){1,2}"
    r"(?:business|segment|division|unit|arm|operations|platform|portfolio)\b"
)


def trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Remove surrounding whitespace while preserving offsets."""

    while start < end and text[start].isspace():
        start += 1

    while end > start and text[end - 1].isspace():
        end -= 1

    return start, end


def rule_extract(text: str) -> list[tuple[int, int, str, float]]:
    """
    Extract company suffixes, tickers and business aspects.

    Returns:
        (start, end, entity_type, confidence)
    """

    if not isinstance(text, str) or not text:
        return []

    results = []

    for match in PAT_CORP.finditer(text):
        s, e = trim(text, match.start(), match.end())
        results.append((s, e, "ORG", 0.60))

    for match in PAT_RIC_CONTEXT.finditer(text):
        s, e = trim(text, match.start(1), match.end(1))
        results.append((s, e, "ORG", 0.90))

    for pattern in (PAT_RIC_BRACKETED, PAT_RIC_BARE):
        for match in pattern.finditer(text):
            results.append(
                (match.start(), match.end(), "TICKER", 0.95)
            )

    for match in PAT_EXCHANGE.finditer(text):
        results.append((match.start(1), match.end(1), "TICKER", 0.90))

    for match in PAT_CASH.finditer(text):
        results.append((match.start(1), match.end(1), "TICKER", 0.80))

    for match in PAT_ASPECT.finditer(text):
        s, e = trim(text, match.start(), match.end())
        results.append((s, e, "BUSINESS_ASPECT", 0.50))

    return results