"""Transformer tokenization utilities."""
from collections.abc import Sequence

def encode_texts(texts: Sequence[str], tokenizer, max_length: int) -> dict:
    """Encode normal text for transformer models."""
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True
    )

def encode_entity_pairs(texts: Sequence[str], entities: Sequence[str], tokenizer, max_length: int) -> dict:
    """
    Encode sentence and target entity pairs.

    Format:
    [CLS] sentence [SEP] entity [SEP]
    """
    if len(texts) != len(entities):
        raise ValueError("texts and entities must have the same length")

    return tokenizer(
        list(texts),
        list(entities),
        truncation="only_first",
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )