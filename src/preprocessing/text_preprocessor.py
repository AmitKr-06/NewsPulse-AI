"""Reusable preprocessing pipeline."""

import spacy
from collections.abc import Iterable
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocessing.text_cleaner import (STOP_SAFE, TOKEN_PATTERN, clean_text, tfidf_text)

class TextPreprocessor:
    def __init__(self, config: dict, safe_stopwords: list[str] | None = None):
        self.config = config
        self.protected = set(config.get("protected_terms", []))
        self.safe_stopwords = (STOP_SAFE if safe_stopwords is None else safe_stopwords)
        self._nlp = None

    @property
    def nlp(self):
        """Load spaCy only when lemmatization is enabled."""
        if self._nlp is None:
            self._nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

        return self._nlp

    def for_transformer(self, texts: Iterable[str]) -> list[str]:
        """Prepare case-preserving transformer inputs."""
        return [
            clean_text(
                text,
                replace_urls=self.config.get("replace_urls", True),
            )
            for text in texts
        ]

    def for_tfidf(self, texts: Iterable[str]) -> list[str]:
        """Prepare lowercase TF-IDF inputs."""
        output = [tfidf_text(text) for text in texts]

        if self.config.get("use_lemmatization", False):
            lemmatized = []

            for doc in self.nlp.pipe(output, batch_size=1000):
                tokens = [
                    token.text
                    if token.text in self.protected
                    else token.lemma_.lower()
                    for token in doc
                    if not token.is_space
                ]

                lemmatized.append(" ".join(tokens))

            output = lemmatized

        return output

    def stop_words(self):
        """Return the configured stopword strategy."""
        mode = self.config.get("stopwords", "safe")

        if mode == "none":
            return None

        if mode == "standard":
            return "english"

        if mode == "safe":
            return self.safe_stopwords

        raise ValueError(f"Unsupported stopword mode: {mode}")

    def build_vectorizer(self) -> TfidfVectorizer:
        """Build a vectorizer using the saved NB02 configuration."""
        return TfidfVectorizer(
            token_pattern=self.config["token_pattern"],
            ngram_range=tuple(self.config["ngram_range"]),
            max_features=self.config["max_features"],
            min_df=self.config["min_df"],
            sublinear_tf=self.config["sublinear_tf"],
            stop_words=self.stop_words(),
        )