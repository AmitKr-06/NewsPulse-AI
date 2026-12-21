from __future__ import annotations

import hashlib, logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from sqlalchemy.orm import Session

from src.database import crud


logger = logging.getLogger(__name__)


class ArticleIngestionError(ValueError): """Raised when an article cannot be ingested."""

@dataclass(frozen=True)
class ArticleRecord:
    title: str
    text: str
    url: str | None = None
    source: str | None = None
    author: str | None = None
    language: str | None = None
    published_at: datetime | None = None


class ArticleIngestionService:
    """
    Production article ingestion and duplicate detection.

    Database transaction ownership remains with the caller.
    """

    def __init__(self, db: Session) -> None:
        if db is None:
            raise ArticleIngestionError("A valid SQLAlchemy session is required.")

        self.db = db

    @staticmethod
    def validate_article(article: ArticleRecord) -> ArticleRecord:
        if not isinstance(article, ArticleRecord):
            raise TypeError("article must be an ArticleRecord instance.")

        if not isinstance(article.title, str) or not article.title.strip():
            raise ArticleIngestionError("Article title must be a non-empty string.")

        if not isinstance(article.text, str) or not article.text.strip():
            raise ArticleIngestionError("Article text must be a non-empty string.")

        optional_fields = {
            "url": article.url,
            "source": article.source,
            "author": article.author,
            "language": article.language,
        }

        for field_name, value in optional_fields.items():
            if value is not None and not isinstance(value, str):
                raise ArticleIngestionError(f"{field_name} must be a string or None.")

        if (
            article.published_at is not None
            and not isinstance(article.published_at, datetime)):
            raise ArticleIngestionError("published_at must be a datetime or None.")

        return ArticleRecord(
            title=article.title.strip(),
            text=article.text,
            url=article.url.strip() if article.url else None,
            source=article.source.strip() if article.source else None,
            author=article.author.strip() if article.author else None,
            language=(
                article.language.strip()
                if article.language
                else None
            ),
            published_at=article.published_at,
        )

    @staticmethod
    def calculate_content_hash(text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Article text must be a string.")

        normalized = " ".join(text.split())

        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def from_mapping(data: dict[str, Any]) -> ArticleRecord:
        if not isinstance(data, dict):
            raise TypeError("Article input must be a dictionary.")

        allowed_fields = {
            "title",
            "text",
            "url",
            "source",
            "author",
            "language",
            "published_at",
        }

        unknown_fields = set(data) - allowed_fields

        if unknown_fields:
            raise ArticleIngestionError("Unsupported article fields: " + ", ".join(sorted(unknown_fields)))

        return ArticleRecord(
            title=data.get("title"),
            text=data.get("text"),
            url=data.get("url"),
            source=data.get("source"),
            author=data.get("author"),
            language=data.get("language"),
            published_at=data.get("published_at"),
        )

    def ingest_one(self, article: ArticleRecord | dict[str, Any]) -> dict[str, Any]:
        """
        Validate and persist one article.

        Returns duplicate or created status.
        Does not commit the database transaction.
        """

        if isinstance(article, dict):
            article = self.from_mapping(article)

        article = self.validate_article(article)

        content_hash = self.calculate_content_hash(article.text)

        existing = crud.get_article_by_hash(self.db, content_hash)

        if existing is not None:
            logger.info("Duplicate article detected. Article ID: %s", existing.id)

            return {
                "status": "duplicate",
                "article_id": existing.id,
                "content_hash": content_hash,
            }

        created = crud.create_article(
            self.db,
            content_hash=content_hash,
            title=article.title,
            text=article.text,
            url=article.url,
            source=article.source,
            author=article.author,
            language=article.language,
            published_at=article.published_at,
        )

        logger.info("Article ingested successfully. Article ID: %s", created.id)

        return {
            "status": "created",
            "article_id": created.id,
            "content_hash": content_hash,
        }

    def ingest_batch(self, articles: Iterable[ArticleRecord | dict[str, Any]]) -> dict[str, Any]:
        """
        Ingest a batch of articles.

        Validation errors are collected per article.
        Database errors propagate to the caller so the caller
        can roll back the transaction.
        """

        if isinstance(articles, (str, bytes, dict)):
            raise TypeError("articles must be an iterable of article records.")

        results = []
        created_count = 0
        duplicate_count = 0
        rejected_count = 0

        for index, article in enumerate(articles):

            try:
                result = self.ingest_one(article)

                if result["status"] == "created":
                    created_count += 1
                else:
                    duplicate_count += 1

                result["input_index"] = index
                results.append(result)

            except ArticleIngestionError as exc:
                rejected_count += 1

                results.append(
                    {
                        "status": "rejected",
                        "input_index": index,
                        "error": str(exc),
                    }
                )

        return {
            "status": "completed",
            "total": len(results),
            "created": created_count,
            "duplicates": duplicate_count,
            "rejected": rejected_count,
            "results": results,
        }
