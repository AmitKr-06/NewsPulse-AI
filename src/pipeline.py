from __future__ import annotations

import hashlib, logging
from dataclasses import asdict, is_dataclass
from typing import Any

from sqlalchemy.orm import Session
from src.database import crud


logger = logging.getLogger(__name__)

PIPELINE_VERSION = "1.0.0"

class PipelineConfigurationError(RuntimeError): """Raised when a required production component is missing."""

class NewsPulsePipeline:
    """
    End-to-end article analysis orchestration.

    The pipeline coordinates existing NB03, NB04 and NB05 predictors
    and persists their results using the existing database CRUD layer.

    Transaction ownership remains with the caller.
    """

    def __init__(self, *, entity_extractor: Any, sentiment_predictor: Any, topic_predictor: Any,
                 entity_sentiment_predictor: Any, pipeline_version: str = PIPELINE_VERSION,
                 model_versions: dict[str, str] | None = None) -> None:

        components = {
            "entity_extractor": entity_extractor,
            "sentiment_predictor": sentiment_predictor,
            "topic_predictor": topic_predictor,
            "entity_sentiment_predictor": entity_sentiment_predictor,
        }

        missing = [
            name
            for name, component in components.items()
            if component is None
        ]

        if missing:
            raise PipelineConfigurationError(f"Missing pipeline components: {', '.join(missing)}")

        self.entity_extractor = entity_extractor
        self.sentiment_predictor = sentiment_predictor
        self.topic_predictor = topic_predictor
        self.entity_sentiment_predictor = entity_sentiment_predictor

        self.pipeline_version = pipeline_version
        self.model_versions = model_versions or {}

    @staticmethod
    def _get_value(item: Any, names: tuple[str, ...], default: Any = None) -> Any:

        if isinstance(item, dict):
            for name in names:
                if name in item and item[name] is not None:
                    return item[name]

        if is_dataclass(item):
            item = asdict(item)

            if isinstance(item, dict):
                for name in names:
                    if name in item and item[name] is not None:
                        return item[name]

        for name in names:
            value = getattr(item, name, None)

            if value is not None:
                return value

        return default

    @staticmethod
    def _normalize_prediction(result: Any) -> dict[str, Any]:
        """Normalize common predictor output formats."""

        if isinstance(result, (list, tuple)):
            if not result:
                raise ValueError("Predictor returned an empty result.")

            result = result[0]

        label = NewsPulsePipeline._get_value(
            result,
            (
                "label",
                "predicted_label",
                "sentiment",
                "topic",
                "class_name",
            ),
        )

        confidence = NewsPulsePipeline._get_value(
            result,
            (
                "confidence",
                "score",
                "probability",
            ),
        )

        probabilities = NewsPulsePipeline._get_value(
            result,
            (
                "probabilities",
                "probs",
                "scores",
            ),
            default={},
        )

        if probabilities is None:
            probabilities = {}

        if not isinstance(probabilities, dict):
            probabilities = {}

        probabilities = {
            str(key): float(value)
            for key, value in probabilities.items()
            if isinstance(value, (int, float))
        }

        if confidence is None and probabilities:
            confidence = max(probabilities.values())

        if confidence is not None:
            confidence = float(confidence)

        return {
            "label": str(label) if label is not None else None,
            "confidence": confidence,
            "probabilities": probabilities,
        }

    @staticmethod
    def _normalize_entities(result: Any) -> list[Any]:
        """Accept common entity-extractor collection formats."""

        if result is None:
            return []

        if isinstance(result, dict):
            result = result.get("entities", result.get("mentions", []))

        if isinstance(result, (list, tuple)):
            return list(result)

        if hasattr(result, "__iter__") and not isinstance(result, str):
            return list(result)

        raise TypeError("Entity extractor must return an entity collection.")

    @staticmethod
    def _content_hash(text: str) -> str:
        normalized = " ".join(text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _resolve_company(db: Session, entity: Any) -> int | None:
        """
        Resolve an already-linked company to its database ID.

        Unlinked entities remain valid mentions with company_id=None.
        """

        existing_id = NewsPulsePipeline._get_value(entity, ("company_id",),)

        if existing_id is not None:
            return int(existing_id)

        canonical_name = NewsPulsePipeline._get_value(
            entity,
            (
                "canonical_name",
                "canonical_entity",
                "company_name",
                "linked_name",
            ),
        )

        if not canonical_name:
            linked = NewsPulsePipeline._get_value(entity, ("linked_entity", "company", "canonical"),)

            if isinstance(linked, str):
                canonical_name = linked
            elif linked is not None:
                canonical_name = NewsPulsePipeline._get_value(linked, ("canonical_name", "name", "canonical"),)

        if not canonical_name:
            return None

        canonical_name = str(canonical_name).strip()

        if not canonical_name:
            return None

        company = crud.get_company_by_name(db, canonical_name)

        if company is None:
            company = crud.create_company(db, canonical_name=canonical_name)

        return int(company.id)

    def _predict_article(self, text: str) -> tuple[dict[str, Any], dict[str, Any]]:

        sentiment_result = self.sentiment_predictor.predict(text)
        topic_result = self.topic_predictor.predict(text)

        sentiment = self._normalize_prediction(sentiment_result)
        topic = self._normalize_prediction(topic_result)

        return sentiment, topic

    def _predict_entity_sentiment(self, text: str, entity_text: str, start: int | None,
                                  end: int | None) -> dict[str, Any]:

        result = self.entity_sentiment_predictor.predict(
            text=text,
            entity=entity_text,
            start=start,
            end=end,
        )

        return self._normalize_prediction(result)

    def _extract_entities(self, text: str) -> list[Any]:

        result = self.entity_extractor(text)
        return self._normalize_entities(result)

    def analyze_article(
        self,
        db: Session,
        *,
        title: str,
        text: str,
        url: str | None = None,
        source: str | None = None,
        author: str | None = None,
        language: str | None = None,
        published_at: Any = None,
    ) -> dict[str, Any]:
        """
        Ingest and analyze one article.

        Article validation, hashing, duplicate detection, and persistence
        are delegated to ArticleIngestionService.

        The caller owns the SQLAlchemy session and final transaction.
        Analysis writes are isolated using a nested transaction.
        """
        from src.data.ingestion import ArticleIngestionService

        ingestion = ArticleIngestionService(db)

        ingestion_result = ingestion.ingest_one(
            {
                "title": title,
                "text": text,
                "url": url,
                "source": source,
                "author": author,
                "language": language,
                "published_at": published_at,
            }
        )

        content_hash = ingestion_result["content_hash"]

        if ingestion_result["status"] == "duplicate":
            return {
                "status": "duplicate",
                "article_id": ingestion_result["article_id"],
                "content_hash": content_hash,
                "message": "Article already exists.",
            }

        article = crud.get_article_by_hash(db, content_hash)

        if article is None:
            raise PipelineConfigurationError(
                "Ingested article could not be retrieved from the database."
            )

        try:
            with db.begin_nested():
                analysis_run = crud.create_analysis_run(
                    db,
                    article_id=article.id,
                    pipeline_version=self.pipeline_version,
                    model_versions=self.model_versions,
                )

                run_id = analysis_run.id

                # NB03: entity extraction and entity linking.
                entities = self._extract_entities(article.text)

                # NB04 and NB05: article sentiment and topic.
                sentiment, topic = self._predict_article(article.text)

                # Persist article-level predictions.
                crud.save_article_prediction(
                    db,
                    run_id,
                    sentiment_label=sentiment["label"],
                    sentiment_confidence=sentiment["confidence"],
                    topic_label=topic["label"],
                    topic_confidence=topic["confidence"],
                    sentiment_probabilities=sentiment["probabilities"],
                    topic_probabilities=topic["probabilities"],
                )

                saved_entities = []

                for entity in entities:
                    entity_text = self._get_value(
                        entity,
                        ("text", "mention", "entity_text", "surface"),
                    )

                    if not entity_text:
                        logger.warning(
                            "Skipping entity without mention text."
                        )
                        continue

                    entity_text = str(entity_text)

                    start_char = self._get_value(
                        entity,
                        ("start", "start_char"),
                    )
                    end_char = self._get_value(
                        entity,
                        ("end", "end_char"),
                    )
                    entity_type = self._get_value(
                        entity,
                        ("entity_type", "label", "type"),
                    )
                    confidence = self._get_value(
                        entity,
                        ("confidence", "score"),
                    )

                    company_id = self._resolve_company(db, entity)

                    mention = crud.save_entity_mention(
                        db,
                        run_id,
                        entity_text,
                        company_id=company_id,
                        entity_type=(
                            str(entity_type)
                            if entity_type is not None
                            else None
                        ),
                        start_char=(
                            int(start_char)
                            if start_char is not None
                            else None
                        ),
                        end_char=(
                            int(end_char)
                            if end_char is not None
                            else None
                        ),
                        confidence=(
                            float(confidence)
                            if confidence is not None
                            else None
                        ),
                    )

                    entity_prediction = self._predict_entity_sentiment(
                        text=article.text,
                        entity_text=entity_text,
                        start=(
                            int(start_char)
                            if start_char is not None
                            else None
                        ),
                        end=(
                            int(end_char)
                            if end_char is not None
                            else None
                        ),
                    )

                    if entity_prediction["label"] is not None:
                        crud.save_entity_sentiment(
                            db,
                            mention.id,
                            entity_prediction["label"],
                            confidence=entity_prediction["confidence"],
                            probabilities=entity_prediction["probabilities"],
                        )

                    saved_entities.append(
                        {
                            "mention_id": mention.id,
                            "entity_text": entity_text,
                            "company_id": company_id,
                            "sentiment": entity_prediction,
                        }
                    )

                crud.complete_analysis_run(db, run_id)

            return {
                "status": "completed",
                "article_id": article.id,
                "analysis_run_id": run_id,
                "content_hash": content_hash,
                "sentiment": sentiment,
                "topic": topic,
                "entities_processed": len(saved_entities),
                "entities": saved_entities,
            }

        except Exception as exc:
            logger.exception(
                "Article analysis failed. Article ID: %s",
                article.id,
            )

            failed_run = crud.create_analysis_run(
                db,
                article_id=article.id,
                pipeline_version=self.pipeline_version,
                model_versions=self.model_versions,
            )

            crud.fail_analysis_run(
                db,
                failed_run.id,
                error_message=str(exc)[:2000],
            )

            return {
                "status": "failed",
                "article_id": article.id,
                "analysis_run_id": failed_run.id,
                "content_hash": content_hash,
                "error": str(exc),
            }
