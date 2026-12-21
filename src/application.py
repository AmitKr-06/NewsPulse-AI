from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from src.entity_sentiment.predictor import TargetSentimentPredictor
from src.forecasting_pipeline import ForecastingPipeline
from src.ner.artifacts import load_entity_extractor
from src.pipeline import NewsPulsePipeline
from src.sentiment.predictor import SentimentPredictor
from src.topic_classification.predictor import TopicPredictor


logger = logging.getLogger(__name__)


@dataclass
class NewsPulseApplication:
    """Container for initialized NewsPulse-AI production components."""

    analysis_pipeline: NewsPulsePipeline
    forecasting_pipeline: ForecastingPipeline

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "analysis_pipeline_loaded": (
                self.analysis_pipeline is not None
            ),
            "forecasting_pipeline_loaded": (
                self.forecasting_pipeline is not None
            ),
            "pipeline_version": (
                self.analysis_pipeline.pipeline_version
            ),
        }


def create_analysis_pipeline(*, device: str | None = None, model_versions: dict[str, str] | None = None) -> NewsPulsePipeline:
    """
    Load trained artifacts and construct the article analysis pipeline.

    Model artifacts are loaded once when this factory is called.
    Reuse the returned pipeline for subsequent articles.
    """

    logger.info("Initializing NewsPulse-AI analysis components.")

    entity_extractor = load_entity_extractor(device=device)
    sentiment_predictor = SentimentPredictor(device=device)
    topic_predictor = TopicPredictor(device=device)

    entity_sentiment_predictor = TargetSentimentPredictor(device=device)

    pipeline = NewsPulsePipeline(
        entity_extractor=entity_extractor,
        sentiment_predictor=sentiment_predictor,
        topic_predictor=topic_predictor,
        entity_sentiment_predictor=entity_sentiment_predictor,
        model_versions=model_versions,
    )

    logger.info("Analysis pipeline initialized successfully.")

    return pipeline


def create_forecasting_pipeline(*, tracker: Any = None, model_versions: dict[str, str] | None = None) -> ForecastingPipeline:
    """Construct the NB06 forecasting pipeline."""

    logger.info("Initializing NewsPulse-AI forecasting pipeline.")

    pipeline = ForecastingPipeline(tracker=tracker, model_versions=model_versions)

    logger.info("Forecasting pipeline initialized successfully.")

    return pipeline


def create_application(*, device: str | None = None, tracker: Any = None, model_versions: dict[str, str] | None = None) -> NewsPulseApplication:
    """
    Initialize the complete NewsPulse-AI application.

    Call once during application startup, not once per request.
    """

    analysis_pipeline = create_analysis_pipeline(device=device, model_versions=model_versions)
    forecasting_pipeline = create_forecasting_pipeline(tracker=tracker, model_versions=model_versions)

    application = NewsPulseApplication(analysis_pipeline=analysis_pipeline, forecasting_pipeline=forecasting_pipeline)

    logger.info("NewsPulse-AI application initialized.")

    return application
