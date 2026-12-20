"""SQLAlchemy database models for NewsPulse-AI."""

from datetime import datetime, timezone
from sqlalchemy import (Boolean, CheckConstraint, DateTime, Float, 
                        ForeignKey, Index, Integer, JSON, String, Text)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.database.base import Base


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)

# 1. Articles
class Article(Base):
    """Store original news articles."""

    __tablename__ = "articles"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)

    title: Mapped[str] = mapped_column(Text, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)

    source: Mapped[str | None] = mapped_column(String(255))
    author: Mapped[str | None] = mapped_column(String(255))
    language: Mapped[str | None] = mapped_column(String(20))

    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(back_populates="article", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_articles_published_at", "published_at"),
        Index("ix_articles_source", "source"))


# 2. Companies 
class Company(Base):
    """Store canonical company information."""
    __tablename__ = "companies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    canonical_name: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    sector: Mapped[str | None] = mapped_column(String(150))
    description: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    aliases: Mapped[list["CompanyAlias"]] = relationship(back_populates="company", cascade="all, delete-orphan")
    entity_mentions: Mapped[list["EntityMention"]] = relationship(back_populates="company")


# 3. Company Aliases
class CompanyAlias(Base):
    """Store company aliases used during entity linking."""
    __tablename__ = "company_aliases"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id", ondelete="CASCADE"), nullable=False)
    alias: Mapped[str] = mapped_column(String(255), nullable=False)

    normalized_alias: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    company: Mapped["Company"] = relationship(back_populates="aliases")
    __table_args__ = (Index("ix_company_aliases_company_id", "company_id"),)


# 4. Analysis Runs
class AnalysisRun(Base):
    """Track individual article analysis executions."""
    __tablename__ = "analysis_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    article_id: Mapped[int] = mapped_column(ForeignKey("articles.id", ondelete="CASCADE"), nullable=False)
    pipeline_version: Mapped[str] = mapped_column(String(100), nullable=False)
    model_versions: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    article: Mapped["Article"] = relationship(back_populates="analysis_runs")

    prediction: Mapped["ArticlePrediction | None"] = relationship(back_populates="analysis_run", cascade="all, delete-orphan", uselist=False)
    entity_mentions: Mapped[list["EntityMention"]] = relationship(back_populates="analysis_run", cascade="all, delete-orphan")

    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="analysis_status",
        ),
        Index("ix_analysis_runs_article_id", "article_id"),
        Index("ix_analysis_runs_status", "status"),
    )


# 5. Article Predictions
class ArticlePrediction(Base):
    """Store article-level sentiment and topic predictions."""
    __tablename__ = "article_predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_run_id: Mapped[int] = mapped_column(ForeignKey("analysis_runs.id", ondelete="CASCADE"), unique=True, nullable=False)

    sentiment_label: Mapped[str | None] = mapped_column(String(50))
    sentiment_confidence: Mapped[float | None] = mapped_column(Float)

    topic_label: Mapped[str | None] = mapped_column(String(150))
    topic_confidence: Mapped[float | None] = mapped_column(Float)

    sentiment_probabilities: Mapped[dict | None] = mapped_column(JSON)
    topic_probabilities: Mapped[dict | None] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    analysis_run: Mapped["AnalysisRun"] = relationship(back_populates="prediction")

    __table_args__ = (
        CheckConstraint(
            "sentiment_confidence IS NULL OR "
            "(sentiment_confidence >= 0 AND sentiment_confidence <= 1)",
            name="sentiment_confidence_range",
        ),
        CheckConstraint(
            "topic_confidence IS NULL OR "
            "(topic_confidence >= 0 AND topic_confidence <= 1)",
            name="topic_confidence_range",
        ),
    )


# 6. Entity Mentions
class EntityMention(Base):
    """Store named entities extracted from news articles."""
    __tablename__ = "entity_mentions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_run_id: Mapped[int] = mapped_column(ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False)

    company_id: Mapped[int | None] = mapped_column(ForeignKey("companies.id", ondelete="SET NULL"), nullable=True)
    entity_text: Mapped[str] = mapped_column(String(500), nullable=False)

    entity_type: Mapped[str | None] = mapped_column(String(50))
    start_char: Mapped[int | None] = mapped_column(Integer)
    end_char: Mapped[int | None] = mapped_column(Integer)
    confidence: Mapped[float | None] = mapped_column(Float)

    is_linked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    analysis_run: Mapped["AnalysisRun"] = relationship(back_populates="entity_mentions")
    company: Mapped["Company | None"] = relationship(back_populates="entity_mentions")

    target_sentiment: Mapped["EntitySentiment | None"] = relationship(back_populates="entity_mention", cascade="all, delete-orphan", uselist=False)
    __table_args__ = (
        CheckConstraint(
            "confidence IS NULL OR "
            "(confidence >= 0 AND confidence <= 1)",
            name="entity_confidence_range",
        ),
        CheckConstraint(
            "start_char IS NULL OR start_char >= 0",
            name="entity_start_nonnegative",
        ),
        CheckConstraint(
            "end_char IS NULL OR end_char >= 0",
            name="entity_end_nonnegative",
        ),
        CheckConstraint(
            "start_char IS NULL OR end_char IS NULL "
            "OR end_char >= start_char",
            name="entity_offsets_order",
        ),
        Index("ix_entity_mentions_analysis_run_id", "analysis_run_id"),
        Index("ix_entity_mentions_company_id", "company_id"),
    )


# 7. Entity Sentiments
class EntitySentiment(Base):
    """Store target-level sentiment for individual entity mentions."""
    __tablename__ = "entity_sentiments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    entity_mention_id: Mapped[int] = mapped_column(ForeignKey("entity_mentions.id", ondelete="CASCADE"), unique=True, nullable=False)
    sentiment_label: Mapped[str] = mapped_column(String(50), nullable=False)

    confidence: Mapped[float | None] = mapped_column(Float)
    probabilities: Mapped[dict | None] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    entity_mention: Mapped["EntityMention"] = relationship(back_populates="target_sentiment")

    __table_args__ = (
        CheckConstraint(
            "confidence IS NULL OR "
            "(confidence >= 0 AND confidence <= 1)",
            name="entity_sentiment_confidence_range",
        ),
    )

# 8. Forecast Runs
class ForecastRun(Base):
    """Track forecasting model executions."""
    __tablename__ = "forecast_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(100))
    target_name: Mapped[str] = mapped_column(String(100), nullable=False)

    frequency: Mapped[str] = mapped_column(String(20), default="daily", nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    forecast_records: Mapped[list["Forecast"]] = relationship(back_populates="forecast_run", cascade="all, delete-orphan")
    __table_args__ = (
        CheckConstraint(
            "horizon_days > 0",
            name="forecast_horizon_positive",
        ),
        Index("ix_forecast_runs_generated_at", "generated_at"),
    )

# 9. Forecasts
class Forecast(Base):
    """Store individual forecast values and prediction intervals."""
    __tablename__ = "forecasts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    forecast_run_id: Mapped[int] = mapped_column(ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False)

    company_id: Mapped[int | None] = mapped_column(ForeignKey("companies.id", ondelete="SET NULL"), nullable=True)
    forecast_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    predicted_value: Mapped[float] = mapped_column(Float, nullable=False)
    lower_bound: Mapped[float | None] = mapped_column(Float)
    upper_bound: Mapped[float | None] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    forecast_run: Mapped["ForecastRun"] = relationship(back_populates="forecast_records")

    __table_args__ = (
        CheckConstraint(
            "lower_bound IS NULL OR upper_bound IS NULL "
            "OR lower_bound <= upper_bound",
            name="forecast_interval_order",
        ),
        Index("ix_forecasts_forecast_date", "forecast_date"),
        Index("ix_forecasts_company_id", "company_id"),
    )
