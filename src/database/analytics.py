from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
from sqlalchemy import func, select

from src.database.models import Article, AnalysisRun, ArticlePrediction


class DatabaseAnalyticsError(RuntimeError): """Raised when database analytics cannot be generated."""


def _latest_completed_predictions(db: Any):
    latest_runs = (
        select(
            AnalysisRun.article_id.label("article_id"),
            AnalysisRun.id.label("analysis_run_id"),
            func.row_number()
            .over(
                partition_by=AnalysisRun.article_id,
                order_by=(
                    AnalysisRun.completed_at.desc(),
                    AnalysisRun.started_at.desc(),
                    AnalysisRun.id.desc(),
                ),
            )
            .label("run_rank"),
        )
        .where(AnalysisRun.status == "completed")
        .subquery()
    )

    return (
        select(
            Article.id.label("article_id"),
            Article.published_at.label("published_at"),
            ArticlePrediction.sentiment_label.label("sentiment_label"),
            ArticlePrediction.topic_label.label("topic_label"),
        )
        .join(latest_runs, latest_runs.c.article_id == Article.id)
        .join(
            ArticlePrediction,
            ArticlePrediction.analysis_run_id == latest_runs.c.analysis_run_id,
        )
        .where(
            latest_runs.c.run_rank == 1,
            Article.published_at.is_not(None),
        )
    )


def _load_prediction_rows(db: Any, start_date: date | datetime | None = None, end_date: date | datetime | None = None) -> pd.DataFrame:
    statement = _latest_completed_predictions(db)

    if start_date is not None:
        statement = statement.where(Article.published_at >= start_date)

    if end_date is not None:
        statement = statement.where(Article.published_at < end_date)

    try:
        rows = db.execute(statement).mappings().all()
    except Exception as exc:
        raise DatabaseAnalyticsError("Failed to retrieve article prediction records.") from exc

    if not rows:
        return pd.DataFrame(
            columns=[
                "article_id",
                "published_at",
                "sentiment_label",
                "topic_label",
                "date",
            ]
        )

    frame = pd.DataFrame([dict(row) for row in rows])
    frame["published_at"] = pd.to_datetime(
        frame["published_at"], errors="coerce", utc=True
    )
    frame = frame.dropna(subset=["published_at"])
    frame["date"] = frame["published_at"].dt.date

    return frame


def get_daily_article_metrics(db: Any, start_date: date | datetime | None = None, end_date: date | datetime | None = None) -> pd.DataFrame:
    """
    Return daily article volume and article-level sentiment index.

    Sentiment index:
        ((positive articles - negative articles) / all articles) * 100

    Neutral articles remain in the denominator.
    """
    frame = _load_prediction_rows(db, start_date, end_date)

    columns = [
        "article_count",
        "positive_count",
        "negative_count",
        "neutral_count",
        "sentiment_index",
    ]

    if frame.empty:
        return pd.DataFrame(columns=columns).rename_axis("date")

    labels = frame["sentiment_label"].fillna("").astype(str).str.lower()

    frame["positive"] = labels.str.contains("positive", regex=False)
    frame["negative"] = labels.str.contains("negative", regex=False)
    frame["neutral"] = labels.str.contains("neutral", regex=False)

    daily = frame.groupby("date").agg(
        article_count=("article_id", "nunique"),
        positive_count=("positive", "sum"),
        negative_count=("negative", "sum"),
        neutral_count=("neutral", "sum"),
    )

    daily["sentiment_index"] = ((daily["positive_count"] - daily["negative_count"]) / daily["article_count"].replace(0, pd.NA)) * 100.0

    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "date"

    return daily[columns].sort_index()


def get_daily_topic_counts(db: Any, topic_label: str | None = None, start_date: date | datetime | None = None, end_date: date | datetime | None = None) -> pd.DataFrame:
    """Return daily article counts grouped by predicted topic."""
    if topic_label is not None and not topic_label.strip():
        raise ValueError("topic_label cannot be empty.")

    frame = _load_prediction_rows(db, start_date, end_date)

    if frame.empty:
        return pd.DataFrame()

    frame["topic_label"] = (frame["topic_label"].fillna("unknown").astype(str))

    if topic_label is not None:
        frame = frame[frame["topic_label"].str.casefold() == topic_label.strip().casefold()]

    if frame.empty:
        return pd.DataFrame()

    daily = (
        frame.groupby(["date", "topic_label"])["article_id"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )

    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "date"

    return daily.astype("int64")


__all__ = ["DatabaseAnalyticsError", "get_daily_article_metrics", "get_daily_topic_counts"]
