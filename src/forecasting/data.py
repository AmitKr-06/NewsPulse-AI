"""Database-backed historical time-series aggregation for NewsPulse-AI."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.database.models import (AnalysisRun, Article, ArticlePrediction, Company, EntityMention, EntitySentiment)


class ForecastingDataError(ValueError): """Raised when historical forecasting data cannot be prepared."""


class ForecastingDataService:
    """
    Build daily forecasting series from successfully analyzed articles.

    Article-level aggregation uses the latest completed analysis run for
    each article. This prevents repeated analysis runs from duplicating
    historical article counts.

    Sentiment convention:
        positive = +1
        neutral  =  0
        negative = -1

    Market sentiment index:
        (positive_count - negative_count) / total_articles * 100

    The caller owns the SQLAlchemy session and its transaction.
    """

    SENTIMENT_SCORES = {
        "positive": 1.0,
        "neutral": 0.0,
        "negative": -1.0,
    }

    def __init__(self, db: Session) -> None:
        if db is None:
            raise ForecastingDataError("A valid database session is required.")

        self.db = db

    @staticmethod
    def _normalize_label(value: Any) -> str:
        if value is None:
            return ""

        return str(value).strip().lower()

    @staticmethod
    def _normalize_date(value: Any) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)

        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert(None)

        return timestamp.normalize()

    @staticmethod
    def _validate_range(start_date: date | datetime | str | None, end_date: date | datetime | str | None) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        start = (pd.Timestamp(start_date).normalize() if start_date is not None else None)

        end = (
            pd.Timestamp(end_date).normalize()
            if end_date is not None
            else None
        )

        if start is not None and end is not None and start > end:
            raise ForecastingDataError("start_date cannot be later than end_date.")

        return start, end

    @staticmethod
    def _build_series(values: dict[pd.Timestamp, float], *, start_date: date | datetime | str | None = None, end_date: date | datetime | str | None = None,
                      fill_value: float | None = 0.0, name: str | None = None) -> pd.Series:
        """Create a continuous daily series from date/value pairs."""

        if not values and start_date is None and end_date is None:
            raise ForecastingDataError("No historical observations are available.")

        start, end = ForecastingDataService._validate_range(start_date, end_date)

        observed_dates = list(values.keys())

        if start is None:
            start = min(observed_dates)

        if end is None:
            end = max(observed_dates)

        if start > end:
            raise ForecastingDataError("The requested date range contains no valid interval.")

        index = pd.date_range(start=start, end=end, freq="D")

        series = pd.Series(values, dtype="float64", name=name)

        series.index = pd.DatetimeIndex(series.index)
        series = series.reindex(index)

        if fill_value is not None:
            series = series.fillna(fill_value)

        series.index.name = "date"

        if series.empty:
            raise ForecastingDataError("The requested date range produced an empty series.")

        return series.astype("float64")

    def _latest_completed_runs(self):
        """
        Return a subquery containing the latest completed run ID per article.
        """

        return (
            select(
                func.max(AnalysisRun.id).label("run_id")
            )
            .where(AnalysisRun.status == "completed")
            .group_by(AnalysisRun.article_id)
            .subquery()
        )

    def _article_prediction_rows(self):
        """Return one prediction record per successfully analyzed article."""

        latest_runs = self._latest_completed_runs()

        statement = (
            select(
                Article.id,
                Article.published_at,
                ArticlePrediction.sentiment_label,
                ArticlePrediction.topic_label,
            )
            .join(
                AnalysisRun,
                AnalysisRun.article_id == Article.id,
            )
            .join(
                latest_runs,
                AnalysisRun.id == latest_runs.c.run_id,
            )
            .join(
                ArticlePrediction,
                ArticlePrediction.analysis_run_id == AnalysisRun.id,
            )
            .where(Article.published_at.is_not(None))
        )

        return self.db.execute(statement).all()

    def get_daily_article_volume(self, *, start_date: date | datetime | str | None = None,
                                end_date: date | datetime | str | None = None) -> pd.Series:
        """Return the number of analyzed articles published per day."""

        counts: dict[pd.Timestamp, float] = defaultdict(float)

        for row in self._article_prediction_rows():
            day = self._normalize_date(row.published_at)
            counts[day] += 1.0

        return self._build_series(
            counts,
            start_date=start_date,
            end_date=end_date,
            name="article_volume",
        )

    def get_daily_market_sentiment_index(self, *, start_date: date | datetime | str | None = None,
                                         end_date: date | datetime | str | None = None) -> pd.Series:
        """
        Return the daily market sentiment index.

        Neutral articles remain in the denominator.
        Days without analyzed articles receive 0.0 as a neutral/no-observation
        value so that the result is a continuous daily forecasting series.
        """

        daily_counts: dict[pd.Timestamp, dict[str, int]] = defaultdict(
            lambda: {
                "positive": 0,
                "negative": 0,
                "neutral": 0,
            }
        )

        for row in self._article_prediction_rows():
            label = self._normalize_label(row.sentiment_label)

            if label not in self.SENTIMENT_SCORES:
                continue

            day = self._normalize_date(row.published_at)
            daily_counts[day][label] += 1

        index_values: dict[pd.Timestamp, float] = {}

        for day, counts in daily_counts.items():
            total = sum(counts.values())

            if total == 0:
                index_values[day] = 0.0
                continue

            index_values[day] = ((counts["positive"] - counts["negative"]) / total) * 100.0

        return self._build_series(
            index_values,
            start_date=start_date,
            end_date=end_date,
            name="market_sentiment_index",
        )

    def get_daily_topic_volume(self, topic_label: str | None = None, *, start_date: date | datetime | str | None = None,
                               end_date: date | datetime | str | None = None) -> pd.Series | dict[str, pd.Series]:
        """
        Return daily volume for one topic or all available topics.

        If topic_label is omitted, returns:
            {topic_name: daily_series}
        """

        daily_counts: dict[str, dict[pd.Timestamp, float]] = defaultdict(lambda: defaultdict(float))

        for row in self._article_prediction_rows():
            if not row.topic_label:
                continue

            label = str(row.topic_label).strip()

            if not label:
                continue

            if topic_label is not None and label.casefold() != topic_label.strip().casefold():
                continue

            day = self._normalize_date(row.published_at)
            daily_counts[label][day] += 1.0

        if topic_label is not None:
            if not daily_counts:
                raise ForecastingDataError(f"No historical observations found for topic '{topic_label}'.")

            selected_label = next(iter(daily_counts))

            return self._build_series(
                daily_counts[selected_label],
                start_date=start_date,
                end_date=end_date,
                name=f"topic_volume_{selected_label}",
            )

        if not daily_counts:
            raise ForecastingDataError("No topic predictions are available.")

        return {
            label: self._build_series(
                values,
                start_date=start_date,
                end_date=end_date,
                name=f"topic_volume_{label}",
            )
            for label, values in sorted(daily_counts.items())
        }

    def get_daily_company_volume(self, company_id: int, *, start_date: date | datetime | str | None = None,
                                 end_date: date | datetime | str | None = None) -> pd.Series:
        """
        Return daily distinct article counts for a linked company.

        Multiple mentions of the same company in one article count once.
        """

        latest_runs = self._latest_completed_runs()

        statement = (
            select(Article.id, Article.published_at)
            .join(AnalysisRun, AnalysisRun.article_id == Article.id)
            .join(latest_runs, AnalysisRun.id == latest_runs.c.run_id)
            .join(EntityMention, EntityMention.analysis_run_id == AnalysisRun.id)
            .where(EntityMention.company_id == company_id, Article.published_at.is_not(None))
            .distinct()
        )

        rows = self.db.execute(statement).all()

        daily_articles: dict[pd.Timestamp, set[int]] = defaultdict(set)

        for row in rows:
            day = self._normalize_date(row.published_at)
            daily_articles[day].add(row.id)

        counts = {
            day: float(len(article_ids))
            for day, article_ids in daily_articles.items()
        }

        return self._build_series(
            counts,
            start_date=start_date,
            end_date=end_date,
            name=f"company_{company_id}_volume",
        )

    def get_daily_company_sentiment(self, company_id: int, *, start_date: date | datetime | str | None = None,
                                    end_date: date | datetime | str | None = None) -> pd.Series:
        """
        Return daily average sentiment for a linked company.

        Each article contributes at most one observation per company per day.
        If an article has multiple mentions of the same company, their
        sentiment scores are averaged before daily aggregation.
        """

        latest_runs = self._latest_completed_runs()

        statement = (
            select(
                Article.id.label("article_id"),
                Article.published_at,
                EntityMention.company_id,
                EntitySentiment.sentiment_label,
            )
            .join(AnalysisRun, AnalysisRun.article_id == Article.id)
            .join(latest_runs, AnalysisRun.id == latest_runs.c.run_id)
            .join(EntityMention, EntityMention.analysis_run_id == AnalysisRun.id)
            .join(EntitySentiment, EntitySentiment.entity_mention_id == EntityMention.id)
            .where(EntityMention.company_id == company_id, Article.published_at.is_not(None))
        )

        rows = self.db.execute(statement).all()

        article_company_scores: dict[
            tuple[pd.Timestamp, int],
            list[float],
        ] = defaultdict(list)

        for row in rows:
            label = self._normalize_label(row.sentiment_label)

            if label not in self.SENTIMENT_SCORES:
                continue

            day = self._normalize_date(row.published_at)
            key = (day, row.article_id)

            article_company_scores[key].append(self.SENTIMENT_SCORES[label])

        daily_scores: dict[pd.Timestamp, list[float]] = defaultdict(list)

        for (day, _article_id), scores in article_company_scores.items():
            if scores:
                daily_scores[day].append(sum(scores) / len(scores))

        daily_means = {
            day: sum(scores) / len(scores)
            for day, scores in daily_scores.items()
            if scores
        }

        return self._build_series(
            daily_means,
            start_date=start_date,
            end_date=end_date,
            name=f"company_{company_id}_sentiment",
        )

    def get_company_history(self, company_id: int, *, start_date: date | datetime | str | None = None,
                            end_date: date | datetime | str | None = None) -> dict[str, pd.Series]:
        """Return both volume and sentiment series for one company."""

        company = self.db.get(Company, company_id)

        if company is None:
            raise ForecastingDataError(f"Company with ID {company_id} does not exist.")

        return {
            "company_volume": self.get_daily_company_volume(
                company_id,
                start_date=start_date,
                end_date=end_date,
            ),
            "company_sentiment": self.get_daily_company_sentiment(
                company_id,
                start_date=start_date,
                end_date=end_date,
            ),
        }

    def get_company_id(self, canonical_name: str) -> int:
        """Resolve a company's canonical name to its database ID."""

        normalized_name = canonical_name.strip()

        if not normalized_name:
            raise ForecastingDataError("Company name cannot be empty.")

        statement = select(Company.id).where(
            func.lower(Company.canonical_name)
            == normalized_name.lower()
        )

        company_id = self.db.execute(statement).scalar_one_or_none()

        if company_id is None:
            raise ForecastingDataError(f"Company '{canonical_name}' was not found.")

        return int(company_id)

    def get_history(self, target_name: str, *, company_id: int | None = None,
                    topic_label: str | None = None, start_date: date | datetime | str | None = None, end_date: date | datetime | str | None = None) -> pd.Series:
        """
        Resolve a supported forecasting target to its historical series.

        Supported targets:
            article_volume
            market_sentiment_index
            topic_volume
            company_volume
            company_sentiment
        """

        target = target_name.strip().lower()

        if target == "article_volume":
            return self.get_daily_article_volume(start_date=start_date, end_date=end_date)

        if target == "market_sentiment_index":
            return self.get_daily_market_sentiment_index(start_date=start_date, end_date=end_date)

        if target == "topic_volume":
            if not topic_label:
                raise ForecastingDataError("topic_label is required for topic_volume.")

            return self.get_daily_topic_volume(
                topic_label,
                start_date=start_date,
                end_date=end_date,
            )

        if target in {"company_volume", "company_sentiment"}:
            if company_id is None:
                raise ForecastingDataError(f"company_id is required for {target}.")

            if target == "company_volume":
                return self.get_daily_company_volume(
                    company_id,
                    start_date=start_date,
                    end_date=end_date,
                )

            return self.get_daily_company_sentiment(
                company_id,
                start_date=start_date,
                end_date=end_date,
            )

        raise ForecastingDataError(f"Unsupported forecasting target '{target_name}'.")
