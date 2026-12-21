"""Request and response schemas for the NewsPulse-AI API."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ArticleAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=10000)
    text: str = Field(min_length=1)
    url: Optional[str] = Field(default=None, max_length=2048)
    source: Optional[str] = Field(default=None, max_length=255)
    author: Optional[str] = Field(default=None, max_length=255)
    language: Optional[str] = Field(default=None, max_length=20)
    published_at: Optional[datetime] = None


class ForecastObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: datetime
    value: float


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_name: str = Field(min_length=1, max_length=100)
    model_name: str = "EXP-03b Holt-Winters"
    horizon: int = Field(default=7, ge=1, le=365)
    company_id: Optional[int] = Field(default=None, ge=1)
    topic_label: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    frequency: str = Field(default="daily", min_length=1, max_length=20)
    interval_coverage: float = Field(default=0.80, gt=0, lt=1)

    # If omitted, the forecasting pipeline loads history from PostgreSQL.
    history: Optional[list[ForecastObservation]] = None
    validation_actual: Optional[list[ForecastObservation]] = None
