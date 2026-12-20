from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database.models import (Article, Company, CompanyAlias, AnalysisRun, ArticlePrediction, 
                                 EntityMention, EntitySentiment, ForecastRun, Forecast)
from datetime import datetime, timezone

# Article Crud
def create_article(db: Session, *, content_hash: str, title: str, text: str, url: str | None = None,
                   source: str | None = None, author: str | None = None, language: str | None = None, published_at=None):
    article = Article(
        content_hash=content_hash,
        title=title,
        text=text,
        url=url,
        source=source,
        author=author,
        language=language,
        published_at=published_at,
    )

    db.add(article)
    db.flush()
    return article

def get_article(db: Session, article_id: int):
    return db.get(Article, article_id)

def get_article_by_hash(db: Session, content_hash: str):
    return db.scalar(select(Article).where(Article.content_hash == content_hash))

def list_articles(db: Session, limit: int = 100):
    return list(db.scalars(select(Article).order_by(Article.created_at.desc()).limit(limit)))


# Company Crud
def create_company(db: Session, canonical_name: str, sector: str | None = None):
    company = Company(canonical_name=canonical_name, sector=sector)

    db.add(company)
    db.flush()
    return company

def get_company(db: Session, company_id: int):
    return db.get(Company, company_id)

def get_company_by_name(db: Session, canonical_name: str):
    return db.scalar(select(Company).where(Company.canonical_name == canonical_name))

def add_company_alias(db: Session, company_id: int, alias: str, normalized_alias: str):
    record = CompanyAlias(company_id=company_id, alias=alias, normalized_alias=normalized_alias)

    db.add(record)
    db.flush()
    return record

def get_company_by_alias(db: Session, normalized_alias: str):
    return db.scalar(select(Company).join(CompanyAlias).where(CompanyAlias.normalized_alias == normalized_alias))


# Analysis Run Crud
def create_analysis_run(db: Session, article_id: int, pipeline_version: str, model_versions: dict | None = None):
    run = AnalysisRun(
        article_id=article_id, pipeline_version=pipeline_version,
        model_versions=model_versions or {}, status="running")

    db.add(run)
    db.flush()
    return run

def complete_analysis_run(db: Session, run_id: int):
    run = db.get(AnalysisRun, run_id)
    if run is None:
        raise ValueError("Analysis run not found")

    run.status = "completed"
    run.completed_at = datetime.now(timezone.utc)

    db.flush()
    return run

def fail_analysis_run(db: Session, run_id: int, error_message: str):
    run = db.get(AnalysisRun, run_id)

    if run is None:
        raise ValueError("Analysis run not found")

    run.status = "failed"
    run.error_message = error_message
    run.completed_at = datetime.now(timezone.utc)

    db.flush()
    return run

# Articles Prediction Crud
def save_article_prediction(
    db: Session,
    analysis_run_id: int,
    *,
    sentiment_label: str | None = None,
    sentiment_confidence: float | None = None,
    topic_label: str | None = None,
    topic_confidence: float | None = None,
    sentiment_probabilities: dict | None = None,
    topic_probabilities: dict | None = None,
):
    prediction = ArticlePrediction(
        analysis_run_id=analysis_run_id,
        sentiment_label=sentiment_label,
        sentiment_confidence=sentiment_confidence,
        topic_label=topic_label,
        topic_confidence=topic_confidence,
        sentiment_probabilities=sentiment_probabilities,
        topic_probabilities=topic_probabilities,
    )

    db.add(prediction)
    db.flush()
    return prediction


# Entity Mention Crud
def save_entity_mention(
    db: Session,
    analysis_run_id: int,
    entity_text: str,
    *,
    company_id: int | None = None,
    entity_type: str | None = None,
    start_char: int | None = None,
    end_char: int | None = None,
    confidence: float | None = None,
):
    mention = EntityMention(
        analysis_run_id=analysis_run_id,
        company_id=company_id,
        entity_text=entity_text,
        entity_type=entity_type,
        start_char=start_char,
        end_char=end_char,
        confidence=confidence,
        is_linked=company_id is not None,
    )

    db.add(mention)
    db.flush()
    return mention

def save_entity_sentiment(
    db: Session,
    entity_mention_id: int,
    sentiment_label: str,
    *,
    confidence: float | None = None,
    probabilities: dict | None = None,
):
    record = EntitySentiment(
        entity_mention_id=entity_mention_id,
        sentiment_label=sentiment_label,
        confidence=confidence,
        probabilities=probabilities,
    )

    db.add(record)
    db.flush()
    return record

# Forecast Crud
def create_forecast_run(
    db: Session,
    *,
    model_name: str,
    target_name: str,
    horizon_days: int,
    model_version: str | None = None,
    frequency: str = "daily",
):
    run = ForecastRun(
        model_name=model_name,
        model_version=model_version,
        target_name=target_name,
        horizon_days=horizon_days,
        frequency=frequency,
    )

    db.add(run)
    db.flush()
    return run


def save_forecast(
    db: Session,
    forecast_run_id: int,
    forecast_date,
    predicted_value: float,
    *,
    company_id: int | None = None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
):
    record = Forecast(
        forecast_run_id=forecast_run_id,
        company_id=company_id,
        forecast_date=forecast_date,
        predicted_value=predicted_value,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )

    db.add(record)
    db.flush()
    return record