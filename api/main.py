"""NewsPulse-AI HTTP API."""

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.application import create_application
from src.database import crud
from src.database.check_db import create_database_tables, verify_database_tables
from src.database.session import engine, get_db

from api.schemas import ArticleAnalysisRequest, ForecastRequest


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database schema and model pipelines once."""
    create_database_tables()

    if not verify_database_tables():
        raise RuntimeError("Database schema verification failed.")

    app.state.newspulse = create_application()

    try:
        yield
    finally:
        app.state.newspulse = None


app = FastAPI(
    title="NewsPulse-AI API",
    description=(
        "News article ingestion, NLP analysis, entity sentiment, "
        "and time-series forecasting."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_application(request: Request):
    application = getattr(request.app.state, "newspulse", None)

    if application is None:
        raise HTTPException(
            status_code=503,
            detail="NewsPulse-AI pipelines are not initialized.",
        )

    return application


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    return {
        "application": "NewsPulse-AI",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/api/v1/health", tags=["Health"])
def health(
    request: Request,
) -> dict[str, Any]:
    """Report application and PostgreSQL availability."""
    application = getattr(request.app.state, "newspulse", None)

    database_status = "ok"

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        database_status = "unavailable"

    pipelines_loaded = application is not None

    result = {
        "status": (
            "ok"
            if pipelines_loaded and database_status == "ok"
            else "degraded"
        ),
        "pipelines_loaded": pipelines_loaded,
        "database": database_status,
    }

    if application is not None:
        result.update(application.health())

    return result


@app.post("/api/v1/articles/analyze", tags=["Articles"])
def analyze_article(
    payload: ArticleAnalysisRequest,
    application=Depends(get_application),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Ingest, analyze, and persist one news article."""
    try:
        result = application.analysis_pipeline.analyze_article(
            db,
            title=payload.title,
            text=payload.text,
            url=payload.url,
            source=payload.source,
            author=payload.author,
            language=payload.language,
            published_at=payload.published_at,
        )

        # The API owns the final transaction.
        db.commit()

        if result.get("status") == "failed":
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Article analysis failed.",
                    "result": result,
                },
            )

        return result

    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Article analysis request could not be completed.",
        ) from exc


@app.get("/api/v1/articles", tags=["Articles"])
def list_articles(
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return recently ingested articles."""
    try:
        articles = crud.list_articles(db, limit=limit)

        return {
            "count": len(articles),
            "articles": [
                {
                    "id": article.id,
                    "title": article.title,
                    "url": article.url,
                    "source": article.source,
                    "author": article.author,
                    "language": article.language,
                    "published_at": (
                        article.published_at.isoformat()
                        if article.published_at
                        else None
                    ),
                    "created_at": (
                        article.created_at.isoformat()
                        if article.created_at
                        else None
                    ),
                }
                for article in articles
            ],
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve articles.",
        ) from exc


@app.post("/api/v1/forecasts", tags=["Forecasting"])
def create_forecast(
    payload: ForecastRequest,
    application=Depends(get_application),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Generate and persist a forecast."""
    try:
        history = None

        if payload.history is not None:
            history = pd.Series(
                [item.value for item in payload.history],
                index=pd.DatetimeIndex(
                    [item.date for item in payload.history]
                ),
                dtype=float,
            )

        validation_actual = None

        if payload.validation_actual is not None:
            validation_actual = pd.Series(
                [item.value for item in payload.validation_actual],
                index=pd.DatetimeIndex(
                    [item.date for item in payload.validation_actual]
                ),
                dtype=float,
            )

        result = application.forecasting_pipeline.run(
            db,
            target_name=payload.target_name,
            history=history,
            horizon=payload.horizon,
            model_name=payload.model_name,
            validation_actual=validation_actual,
            company_id=payload.company_id,
            topic_label=payload.topic_label,
            start_date=payload.start_date,
            end_date=payload.end_date,
            frequency=payload.frequency,
            interval_coverage=payload.interval_coverage,
        )

        db.commit()
        return result

    except (TypeError, ValueError) as exc:
        db.rollback()
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Forecast generation failed.",
        ) from exc


@app.get("/api/v1/forecasting/models", tags=["Forecasting"])
def list_forecasting_models(
    application=Depends(get_application),
) -> dict[str, Any]:
    """List available forecasting models."""
    return {
        "models": list(application.forecasting_pipeline.models.keys())
    }
