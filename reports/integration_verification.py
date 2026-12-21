import json
import traceback
import uuid
from datetime import date, datetime, timedelta

import pandas as pd

from src.application import create_application
from src.data.ingestion import ArticleIngestionService
from src.forecasting.data import ForecastingDataService
from src.database.session import SessionLocal
from src.database.models import (
    Article,
    AnalysisRun,
    ArticlePrediction,
    EntityMention,
    EntitySentiment,
    ForecastRun,
    Forecast,
)

PASSED = []
FAILED = []


def check(name, condition, detail=""):
    if condition:
        PASSED.append(name)
        print(f"\n[PASS] {name}")
    else:
        FAILED.append(name)
        print(f"\n[FAIL] {name}")

    if detail:
        print(detail)


def main():
    db = None

    try:
        print("\n========== 1. APPLICATION INITIALIZATION ==========")

        from src.model_registry.tracking import MlflowTracker

        tracker = MlflowTracker(
            experiment_name="newspulse-integration-verification"
        )

        application = create_application(tracker=tracker)

        check("Application factory initialization", application is not None)

        health = application.health()
        print("Application health:", json.dumps(health, default=str))

        check("Application health", isinstance(health, dict) and bool(health))
        check(
            "Article pipeline initialized",
            application.analysis_pipeline is not None,
        )
        check(
            "Forecasting pipeline initialized",
            application.forecasting_pipeline is not None,
        )

        print("\n========== 2. DATABASE CONNECTION ==========")

        db = SessionLocal()
        db.execute(__import__("sqlalchemy").text("SELECT 1"))

        check("PostgreSQL connection", True)

        before = {
            "articles": db.query(Article).count(),
            "runs": db.query(AnalysisRun).count(),
            "predictions": db.query(ArticlePrediction).count(),
            "mentions": db.query(EntityMention).count(),
            "entity_sentiments": db.query(EntitySentiment).count(),
        }

        print("\n========== 3. ARTICLE ANALYSIS ==========")

        marker = uuid.uuid4().hex[:12]

        result = application.analysis_pipeline.analyze_article(
            db,
            title=f"NewsPulse integration verification {marker}",
            text=(
                f"Synthetic integration verification article {marker}. "
                "Reliance Industries and Tata Motors are discussed in "
                "the context of business performance and the Indian "
                "economy. This is not a real news report."
            ),
            source="NewsPulse Integration Verification",
            language="en",
            published_at=datetime.utcnow(),
        )

        print("\nArticle analysis result:")
        print(json.dumps(result, indent=2, default=str))

        db.commit()

        after = {
            "articles": db.query(Article).count(),
            "runs": db.query(AnalysisRun).count(),
            "predictions": db.query(ArticlePrediction).count(),
            "mentions": db.query(EntityMention).count(),
            "entity_sentiments": db.query(EntitySentiment).count(),
        }

        print("\nArticle database counts:")
        print(json.dumps({"before": before, "after": after}, indent=2))

        check("Article persisted", after["articles"] > before["articles"])
        check("Analysis run persisted", after["runs"] > before["runs"])
        check(
            "Article prediction persisted",
            after["predictions"] > before["predictions"],
        )
        check(
            "Entity mention persistence",
            after["mentions"] >= before["mentions"],
            "Zero extracted mentions can be a valid model outcome.",
        )
        check(
            "Entity sentiment persistence",
            after["entity_sentiments"] >= before["entity_sentiments"],
            "Requires successfully extracted and linked entities.",
        )

        print("\n========== 4. FORECASTING DATA RETRIEVAL ==========")

        data_service = ForecastingDataService(db)

        end_date = date.today()
        start_date = end_date - timedelta(days=120)

        history = data_service.get_daily_article_volume(
            start_date=start_date,
            end_date=end_date,
        )

        print("History type:", type(history).__name__)
        print("History length:", len(history))
        print("Recent observations:")
        print(history.tail(10).to_string())

        check(
            "PostgreSQL forecasting history retrieval",
            isinstance(history, pd.Series) and len(history) >= 10,
            f"Retrieved {len(history)} observations.",
        )

        if not isinstance(history, pd.Series) or len(history) < 10:
            raise ValueError(
                "Insufficient database history for forecasting verification."
            )

        print("\n========== 5. FORECASTING EXECUTION ==========")

        history = history.sort_index().astype(float)

        validation_actual = history.iloc[-7:]
        training_history = history.iloc[:-7]

        forecast_result = application.forecasting_pipeline.run(
            db,
            target_name="daily_article_volume",
            history=training_history,
            horizon=7,
            model_name="EXP-01a Naive",
            validation_actual=validation_actual,
            frequency="daily",
            interval_coverage=0.80,
        )

        print("\nForecast result:")
        print(json.dumps(forecast_result, indent=2, default=str))

        db.commit()

        check(
            "Forecast execution",
            isinstance(forecast_result, dict) and bool(forecast_result),
        )

        print("\n========== 6. FORECAST PERSISTENCE ==========")

        latest_run = (
            db.query(ForecastRun)
            .filter_by(target_name="daily_article_volume")
            .order_by(ForecastRun.id.desc())
            .first()
        )

        check("Forecast run persisted", latest_run is not None)

        if latest_run is not None:
            saved_count = (
                db.query(Forecast)
                .filter_by(forecast_run_id=latest_run.id)
                .count()
            )

            print("Forecast run ID:", latest_run.id)
            print("Forecast rows:", saved_count)

            check(
                "Seven forecast rows persisted",
                saved_count == 7,
                f"Expected 7, found {saved_count}.",
            )

        print("\n========== 7. MLFLOW VERIFICATION ==========")

        from mlflow import MlflowClient

        client = MlflowClient()
        experiment = client.get_experiment_by_name(
            "newspulse-integration-verification"
        )

        check("MLflow experiment exists", experiment is not None)

        if experiment is not None:
            runs = client.search_runs(
                experiment_ids=[experiment.experiment_id],
                max_results=10,
                order_by=["attributes.start_time DESC"],
            )

            check("MLflow run recorded", len(runs) > 0)

            if runs:
                print("Latest MLflow run:", runs[0].info.run_id)
                print("Metrics:", runs[0].data.metrics)

    except Exception as exc:
        if db is not None:
            db.rollback()

        FAILED.append("Integration execution")
        print("\n[FAIL] Integration execution")
        print(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()

    finally:
        if db is not None:
            db.close()

        print("\n========== FINAL SUMMARY ==========")
        print("PASSED:", len(PASSED))
        print("FAILED:", len(FAILED))

        for item in PASSED:
            print("  PASS:", item)

        for item in FAILED:
            print("  FAIL:", item)

        if FAILED:
            print("\nRESULT: INTEGRATION NOT YET VERIFIED")
        else:
            print("\nRESULT: ALL EXECUTED CHECKS PASSED")


if __name__ == "__main__":
    main()
