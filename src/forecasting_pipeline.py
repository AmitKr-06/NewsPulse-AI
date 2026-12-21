"""Production forecasting pipeline for NewsPulse-AI."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from src.database import crud
from src.evaluation.evaluator import evaluate_forecasting_model
from src.evaluation.intervals import (
    calculate_calibration_residuals,
    generate_prediction_intervals,
)
from src.forecasting.data import (
    ForecastingDataError,
    ForecastingDataService,
)
from src.forecasting.models import get_forecasting_models
from src.logger import get_logger

logger = get_logger(__name__)


class ForecastingPipelineError(Exception):
    """Raised when forecasting execution fails."""


class ForecastingPipeline:
    """Generate, evaluate, and persist forecasts."""

    def __init__(
        self,
        *,
        tracker: Any = None,
        model_versions: dict[str, str] | None = None,
    ) -> None:

        self.models = get_forecasting_models()
        self.tracker = tracker
        self.model_versions = model_versions or {}

        if not self.models:
            raise ForecastingPipelineError(
                "No forecasting models are registered."
            )

    @staticmethod
    def _validate_series(series: pd.Series) -> pd.Series:
        """Validate and normalize historical or validation data."""

        if not isinstance(series, pd.Series):
            raise TypeError("Input history must be a pandas Series.")

        if len(series) < 3:
            raise ForecastingPipelineError(
                "At least three historical observations are required."
            )

        if not isinstance(series.index, pd.DatetimeIndex):
            raise ForecastingPipelineError(
                "Forecasting history must have a DatetimeIndex."
            )

        if not series.index.is_monotonic_increasing:
            raise ForecastingPipelineError(
                "Historical dates must be in chronological order."
            )

        if series.index.has_duplicates:
            raise ForecastingPipelineError(
                "Historical dates must not contain duplicates."
            )

        values = pd.to_numeric(series, errors="coerce")

        if values.isna().any():
            raise ForecastingPipelineError(
                "Historical values contain missing or non-numeric data."
            )

        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ForecastingPipelineError(
                "Historical values contain infinite values."
            )

        return values.astype(float)

    @staticmethod
    def _normalize_forecast(
        result: Any,
        history: pd.Series,
        horizon: int,
    ) -> pd.Series:
        """Validate model output and assign future dates when necessary."""

        if isinstance(result, pd.DataFrame):
            raise ForecastingPipelineError(
                "Forecast model must return a Series or array, not DataFrame."
            )

        with pd.option_context("future.infer_freq_returns_offset", True):
            inferred_frequency = pd.infer_freq(history.index)

        frequency = (
            inferred_frequency.freqstr
            if inferred_frequency is not None
            else "D"
        )

        future_dates = pd.date_range(
            start=history.index[-1],
            periods=horizon + 1,
            freq=frequency,
        )[1:]

        if isinstance(result, pd.Series):
            forecast = result.copy()

            if not isinstance(forecast.index, pd.DatetimeIndex):
                forecast.index = future_dates

        else:
            try:
                values = np.asarray(result, dtype=float).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise ForecastingPipelineError(
                    "Forecast model returned invalid numeric predictions."
                ) from exc

            if len(values) != horizon:
                raise ForecastingPipelineError(
                    f"Expected {horizon} predictions; received {len(values)}."
                )

            forecast = pd.Series(
                values,
                index=future_dates,
                dtype=float,
            )

        if len(forecast) != horizon:
            raise ForecastingPipelineError(
                f"Expected {horizon} predictions; received {len(forecast)}."
            )

        forecast = pd.to_numeric(forecast, errors="coerce")

        if forecast.isna().any():
            raise ForecastingPipelineError(
                "Forecast contains missing or non-numeric values."
            )

        if not np.isfinite(forecast.to_numpy(dtype=float)).all():
            raise ForecastingPipelineError(
                "Forecast contains infinite values."
            )

        if forecast.index.has_duplicates:
            raise ForecastingPipelineError(
                "Forecast dates contain duplicates."
            )

        if not forecast.index.is_monotonic_increasing:
            raise ForecastingPipelineError(
                "Forecast dates must be chronological."
            )

        if forecast.index[0] <= history.index[-1]:
            raise ForecastingPipelineError(
                "Forecast dates must occur after the historical period."
            )

        if not isinstance(forecast.index, pd.DatetimeIndex):
            raise ForecastingPipelineError(
                "Forecast dates must be datetime values."
            )

        return forecast.astype(float)

    def _evaluate(
        self,
        *,
        model_name: str,
        actual: pd.Series,
        predicted: pd.Series,
        interval_coverage: float,
    ) -> dict[str, Any]:
        """Evaluate validation predictions using the shared evaluator."""

        if not predicted.index.equals(actual.index):
            raise ForecastingPipelineError(
                "Validation forecast dates do not match actual dates."
            )

        try:
            report = evaluate_forecasting_model(
                model_name=model_name,
                actual=actual.to_numpy(dtype=float),
                predicted=predicted.to_numpy(dtype=float),
                dates=actual.index,
                interval_coverage=interval_coverage,
                parameters={
                    "validation_horizon": len(actual),
                    "interval_coverage": interval_coverage,
                },
                tags={
                    "pipeline": "NewsPulse-AI",
                    "stage": "forecast_validation",
                },
                tracker=self.tracker,
            )

        except (TypeError, ValueError) as exc:
            raise ForecastingPipelineError(
                f"Forecast evaluation failed: {exc}"
            ) from exc

        return report

    def _load_history(
        self,
        db: Session,
        *,
        target_name: str,
        company_id: int | None,
        topic_label: str | None,
        start_date: date | datetime | str | None,
        end_date: date | datetime | str | None,
    ) -> pd.Series:
        """Load a historical forecasting series from PostgreSQL."""

        try:
            service = ForecastingDataService(db)

            return service.get_history(
                target_name,
                company_id=company_id,
                topic_label=topic_label,
                start_date=start_date,
                end_date=end_date,
            )

        except ForecastingDataError as exc:
            raise ForecastingPipelineError(
                f"Could not load historical data: {exc}"
            ) from exc

    def run(
        self,
        db: Session,
        *,
        target_name: str,
        history: pd.Series | None = None,
        horizon: int = 7,
        model_name: str = "EXP-03b Holt-Winters",
        validation_actual: pd.Series | None = None,
        company_id: int | None = None,
        topic_label: str | None = None,
        start_date: date | datetime | str | None = None,
        end_date: date | datetime | str | None = None,
        frequency: str = "daily",
        interval_coverage: float = 0.80,
    ) -> dict[str, Any]:
        """
        Generate future forecasts and persist them in PostgreSQL.

        When history is supplied, it is used directly.

        When history is omitted, historical observations are loaded from
        PostgreSQL through ForecastingDataService.

        Validation data is a separate chronological holdout period. Its
        out-of-sample residuals can calibrate future prediction intervals.

        The caller owns the database transaction and final commit/rollback.
        """

        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise TypeError("Forecast horizon must be an integer.")

        if horizon < 1:
            raise ForecastingPipelineError(
                "Forecast horizon must be at least one."
            )

        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("A target name is required.")

        if model_name not in self.models:
            available = ", ".join(self.models)

            raise ForecastingPipelineError(
                f"Unknown forecasting model '{model_name}'. "
                f"Available models: {available}"
            )

        if (
            not isinstance(interval_coverage, (int, float))
            or isinstance(interval_coverage, bool)
            or not 0 < interval_coverage < 1
        ):
            raise ForecastingPipelineError(
                "interval_coverage must be between 0 and 1."
            )

        if history is None:
            history = self._load_history(
                db,
                target_name=target_name,
                company_id=company_id,
                topic_label=topic_label,
                start_date=start_date,
                end_date=end_date,
            )

        history = self._validate_series(history)

        model_fn = self.models[model_name]

        validation_report = None
        calibration_residuals = None

        if validation_actual is not None:
            validation_actual = self._validate_series(
                validation_actual
            )

            if validation_actual.index[0] <= history.index[-1]:
                raise ForecastingPipelineError(
                    "Validation data must occur after training history."
                )

            validation_prediction = self._normalize_forecast(
                model_fn(history, len(validation_actual)),
                history,
                len(validation_actual),
            )

            if not validation_prediction.index.equals(
                validation_actual.index
            ):
                raise ForecastingPipelineError(
                    "Validation forecast dates do not match actual dates."
                )

            validation_report = self._evaluate(
                model_name=model_name,
                actual=validation_actual,
                predicted=validation_prediction,
                interval_coverage=float(interval_coverage),
            )

            calibration_residuals = calculate_calibration_residuals(
                validation_actual.to_numpy(dtype=float),
                validation_prediction.to_numpy(dtype=float),
            )

        # Generate future predictions using all available history.
        future_forecast = self._normalize_forecast(
            model_fn(history, horizon),
            history,
            horizon,
        )

        interval_frame = None

        if calibration_residuals is not None:
            try:
                interval_frame = generate_prediction_intervals(
                    point_forecasts=future_forecast.to_numpy(dtype=float),
                    calibration_residuals=calibration_residuals,
                    coverage=float(interval_coverage),
                    index=future_forecast.index,
                )

            except (TypeError, ValueError) as exc:
                raise ForecastingPipelineError(
                    f"Prediction interval generation failed: {exc}"
                ) from exc

        model_version = self.model_versions.get(model_name)

        forecast_run = crud.create_forecast_run(
            db,
            model_name=model_name,
            target_name=target_name,
            horizon_days=horizon,
            model_version=model_version,
            frequency=frequency,
        )

        run_id = forecast_run.id
        saved_forecasts = []

        for position, (forecast_date, predicted_value) in enumerate(
            future_forecast.items()
        ):
            lower_bound = None
            upper_bound = None

            if interval_frame is not None:
                lower_bound = float(
                    interval_frame["lower_bound"].iloc[position]
                )

                upper_bound = float(
                    interval_frame["upper_bound"].iloc[position]
                )

            crud.save_forecast(
                db,
                run_id,
                forecast_date,
                float(predicted_value),
                company_id=company_id,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
            )

            forecast_record = {
                "forecast_date": forecast_date.isoformat(),
                "predicted_value": float(predicted_value),
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }

            saved_forecasts.append(forecast_record)

        logger.info(
            "Forecast run %s completed for target %s using %s.",
            run_id,
            target_name,
            model_name,
        )

        return {
            "status": "completed",
            "forecast_run_id": run_id,
            "model_name": model_name,
            "model_version": model_version,
            "target_name": target_name,
            "company_id": company_id,
            "horizon": horizon,
            "frequency": frequency,
            "validation": validation_report,
            "interval_coverage": (
                float(interval_coverage)
                if interval_frame is not None
                else None
            ),
            "forecasts": saved_forecasts,
        }
