from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.forecasting_pipeline as pipeline_module
from src.forecasting_pipeline import (
    ForecastingPipeline,
    ForecastingPipelineError,
)


@pytest.fixture
def history():
    return pd.Series(
        [10, 12, 11, 14, 15, 13, 16],
        index=pd.date_range("2026-01-01", periods=7, freq="D"),
        dtype=float,
    )


@pytest.fixture
def pipeline(monkeypatch):
    def fake_model(series, horizon):
        return np.full(horizon, float(series.iloc[-1] + 1))

    monkeypatch.setattr(
        pipeline_module,
        "get_forecasting_models",
        lambda: {"test_model": fake_model},
    )

    return ForecastingPipeline(
        model_versions={"test_model": "test-version-1"}
    )


@pytest.fixture
def mocked_database_writes(monkeypatch):
    saved = []
    created = []

    def create_run(db, **kwargs):
        created.append(kwargs)
        return SimpleNamespace(id=123)

    def save_forecast(
        db,
        run_id,
        forecast_date,
        predicted_value,
        **kwargs,
    ):
        saved.append(
            {
                "run_id": run_id,
                "forecast_date": forecast_date,
                "predicted_value": predicted_value,
                **kwargs,
            }
        )

    monkeypatch.setattr(
        pipeline_module.crud,
        "create_forecast_run",
        create_run,
    )
    monkeypatch.setattr(
        pipeline_module.crud,
        "save_forecast",
        save_forecast,
    )

    return {"created": created, "saved": saved}


def test_pipeline_initializes_with_registered_models(pipeline):
    assert "test_model" in pipeline.models
    assert pipeline.model_versions["test_model"] == "test-version-1"


def test_pipeline_rejects_empty_model_registry(monkeypatch):
    monkeypatch.setattr(
        pipeline_module,
        "get_forecasting_models",
        lambda: {},
    )

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline()


def test_validate_series_returns_float_series(history):
    result = ForecastingPipeline._validate_series(history)

    assert result.dtype == float
    assert result.index.equals(history.index)


def test_validate_series_rejects_non_series():
    with pytest.raises(TypeError):
        ForecastingPipeline._validate_series([1, 2, 3])


def test_validate_series_requires_three_observations():
    series = pd.Series(
        [1, 2],
        index=pd.date_range("2026-01-01", periods=2),
    )

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._validate_series(series)


def test_validate_series_requires_datetime_index():
    series = pd.Series([1, 2, 3], index=[1, 2, 3])

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._validate_series(series)


def test_validate_series_rejects_unsorted_dates():
    series = pd.Series(
        [1, 2, 3],
        index=pd.to_datetime(
            ["2026-01-03", "2026-01-01", "2026-01-02"]
        ),
    )

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._validate_series(series)


def test_validate_series_rejects_duplicate_dates():
    series = pd.Series(
        [1, 2, 3],
        index=pd.to_datetime(
            ["2026-01-01", "2026-01-01", "2026-01-02"]
        ),
    )

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._validate_series(series)


def test_validate_series_rejects_missing_values():
    series = pd.Series(
        [1, np.nan, 3],
        index=pd.date_range("2026-01-01", periods=3),
    )

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._validate_series(series)


def test_validate_series_rejects_infinite_values():
    series = pd.Series(
        [1, np.inf, 3],
        index=pd.date_range("2026-01-01", periods=3),
    )

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._validate_series(series)


def test_normalize_forecast_assigns_future_dates(history):
    result = ForecastingPipeline._normalize_forecast(
        np.array([17.0, 18.0]),
        history,
        2,
    )

    expected_dates = pd.date_range(
        history.index[-1] + pd.Timedelta(days=1),
        periods=2,
        freq="D",
    )

    assert result.index.equals(expected_dates)
    assert result.tolist() == [17.0, 18.0]


def test_normalize_forecast_rejects_wrong_horizon(history):
    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._normalize_forecast(
            [17.0],
            history,
            2,
        )


def test_normalize_forecast_rejects_dataframe(history):
    frame = pd.DataFrame({"value": [17.0, 18.0]})

    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._normalize_forecast(
            frame,
            history,
            2,
        )


def test_normalize_forecast_rejects_nan(history):
    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._normalize_forecast(
            [17.0, np.nan],
            history,
            2,
        )


def test_normalize_forecast_rejects_infinity(history):
    with pytest.raises(ForecastingPipelineError):
        ForecastingPipeline._normalize_forecast(
            [17.0, np.inf],
            history,
            2,
        )


def test_run_persists_forecasts(
    pipeline,
    history,
    mocked_database_writes,
):
    result = pipeline.run(
        object(),
        target_name="article_volume",
        history=history,
        horizon=3,
        model_name="test_model",
    )

    assert result["status"] == "completed"
    assert result["forecast_run_id"] == 123
    assert result["model_version"] == "test-version-1"
    assert result["target_name"] == "article_volume"
    assert result["horizon"] == 3
    assert len(result["forecasts"]) == 3
    assert len(mocked_database_writes["created"]) == 1
    assert len(mocked_database_writes["saved"]) == 3

    assert all(
        item["run_id"] == 123
        for item in mocked_database_writes["saved"]
    )


def test_run_rejects_invalid_horizon(pipeline, history):
    with pytest.raises(ForecastingPipelineError):
        pipeline.run(
            object(),
            target_name="article_volume",
            history=history,
            horizon=0,
            model_name="test_model",
        )


def test_run_rejects_boolean_horizon(pipeline, history):
    with pytest.raises(TypeError):
        pipeline.run(
            object(),
            target_name="article_volume",
            history=history,
            horizon=True,
            model_name="test_model",
        )


def test_run_requires_target_name(pipeline, history):
    with pytest.raises(ValueError):
        pipeline.run(
            object(),
            target_name=" ",
            history=history,
            model_name="test_model",
        )


def test_run_rejects_unknown_model(pipeline, history):
    with pytest.raises(ForecastingPipelineError):
        pipeline.run(
            object(),
            target_name="article_volume",
            history=history,
            model_name="unknown_model",
        )


@pytest.mark.parametrize("coverage", [0, 1, -0.1, 1.1, True])
def test_run_rejects_invalid_interval_coverage(
    pipeline,
    history,
    coverage,
):
    with pytest.raises(ForecastingPipelineError):
        pipeline.run(
            object(),
            target_name="article_volume",
            history=history,
            model_name="test_model",
            interval_coverage=coverage,
        )


def test_run_loads_history_when_not_supplied(
    pipeline,
    history,
    monkeypatch,
    mocked_database_writes,
):
    calls = {}

    def fake_load_history(db, **kwargs):
        calls.update(kwargs)
        return history

    monkeypatch.setattr(
        pipeline,
        "_load_history",
        fake_load_history,
    )

    result = pipeline.run(
        object(),
        target_name="company_volume",
        company_id=42,
        start_date="2026-01-01",
        end_date="2026-01-07",
        horizon=2,
        model_name="test_model",
    )

    assert result["status"] == "completed"
    assert calls["target_name"] == "company_volume"
    assert calls["company_id"] == 42
    assert calls["start_date"] == "2026-01-01"
    assert calls["end_date"] == "2026-01-07"


def test_run_rejects_validation_period_before_training_end(
    pipeline,
    history,
):
    validation = pd.Series(
        [20, 21, 22],
        index=pd.date_range("2026-01-05", periods=3),
    )

    with pytest.raises(ForecastingPipelineError):
        pipeline.run(
            object(),
            target_name="article_volume",
            history=history,
            validation_actual=validation,
            model_name="test_model",
        )


def test_run_evaluates_validation_and_generates_intervals(
    pipeline,
    history,
    monkeypatch,
    mocked_database_writes,
):
    validation = pd.Series(
        [17.0, 18.0, 19.0],
        index=pd.date_range("2026-01-08", periods=3),
    )

    monkeypatch.setattr(
        pipeline_module,
        "evaluate_forecasting_model",
        lambda **kwargs: {"metrics": {"mae": 1.0}},
    )

    monkeypatch.setattr(
        pipeline_module,
        "calculate_calibration_residuals",
        lambda actual, predicted: np.array([1.0, -1.0, 0.5]),
    )

    def fake_intervals(
        point_forecasts,
        calibration_residuals,
        coverage,
        index,
    ):
        return pd.DataFrame(
            {
                "lower_bound": np.asarray(point_forecasts) - 2,
                "upper_bound": np.asarray(point_forecasts) + 2,
            },
            index=index,
        )

    monkeypatch.setattr(
        pipeline_module,
        "generate_prediction_intervals",
        fake_intervals,
    )

    result = pipeline.run(
        object(),
        target_name="article_volume",
        history=history,
        validation_actual=validation,
        horizon=2,
        model_name="test_model",
        interval_coverage=0.8,
    )

    assert result["validation"] == {"metrics": {"mae": 1.0}}
    assert result["interval_coverage"] == 0.8
    assert len(result["forecasts"]) == 2

    for forecast in result["forecasts"]:
        assert forecast["lower_bound"] is not None
        assert forecast["upper_bound"] is not None
        assert forecast["lower_bound"] <= forecast["upper_bound"]


def test_run_rejects_validation_date_mismatch(
    pipeline,
    history,
    monkeypatch,
):
    validation = pd.Series(
        [17.0, 18.0, 19.0],
        index=pd.date_range("2026-01-08", periods=3),
    )

    def wrong_dates(series, horizon):
        return pd.Series(
            np.ones(horizon),
            index=pd.date_range("2026-02-01", periods=horizon),
        )

    pipeline.models["test_model"] = wrong_dates

    with pytest.raises(ForecastingPipelineError):
        pipeline.run(
            object(),
            target_name="article_volume",
            history=history,
            validation_actual=validation,
            model_name="test_model",
        )


def test_pipeline_does_not_commit_database_transaction(
    pipeline,
    history,
    monkeypatch,
    mocked_database_writes,
):
    class FakeSession:
        commit_called = False

        def commit(self):
            self.commit_called = True

    db = FakeSession()

    pipeline.run(
        db,
        target_name="article_volume",
        history=history,
        horizon=2,
        model_name="test_model",
    )

    assert db.commit_called is False
