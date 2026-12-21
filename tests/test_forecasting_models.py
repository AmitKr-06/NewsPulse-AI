from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.forecasting.models as forecasting


@pytest.fixture
def daily_series():
    dates = pd.date_range("2026-01-01", periods=35, freq="D")
    values = (
        20.0
        + np.linspace(0.0, 5.0, 35)
        + 2.0 * np.sin(np.arange(35) * 2.0 * np.pi / 7.0)
    )
    return pd.Series(values, index=dates, name="article_count")


@pytest.fixture
def negative_daily_series():
    dates = pd.date_range("2026-01-01", periods=21, freq="D")
    values = -5.0 + np.sin(np.arange(21) * 2.0 * np.pi / 7.0)
    return pd.Series(values, index=dates, name="sentiment_index")


@pytest.fixture
def fast_arima_order(monkeypatch):
    monkeypatch.setattr(
        forecasting,
        "_select_arima_order",
        lambda values, exog=None: (1, 0, 0),
    )


class FakeXGBRegressor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fitted = False

    def fit(self, X, y):
        self.fitted = True
        self.mean_target = float(np.mean(y))
        self.n_features = X.shape[1]
        return self

    def predict(self, X):
        assert self.fitted
        assert X.shape[1] == self.n_features
        return np.repeat(self.mean_target, len(X))


def test_model_registry_contains_all_nine_models():
    registry = forecasting.get_forecasting_models()

    assert len(registry) == 9
    assert set(registry) == {
        "EXP-01a Naive",
        "EXP-01b Seasonal naive",
        "EXP-02a MA(3)",
        "EXP-02b MA(7)",
        "EXP-03a SES",
        "EXP-03b Holt-Winters",
        "EXP-04a ARIMA",
        "EXP-04b ARIMA+weekend",
        "EXP-05 XGBoost lags",
    }
    assert all(callable(model) for model in registry.values())


@pytest.mark.parametrize(
    "model_function",
    [
        forecasting.forecast_naive,
        forecasting.forecast_seasonal_naive,
        forecasting.forecast_ma3,
        forecasting.forecast_ma7,
        forecasting.forecast_ses,
        forecasting.forecast_holt_winters,
        forecasting.forecast_arima,
        forecasting.forecast_arima_weekend,
        forecasting.forecast_xgboost,
    ],
)
def test_model_functions_return_finite_forecasts(
    model_function, daily_series, fast_arima_order, monkeypatch
):
    monkeypatch.setattr(forecasting, "XGBRegressor", FakeXGBRegressor)

    result = model_function(daily_series, horizon=5)

    assert isinstance(result, np.ndarray)
    assert result.shape == (5,)
    assert np.isfinite(result).all()


def test_naive_repeats_latest_observation(daily_series):
    result = forecasting.forecast_naive(daily_series, horizon=4)

    np.testing.assert_allclose(
        result,
        np.repeat(daily_series.iloc[-1], 4),
    )


def test_seasonal_naive_repeats_latest_weekly_pattern(daily_series):
    result = forecasting.forecast_seasonal_naive(
        daily_series,
        horizon=10,
    )

    expected = np.resize(daily_series.iloc[-7:].to_numpy(), 10)
    np.testing.assert_allclose(result, expected)


def test_seasonal_naive_rejects_insufficient_history():
    series = pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )

    with pytest.raises(ValueError, match="At least 7 observations"):
        forecasting.forecast_seasonal_naive(series, horizon=2)


def test_seasonal_naive_rejects_invalid_season_length(daily_series):
    with pytest.raises(ValueError, match="season_length must be positive"):
        forecasting.forecast_seasonal_naive(
            daily_series,
            horizon=2,
            season_length=0,
        )


def test_moving_average_uses_latest_window(daily_series):
    result = forecasting.forecast_moving_average(
        daily_series,
        horizon=3,
        window=3,
    )

    expected = daily_series.iloc[-3:].mean()
    np.testing.assert_allclose(result, [expected] * 3)


def test_moving_average_uses_available_history_when_window_is_larger():
    series = pd.Series(
        [2.0, 4.0, 6.0],
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )

    result = forecasting.forecast_moving_average(
        series,
        horizon=2,
        window=7,
    )

    np.testing.assert_allclose(result, [4.0, 4.0])


def test_moving_average_rejects_invalid_window(daily_series):
    with pytest.raises(ValueError, match="window must be positive"):
        forecasting.forecast_moving_average(
            daily_series,
            horizon=2,
            window=0,
        )


def test_holt_winters_uses_ses_fallback_for_short_history(monkeypatch):
    series = pd.Series(
        np.arange(10, dtype=float),
        index=pd.date_range("2026-01-01", periods=10, freq="D"),
    )
    expected = np.array([10.0, 11.0])
    mocked = lambda values, horizon: expected

    monkeypatch.setattr(forecasting, "forecast_ses", mocked)

    result = forecasting.forecast_holt_winters(series, horizon=2)

    np.testing.assert_array_equal(result, expected)


def test_arima_rejects_insufficient_history():
    series = pd.Series(
        np.arange(9, dtype=float),
        index=pd.date_range("2026-01-01", periods=9, freq="D"),
    )

    with pytest.raises(ValueError, match="at least 10 observations"):
        forecasting.forecast_arima(series, horizon=2)


def test_arima_weekend_rejects_insufficient_history():
    series = pd.Series(
        np.arange(9, dtype=float),
        index=pd.date_range("2026-01-01", periods=9, freq="D"),
    )

    with pytest.raises(ValueError, match="at least 10 observations"):
        forecasting.forecast_arima_weekend(series, horizon=2)


def test_xgboost_rejects_insufficient_history():
    series = pd.Series(
        np.arange(14, dtype=float),
        index=pd.date_range("2026-01-01", periods=14, freq="D"),
    )

    with pytest.raises(ValueError, match="at least 15 observations"):
        forecasting.forecast_xgboost(series, horizon=2)


def test_xgboost_recursive_forecast_uses_expected_features(
    daily_series, monkeypatch
):
    monkeypatch.setattr(forecasting, "XGBRegressor", FakeXGBRegressor)

    result = forecasting.forecast_xgboost(daily_series, horizon=4)

    assert result.shape == (4,)
    assert np.isfinite(result).all()


def test_negative_forecasts_are_not_clipped(negative_daily_series):
    result = forecasting.forecast_naive(
        negative_daily_series,
        horizon=3,
    )

    assert np.all(result < 0)
    np.testing.assert_allclose(
        result,
        np.repeat(negative_daily_series.iloc[-1], 3),
    )


@pytest.mark.parametrize("horizon", [0, -1])
def test_models_reject_invalid_horizon(daily_series, horizon):
    with pytest.raises(ValueError, match="horizon must be at least 1"):
        forecasting.forecast_naive(daily_series, horizon)


def test_models_require_pandas_series():
    with pytest.raises(TypeError, match="pandas Series"):
        forecasting.forecast_naive([1.0, 2.0, 3.0], horizon=2)


def test_models_require_datetime_index():
    series = pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2])

    with pytest.raises(TypeError, match="DatetimeIndex"):
        forecasting.forecast_naive(series, horizon=2)


def test_models_reject_empty_series():
    series = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))

    with pytest.raises(ValueError, match="cannot be empty"):
        forecasting.forecast_naive(series, horizon=2)


@pytest.mark.parametrize(
    "values",
    [
        [1.0, np.nan, 3.0],
        [1.0, np.inf, 3.0],
        [1.0, -np.inf, 3.0],
        [1.0, "invalid", 3.0],
    ],
)
def test_models_reject_invalid_observations(values):
    series = pd.Series(
        values,
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )

    with pytest.raises(ValueError):
        forecasting.forecast_naive(series, horizon=2)


def test_models_reject_non_chronological_dates():
    dates = pd.to_datetime(
        ["2026-01-01", "2026-01-03", "2026-01-02"]
    )
    series = pd.Series([1.0, 2.0, 3.0], index=dates)

    with pytest.raises(ValueError, match="chronological"):
        forecasting.forecast_naive(series, horizon=2)


def test_models_reject_duplicate_dates():
    dates = pd.to_datetime(
        ["2026-01-01", "2026-01-02", "2026-01-02"]
    )
    series = pd.Series([1.0, 2.0, 3.0], index=dates)

    with pytest.raises(ValueError, match="duplicate dates"):
        forecasting.forecast_naive(series, horizon=2)


def test_models_reject_non_consecutive_daily_dates():
    dates = pd.to_datetime(
        ["2026-01-01", "2026-01-02", "2026-01-04"]
    )
    series = pd.Series([1.0, 2.0, 3.0], index=dates)

    with pytest.raises(ValueError, match="consecutive daily"):
        forecasting.forecast_naive(series, horizon=2)


def test_future_dates_are_consecutive_daily_dates(daily_series):
    result = forecasting._future_dates(daily_series, horizon=3)

    expected = pd.date_range(
        daily_series.index[-1] + pd.Timedelta(days=1),
        periods=3,
        freq="D",
    )

    pd.testing.assert_index_equal(result, expected)


def test_weekend_features_identify_saturday_and_sunday():
    dates = pd.date_range("2026-01-02", periods=3, freq="D")

    result = forecasting._weekend_features(dates)

    np.testing.assert_array_equal(result.ravel(), [0.0, 1.0, 1.0])


def test_forecast_output_validator_rejects_wrong_length():
    with pytest.raises(ValueError, match="Expected 3 predictions"):
        forecasting._validate_forecast(
            np.array([1.0, 2.0]),
            horizon=3,
        )


@pytest.mark.parametrize(
    "values",
    [
        [1.0, np.nan],
        [1.0, np.inf],
        [1.0, -np.inf],
    ],
)
def test_forecast_output_validator_rejects_non_finite_values(values):
    with pytest.raises(ValueError, match="non-finite"):
        forecasting._validate_forecast(
            np.asarray(values),
            horizon=2,
        )
