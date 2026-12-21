import numpy as np
import pytest

from src.evaluation.metrics import (mae, rmse, wape, mape, smape, evaluate_forecasts)


@pytest.fixture
def forecast_data():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([2.0, 2.0, 5.0])
    return actual, predicted


def test_mae(forecast_data):
    actual, predicted = forecast_data
    assert mae(actual, predicted) == pytest.approx(1.0)


def test_rmse(forecast_data):
    actual, predicted = forecast_data
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(5.0 / 3.0))


def test_wape(forecast_data):
    actual, predicted = forecast_data
    assert wape(actual, predicted) == pytest.approx(50.0)


def test_mape(forecast_data):
    actual, predicted = forecast_data
    assert mape(actual, predicted) == pytest.approx(55.5555555556)


def test_smape(forecast_data):
    actual, predicted = forecast_data
    assert smape(actual, predicted) == pytest.approx(38.8888888889)


def test_evaluate_forecasts_returns_supported_metrics(forecast_data):
    actual, predicted = forecast_data

    result = evaluate_forecasts(actual, predicted)

    assert isinstance(result, dict)
    assert result["mae"] == pytest.approx(1.0)
    assert result["rmse"] == pytest.approx(np.sqrt(5.0 / 3.0))
    assert result["wape"] == pytest.approx(50.0)
    assert result["mape"] == pytest.approx(55.5555555556)
    assert result["smape"] == pytest.approx(38.8888888889)


def test_evaluate_forecasts_can_exclude_smape(forecast_data):
    actual, predicted = forecast_data

    result = evaluate_forecasts(
        actual,
        predicted,
        include_smape=False,
    )

    assert "mae" in result
    assert "rmse" in result
    assert "wape" in result
    assert "mape" in result
    assert result.get("smape") is None
