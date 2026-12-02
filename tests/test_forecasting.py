from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    forecast_models,
    evaluate_forecasts,
    MODELS
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def backtest():

    return pd.read_parquet(
        ROOT / "data/processed/historical_forecast_backtest.parquet"
    )


@pytest.fixture(scope="module")
def metrics(backtest):
    return evaluate_forecasts(backtest)


def test_model_count():

    result = forecast_models(
        [2014, 2015, 2016, 2017],
        [100, 110, 120, 130],
        1
    )

    assert set(result) == set(MODELS)


def test_naive_forecast():

    result = forecast_models(
        [2014, 2015, 2016, 2017],
        [100, 110, 120, 130],
        1
    )

    assert result["naive"] == 130


def test_constant_series():

    result = forecast_models(
        [2014, 2015, 2016, 2017],
        [100, 100, 100, 100],
        3
    )

    assert all(
        np.isclose(value, 100)
        for value in result.values()
    )


def test_compound_growth():

    result = forecast_models(
        [2014, 2015, 2016, 2017],
        [100, 200, 400, 800],
        1
    )

    assert np.isclose(
        result["compound_growth"], 1600
    )


def test_insufficient_history():

    assert forecast_models(
        [2014, 2015],
        [100, 110],
        1
    ) == {}


def test_damped_growth():

    result = forecast_models(
        [2014, 2015, 2016, 2017],
        [100, 110, 121, 133.1],
        3
    )

    assert (
        result["naive"]
        < result["damped_growth"]
        < result["compound_growth"]
    )


def test_no_future_training(backtest):

    assert (
        backtest["training_end"]
        <= backtest["forecast_origin"]
    ).all()

    assert (
        backtest["training_end"]
        < backtest["target_year"]
    ).all()


def test_forecast_horizon(backtest):

    assert (
        backtest["target_year"]
        - backtest["forecast_origin"]
        == backtest["horizon"]
    ).all()


def test_minimum_training_history(backtest):
    assert backtest["training_observations"].ge(4).all()


def test_positive_predictions(backtest):

    assert backtest["prediction"].gt(0).all()
    assert np.isfinite(backtest["prediction"]).all()


def test_positive_actuals(backtest):
    assert backtest["actual"].gt(0).all()


def test_unique_forecasts(backtest):

    assert not backtest.duplicated([
        "occupation_code",
        "outcome",
        "model",
        "forecast_origin",
        "target_year"
    ]).any()


def test_matched_evaluation_samples(backtest):

    counts = backtest.groupby([
        "occupation_code",
        "outcome",
        "forecast_origin",
        "target_year"
    ])["model"].nunique()

    assert counts.eq(4).all()


def test_error_calculation(backtest):

    np.testing.assert_allclose(
        backtest["error"],
        backtest["prediction"] - backtest["actual"]
    )


def test_metric_count(metrics):
    assert len(metrics) == 24


def test_rmse_mae_relationship(metrics):

    assert (
        metrics["rmse"]
        >= metrics["mae"] - 1e-10
    ).all()


def test_naive_benchmark_skill(metrics):

    naive = metrics.loc[
        metrics["model"].eq("naive")
    ]

    for column in [
        "mae_skill",
        "rmse_skill",
        "mape_skill"
    ]:

        np.testing.assert_allclose(
            naive[column], 0
        )


def test_nonnegative_error_metrics(metrics):

    for column in ["mae", "rmse", "mape"]:
        assert metrics[column].ge(0).all()
