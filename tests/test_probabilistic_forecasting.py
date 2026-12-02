from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.probabilistic_forecasting import (
    predictive_distribution,
    summarize_distribution,
    evaluate_probabilities,
    EVENTS
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


@pytest.fixture(scope="module")
def forecasts():
    return pd.read_parquet(
        PROCESSED / "probabilistic_forecasts.parquet"
    )


@pytest.fixture(scope="module")
def evaluation():
    return pd.read_parquet(
        PROCESSED / "probability_backtest.parquet"
    )


def test_distribution_positive():
    result = predictive_distribution(
        100, np.array([-0.2, 0, 0.2]), 1
    )
    assert np.isfinite(result).all()
    assert (result > 0).all()


def test_zero_residual():
    result = predictive_distribution(
        100, np.zeros(100), 3
    )
    np.testing.assert_allclose(result, 100)


def test_extrapolation_scale():
    errors = np.array([-0.2, 0, 0.2])
    short = predictive_distribution(100, errors, 3)
    long = predictive_distribution(100, errors, 5)
    assert long.min() < short.min()
    assert long.max() > short.max()


def test_forecast_count(forecasts):
    point = pd.read_parquet(
        PROCESSED / "future_occupational_forecasts.parquet"
    )
    assert len(forecasts) == len(point)


def test_unique_forecasts(forecasts):
    assert not forecasts.duplicated([
        "occupation_code", "outcome", "target_year"
    ]).any()


def test_interval_order(forecasts):
    columns = [
        "lower_95", "lower_80",
        "predictive_median",
        "upper_80", "upper_95"
    ]
    values = forecasts[columns].to_numpy()
    assert np.isfinite(values).all()
    assert (np.diff(values, axis=1) >= 0).all()
    assert (values > 0).all()


def test_probability_bounds(forecasts):
    for event in EVENTS:
        assert forecasts[
            f"prob_{event}"
        ].between(0, 1).all()


def test_decline_probability_order(forecasts):
    assert (
        forecasts["prob_decline_10pct"]
        <= forecasts["prob_decline_5pct"]
    ).all()


def test_growth_probability_order(forecasts):
    assert (
        forecasts["prob_growth_10pct"]
        <= forecasts["prob_growth_5pct"]
    ).all()


def test_event_outcomes(evaluation):
    assert set(
        evaluation["actual_event"].unique()
    ).issubset({0, 1})


def test_brier_calculation(evaluation):
    expected = (
        evaluation["probability"]
        - evaluation["actual_event"]
    ) ** 2
    np.testing.assert_allclose(
        evaluation["brier_score"], expected
    )


def test_brier_bounds(evaluation):
    assert evaluation[
        "brier_score"
    ].between(0, 1).all()


def test_resolved_targets(evaluation):
    assert evaluation["target_year"].le(2025).all()
    assert (
        evaluation["target_year"]
        > evaluation["forecast_origin"]
    ).all()


def test_minimum_residuals(forecasts, evaluation):
    assert forecasts[
        "residual_sample_size"
    ].ge(100).all()
    assert evaluation[
        "residual_sample_size"
    ].ge(100).all()


def test_nested_coverage(evaluation):
    assert (
        evaluation["covered_80"]
        <= evaluation["covered_95"]
    ).all()


def test_metric_bounds(evaluation):
    metrics = evaluate_probabilities(evaluation)
    for column in [
        "brier_score",
        "mean_probability",
        "observed_frequency",
        "coverage_80",
        "coverage_95"
    ]:
        assert metrics[column].between(0, 1).all()


def test_uncertainty_extrapolation(forecasts):
    assert (
        forecasts["extrapolated_uncertainty"]
        == forecasts["horizon"].gt(3)
    ).all()
