from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.future_forecasting import (
    select_models,
    evaluate_selected_models,
    generate_future_forecasts,
    DEVELOPMENT_END,
    FORECAST_ORIGIN
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"


@pytest.fixture(scope="module")
def backtest():

    return pd.read_parquet(
        PROCESSED / "historical_forecast_backtest.parquet"
    )


@pytest.fixture(scope="module")
def selected(backtest):
    return select_models(backtest)


@pytest.fixture(scope="module")
def evaluation(backtest, selected):
    return evaluate_selected_models(backtest, selected)


@pytest.fixture(scope="module")
def forecasts():

    return pd.read_parquet(
        PROCESSED / "future_occupational_forecasts.parquet"
    )


def test_selection_count(selected):
    assert len(selected) == 6


def test_unique_selection(selected):

    assert not selected.duplicated([
        "outcome", "horizon"
    ]).any()


def test_selection_ignores_evaluation_data(backtest):

    original = select_models(backtest)

    modified = backtest.copy()

    mask = (
        modified["target_year"] > DEVELOPMENT_END
    )

    modified.loc[
        mask, "absolute_percentage_error"
    ] = 999999

    pd.testing.assert_frame_equal(
        original,
        select_models(modified)
    )


def test_temporal_evaluation_period(evaluation):

    records, _ = evaluation

    assert records["target_year"].gt(
        DEVELOPMENT_END
    ).all()


def test_evaluation_models(evaluation):

    records, _ = evaluation

    assert (
        records["model"].eq("naive")
        | records["model"].eq(
            records["selected_model"]
        )
    ).all()


def test_selected_evaluation_count(evaluation):

    _, metrics = evaluation

    assert metrics["is_selected"].sum() == 6


def test_future_years(forecasts):

    assert set(forecasts["target_year"]) == set(
        range(2026, 2031)
    )


def test_forecast_origin(forecasts):

    assert forecasts["forecast_origin"].eq(
        FORECAST_ORIGIN
    ).all()


def test_no_future_training(forecasts):

    assert forecasts["training_end"].eq(
        FORECAST_ORIGIN
    ).all()


def test_unique_forecasts(forecasts):

    assert not forecasts.duplicated([
        "occupation_code",
        "outcome",
        "target_year"
    ]).any()


def test_positive_predictions(forecasts):

    assert forecasts["prediction"].gt(0).all()
    assert np.isfinite(forecasts["prediction"]).all()


def test_growth_calculation(forecasts):

    expected = (
        forecasts["prediction"]
        / forecasts["baseline_2025"] - 1
    ) * 100

    np.testing.assert_allclose(
        forecasts["growth_from_2025_pct"],
        expected
    )


def test_extrapolation_flag(forecasts):

    assert (
        forecasts["beyond_validated_horizon"]
        == forecasts["horizon"].gt(3)
    ).all()


def test_selected_model_consistency(
    forecasts, selected
):

    merged = forecasts.merge(
        selected[[
            "outcome", "horizon", "model"
        ]],
        left_on=[
            "outcome", "selection_horizon"
        ],
        right_on=[
            "outcome", "horizon"
        ],
        suffixes=("_forecast", "_selected"),
        validate="many_to_one"
    )

    assert len(merged) == len(forecasts)

    assert (
        merged["model_forecast"]
        == merged["model_selected"]
    ).all()


def test_naive_predictions(forecasts):

    sample = forecasts.loc[
        forecasts["model"].eq("naive")
    ]

    np.testing.assert_allclose(
        sample["prediction"],
        sample["baseline_2025"]
    )
