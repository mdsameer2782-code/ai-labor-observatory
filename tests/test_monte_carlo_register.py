from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.monte_carlo import (
    simulate_forecast,
    summarize_simulations,
    N_SIMULATIONS
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def simulations():
    return pd.read_parquet(
        ROOT / "data/processed/monte_carlo_forecasts.parquet"
    )


@pytest.fixture(scope="module")
def register():
    return pd.read_csv(
        ROOT / "forecasts/forecast_register.csv"
    )


def test_simulation_reproducibility():

    errors = np.array([-0.2, 0, 0.2])

    first = simulate_forecast(
        100, errors, 3,
        np.random.default_rng(42)
    )

    second = simulate_forecast(
        100, errors, 3,
        np.random.default_rng(42)
    )

    np.testing.assert_array_equal(first, second)


def test_simulation_count():

    draws = simulate_forecast(
        100,
        np.array([-0.1, 0.1]),
        1,
        np.random.default_rng(42)
    )

    assert len(draws) == N_SIMULATIONS


def test_constant_simulation():

    draws = simulate_forecast(
        100,
        np.zeros(100),
        3,
        np.random.default_rng(42)
    )

    np.testing.assert_allclose(draws, 100)


def test_simulation_coverage(simulations):
    assert len(simulations) == 5685


def test_simulation_draw_counts(simulations):
    assert simulations["simulations"].eq(10000).all()


def test_simulation_unique(simulations):

    assert not simulations.duplicated([
        "occupation_code", "outcome", "target_year"
    ]).any()


def test_simulation_intervals(simulations):

    values = simulations[[
        "lower_95",
        "lower_80",
        "simulation_median",
        "upper_80",
        "upper_95"
    ]].to_numpy()

    assert np.isfinite(values).all()
    assert (np.diff(values, axis=1) >= 0).all()


def test_simulation_probabilities(simulations):

    columns = [
        c for c in simulations
        if c.startswith("mc_prob_")
    ]

    assert len(columns) == 4

    for column in columns:
        assert simulations[column].between(0, 1).all()


def test_monte_carlo_standard_error(simulations):

    columns = [
        c for c in simulations
        if c.startswith("mc_se_")
    ]

    for column in columns:

        assert simulations[column].between(
            0, 0.00500001
        ).all()


def test_register_count(register):
    assert len(register) == 20


def test_register_unique_ids(register):
    assert register["forecast_id"].is_unique


def test_register_occupations(register):
    assert register["occupation_code"].nunique() == 10


def test_register_outcome_balance(register):

    assert register.groupby(
        "outcome"
    ).size().eq(10).all()


def test_register_probabilities(register):
    assert register["probability"].between(0, 1).all()


def test_register_open_status(register):
    assert register["status"].eq("open").all()


def test_register_unresolved_scores(register):
    assert register["actual_outcome"].isna().all()
    assert register["brier_score"].isna().all()


def test_register_target(register):
    assert register["target_year"].eq(2028).all()


def test_register_thresholds(register):

    employment = register["outcome"].eq("employment")

    expected = register["baseline_value"] * np.where(
        employment, 1.05, 0.95
    )

    np.testing.assert_allclose(
        register["threshold_value"],
        expected
    )
