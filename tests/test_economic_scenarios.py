from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.economic_scenarios import (
    employment_multiplier,
    SCENARIOS
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results():

    return pd.read_parquet(
        ROOT / "data/processed/economic_scenario_forecasts.parquet"
    )


def test_zero_adoption():

    result = employment_multiplier(
        0.8, 0, 0.3, 1.5, 0.1
    )

    assert result == 1


def test_zero_exposure():

    result = employment_multiplier(
        0, 0.8, 0.3, 1.5, 0.1
    )

    assert result == 1


def test_unit_elasticity():

    result = employment_multiplier(
        0.8, 0.8, 0.3, 1, 0
    )

    assert np.isclose(result, 1)


def test_augmentation():

    result = employment_multiplier(
        0.8, 0.6, 0.25, 1.5, 0
    )

    assert result > 1


def test_displacement():

    result = employment_multiplier(
        0.8, 0.8, 0.3, 0.5, 0.15
    )

    assert result < 1


def test_invalid_exposure():

    with pytest.raises(ValueError):

        employment_multiplier(
            1.5, 0.8, 0.3, 0.5, 0.15
        )


def test_scenario_count(results):

    assert set(results["scenario"]) == set(SCENARIOS)


def test_record_count(results):

    assert len(results) == 11420


def test_occupation_count(results):

    assert results["occupation_code"].nunique() == 571


def test_unique_scenario_records(results):

    assert not results.duplicated([
        "occupation_code",
        "target_year",
        "scenario"
    ]).any()


def test_positive_employment(results):

    assert np.isfinite(
        results["scenario_employment"]
    ).all()

    assert results["scenario_employment"].gt(0).all()


def test_baseline_consistency(results):

    baseline = results.loc[
        results["scenario"].eq("baseline")
    ]

    np.testing.assert_allclose(
        baseline["scenario_employment"],
        baseline["prediction"]
    )


def test_adoption_bounds(results):

    assert results[
        "adoption_intensity"
    ].between(0, 1).all()


def test_adoption_terminal_values(results):

    terminal = results.loc[
        results["target_year"].eq(2030)
    ]

    for name, parameters in SCENARIOS.items():

        sample = terminal.loc[
            terminal["scenario"].eq(name)
        ]

        np.testing.assert_allclose(
            sample["adoption_intensity"],
            parameters["adoption"]
        )


def test_employment_difference(results):

    np.testing.assert_allclose(
        results["employment_difference"],
        results["scenario_employment"]
        - results["prediction"]
    )


def test_displacement_scenario_direction(results):

    sample = results.loc[
        results["scenario"].eq("displacement_led")
    ]

    assert sample[
        "employment_difference"
    ].le(0).all()


def test_augmentation_scenario_direction(results):

    sample = results.loc[
        results["scenario"].eq("augmentation_led")
    ]

    assert sample[
        "employment_difference"
    ].ge(0).all()


def test_summary_reconciliation(results):

    summary = pd.read_csv(
        ROOT / "reports/economic_scenario_summary.csv"
    )

    expected = results.groupby([
        "scenario", "target_year"
    ])["scenario_employment"].sum().sort_index()

    actual = summary.set_index([
        "scenario", "target_year"
    ])["scenario_employment"].sort_index()

    np.testing.assert_allclose(
        actual.to_numpy(),
        expected.to_numpy()
    )
