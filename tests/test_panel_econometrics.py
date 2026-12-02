from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.panel_econometrics import (
    prepare_panel,
    fit_panel_models,
    EXPOSURES
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def panel():

    df = pd.read_parquet(
        ROOT / "data/processed/balanced_research_panel.parquet"
    )

    return prepare_panel(df)


@pytest.fixture(scope="module")
def results(panel):
    return fit_panel_models(panel)


def test_panel_size(panel):
    assert len(panel) == 6852


def test_unique_panel_index(panel):
    assert panel.index.is_unique


def test_occupation_count(panel):
    assert panel.index.get_level_values(0).nunique() == 571


def test_year_coverage(panel):
    assert set(panel.index.get_level_values(1)) == set(
        range(2014, 2026)
    )


def test_post_indicator(panel):

    expected = (
        panel.index.get_level_values(1) >= 2023
    ).astype(int)

    np.testing.assert_array_equal(
        panel["post_2022"],
        expected
    )


def test_time_trend(panel):

    np.testing.assert_array_equal(
        panel["time_trend"],
        panel.index.get_level_values(1) - 2014
    )


def test_interaction_baseline(panel):

    baseline = panel.xs(2014, level="year")

    for exposure in EXPOSURES:

        assert baseline[
            f"{exposure}_trend"
        ].eq(0).all()

        assert baseline[
            f"{exposure}_post"
        ].eq(0).all()


def test_log_outcomes(panel):

    for column in ["log_employment", "log_real_wage"]:

        assert np.isfinite(
            panel[column].dropna()
        ).all()


def test_model_count(results):

    assert len(results[[
        "model", "exposure", "outcome"
    ]].drop_duplicates()) == 18


def test_coefficient_count(results):
    assert len(results) == 24


def test_finite_coefficients(results):
    assert np.isfinite(results["coefficient"]).all()


def test_standard_errors(results):
    assert results["standard_error"].gt(0).all()


def test_p_values(results):

    assert results["p_value"].between(0, 1).all()

    assert results[
        "p_value_adjusted"
    ].between(0, 1).all()


def test_multiple_testing(results):

    assert (
        results["p_value_adjusted"]
        >= results["p_value"]
    ).all()


def test_confidence_intervals(results):

    assert (
        results["ci_lower"]
        <= results["coefficient"]
    ).all()

    assert (
        results["ci_upper"]
        >= results["coefficient"]
    ).all()


def test_percentage_conversion(results):

    np.testing.assert_allclose(
        results["exact_percent_change"],
        100 * np.expm1(results["coefficient"])
    )
