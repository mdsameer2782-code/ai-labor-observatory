from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.statistical_analysis import (
    build_growth_dataset,
    correlation_analysis,
    quartile_analysis,
    group_comparisons,
    EXPOSURES,
    OUTCOMES
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def growth():

    panel = pd.read_parquet(
        ROOT / "data/processed/balanced_research_panel.parquet"
    )

    return build_growth_dataset(panel)


def test_sample_size(growth):
    assert len(growth) == 571


def test_unique_occupations(growth):
    assert growth["occupation_code"].is_unique


def test_exposure_completeness(growth):
    assert growth[EXPOSURES].notna().all().all()


def test_finite_growth(growth):

    for outcome in OUTCOMES:
        assert np.isfinite(
            growth[outcome].dropna()
        ).all()


def test_employment_growth_calculation(growth):

    sample = growth.dropna(
        subset=["employment_growth_pct"]
    )

    expected = (
        sample["employment_2025"]
        / sample["employment_2014"] - 1
    ) * 100

    np.testing.assert_allclose(
        sample["employment_growth_pct"],
        expected
    )


def test_wage_growth_calculation(growth):

    sample = growth.dropna(
        subset=["real_wage_growth_pct"]
    )

    expected = (
        sample["real_wage_2025"]
        / sample["real_wage_2014"] - 1
    ) * 100

    np.testing.assert_allclose(
        sample["real_wage_growth_pct"],
        expected
    )


def test_correlation_count(growth):
    assert len(correlation_analysis(growth)) == 6


def test_correlation_bounds(growth):

    result = correlation_analysis(growth)

    assert result["pearson_r"].between(-1, 1).all()
    assert result["spearman_rho"].between(-1, 1).all()


def test_adjusted_p_values(growth):

    result = correlation_analysis(growth)

    for method in ["pearson", "spearman"]:

        raw = result[f"{method}_p"]
        adjusted = result[f"{method}_p_adjusted"]

        assert adjusted.between(0, 1).all()
        assert (adjusted >= raw).all()


def test_quartile_count(growth):
    assert len(quartile_analysis(growth)) == 24


def test_quartile_sample_coverage(growth):

    result = quartile_analysis(growth)

    for exposure in EXPOSURES:

        for outcome in OUTCOMES:

            sample = result[
                result["exposure"].eq(exposure)
                & result["outcome"].eq(outcome)
            ]

            assert sample["sample_size"].sum() == (
                growth[outcome].notna().sum()
            )


def test_group_comparison_count(growth):
    assert len(group_comparisons(growth)) == 6


def test_group_comparison_p_values(growth):

    result = group_comparisons(growth)

    for method in ["welch", "mann_whitney"]:

        assert result[
            f"{method}_p_adjusted"
        ].between(0, 1).all()

        assert (
            result[f"{method}_p_adjusted"]
            >= result[f"{method}_p"]
        ).all()


def test_effect_size_bounds(growth):

    result = group_comparisons(growth)

    assert result["rank_biserial"].between(-1, 1).all()
