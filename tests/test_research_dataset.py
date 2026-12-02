from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def panel():
    return pd.read_parquet(
        ROOT / "data/processed/balanced_research_panel.parquet"
    )


def test_expected_years(panel):
    assert set(panel["year"]) == set(range(2014, 2026))


def test_unique_occupation_year(panel):
    assert not panel.duplicated(
        ["occupation_code", "year"]
    ).any()


def test_balanced_coverage(panel):
    assert panel.groupby(
        "occupation_code"
    )["year"].nunique().eq(12).all()


def test_exposure_values(panel):
    columns = [
        "ai_exposure_score",
        "language_modeling_exposure_score",
        "image_generation_exposure_score"
    ]
    assert np.isfinite(panel[columns]).all().all()


def test_exposure_constant_by_occupation(panel):
    columns = [
        "ai_exposure_score",
        "language_modeling_exposure_score",
        "image_generation_exposure_score"
    ]
    assert panel.groupby(
        "occupation_code"
    )[columns].nunique().eq(1).all().all()


def test_positive_inflation_factor(panel):
    assert np.isfinite(panel["inflation_factor"]).all()
    assert panel["inflation_factor"].gt(0).all()


def test_base_year_wages(panel):
    base = panel[panel["year"] == 2025]

    assert np.allclose(
        base["annual_mean_wage"],
        base["real_annual_mean_wage"],
        equal_nan=True
    )


def test_nonnegative_employment(panel):
    assert panel["employment"].dropna().ge(0).all()


def test_real_wage_calculation(panel):
    expected = (
        panel["annual_median_wage"]
        * panel["inflation_factor"]
    )

    assert np.allclose(
        expected,
        panel["real_annual_median_wage"],
        equal_nan=True
    )


def test_classification_screening(panel):
    assert panel["crosswalk_candidate"].all()
    assert panel["exposure_title_match"].all()
    assert panel["included"].all()
