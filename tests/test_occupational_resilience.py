from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.occupational_resilience import (
    prepare_data,
    screen_features,
    analyze_features,
    MIN_COVERAGE,
    MIN_SAMPLE
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prepared():

    growth = pd.read_parquet(
        ROOT / "data/processed/statistical_growth_dataset.parquet"
    )

    onet = pd.read_parquet(
        ROOT / "data/processed/onet_research_cross_section.parquet"
    )

    return prepare_data(growth, onet)


@pytest.fixture(scope="module")
def screening(prepared):
    return screen_features(*prepared)


@pytest.fixture(scope="module")
def results(prepared, screening):
    return analyze_features(prepared[0], screening)


def test_occupation_count(prepared):
    assert len(prepared[0]) == 571


def test_unique_occupations(prepared):
    assert prepared[0]["occupation_code"].is_unique


def test_feature_count(prepared):
    assert len(prepared[1]) == 218


def test_screening_count(screening):
    assert len(screening) == 218


def test_coverage_bounds(screening):
    assert screening["coverage"].between(0, 1).all()


def test_eligible_coverage(screening):

    eligible = screening.loc[screening["eligible"]]

    assert eligible["coverage"].ge(MIN_COVERAGE).all()
    assert eligible["unique_values"].gt(1).all()


def test_minimum_sample(results):
    assert results["sample_size"].ge(MIN_SAMPLE).all()


def test_unique_models(results):

    assert not results.duplicated([
        "feature", "outcome"
    ]).any()


def test_finite_coefficients(results):
    assert np.isfinite(results["coefficient"]).all()


def test_correlation_bounds(results):
    assert results["spearman_rho"].between(-1, 1).all()


def test_standard_errors(results):
    assert results["robust_se"].gt(0).all()


def test_adjusted_p_values(results):

    for column in [
        "spearman_p",
        "robust_p",
        "clustered_p"
    ]:

        valid = results[column].notna()

        adjusted = results.loc[
            valid, f"{column}_fdr"
        ]

        raw = results.loc[valid, column]

        assert adjusted.between(0, 1).all()
        assert (adjusted >= raw - 1e-12).all()


def test_confidence_intervals(results):

    assert (
        results["ci_lower"] <= results["coefficient"]
    ).all()

    assert (
        results["ci_upper"] >= results["coefficient"]
    ).all()
