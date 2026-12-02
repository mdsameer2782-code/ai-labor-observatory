from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"


@pytest.fixture(scope="module")
def temporal():
    return pd.read_parquet(
        PROCESSED / "strict_temporal_evaluation.parquet"
    )


@pytest.fixture(scope="module")
def probability():
    return pd.read_parquet(
        PROCESSED / "probability_benchmark_evaluation.parquet"
    )


@pytest.fixture(scope="module")
def sensitivity():
    return pd.read_csv(
        REPORTS / "economic_sensitivity_results.csv"
    )


def test_temporal_nonempty(temporal):
    assert not temporal.empty


def test_temporal_cutoff(temporal):
    assert temporal["forecast_origin"].ge(2022).all()


def test_training_cutoff(temporal):
    assert (
        temporal["training_end"]
        <= temporal["forecast_origin"]
    ).all()


def test_future_targets(temporal):
    assert (
        temporal["target_year"]
        > temporal["forecast_origin"]
    ).all()


def test_historical_targets(temporal):
    assert temporal["target_year"].le(2025).all()


def test_probability_nonempty(probability):
    assert not probability.empty


def test_probability_cutoff(probability):
    assert probability["forecast_origin"].ge(2022).all()


def test_benchmark_bounds(probability):
    assert probability[
        "benchmark_probability"
    ].between(0, 1).all()


def test_benchmark_sample_size(probability):
    assert probability[
        "benchmark_sample_size"
    ].ge(100).all()


def test_benchmark_brier(probability):
    expected = (
        probability["benchmark_probability"]
        - probability["actual_event"]
    ) ** 2

    np.testing.assert_allclose(
        probability["benchmark_brier"], expected
    )


def test_brier_skill_formula():
    metrics = pd.read_csv(
        REPORTS / "probability_benchmark_metrics.csv"
    )

    expected = (
        1 - metrics["model_brier"]
        / metrics["benchmark_brier"]
    )

    np.testing.assert_allclose(
        metrics["brier_skill_score"], expected
    )


def test_sensitivity_count(sensitivity):
    assert len(sensitivity) == 625


def test_unique_scenarios(sensitivity):
    assert not sensitivity.duplicated([
        "adoption",
        "productivity",
        "elasticity",
        "displacement"
    ]).any()


def test_positive_employment(sensitivity):
    assert sensitivity["scenario_employment"].gt(0).all()
    assert np.isfinite(
        sensitivity["scenario_employment"]
    ).all()


def test_zero_adoption(sensitivity):
    sample = sensitivity.loc[
        sensitivity["adoption"].eq(0)
    ]

    np.testing.assert_allclose(
        sample["employment_impact_pct"],
        0,
        atol=1e-10
    )


def test_neutral_elasticity(sensitivity):
    sample = sensitivity.loc[
        sensitivity["elasticity"].eq(1)
        & sensitivity["displacement"].eq(0)
    ]

    np.testing.assert_allclose(
        sample["employment_impact_pct"],
        0,
        atol=1e-10
    )


def test_occupation_reconciliation(sensitivity):
    total = (
        sensitivity["occupations_gaining"]
        + sensitivity["occupations_declining"]
        + sensitivity["occupations_unchanged"]
    )

    assert total.eq(sensitivity["occupations"]).all()


def test_impact_calculation(sensitivity):
    expected = (
        sensitivity["scenario_employment"]
        / sensitivity["baseline_employment"] - 1
    ) * 100

    np.testing.assert_allclose(
        sensitivity["employment_impact_pct"],
        expected,
        atol=1e-10
    )
