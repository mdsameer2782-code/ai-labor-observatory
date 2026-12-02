from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.economic_models import (
    prepare_regression_data,
    fit_regressions,
    EXPOSURES,
    OUTCOMES
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prepared():

    df = pd.read_parquet(
        ROOT / "data/processed/statistical_growth_dataset.parquet"
    )

    return prepare_regression_data(df)


@pytest.fixture(scope="module")
def results(prepared):
    return fit_regressions(prepared)


def test_sample_integrity(prepared):
    assert len(prepared) == 571
    assert prepared["occupation_code"].is_unique


def test_standardized_exposures(prepared):

    for exposure in EXPOSURES:

        values = prepared[f"z_{exposure}"]

        assert abs(values.mean()) < 1e-10
        assert np.isclose(values.std(ddof=0), 1)


def test_model_count(results):
    assert len(results) == 24


def test_model_specifications(results):
    assert set(results["model"]) == {
        "M1", "M2", "M3", "M4"
    }


def test_unique_models(results):

    assert not results.duplicated([
        "model", "exposure", "outcome"
    ]).any()


def test_finite_coefficients(results):
    assert np.isfinite(results["coefficient"]).all()


def test_positive_standard_errors(results):
    assert results["robust_se"].gt(0).all()
    assert results["clustered_se"].gt(0).all()


def test_p_value_bounds(results):

    for column in [
        "p_value",
        "p_value_adjusted",
        "clustered_p",
        "clustered_p_adjusted"
    ]:

        assert results[column].between(0, 1).all()


def test_confidence_intervals(results):

    assert (
        results["ci_lower"]
        <= results["coefficient"]
    ).all()

    assert (
        results["ci_upper"]
        >= results["coefficient"]
    ).all()


def test_r_squared_bounds(results):
    assert results["r_squared"].between(0, 1).all()


def test_common_sample(results):

    counts = results.groupby([
        "exposure", "outcome"
    ])["sample_size"].nunique()

    assert counts.eq(1).all()


def test_nested_model_fit(results):

    for _, group in results.groupby([
        "exposure", "outcome"
    ]):

        values = group.sort_values(
            "model"
        )["r_squared"].to_numpy()

        assert (np.diff(values) >= -1e-10).all()


def test_multiple_testing_correction(results):

    assert (
        results["p_value_adjusted"]
        >= results["p_value"]
    ).all()

    assert (
        results["clustered_p_adjusted"]
        >= results["clustered_p"]
    ).all()
