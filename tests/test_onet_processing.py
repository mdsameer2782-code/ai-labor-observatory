from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def features():
    return pd.read_parquet(
        ROOT / "data/processed/onet_occupational_features.parquet"
    )


@pytest.fixture(scope="module")
def integrated():
    return pd.read_parquet(
        ROOT / "data/processed/onet_research_cross_section.parquet"
    )


def test_features_not_empty(features):
    assert not features.empty


def test_unique_occupations(features):
    assert features["occupation_code"].is_unique


def test_valid_soc_codes(features):
    assert features["occupation_code"].str.fullmatch(
        r"\d{2}-\d{4}"
    ).all()


def test_integrated_unique_occupations(integrated):
    assert integrated["occupation_code"].is_unique


def test_complete_matching(integrated):

    panel = pd.read_parquet(
        ROOT / "data/processed/balanced_research_panel.parquet"
    )

    expected = set(
        panel.loc[
            panel["year"] == 2025,
            "occupation_code"
        ]
    )

    assert set(integrated["occupation_code"]) == expected


def test_title_matching(integrated):
    assert integrated["onet_title_match"].all()


def test_reference_year(integrated):
    assert integrated["year"].eq(2025).all()


def test_feature_ranges(features):

    prefixes = (
        "skill_", "ability_", "knowledge_",
        "activity_", "context_"
    )

    columns = [
        c for c in features.columns
        if c.startswith(prefixes)
    ]

    assert columns

    for column in columns:
        values = features[column].dropna()
        assert np.isfinite(values).all()
        assert values.between(1, 5).all()


def test_job_zone_range(features):

    values = features["onet_job_zone"].dropna()

    assert values.between(1, 5).all()
    assert (values % 1 == 0).all()


def test_task_counts(features):

    values = features[
        "onet_documented_task_count"
    ].dropna()

    assert (values >= 0).all()
    assert (values % 1 == 0).all()


def test_exposure_preserved(integrated):

    columns = [
        "ai_exposure_score",
        "language_modeling_exposure_score",
        "image_generation_exposure_score"
    ]

    original = pd.read_parquet(
        ROOT / "data/processed/balanced_research_panel.parquet"
    )

    original = original.loc[
        original["year"] == 2025
    ].set_index("occupation_code").sort_index()

    actual = integrated.set_index(
        "occupation_code"
    ).sort_index()

    for column in columns:

        assert column in actual.columns
        assert column in original.columns
        assert np.isfinite(actual[column]).all()

        pd.testing.assert_series_equal(
            original[column],
            actual[column],
            check_exact=True
        )
