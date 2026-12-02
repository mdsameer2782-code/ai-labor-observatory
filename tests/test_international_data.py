from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    return pd.read_parquet(
        ROOT / "data/processed/international_labor_indicators.parquet"
    )


def test_country_coverage(data):
    assert set(data["country_code"]) == {
        "USA", "IND", "GBR", "DEU"
    }


def test_year_coverage(data):
    assert set(data["year"]) == set(range(2014, 2026))


def test_indicator_coverage(data):
    assert set(data["indicator"]) == {
        "unemployment_rate",
        "youth_unemployment_rate",
        "employment_population_ratio"
    }


def test_unique_observations(data):
    assert not data.duplicated([
        "country_code", "year", "indicator"
    ]).any()


def test_complete_observations(data):
    assert len(data) == 144
    assert data["value"].notna().all()


def test_percentage_ranges(data):
    assert data["value"].between(0, 100).all()


def test_balanced_coverage(data):
    counts = data.groupby([
        "country_code", "indicator"
    ])["year"].nunique()

    assert len(counts) == 12
    assert counts.eq(12).all()
