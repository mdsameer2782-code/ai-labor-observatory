import pandas as pd
import pytest

from src.historical_processing import (
    standardize_historical_schema
)


def make_legacy_sample():

    return pd.DataFrame({
        "OCC_CODE": ["11-1011"],
        "OCC_TITLE": ["Chief Executives"],
        "OCC_GROUP": ["detailed"],
        "TOT_EMP": [1000]
    })


def test_legacy_group_column_renamed():

    result = standardize_historical_schema(
        make_legacy_sample(), 2014
    )

    assert "O_GROUP" in result.columns
    assert "OCC_GROUP" not in result.columns


def test_legacy_scope_identifiers():

    result = standardize_historical_schema(
        make_legacy_sample(), 2015
    )

    assert result.iloc[0]["AREA"] == 99
    assert result.iloc[0]["NAICS"] == 0
    assert result.iloc[0]["OWN_CODE"] == 1235


def test_modern_historical_schema():

    sample = make_legacy_sample().rename(
        columns={"OCC_GROUP": "O_GROUP"}
    )

    sample["AREA"] = 99
    sample["NAICS"] = 0
    sample["OWN_CODE"] = 1235

    result = standardize_historical_schema(
        sample, 2020
    )

    pd.testing.assert_frame_equal(result, sample)


def test_missing_group_rejected():

    sample = make_legacy_sample().drop(
        columns=["OCC_GROUP"]
    )

    with pytest.raises(ValueError):
        standardize_historical_schema(sample, 2014)


def test_missing_required_column_rejected():

    sample = make_legacy_sample().drop(
        columns=["TOT_EMP"]
    )

    with pytest.raises(ValueError, match="Missing"):
        standardize_historical_schema(sample, 2014)


def test_unsupported_year_rejected():

    with pytest.raises(ValueError, match="Unsupported"):
        standardize_historical_schema(
            make_legacy_sample(), 2025
        )


def test_original_dataframe_preserved():

    sample = make_legacy_sample()
    original = sample.copy(deep=True)

    standardize_historical_schema(sample, 2014)

    pd.testing.assert_frame_equal(sample, original)
