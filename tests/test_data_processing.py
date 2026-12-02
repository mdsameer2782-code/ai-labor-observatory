from pathlib import Path

import pandas as pd
import pytest

from src.data_processing import (
    clean_numeric,
    extract_year,
    clean_oews_dataset,
    COLUMN_MAPPING,
)


def make_sample():
    row = {column: 100 for column in COLUMN_MAPPING}

    row.update({
        "AREA": 99,
        "NAICS": 0,
        "OWN_CODE": 1235,
        "OCC_CODE": "15-1252",
        "OCC_TITLE": "Software Developers",
        "O_GROUP": "detailed",
        "TOT_EMP": 1000,
        "A_MEAN": 120000,
        "A_MEDIAN": "#",
    })

    return pd.DataFrame([row])


def test_clean_numeric():
    values = pd.Series(["1,000", "25.5", "#", "*", None])

    result = clean_numeric(values)

    assert result.iloc[0] == 1000
    assert result.iloc[1] == 25.5
    assert result.iloc[2:].isna().all()


def test_extract_year():
    assert extract_year(Path("oews_2024.zip")) == 2024


def test_invalid_filename():
    with pytest.raises(ValueError):
        extract_year(Path("invalid.zip"))


def test_clean_detailed_occupation():
    result = clean_oews_dataset(make_sample(), 2024)

    assert len(result) == 1
    assert result.iloc[0]["occupation_code"] == "15-1252"
    assert result.iloc[0]["employment"] == 1000
    assert result.iloc[0]["year"] == 2024


def test_suppression_preserved():
    result = clean_oews_dataset(make_sample(), 2024)

    assert pd.isna(result.iloc[0]["annual_median_wage"])
    assert result.iloc[0]["annual_median_wage_raw"] == "#"


def test_exclude_aggregate_occupations():
    detailed = make_sample()

    aggregate = detailed.copy()
    aggregate["OCC_CODE"] = "15-0000"
    aggregate["O_GROUP"] = "major"

    combined = pd.concat(
        [detailed, aggregate], ignore_index=True
    )

    result = clean_oews_dataset(combined, 2024)

    assert len(result) == 1
    assert result.iloc[0]["occupation_group"] == "detailed"


def test_duplicate_occupation_rejected():
    sample = make_sample()

    duplicated = pd.concat(
        [sample, sample], ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        clean_oews_dataset(duplicated, 2024)


def test_negative_employment_rejected():
    sample = make_sample()
    sample["TOT_EMP"] = -100

    with pytest.raises(ValueError, match="Negative"):
        clean_oews_dataset(sample, 2024)


def test_missing_column_rejected():
    sample = make_sample().drop(columns=["TOT_EMP"])

    with pytest.raises(ValueError, match="Missing columns"):
        clean_oews_dataset(sample, 2024)


def test_invalid_occupation_code_rejected():
    sample = make_sample()
    sample["OCC_CODE"] = "INVALID"

    with pytest.raises(ValueError, match="Invalid occupation"):
        clean_oews_dataset(sample, 2024)
