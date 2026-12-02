import pandas as pd
import pytest

from src.ai_exposure_processing import (
    clean_exposure_dataset,
    combine_exposure_datasets
)


def make_sample():

    return pd.DataFrame({
        "SOC Code": ["11-1011", "11-1021"],
        "Occupation Title": [
            "Chief Executives",
            "General and Operations Managers"
        ],
        "AIOE": [1.3, -0.5]
    })


def clean(sample=None, target="ai_exposure_score"):

    if sample is None:
        sample = make_sample()

    return clean_exposure_dataset(
        sample, "AIOE", target
    )


def test_valid_exposure_dataset():

    result = clean()

    assert len(result) == 2
    assert "ai_exposure_score" in result.columns


def test_negative_scores_preserved():

    result = clean()

    assert result.iloc[1]["ai_exposure_score"] == -0.5


def test_duplicate_codes_rejected():

    sample = make_sample()

    sample.loc[1, "SOC Code"] = "11-1011"

    with pytest.raises(ValueError, match="Duplicate"):
        clean(sample)


def test_missing_score_rejected():

    sample = make_sample()
    sample.loc[0, "AIOE"] = None

    with pytest.raises(ValueError, match="Missing"):
        clean(sample)


def test_invalid_soc_code_rejected():

    sample = make_sample()
    sample.loc[0, "SOC Code"] = "INVALID"

    with pytest.raises(ValueError, match="Invalid"):
        clean(sample)


def test_infinite_score_rejected():

    sample = make_sample()
    sample.loc[0, "AIOE"] = float("inf")

    with pytest.raises(ValueError, match="Non-finite"):
        clean(sample)


def test_missing_column_rejected():

    sample = make_sample().drop(columns=["AIOE"])

    with pytest.raises(ValueError, match="Missing"):
        clean(sample)


def test_combining_three_exposure_measures():

    general = clean()

    language = clean(
        target="language_modeling_exposure_score"
    )

    image = clean(
        target="image_generation_exposure_score"
    )

    result = combine_exposure_datasets(
        [general, language, image]
    )

    assert result.shape == (2, 5)


def test_mismatched_coverage_rejected():

    general = clean()

    language = clean(
        target="language_modeling_exposure_score"
    ).iloc[:1]

    with pytest.raises(ValueError, match="coverage"):
        combine_exposure_datasets(
            [general, language]
        )


def test_mismatched_titles_rejected():

    general = clean()

    language = clean(
        target="language_modeling_exposure_score"
    )

    language.loc[0, "occupation_title"] = "Different Title"

    with pytest.raises(ValueError, match="titles"):
        combine_exposure_datasets(
            [general, language]
        )


def test_original_dataframe_preserved():

    sample = make_sample()
    original = sample.copy(deep=True)

    clean(sample)

    pd.testing.assert_frame_equal(sample, original)
