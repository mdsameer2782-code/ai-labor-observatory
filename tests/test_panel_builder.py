import pandas as pd
import pytest

from src.panel_builder import build_balanced_panel


def make_panel():

    return pd.DataFrame({
        "occupation_code": ["15-1252"] * 5 + ["11-1031"] * 4,
        "year": [
            2021, 2022, 2023, 2024, 2025,
            2021, 2022, 2023, 2024
        ],
        "employment": [100] * 9
    })


def test_balanced_panel():

    result = build_balanced_panel(make_panel())

    assert len(result) == 5
    assert result["occupation_code"].nunique() == 1


def test_incomplete_occupation_excluded():

    result = build_balanced_panel(make_panel())

    assert "11-1031" not in result["occupation_code"].values


def test_duplicate_records_rejected():

    panel = make_panel()

    panel = pd.concat(
        [panel, panel.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate"):
        build_balanced_panel(panel)


def test_empty_balanced_panel_rejected():

    panel = make_panel().iloc[:3]

    with pytest.raises(ValueError, match="No occupations"):
        build_balanced_panel(panel)


def test_original_panel_preserved():

    panel = make_panel()
    original = panel.copy(deep=True)

    build_balanced_panel(panel)

    pd.testing.assert_frame_equal(panel, original)
