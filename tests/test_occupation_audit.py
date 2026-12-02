import pandas as pd

from src.occupation_audit import (
    audit_occupations,
    audit_numeric_markers,
)


def make_panel():
    return pd.DataFrame({
        "occupation_code": ["15-1252"] * 5,
        "occupation_title": ["Software Developers"] * 5,
        "year": [2021, 2022, 2023, 2024, 2025],
    })


def test_complete_coverage():

    result = audit_occupations(make_panel())

    assert bool(result.iloc[0]["complete_coverage"])
    assert result.iloc[0]["years_available"] == 5


def test_missing_year():

    panel = make_panel().iloc[:-1]

    result = audit_occupations(panel)

    assert not bool(result.iloc[0]["complete_coverage"])
    assert result.iloc[0]["missing_years"] == "2025"


def test_title_change():

    panel = make_panel()

    panel.loc[4, "occupation_title"] = "Changed Title"

    result = audit_occupations(panel)

    assert bool(result.iloc[0]["title_changed"])
    assert result.iloc[0]["title_count"] == 2


def test_review_required():

    panel = make_panel().iloc[:-1]

    result = audit_occupations(panel)

    assert bool(result.iloc[0]["requires_review"])


def test_numeric_markers():

    panel = pd.DataFrame({
        "annual_mean_wage_raw": [
            "100000", "#", "*", "#", None
        ]
    })

    result = audit_numeric_markers(panel)

    counts = dict(zip(result["marker"], result["count"]))

    assert counts["#"] == 2
    assert counts["*"] == 1


def test_numeric_values_not_markers():

    panel = pd.DataFrame({
        "employment_raw": ["1000", "2,000", "3000"]
    })

    result = audit_numeric_markers(panel)

    assert result.empty
