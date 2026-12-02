from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

EXPECTED_YEARS = set(range(2021, 2026))


def audit_occupations(panel):
    """Audit occupation coverage and title consistency."""

    records = []

    for code, group in panel.groupby("occupation_code"):

        years = set(group["year"].astype(int))

        titles = sorted(
            group["occupation_title"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        missing_years = sorted(EXPECTED_YEARS - years)

        records.append({
            "occupation_code": code,
            "occupation_titles": " | ".join(titles),
            "years_available": len(years),
            "first_year": min(years),
            "last_year": max(years),
            "missing_years": ",".join(
                map(str, missing_years)
            ),
            "title_count": len(titles),
            "title_changed": len(titles) > 1,
            "complete_coverage": EXPECTED_YEARS.issubset(years),
            "requires_review": (
                bool(missing_years) or len(titles) != 1
            ),
        })

    return pd.DataFrame(records)


def audit_numeric_markers(panel):
    """Identify nonnumeric source values."""

    records = []

    raw_columns = [
        column for column in panel.columns
        if column.endswith("_raw")
    ]

    for column in raw_columns:

        values = panel[column].astype("string").str.strip()

        numeric = pd.to_numeric(
            values.str.replace(",", "", regex=False),
            errors="coerce"
        )

        markers = values[
            values.notna() & numeric.isna()
        ]

        for marker, count in markers.value_counts().items():

            records.append({
                "column": column,
                "marker": marker,
                "count": int(count),
            })

    return pd.DataFrame(
        records,
        columns=["column", "marker", "count"]
    )


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(
        PROCESSED_DIR / "occupational_panel.parquet"
    )

    if panel.duplicated(
        ["occupation_code", "year"]
    ).any():
        raise ValueError("Duplicate occupation-year records")

    audit = audit_occupations(panel)

    markers = audit_numeric_markers(panel)

    audit.to_csv(
        REPORTS_DIR / "occupation_classification_audit.csv",
        index=False
    )

    markers.to_csv(
        REPORTS_DIR / "numeric_marker_audit.csv",
        index=False
    )

    review = audit[audit["requires_review"]].copy()

    review.to_csv(
        REPORTS_DIR / "occupations_requiring_review.csv",
        index=False
    )

    print("\nOCCUPATIONAL CLASSIFICATION AUDIT")

    print(f"Unique occupation codes: {len(audit)}")

    print(
        "Complete five-year coverage:",
        int(audit["complete_coverage"].sum())
    )

    print(
        "Incomplete coverage:",
        int((~audit["complete_coverage"]).sum())
    )

    print(
        "Occupation title changes:",
        int(audit["title_changed"].sum())
    )

    print(
        "Occupations requiring review:",
        len(review)
    )

    print("\nOCCUPATIONS REQUIRING REVIEW")

    if review.empty:
        print("No coverage or title issues detected.")
    else:
        print(review.to_string(index=False))

    print("\nNUMERIC MARKERS")

    if markers.empty:
        print("No nonnumeric markers detected.")
    else:
        print(markers.to_string(index=False))

    print("\nAudit completed successfully.")


if __name__ == "__main__":
    main()
