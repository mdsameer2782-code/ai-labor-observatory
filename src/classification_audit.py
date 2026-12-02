from pathlib import Path
import pandas as pd

from src.ai_exposure_processing import normalize_title


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main():

    historical = pd.read_parquet(
        PROCESSED_DIR / "historical_occupational_panel.parquet"
    )

    recent = pd.read_parquet(
        PROCESSED_DIR / "occupational_panel.parquet"
    )

    exposure = pd.read_parquet(
        PROCESSED_DIR / "ai_exposure_scores.parquet"
    )

    inventory = pd.concat(
        [
            historical[
                ["occupation_code", "occupation_title", "year"]
            ],
            recent[
                ["occupation_code", "occupation_title", "year"]
            ]
        ],
        ignore_index=True
    )

    if inventory.duplicated(
        ["occupation_code", "year"]
    ).any():
        raise ValueError("Duplicate occupation-year records")

    exposure_titles = exposure[
        ["occupation_code", "occupation_title"]
    ].rename(columns={
        "occupation_title": "exposure_occupation_title"
    })

    audit = inventory.merge(
        exposure_titles,
        on="occupation_code",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    audit["code_match"] = audit["_merge"].eq("both")

    audit["title_match"] = (
        audit["code_match"]
        &
        (
            audit["occupation_title"].map(normalize_title)
            ==
            audit["exposure_occupation_title"].map(
                normalize_title
            )
        )
    )

    audit["match_status"] = "unmatched_code"

    audit.loc[
        audit["code_match"],
        "match_status"
    ] = "code_match_title_difference"

    audit.loc[
        audit["title_match"],
        "match_status"
    ] = "code_and_title_candidate"

    audit = audit.drop(columns=["_merge"])

    summary = (
        audit.groupby("year")
        .agg(
            occupations=("occupation_code", "size"),
            code_matches=("code_match", "sum"),
            code_title_matches=("title_match", "sum")
        )
        .reset_index()
    )

    summary["unmatched_codes"] = (
        summary["occupations"] - summary["code_matches"]
    )

    summary["title_differences"] = (
        summary["code_matches"]
        - summary["code_title_matches"]
    )

    summary["code_match_rate_pct"] = (
        100 * summary["code_matches"]
        / summary["occupations"]
    ).round(2)

    title_audit = (
        inventory.groupby("occupation_code")
        .agg(
            distinct_titles=("occupation_title", "nunique"),
            titles=(
                "occupation_title",
                lambda x: " | ".join(sorted(set(x)))
            ),
            first_year=("year", "min"),
            last_year=("year", "max"),
            years_observed=("year", "nunique")
        )
        .reset_index()
    )

    title_changes = title_audit[
        title_audit["distinct_titles"] > 1
    ]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    audit.to_csv(
        REPORTS_DIR / "soc_compatibility_audit.csv",
        index=False
    )

    summary.to_csv(
        REPORTS_DIR / "soc_match_summary.csv",
        index=False
    )

    title_changes.to_csv(
        REPORTS_DIR / "historical_title_changes.csv",
        index=False
    )

    audit.loc[
        audit["match_status"] != "code_and_title_candidate"
    ].to_csv(
        REPORTS_DIR / "soc_mapping_review.csv",
        index=False
    )

    print("SOC CLASSIFICATION COMPATIBILITY AUDIT")

    print(f"\nTotal observations: {len(inventory):,}")

    print(
        "Unique occupational codes:",
        inventory["occupation_code"].nunique()
    )

    print(
        "Codes with historical title differences:",
        len(title_changes)
    )

    print("\nAnnual exposure matching coverage:")
    print(summary.to_string(index=False))

    print("\nMatch status counts:")
    print(audit["match_status"].value_counts().to_string())

    print("\nClassification audit completed.")


if __name__ == "__main__":
    main()
