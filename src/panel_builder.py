from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EXPECTED_YEARS = {2021, 2022, 2023, 2024, 2025}


def build_balanced_panel(panel):

    if panel.duplicated(["occupation_code", "year"]).any():
        raise ValueError("Duplicate occupation-year records")

    panel = panel[
        panel["year"].isin(EXPECTED_YEARS)
    ].copy()

    coverage = panel.groupby("occupation_code")["year"].agg(set)

    eligible_codes = coverage[
        coverage.apply(lambda years: years == EXPECTED_YEARS)
    ].index

    balanced = panel[
        panel["occupation_code"].isin(eligible_codes)
    ].copy()

    if balanced.empty:
        raise ValueError("No occupations with complete coverage")

    return balanced.sort_values(
        ["occupation_code", "year"]
    ).reset_index(drop=True)


def main():

    panel = pd.read_parquet(
        PROCESSED_DIR / "occupational_panel.parquet"
    )

    balanced = build_balanced_panel(panel)

    balanced.to_csv(
        PROCESSED_DIR / "balanced_occupational_panel.csv",
        index=False
    )

    balanced.to_parquet(
        PROCESSED_DIR / "balanced_occupational_panel.parquet",
        index=False
    )

    print("BALANCED OCCUPATIONAL PANEL")
    print(f"Original observations: {len(panel):,}")
    print(f"Balanced observations: {len(balanced):,}")
    print(f"Excluded observations: {len(panel) - len(balanced):,}")
    print(f"Unique occupations: {balanced['occupation_code'].nunique()}")
    print("\nObservations per year:")
    print(balanced.groupby("year").size().to_string())
    print("\nBalanced panel generated successfully.")


if __name__ == "__main__":
    main()
