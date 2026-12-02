from pathlib import Path
import numpy as np
import pandas as pd

from src.ai_exposure_processing import normalize_title

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

YEARS = set(range(2014, 2026))


def load_crosswalk():

    df = pd.read_excel(
        RAW / "crosswalk" / "soc_2010_to_2018.xlsx",
        sheet_name="Sorted by 2010",
        header=8,
        dtype=str
    )

    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "2010 SOC Code": "code_2010",
        "2010 SOC Title": "title_2010",
        "2018 SOC Code": "code_2018",
        "2018 SOC Title": "title_2018"
    })

    columns = [
        "code_2010", "title_2010",
        "code_2018", "title_2018"
    ]

    df = df[columns].dropna().copy()

    for column in columns:
        df[column] = df[column].str.strip()

    df = df[
        df["code_2010"].str.fullmatch(r"\d{2}-\d{4}")
        & df["code_2018"].str.fullmatch(r"\d{2}-\d{4}")
    ].drop_duplicates()

    if df.empty:
        raise ValueError("No valid SOC mappings")

    forward = df.groupby("code_2010")["code_2018"].transform("nunique")
    reverse = df.groupby("code_2018")["code_2010"].transform("nunique")

    df["one_to_one"] = (forward == 1) & (reverse == 1)

    df["same_code"] = df["code_2010"] == df["code_2018"]

    df["same_title"] = (
        df["title_2010"].map(normalize_title)
        == df["title_2018"].map(normalize_title)
    )

    df["conservative_candidate"] = (
        df["one_to_one"]
        & df["same_code"]
        & df["same_title"]
    )

    df.to_csv(
        REPORTS / "soc_crosswalk_audit.csv",
        index=False
    )

    stable = df[df["conservative_candidate"]].copy()

    print("Crosswalk mappings:", len(df))
    print("Conservative SOC candidates:",
          stable["code_2010"].nunique())

    return stable


def load_cpi():

    cpi = pd.read_csv(
        RAW / "economic" / "cpi_u.csv"
    )

    cpi["observation_date"] = pd.to_datetime(
        cpi["observation_date"],
        errors="raise"
    )

    cpi["CPIAUCNS"] = pd.to_numeric(
        cpi["CPIAUCNS"],
        errors="coerce"
    )

    cpi = cpi[
        cpi["observation_date"].dt.month == 5
    ].copy()

    cpi["year"] = cpi["observation_date"].dt.year

    cpi = cpi[cpi["year"].isin(YEARS)]

    if set(cpi["year"]) != YEARS:
        raise ValueError("Missing required May CPI years")

    if cpi["year"].duplicated().any():
        raise ValueError("Duplicate CPI years")

    if (
        not np.isfinite(cpi["CPIAUCNS"]).all()
        or (cpi["CPIAUCNS"] <= 0).any()
    ):
        raise ValueError("Invalid May CPI values")

    base = cpi.loc[
        cpi["year"] == 2025, "CPIAUCNS"
    ].iloc[0]

    cpi["inflation_factor"] = base / cpi["CPIAUCNS"]

    print("\nMay CPI observations:", len(cpi))
    print("2025 base CPI:", base)

    return cpi[
        ["year", "CPIAUCNS", "inflation_factor"]
    ]


def build_dataset():

    REPORTS.mkdir(parents=True, exist_ok=True)

    crosswalk = load_crosswalk()
    cpi = load_cpi()

    historical = pd.read_parquet(
        PROCESSED / "historical_occupational_panel.parquet"
    )

    recent = pd.read_parquet(
        PROCESSED / "occupational_panel.parquet"
    )

    exposure = pd.read_parquet(
        PROCESSED / "ai_exposure_scores.parquet"
    )

    panel = pd.concat(
        [historical, recent],
        ignore_index=True
    )

    if panel.duplicated(
        ["occupation_code", "year"]
    ).any():
        raise ValueError("Duplicate occupation-year records")

    if set(panel["year"]) != YEARS:
        raise ValueError("Unexpected panel years")

    stable_codes = set(crosswalk["code_2010"])

    panel["crosswalk_candidate"] = (
        panel["occupation_code"].isin(stable_codes)
    )

    exposure = exposure.rename(columns={
        "occupation_title": "exposure_occupation_title"
    })

    panel = panel.merge(
        exposure,
        on="occupation_code",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    panel["exposure_code_match"] = panel["_merge"].eq("both")

    panel["exposure_title_match"] = (
        panel["exposure_code_match"]
        & (
            panel["occupation_title"].map(normalize_title)
            == panel["exposure_occupation_title"].map(normalize_title)
        )
    )

    panel = panel.drop(columns="_merge")

    panel["included"] = (
        panel["crosswalk_candidate"]
        & panel["exposure_title_match"]
    )

    panel = panel.merge(
        cpi,
        on="year",
        how="left",
        validate="many_to_one"
    )

    for column in [
        "annual_mean_wage",
        "annual_median_wage",
        "hourly_mean_wage",
        "hourly_median_wage"
    ]:

        panel[f"real_{column}"] = (
            panel[column] * panel["inflation_factor"]
        )

    panel.to_parquet(
        PROCESSED / "integrated_occupational_inventory.parquet",
        index=False
    )

    excluded = panel.loc[~panel["included"]].copy()

    excluded.to_csv(
        REPORTS / "research_sample_exclusions.csv",
        index=False
    )

    sample = panel.loc[panel["included"]].copy()

    if sample.empty:
        raise ValueError("Empty research sample")

    coverage = sample.groupby(
        "occupation_code"
    )["year"].agg(set)

    complete_codes = coverage[
        coverage.map(lambda years: years == YEARS)
    ].index

    balanced = sample[
        sample["occupation_code"].isin(complete_codes)
    ].copy()

    if balanced.empty:
        raise ValueError("Empty balanced research sample")

    for df in [sample, balanced]:

        df.sort_values(
            ["occupation_code", "year"],
            inplace=True
        )

        df.reset_index(drop=True, inplace=True)

        scores = [
            "ai_exposure_score",
            "language_modeling_exposure_score",
            "image_generation_exposure_score"
        ]

        if not np.isfinite(df[scores]).all().all():
            raise ValueError("Invalid exposure scores")

        base_year = df[df["year"] == 2025]

        if not np.allclose(
            base_year["inflation_factor"], 1.0
        ):
            raise ValueError("Invalid CPI base year")

    sample.to_csv(
        PROCESSED / "research_panel.csv",
        index=False
    )

    sample.to_parquet(
        PROCESSED / "research_panel.parquet",
        index=False
    )

    balanced.to_csv(
        PROCESSED / "balanced_research_panel.csv",
        index=False
    )

    balanced.to_parquet(
        PROCESSED / "balanced_research_panel.parquet",
        index=False
    )

    summary = panel.groupby("year").agg(
        original_observations=("occupation_code", "size"),
        retained_observations=("included", "sum")
    )

    summary["balanced_observations"] = (
        balanced.groupby("year").size()
    )

    summary["retention_pct"] = (
        100 * summary["retained_observations"]
        / summary["original_observations"]
    ).round(2)

    summary.to_csv(
        REPORTS / "research_sample_coverage.csv"
    )

    print("\nRESEARCH DATASET SUMMARY")
    print("Original observations:", len(panel))
    print("Retained observations:", len(sample))
    print("Excluded observations:", len(excluded))
    print("Retained occupations:", sample["occupation_code"].nunique())
    print("Balanced observations:", len(balanced))
    print("Balanced occupations:", len(complete_codes))

    print("\nAnnual coverage:")
    print(summary.to_string())

    print("\nMissing analytical values:")
    print(balanced[[
        "employment",
        "real_annual_mean_wage",
        "real_annual_median_wage",
        "ai_exposure_score",
        "language_modeling_exposure_score",
        "image_generation_exposure_score"
    ]].isna().sum().to_string())

    print("\nResearch datasets generated successfully.")


if __name__ == "__main__":
    build_dataset()
