from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd

from src.ai_exposure_processing import normalize_title
from src.data_collection import calculate_checksum

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/onet/db_30_0_excel.zip"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

SOURCES = {
    "Skills.xlsx": ("skill", "IM"),
    "Abilities.xlsx": ("ability", "IM"),
    "Knowledge.xlsx": ("knowledge", "IM"),
    "Work Activities.xlsx": ("activity", "IM"),
    "Work Context.xlsx": ("context", "CX")
}


def read_workbook(archive, filename):

    matches = [
        name for name in archive.namelist()
        if Path(name).name == filename
    ]

    if len(matches) != 1:
        raise ValueError(f"Invalid workbook match: {filename}")

    return pd.read_excel(
        BytesIO(archive.read(matches[0]))
    )


def standardize(df):

    df = df.copy()

    df["O*NET-SOC Code"] = (
        df["O*NET-SOC Code"].astype(str).str.strip()
    )

    df = df[
        df["O*NET-SOC Code"].str.fullmatch(
            r"\d{2}-\d{4}\.00"
        )
    ].copy()

    df["occupation_code"] = (
        df["O*NET-SOC Code"].str[:7]
    )

    return df


def build_features(df, prefix, scale):

    df = standardize(df)

    df = df[df["Scale ID"] == scale].copy()

    df = df[
        df["Recommend Suppress"].eq("N")
    ].copy()

    if "Not Relevant" in df.columns:
        df = df[~df["Not Relevant"].eq("Y")]

    df["Data Value"] = pd.to_numeric(
        df["Data Value"], errors="coerce"
    )

    df = df[np.isfinite(df["Data Value"])]

    df = df[df["Data Value"].between(1, 5)]

    if df.duplicated(
        ["occupation_code", "Element ID"]
    ).any():
        raise ValueError(f"Duplicate elements: {prefix}")

    df["feature"] = (
        prefix + "_" + df["Element ID"].astype(str)
    )

    mapping = df[[
        "feature", "Element ID",
        "Element Name", "Scale ID", "Scale Name"
    ]].drop_duplicates()

    wide = df.pivot(
        index="occupation_code",
        columns="feature",
        values="Data Value"
    ).reset_index()

    wide.columns.name = None

    return wide, mapping


def main():

    feature_maps = []

    with ZipFile(RAW) as archive:

        occupations = standardize(
            read_workbook(
                archive, "Occupation Data.xlsx"
            )
        )

        features = occupations[[
            "occupation_code", "Title"
        ]].rename(columns={
            "Title": "onet_occupation_title"
        })

        if features["occupation_code"].duplicated().any():
            raise ValueError("Duplicate O*NET occupations")

        for filename, (prefix, scale) in SOURCES.items():

            df = read_workbook(archive, filename)

            wide, mapping = build_features(
                df, prefix, scale
            )

            features = features.merge(
                wide,
                on="occupation_code",
                how="left",
                validate="one_to_one"
            )

            feature_maps.append(mapping)

            print(
                filename,
                "features:", len(wide.columns) - 1
            )

        zones = standardize(
            read_workbook(archive, "Job Zones.xlsx")
        )

        zones = zones[[
            "occupation_code", "Job Zone"
        ]].rename(columns={
            "Job Zone": "onet_job_zone"
        })

        features = features.merge(
            zones,
            on="occupation_code",
            how="left",
            validate="one_to_one"
        )

        tasks = standardize(
            read_workbook(
                archive, "Task Statements.xlsx"
            )
        )

        counts = tasks.groupby(
            "occupation_code"
        )["Task ID"].nunique().rename(
            "onet_documented_task_count"
        )

        features = features.merge(
            counts.reset_index(),
            on="occupation_code",
            how="left",
            validate="one_to_one"
        )

    features.to_parquet(
        PROCESSED / "onet_occupational_features.parquet",
        index=False
    )

    pd.concat(
        feature_maps,
        ignore_index=True
    ).to_csv(
        REPORTS / "onet_feature_dictionary.csv",
        index=False
    )

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    baseline = panel[
        panel["year"] == 2025
    ].copy()

    integrated = baseline.merge(
        features,
        on="occupation_code",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    integrated["onet_title_match"] = (
        integrated["_merge"].eq("both")
        & (
            integrated["occupation_title"].map(normalize_title)
            == integrated["onet_occupation_title"].map(normalize_title)
        )
    )

    matched = integrated[
        integrated["onet_title_match"]
    ].drop(columns="_merge").copy()

    matched.to_parquet(
        PROCESSED / "onet_research_cross_section.parquet",
        index=False
    )

    integrated[[
        "occupation_code",
        "occupation_title",
        "onet_occupation_title",
        "onet_title_match"
    ]].to_csv(
        REPORTS / "onet_matching_audit.csv",
        index=False
    )

    matched.isna().sum().rename(
        "missing_values"
    ).to_csv(
        REPORTS / "onet_missing_values.csv"
    )

    pd.DataFrame([{
        "source": "ONET 30.0",
        "archive": RAW.name,
        "sha256": calculate_checksum(RAW),
        "reference_year": 2025
    }]).to_csv(
        REPORTS / "onet_provenance.csv",
        index=False
    )

    print("\nONET INTEGRATION COMPLETE")
    print("O*NET occupations:", len(features))
    print("Research occupations:", len(baseline))
    print("Code matches:", integrated["_merge"].eq("both").sum())
    print("Code and title matches:", len(matched))
    print("Unmatched or excluded:", len(baseline) - len(matched))
    print("O*NET feature columns:", len(features.columns) - 2)
    print("Matching coverage:", round(
        100 * len(matched) / len(baseline), 2
    ), "%")


if __name__ == "__main__":
    main()
