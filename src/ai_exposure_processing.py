from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.data_collection import calculate_checksum


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = (
    PROJECT_ROOT / "data" / "raw"
    / "ai_exposure" / "AIOE"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


DATASETS = [
    (
        "AIOE_DataAppendix.xlsx",
        "Appendix A",
        "AIOE",
        "ai_exposure_score"
    ),
    (
        "Language Modeling AIOE and AIIE.xlsx",
        "LM AIOE",
        "Language Modeling AIOE",
        "language_modeling_exposure_score"
    ),
    (
        "Image Generation AIOE and AIIE.xlsx",
        "IG AIOE",
        "Image Generation AIOE",
        "image_generation_exposure_score"
    )
]


def normalize_title(value):

    return re.sub(
        r"\s+", " ", str(value).strip().casefold()
    )


def clean_exposure_dataset(df, source_column, target_column):

    required = {
        "SOC Code",
        "Occupation Title",
        source_column
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    result = df[
        ["SOC Code", "Occupation Title", source_column]
    ].copy()

    result.columns = [
        "occupation_code",
        "occupation_title",
        target_column
    ]

    if result.isna().any().any():
        raise ValueError("Missing exposure data")

    result["occupation_code"] = (
        result["occupation_code"]
        .astype(str)
        .str.strip()
    )

    result["occupation_title"] = (
        result["occupation_title"]
        .astype(str)
        .str.strip()
    )

    valid_codes = (
        result["occupation_code"]
        .str.fullmatch(r"\d{2}-\d{4}")
    )

    if not valid_codes.all():
        raise ValueError("Invalid SOC code")

    if result["occupation_code"].duplicated().any():
        raise ValueError("Duplicate SOC codes")

    if result["occupation_title"].eq("").any():
        raise ValueError("Empty occupation title")

    result[target_column] = pd.to_numeric(
        result[target_column],
        errors="raise"
    )

    if not np.isfinite(result[target_column]).all():
        raise ValueError("Non-finite exposure score")

    return result


def combine_exposure_datasets(datasets):

    if not datasets:
        raise ValueError("No exposure datasets")

    combined = datasets[0].copy()

    expected_codes = set(
        combined["occupation_code"]
    )

    for dataset in datasets[1:]:

        actual_codes = set(
            dataset["occupation_code"]
        )

        if actual_codes != expected_codes:
            raise ValueError(
                "Exposure datasets have different SOC coverage"
            )

        merged = combined.merge(
            dataset,
            on="occupation_code",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_incoming")
        )

        titles_match = (
            merged["occupation_title"].map(normalize_title)
            ==
            merged["occupation_title_incoming"].map(
                normalize_title
            )
        )

        if not titles_match.all():
            raise ValueError(
                "Occupation titles differ between exposure datasets"
            )

        combined = merged.drop(
            columns=["occupation_title_incoming"]
        )

    return combined.sort_values(
        "occupation_code"
    ).reset_index(drop=True)


def build_ai_exposure_dataset():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = []
    provenance = []

    for filename, sheet, source, target in DATASETS:

        path = RAW_DIR / filename

        df = pd.read_excel(
            path,
            sheet_name=sheet,
            engine="openpyxl"
        )

        cleaned = clean_exposure_dataset(
            df, source, target
        )

        datasets.append(cleaned)

        provenance.append({
            "variable": target,
            "source_file": filename,
            "worksheet": sheet,
            "source_column": source,
            "records": len(cleaned),
            "sha256": calculate_checksum(path)
        })

        print(f"{target}: {len(cleaned)} records")

    combined = combine_exposure_datasets(datasets)

    combined.to_csv(
        PROCESSED_DIR / "ai_exposure_scores.csv",
        index=False
    )

    combined.to_parquet(
        PROCESSED_DIR / "ai_exposure_scores.parquet",
        index=False
    )

    pd.DataFrame(provenance).to_csv(
        REPORTS_DIR / "ai_exposure_provenance.csv",
        index=False
    )

    print("\nAI EXPOSURE SUMMARY")
    print(f"Occupations: {len(combined)}")
    print(f"Columns: {combined.columns.tolist()}")

    print("\nDescriptive statistics:")
    print(
        combined.select_dtypes(include="number")
        .describe().round(4).to_string()
    )

    print("\nCorrelation matrix:")
    print(
        combined.select_dtypes(include="number")
        .corr().round(4).to_string()
    )

    print("\nMissing values:")
    print(combined.isna().sum().to_string())

    return combined


if __name__ == "__main__":
    build_ai_exposure_dataset()
