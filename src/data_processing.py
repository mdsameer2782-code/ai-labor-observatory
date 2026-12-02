from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import logging
import re

import pandas as pd

from src.data_collection import calculate_checksum


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


COLUMN_MAPPING = {
    "OCC_CODE": "occupation_code",
    "OCC_TITLE": "occupation_title",
    "O_GROUP": "occupation_group",
    "TOT_EMP": "employment",
    "EMP_PRSE": "employment_prse",
    "A_MEAN": "annual_mean_wage",
    "A_MEDIAN": "annual_median_wage",
    "H_MEAN": "hourly_mean_wage",
    "H_MEDIAN": "hourly_median_wage",
    "MEAN_PRSE": "mean_wage_prse",
}


NUMERIC_COLUMNS = [
    "employment",
    "employment_prse",
    "annual_mean_wage",
    "annual_median_wage",
    "hourly_mean_wage",
    "hourly_median_wage",
    "mean_wage_prse",
]


def clean_numeric(series):
    """Convert numeric values while preserving missing data."""

    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
    )

    return pd.to_numeric(cleaned, errors="coerce")


def extract_year(path):
    """Extract the reference year from a dataset filename."""

    match = re.fullmatch(r"oews_(\d{4})\.zip", path.name)

    if not match:
        raise ValueError(f"Invalid dataset filename: {path.name}")

    return int(match.group(1))


def load_oews_dataset(path):
    """Load the national occupational worksheet."""

    year = extract_year(path)

    with ZipFile(path) as archive:

        if archive.testzip() is not None:
            raise ValueError(f"Damaged ZIP archive: {path.name}")

        workbooks = [
            name for name in archive.namelist()
            if name.lower().endswith(".xlsx")
        ]

        if len(workbooks) != 1:
            raise ValueError(
                f"Expected one workbook in {path.name}"
            )

        content = BytesIO(archive.read(workbooks[0]))

        with pd.ExcelFile(
            content, engine="openpyxl"
        ) as workbook:

            expected_sheet = f"national_M{year}_dl"

            if expected_sheet not in workbook.sheet_names:
                raise ValueError(
                    f"Missing worksheet: {expected_sheet}"
                )

            df = workbook.parse(expected_sheet)

    df.columns = df.columns.str.strip().str.upper()

    return df


def clean_oews_dataset(df, year):
    """Clean detailed occupational employment observations."""

    required = set(COLUMN_MAPPING) | {
        "AREA", "NAICS", "OWN_CODE"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.copy()

    # Restrict to national, cross-industry estimates.
    df = df[
        pd.to_numeric(df["AREA"], errors="coerce").eq(99)
        & pd.to_numeric(df["NAICS"], errors="coerce").eq(0)
        & pd.to_numeric(df["OWN_CODE"], errors="coerce").eq(1235)
    ].copy()

    df = df[list(COLUMN_MAPPING)].rename(
        columns=COLUMN_MAPPING
    )

    df["occupation_code"] = (
        df["occupation_code"].astype("string").str.strip()
    )

    df["occupation_title"] = (
        df["occupation_title"].astype("string").str.strip()
    )

    df["occupation_group"] = (
        df["occupation_group"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Exclude total, major, minor and broad groups.
    df = df[
        df["occupation_group"].eq("detailed")
    ].copy()

    if df.empty:
        raise ValueError(f"No detailed occupations for {year}")

    # Preserve original values and suppression indicators.
    for column in NUMERIC_COLUMNS:
        df[f"{column}_raw"] = df[column].astype("string")
        df[column] = clean_numeric(df[column])

    valid_codes = df["occupation_code"].str.fullmatch(
        r"\d{2}-\d{4}", na=False
    )

    if not valid_codes.all():
        raise ValueError(f"Invalid occupation codes in {year}")

    if df["occupation_code"].duplicated().any():
        raise ValueError(
            f"Duplicate occupation codes in {year}"
        )

    for column in NUMERIC_COLUMNS:
        if df[column].dropna().lt(0).any():
            raise ValueError(
                f"Negative values in {column}, year {year}"
            )

    df["year"] = year
    df["source_id"] = "S001"
    df["source_file"] = f"oews_{year}.zip"

    return df.sort_values(
        "occupation_code"
    ).reset_index(drop=True)


def build_occupational_panel():
    """Combine cleaned annual occupational datasets."""

    files = sorted(RAW_DIR.glob("oews_*.zip"))

    expected_years = set(range(2021, 2026))
    available_years = {extract_year(path) for path in files}

    missing_years = expected_years - available_years

    if missing_years:
        raise ValueError(
            f"Missing datasets for years: {sorted(missing_years)}"
        )

    datasets = []
    quality_records = []

    for path in files:

        year = extract_year(path)

        logger.info("Processing %s", path.name)

        raw = load_oews_dataset(path)
        cleaned = clean_oews_dataset(raw, year)

        cleaned["source_sha256"] = calculate_checksum(path)

        datasets.append(cleaned)

        quality_records.append({
            "year": year,
            "raw_rows": len(raw),
            "detailed_rows": len(cleaned),
            "excluded_rows": len(raw) - len(cleaned),
            "missing_employment": int(
                cleaned["employment"].isna().sum()
            ),
            "missing_mean_wage": int(
                cleaned["annual_mean_wage"].isna().sum()
            ),
            "missing_median_wage": int(
                cleaned["annual_median_wage"].isna().sum()
            ),
            "duplicate_codes": int(
                cleaned["occupation_code"].duplicated().sum()
            ),
            "source_file": path.name,
            "sha256": calculate_checksum(path),
        })

        logger.info(
            "Year %s: %s raw rows -> %s detailed rows",
            year, len(raw), len(cleaned)
        )

    panel = pd.concat(datasets, ignore_index=True)

    panel = panel.sort_values(
        ["occupation_code", "year"]
    ).reset_index(drop=True)

    if panel.duplicated(
        ["occupation_code", "year"]
    ).any():
        raise ValueError("Duplicate occupation-year records.")

    quality_report = pd.DataFrame(quality_records)

    panel.to_csv(
        PROCESSED_DIR / "occupational_panel.csv",
        index=False
    )

    panel.to_parquet(
        PROCESSED_DIR / "occupational_panel.parquet",
        index=False
    )

    quality_report.to_csv(
        REPORTS_DIR / "data_quality_report.csv",
        index=False
    )

    print("\nDATA QUALITY REPORT")
    print(quality_report.drop(
        columns=["sha256"]
    ).to_string(index=False))

    print("\nPANEL SUMMARY")
    print(f"Total observations: {len(panel):,}")
    print(
        f"Unique occupation codes: "
        f"{panel['occupation_code'].nunique():,}"
    )
    print(f"Years: {sorted(panel['year'].unique().tolist())}")

    print("\nObservations per year:")
    print(panel.groupby("year").size().to_string())

    print("\nMissing numeric values:")
    print(panel[NUMERIC_COLUMNS].isna().sum().to_string())

    return panel


if __name__ == "__main__":
    build_occupational_panel()
