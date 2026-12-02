from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import pandas as pd

from src.data_collection import calculate_checksum
from src.data_processing import clean_oews_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "historical"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

EXPECTED_YEARS = set(range(2014, 2021))


def load_historical_dataset(path):

    year = int(path.stem.split("_")[-1])

    expected_workbook = f"national_M{year}_dl.xlsx"

    with ZipFile(path) as archive:

        if archive.testzip() is not None:
            raise ValueError(f"Damaged archive: {path.name}")

        workbooks = [
            name for name in archive.namelist()
            if Path(name).name.lower()
            == expected_workbook.lower()
        ]

        if len(workbooks) != 1:
            raise ValueError(
                f"Expected one national workbook in {path.name}"
            )

        content = BytesIO(archive.read(workbooks[0]))

        sheet = (
            "national_dl"
            if year <= 2018
            else f"national_M{year}_dl"
        )

        df = pd.read_excel(
            content,
            sheet_name=sheet,
            engine="openpyxl"
        )

    df.columns = [
        str(column).strip().upper()
        for column in df.columns
    ]

    return df


def standardize_historical_schema(df, year):

    df = df.copy()

    if year not in EXPECTED_YEARS:
        raise ValueError(f"Unsupported historical year: {year}")

    if year <= 2018:

        if "OCC_GROUP" not in df.columns:
            raise ValueError("Missing OCC_GROUP column")

        df = df.rename(columns={
            "OCC_GROUP": "O_GROUP"
        })

        # National-only archives do not contain these fields.
        # Supply scope identifiers for the shared cleaner.

        df["AREA"] = 99
        df["NAICS"] = 0
        df["OWN_CODE"] = 1235

    required = {
        "OCC_CODE",
        "OCC_TITLE",
        "O_GROUP",
        "TOT_EMP",
        "AREA",
        "NAICS",
        "OWN_CODE"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing historical columns: {sorted(missing)}"
        )

    return df


def build_historical_panel():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = []
    quality_records = []

    for year in sorted(EXPECTED_YEARS):

        path = RAW_DIR / f"oews_{year}.zip"

        if not path.exists():
            raise FileNotFoundError(path)

        raw = load_historical_dataset(path)

        standardized = standardize_historical_schema(
            raw, year
        )

        cleaned = clean_oews_dataset(
            standardized, year
        )

        checksum = calculate_checksum(path)

        cleaned["source_sha256"] = checksum

        cleaned["source_file"] = (
            f"historical/oews_{year}.zip"
        )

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
            "sha256": checksum
        })

        print(
            f"{year}: {len(raw)} raw rows "
            f"-> {len(cleaned)} detailed rows"
        )

    panel = pd.concat(
        datasets,
        ignore_index=True
    )

    panel = panel.sort_values(
        ["occupation_code", "year"]
    ).reset_index(drop=True)

    if panel.duplicated(
        ["occupation_code", "year"]
    ).any():
        raise ValueError("Duplicate occupation-year records")

    panel.to_csv(
        PROCESSED_DIR / "historical_occupational_panel.csv",
        index=False
    )

    panel.to_parquet(
        PROCESSED_DIR / "historical_occupational_panel.parquet",
        index=False
    )

    quality = pd.DataFrame(quality_records)

    quality.to_csv(
        REPORTS_DIR / "historical_data_quality_report.csv",
        index=False
    )

    print("\nHISTORICAL PANEL SUMMARY")
    print(f"Observations: {len(panel):,}")

    print(
        "Unique occupation codes:",
        panel["occupation_code"].nunique()
    )

    print("\nObservations per year:")
    print(panel.groupby("year").size().to_string())

    print("\nDATA QUALITY REPORT")
    print(
        quality.drop(columns=["sha256"])
        .to_string(index=False)
    )

    return panel


if __name__ == "__main__":
    build_historical_panel()
