from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import pandas as pd

from src.data_collection import calculate_checksum


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "historical"
REPORTS_DIR = PROJECT_ROOT / "reports"


def inspect_historical_datasets():

    files = sorted(RAW_DIR.glob("oews_*.zip"))

    expected = {
        f"oews_{year}.zip"
        for year in range(2014, 2021)
    }

    missing = expected - {path.name for path in files}

    if missing:
        raise FileNotFoundError(
            f"Missing archives: {sorted(missing)}"
        )

    records = []

    for path in files:

        year = int(path.stem.split("_")[-1])

        print("\n" + "=" * 70)
        print(f"YEAR: {year}")
        print(f"FILE: {path.name}")
        print(f"SHA256: {calculate_checksum(path)}")

        with ZipFile(path) as archive:

            if archive.testzip() is not None:
                raise ValueError(f"Damaged archive: {path.name}")

            workbooks = [
                name for name in archive.namelist()
                if name.lower().endswith(".xlsx")
                and not Path(name).name.startswith("~$")
            ]

            if not workbooks:
                raise ValueError(
                    f"No Excel workbook in {path.name}"
                )

            for filename in workbooks:

                print(f"\nWorkbook: {filename}")

                content = BytesIO(archive.read(filename))

                with pd.ExcelFile(
                    content,
                    engine="openpyxl"
                ) as workbook:

                    print(f"Worksheets: {workbook.sheet_names}")

                    for sheet in workbook.sheet_names:

                        df = workbook.parse(sheet)

                        df.columns = [
                            str(column).strip().upper()
                            for column in df.columns
                        ]

                        print(f"\nSheet: {sheet}")
                        print(f"Rows: {len(df)}")
                        print(f"Columns: {len(df.columns)}")
                        print(f"Schema: {df.columns.tolist()}")

                        records.append({
                            "year": year,
                            "archive": path.name,
                            "workbook": filename,
                            "sheet": sheet,
                            "rows": len(df),
                            "columns": len(df.columns),
                            "column_names": "|".join(df.columns),
                            "sha256": calculate_checksum(path),
                        })

                        if "OCC_CODE" in df.columns:

                            print("\nOccupation code samples:")
                            print(
                                df["OCC_CODE"]
                                .head(10)
                                .to_string(index=False)
                            )

                        if "O_GROUP" in df.columns:

                            print("\nOccupation groups:")
                            print(
                                df["O_GROUP"]
                                .value_counts(dropna=False)
                                .to_string()
                            )

                        print("\nFirst three rows:")
                        print(df.head(3).to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(records).to_csv(
        REPORTS_DIR / "historical_schema_audit.csv",
        index=False
    )

    print("\nHistorical inspection completed successfully.")


if __name__ == "__main__":
    inspect_historical_datasets()
