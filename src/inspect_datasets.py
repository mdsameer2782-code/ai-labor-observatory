from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import pandas as pd

from src.data_collection import calculate_checksum


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_dataset(path: Path):
    print("\n" + "=" * 70)
    print(f"Dataset: {path.name}")
    print(f"Size: {path.stat().st_size:,} bytes")
    print(f"SHA-256: {calculate_checksum(path)}")

    with ZipFile(path) as archive:
        damaged = archive.testzip()

        if damaged:
            raise ValueError(f"Damaged ZIP member: {damaged}")

        excel_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".xlsx")
        ]

        if not excel_files:
            raise ValueError("No XLSX workbook found.")

        for filename in excel_files:
            print(f"\nWorkbook: {filename}")

            content = BytesIO(archive.read(filename))

            with pd.ExcelFile(
                content, engine="openpyxl"
            ) as workbook:

                print("Sheets:", workbook.sheet_names)

                for sheet in workbook.sheet_names:
                    df = workbook.parse(sheet)

                    print(f"\nSheet: {sheet}")
                    print(f"Rows: {len(df)}")
                    print(f"Columns: {len(df.columns)}")
                    print("Column names:")
                    print(df.columns.tolist())

                    print("\nFirst 3 observations:")
                    print(df.head(3).to_string(index=False))


def main():
    datasets = sorted(RAW_DIR.glob("oews_*.zip"))

    if not datasets:
        raise FileNotFoundError(
            "No OEWS ZIP datasets found in data/raw."
        )

    for dataset in datasets:
        inspect_dataset(dataset)

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()
