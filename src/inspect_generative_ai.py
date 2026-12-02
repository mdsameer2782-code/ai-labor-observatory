from pathlib import Path

import pandas as pd

from src.data_collection import calculate_checksum


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = (
    PROJECT_ROOT / "data" / "raw"
    / "ai_exposure" / "AIOE"
)

FILES = [
    "Language Modeling AIOE and AIIE.xlsx",
    "Image Generation AIOE and AIIE.xlsx"
]


def main():

    for filename in FILES:

        path = RAW_DIR / filename

        print("\n" + "=" * 70)
        print(f"FILE: {filename}")
        print(f"SHA256: {calculate_checksum(path)}")

        with pd.ExcelFile(
            path, engine="openpyxl"
        ) as workbook:

            print(f"Worksheets: {workbook.sheet_names}")

            for sheet in workbook.sheet_names:

                df = workbook.parse(sheet)

                print(f"\nWorksheet: {sheet}")
                print(f"Shape: {df.shape}")
                print(f"Columns: {df.columns.tolist()}")

                print("\nFirst five rows:")
                print(df.head().to_string(index=False))

                print("\nMissing values:")
                print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
