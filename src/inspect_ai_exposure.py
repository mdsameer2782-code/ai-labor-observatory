from pathlib import Path

import pandas as pd

from src.data_collection import calculate_checksum


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "ai_exposure" / "AIOE"


def main():

    files = list(RAW_DIR.rglob("AIOE_DataAppendix.xlsx"))

    if len(files) != 1:
        raise ValueError(
            f"Expected one AIOE workbook, found {len(files)}"
        )

    path = files[0]

    print("AIOE DATASET INSPECTION")
    print(f"File: {path.relative_to(PROJECT_ROOT)}")
    print(f"SHA256: {calculate_checksum(path)}")

    with pd.ExcelFile(path, engine="openpyxl") as workbook:

        print("\nWorksheets:")
        print(workbook.sheet_names)

        for sheet in workbook.sheet_names:

            df = workbook.parse(sheet)

            print("\n" + "=" * 70)
            print(f"Worksheet: {sheet}")
            print(f"Shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")

            print("\nFirst five rows:")
            print(df.head().to_string(index=False))

            print("\nMissing values:")
            print(df.isna().sum().to_string())

    print("\nAIOE inspection completed successfully.")


if __name__ == "__main__":
    main()
