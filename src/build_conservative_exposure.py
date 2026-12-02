import pandas as pd

from src.ai_exposure_processing import (
    RAW_DIR,
    DATASETS,
    clean_exposure_dataset,
    combine_exposure_datasets
)

from src.data_collection import calculate_checksum

conflicts = pd.read_csv(
    "reports/exposure_title_conflicts.csv"
)

excluded_codes = set(conflicts["occupation_code"])

datasets = []
provenance = []

for filename, sheet, source, target in DATASETS:

    path = RAW_DIR / filename

    raw = pd.read_excel(path, sheet_name=sheet)

    cleaned = clean_exposure_dataset(
        raw, source, target
    )

    retained = cleaned[
        ~cleaned["occupation_code"].isin(excluded_codes)
    ].copy()

    datasets.append(retained)

    provenance.append({
        "variable": target,
        "source_file": filename,
        "worksheet": sheet,
        "source_column": source,
        "original_records": len(cleaned),
        "excluded_records": len(cleaned) - len(retained),
        "retained_records": len(retained),
        "sha256": calculate_checksum(path)
    })

combined = combine_exposure_datasets(datasets)

combined.to_csv(
    "data/processed/ai_exposure_scores.csv",
    index=False
)

combined.to_parquet(
    "data/processed/ai_exposure_scores.parquet",
    index=False
)

pd.DataFrame(provenance).to_csv(
    "reports/ai_exposure_provenance.csv",
    index=False
)

print(f"Excluded occupation codes: {len(excluded_codes)}")
print(f"Retained occupations: {len(combined)}")
print(f"Missing values: {combined.isna().sum().sum()}")

print("\nExposure statistics:")
print(combined.describe().round(4).to_string())

print("\nAI exposure dataset generated successfully.")
