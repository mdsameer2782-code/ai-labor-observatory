from pathlib import Path
import requests
import pandas as pd

from src.data_collection import calculate_checksum

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/worldbank"
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

INDICATORS = {
    "SL.UEM.TOTL.ZS": "unemployment_rate",
    "SL.UEM.1524.ZS": "youth_unemployment_rate",
    "SL.EMP.TOTL.SP.ZS": "employment_population_ratio"
}

COUNTRIES = "USA;IND;GBR;DEU"


def main():

    RAW.mkdir(parents=True, exist_ok=True)

    records = []
    provenance = []

    for indicator, name in INDICATORS.items():

        url = (
            "https://api.worldbank.org/v2/country/"
            f"{COUNTRIES}/indicator/{indicator}"
        )

        response = requests.get(
            url,
            params={
                "format": "json",
                "date": "2014:2025",
                "per_page": 1000
            },
            timeout=60
        )

        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, list) or len(payload) < 2:
            raise ValueError(f"Invalid response: {indicator}")

        if not payload[1]:
            raise ValueError(f"No observations: {indicator}")

        path = RAW / f"{indicator}.json"
        path.write_bytes(response.content)

        provenance.append({
            "indicator": indicator,
            "source_url": response.url,
            "source_file": path.name,
            "sha256": calculate_checksum(path)
        })

        for item in payload[1]:

            records.append({
                "country_code": item["countryiso3code"],
                "country": item["country"]["value"],
                "year": int(item["date"]),
                "indicator": name,
                "indicator_code": indicator,
                "value": item["value"]
            })

        print(name, "downloaded successfully")

    df = pd.DataFrame(records)

    if df.duplicated([
        "country_code", "year", "indicator"
    ]).any():
        raise ValueError("Duplicate observations")

    if not df["value"].dropna().between(0, 100).all():
        raise ValueError("Invalid percentage values")

    df = df.sort_values([
        "country_code", "year", "indicator"
    ])

    df.to_csv(
        PROCESSED / "international_labor_indicators.csv",
        index=False
    )

    df.to_parquet(
        PROCESSED / "international_labor_indicators.parquet",
        index=False
    )

    pd.DataFrame(provenance).to_csv(
        REPORTS / "international_data_provenance.csv",
        index=False
    )

    print("\nINTERNATIONAL DATA SUMMARY")
    print("Countries:", df["country"].nunique())
    print("Indicators:", df["indicator"].nunique())
    print("Observations:", len(df))
    print("Missing values:", df["value"].isna().sum())
    print("Years:", df["year"].min(), "-", df["year"].max())

    print("\nCoverage:")
    print(df.groupby([
        "country", "indicator"
    ])["value"].count())


if __name__ == "__main__":
    main()
