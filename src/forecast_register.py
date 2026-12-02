from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
FORECASTS = ROOT / "forecasts"

TARGET_YEAR = 2028


def build_register(probabilities, panel):

    exposure = panel.loc[
        panel["year"].eq(2025),
        ["occupation_code", "ai_exposure_score"]
    ]

    candidates = probabilities.loc[
        probabilities["target_year"].eq(TARGET_YEAR)
    ].copy()

    counts = candidates.groupby(
        "occupation_code"
    )["outcome"].nunique()

    eligible = counts[counts.eq(2)].index

    exposure = exposure.loc[
        exposure["occupation_code"].isin(eligible)
    ].sort_values([
        "ai_exposure_score",
        "occupation_code"
    ]).reset_index(drop=True)

    if len(exposure) < 10:
        raise ValueError("Insufficient occupations")

    positions = np.linspace(
        0, len(exposure) - 1, 10
    ).round().astype(int)

    chosen = exposure.iloc[positions]

    sample = candidates.merge(
        chosen,
        on="occupation_code",
        validate="many_to_one"
    ).sort_values([
        "ai_exposure_score",
        "occupation_code",
        "outcome"
    ])

    records = []

    issued_at = datetime.now(
        timezone.utc
    ).isoformat()

    for number, row in enumerate(
        sample.itertuples(index=False),
        start=1
    ):

        employment = row.outcome == "employment"

        event = (
            "growth_5pct"
            if employment
            else "decline_5pct"
        )

        operator = ">=" if employment else "<="

        threshold = row.baseline_2025 * (
            1.05 if employment else 0.95
        )

        description = (
            "employment increase by at least 5%"
            if employment
            else "real annual median wage decrease by at least 5%"
        )

        question = (
            f"Will {description} occur for US "
            f"{row.occupation_title} "
            f"({row.occupation_code}) "
            f"between May 2025 and May 2028?"
        )

        records.append({
            "forecast_id": f"F{number:03d}",
            "question": question,
            "occupation_code": row.occupation_code,
            "occupation_title": row.occupation_title,
            "ai_exposure_score": row.ai_exposure_score,
            "outcome": row.outcome,
            "event": event,
            "baseline_year": 2025,
            "baseline_value": row.baseline_2025,
            "target_year": TARGET_YEAR,
            "threshold_value": threshold,
            "comparison_operator": operator,
            "probability": getattr(
                row, f"prob_{event}"
            ),
            "model": row.model,
            "issued_at_utc": issued_at,
            "resolution_deadline": "2030-12-31",
            "resolution_source": "https://www.bls.gov/oes/",
            "inflation_source": (
                ""
                if employment
                else "https://fred.stlouisfed.org/series/CPIAUCNS"
            ),
            "status": "open",
            "actual_value": np.nan,
            "actual_outcome": np.nan,
            "brier_score": np.nan,
            "calibration_warning": (
                "Experimental pooled residual probability; "
                "historical calibration limitations apply."
            )
        })

    result = pd.DataFrame(records)

    if len(result) != 20:
        raise ValueError("Expected exactly 20 forecasts")

    if not result["probability"].between(0, 1).all():
        raise ValueError("Invalid forecast probabilities")

    return result


def main():

    probabilities = pd.read_parquet(
        PROCESSED / "probabilistic_forecasts.parquet"
    )

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    register = build_register(
        probabilities, panel
    )

    FORECASTS.mkdir(
        parents=True, exist_ok=True
    )

    path = FORECASTS / "forecast_register.csv"

    if path.exists():

        try:
            existing = pd.read_csv(path)

        except pd.errors.EmptyDataError:
            existing = pd.DataFrame()

        if not existing.empty:
            raise FileExistsError(
                "Forecast register already populated. "
                "Do not overwrite issued forecasts."
            )

    temporary = path.with_suffix(".csv.part")

    register.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)

    print("\nFORMAL FORECAST REGISTER")
    print("Forecast questions:", len(register))
    print(
        "Occupations:",
        register["occupation_code"].nunique()
    )
    print("Target year:", TARGET_YEAR)

    print(register[[
        "forecast_id",
        "occupation_title",
        "event",
        "probability",
        "status"
    ]].round(4).to_string(index=False))

    print("\nForecast register created.")


if __name__ == "__main__":
    main()
