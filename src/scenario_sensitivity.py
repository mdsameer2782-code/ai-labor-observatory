from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from src.economic_scenarios import (
    employment_multiplier,
    prepare_data
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

ADOPTION = [0, 0.25, 0.50, 0.75, 1.0]
PRODUCTIVITY = [0, 0.10, 0.20, 0.30, 0.40]
ELASTICITY = [0, 0.5, 1, 1.5, 2]
DISPLACEMENT = [0, 0.05, 0.10, 0.15, 0.20]


def sensitivity_analysis(data):

    sample = data.loc[
        data["target_year"].eq(2030)
    ].copy()

    exposure = sample[
        "exposure_percentile"
    ].to_numpy(dtype=float)

    baseline = sample[
        "prediction"
    ].to_numpy(dtype=float)

    if len(baseline) == 0:
        raise ValueError("Missing 2030 forecasts")

    if not np.isfinite(baseline).all() or np.any(baseline <= 0):
        raise ValueError("Invalid baseline employment")

    baseline_total = baseline.sum()

    records = []

    combinations = product(
        ADOPTION,
        PRODUCTIVITY,
        ELASTICITY,
        DISPLACEMENT
    )

    for number, parameters in enumerate(
        combinations, start=1
    ):

        adoption, productivity, elasticity, displacement = parameters

        multipliers = employment_multiplier(
            exposure,
            adoption,
            productivity,
            elasticity,
            displacement
        )

        adjusted = baseline * multipliers

        impact = (
            adjusted.sum() / baseline_total - 1
        ) * 100

        records.append({
            "scenario_id": f"S{number:04d}",
            "target_year": 2030,
            "adoption": adoption,
            "productivity": productivity,
            "elasticity": elasticity,
            "displacement": displacement,
            "occupations": len(sample),
            "baseline_employment": baseline_total,
            "scenario_employment": adjusted.sum(),
            "employment_difference": (
                adjusted.sum() - baseline_total
            ),
            "employment_impact_pct": impact,
            "occupations_gaining": int(
                np.sum(multipliers > 1 + 1e-10)
            ),
            "occupations_declining": int(
                np.sum(multipliers < 1 - 1e-10)
            ),
            "occupations_unchanged": int(
                np.sum(np.isclose(
                    multipliers, 1,
                    atol=1e-10, rtol=0
                ))
            )
        })

    return pd.DataFrame(records)


def parameter_summary(results):

    records = []

    for parameter in [
        "adoption",
        "productivity",
        "elasticity",
        "displacement"
    ]:

        for value, sample in results.groupby(parameter):

            impact = sample["employment_impact_pct"]

            records.append({
                "parameter": parameter,
                "value": value,
                "combinations": len(sample),
                "minimum_impact": impact.min(),
                "median_impact": impact.median(),
                "maximum_impact": impact.max()
            })

    return pd.DataFrame(records)


def main():

    forecasts = pd.read_parquet(
        PROCESSED / "future_occupational_forecasts.parquet"
    )

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    data = prepare_data(forecasts, panel)

    results = sensitivity_analysis(data)

    summary = parameter_summary(results)

    results.to_csv(
        REPORTS / "economic_sensitivity_results.csv",
        index=False
    )

    summary.to_csv(
        REPORTS / "economic_sensitivity_summary.csv",
        index=False
    )

    impact = results["employment_impact_pct"]

    print("\nECONOMIC SENSITIVITY ANALYSIS")
    print("Parameter combinations:", len(results))
    print("Occupations:", results["occupations"].iloc[0])
    print("Minimum impact (%):", round(impact.min(), 4))
    print("Median impact (%):", round(impact.median(), 4))
    print("Maximum impact (%):", round(impact.max(), 4))

    print("Positive scenarios:", impact.gt(1e-10).sum())
    print("Negative scenarios:", impact.lt(-1e-10).sum())
    print("Neutral scenarios:", impact.abs().le(1e-10).sum())

    print("\nPARAMETER SENSITIVITY")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
