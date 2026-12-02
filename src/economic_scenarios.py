from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

SCENARIOS = {
    "baseline": {
        "adoption": 0.0,
        "productivity": 0.0,
        "elasticity": 0.0,
        "displacement": 0.0
    },
    "gradual_adoption": {
        "adoption": 0.25,
        "productivity": 0.10,
        "elasticity": 0.8,
        "displacement": 0.02
    },
    "augmentation_led": {
        "adoption": 0.60,
        "productivity": 0.25,
        "elasticity": 1.5,
        "displacement": 0.03
    },
    "displacement_led": {
        "adoption": 0.80,
        "productivity": 0.30,
        "elasticity": 0.5,
        "displacement": 0.15
    }
}


def employment_multiplier(
    exposure,
    adoption,
    productivity,
    elasticity,
    displacement
):

    exposure = np.asarray(exposure, dtype=float)

    if not np.isfinite(exposure).all():
        raise ValueError("Nonfinite exposure")

    if np.any((exposure < 0) | (exposure > 1)):
        raise ValueError("Exposure outside valid range")

    if not 0 <= adoption <= 1:
        raise ValueError("Invalid adoption")

    if productivity < 0 or elasticity < 0:
        raise ValueError("Invalid economic parameters")

    if not 0 <= displacement < 1:
        raise ValueError("Invalid displacement")

    productivity_factor = (
        1 + adoption * exposure * productivity
    )

    demand_factor = (
        productivity_factor ** elasticity
    )

    displacement_factor = (
        1 - adoption * exposure * displacement
    )

    return (
        demand_factor
        / productivity_factor
        * displacement_factor
    )


def prepare_data(forecasts, panel):

    exposure = panel.loc[
        panel["year"].eq(2025),
        ["occupation_code", "ai_exposure_score"]
    ].copy()

    exposure["exposure_percentile"] = (
        exposure["ai_exposure_score"]
        .rank(method="average", pct=True)
    )

    exposure["exposure_quartile"] = pd.qcut(
        exposure["ai_exposure_score"],
        4,
        labels=["Q1", "Q2", "Q3", "Q4"]
    )

    employment = forecasts.loc[
        forecasts["outcome"].eq("employment")
    ].copy()

    result = employment.merge(
        exposure,
        on="occupation_code",
        validate="many_to_one"
    )

    if len(result) != len(employment):
        raise ValueError("Missing exposure matches")

    return result


def generate_scenarios(data):

    records = []

    for name, parameters in SCENARIOS.items():

        frame = data.copy()

        frame["scenario"] = name

        progress = (
            (frame["target_year"] - 2025) / 5
        ).clip(0, 1)

        frame["adoption_intensity"] = (
            parameters["adoption"] * progress
        )

        frame["productivity_assumption"] = (
            parameters["productivity"]
        )

        frame["demand_elasticity"] = (
            parameters["elasticity"]
        )

        frame["displacement_assumption"] = (
            parameters["displacement"]
        )

        adoption = frame[
            "adoption_intensity"
        ].to_numpy()

        exposure = frame[
            "exposure_percentile"
        ].to_numpy()

        multipliers = [
            float(employment_multiplier(
                e,
                a,
                parameters["productivity"],
                parameters["elasticity"],
                parameters["displacement"]
            ))
            for e, a in zip(exposure, adoption)
        ]

        frame["employment_multiplier"] = multipliers

        frame["scenario_employment"] = (
            frame["prediction"]
            * frame["employment_multiplier"]
        )

        frame["employment_difference"] = (
            frame["scenario_employment"]
            - frame["prediction"]
        )

        frame["difference_from_baseline_pct"] = (
            frame["employment_multiplier"] - 1
        ) * 100

        frame["growth_from_2025_pct"] = (
            frame["scenario_employment"]
            / frame["baseline_2025"] - 1
        ) * 100

        records.append(frame)

    return pd.concat(
        records, ignore_index=True
    )


def summarize_scenarios(results):

    summary = results.groupby([
        "scenario", "target_year"
    ]).agg(
        occupations=("occupation_code", "nunique"),
        employment_2025=("baseline_2025", "sum"),
        baseline_forecast=("prediction", "sum"),
        scenario_employment=("scenario_employment", "sum"),
        employment_difference=("employment_difference", "sum"),
        median_occupation_impact=(
            "difference_from_baseline_pct", "median"
        )
    ).reset_index()

    summary["difference_from_baseline_pct"] = (
        summary["scenario_employment"]
        / summary["baseline_forecast"] - 1
    ) * 100

    summary["growth_from_2025_pct"] = (
        summary["scenario_employment"]
        / summary["employment_2025"] - 1
    ) * 100

    return summary


def summarize_quartiles(results):

    summary = results.groupby([
        "scenario",
        "target_year",
        "exposure_quartile"
    ], observed=True).agg(
        occupations=("occupation_code", "nunique"),
        baseline_forecast=("prediction", "sum"),
        scenario_employment=("scenario_employment", "sum"),
        employment_difference=("employment_difference", "sum")
    ).reset_index()

    summary["difference_from_baseline_pct"] = (
        summary["scenario_employment"]
        / summary["baseline_forecast"] - 1
    ) * 100

    return summary


def main():

    forecasts = pd.read_parquet(
        PROCESSED / "future_occupational_forecasts.parquet"
    )

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    data = prepare_data(forecasts, panel)

    results = generate_scenarios(data)

    summary = summarize_scenarios(results)

    quartiles = summarize_quartiles(results)

    results.to_parquet(
        PROCESSED / "economic_scenario_forecasts.parquet",
        index=False
    )

    summary.to_csv(
        REPORTS / "economic_scenario_summary.csv",
        index=False
    )

    quartiles.to_csv(
        REPORTS / "economic_scenario_quartiles.csv",
        index=False
    )

    pd.DataFrame(SCENARIOS).T.rename_axis(
        "scenario"
    ).reset_index().to_csv(
        REPORTS / "economic_scenario_assumptions.csv",
        index=False
    )

    print("\nECONOMIC SCENARIO SUMMARY")

    print("Scenario records:", len(results))
    print("Occupations:", results["occupation_code"].nunique())
    print("Scenarios:", results["scenario"].nunique())
    print("Summary groups:", len(summary))
    print("Exposure quartile groups:", len(quartiles))

    print("\n2030 EMPLOYMENT SCENARIOS")

    print(
        summary.loc[
            summary["target_year"].eq(2030)
        ].round(4).to_string(index=False)
    )

    print("\n2030 EXPOSURE QUARTILE IMPACTS")

    print(
        quartiles.loc[
            quartiles["target_year"].eq(2030)
        ].round(4).to_string(index=False)
    )

    print("\nEconomic scenario analysis completed.")


if __name__ == "__main__":
    main()
