from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting import (
    forecast_models,
    evaluate_forecasts,
    OUTCOMES,
    MIN_HISTORY
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

DEVELOPMENT_END = 2022
FORECAST_ORIGIN = 2025
FORECAST_YEARS = range(2026, 2031)


def select_models(backtest):

    development = backtest.loc[
        backtest["target_year"] <= DEVELOPMENT_END
    ].copy()

    metrics = evaluate_forecasts(development)

    metrics["naive_priority"] = (
        metrics["model"] != "naive"
    ).astype(int)

    selected = (
        metrics.sort_values([
            "outcome",
            "horizon",
            "mape",
            "naive_priority",
            "model"
        ])
        .drop_duplicates(["outcome", "horizon"])
        .reset_index(drop=True)
    )

    return selected.drop(
        columns="naive_priority"
    )


def evaluate_selected_models(backtest, selected):

    evaluation = backtest.loc[
        backtest["target_year"] > DEVELOPMENT_END
    ].copy()

    selection = selected[[
        "outcome",
        "horizon",
        "model"
    ]].rename(columns={
        "model": "selected_model"
    })

    evaluation = evaluation.merge(
        selection,
        on=["outcome", "horizon"],
        validate="many_to_one"
    )

    evaluation = evaluation.loc[
        evaluation["model"].eq(
            evaluation["selected_model"]
        )
        | evaluation["model"].eq("naive")
    ].copy()

    metrics = evaluate_forecasts(evaluation)

    metrics = metrics.merge(
        selection,
        on=["outcome", "horizon"],
        validate="many_to_one"
    )

    metrics["is_selected"] = (
        metrics["model"]
        == metrics["selected_model"]
    )

    return evaluation, metrics


def generate_future_forecasts(panel, selected):

    lookup = selected.set_index([
        "outcome", "horizon"
    ])["model"].to_dict()

    records = []

    for code, occupation in panel.groupby(
        "occupation_code"
    ):

        occupation = occupation.sort_values("year")

        for outcome in OUTCOMES:

            training = occupation.loc[
                occupation["year"] <= FORECAST_ORIGIN,
                ["year", outcome]
            ].dropna()

            training = training.loc[
                np.isfinite(training[outcome])
                & training[outcome].gt(0)
            ]

            if len(training) < MIN_HISTORY:
                continue

            if training["year"].max() != FORECAST_ORIGIN:
                continue

            baseline = float(
                training[outcome].iloc[-1]
            )

            title = occupation.loc[
                occupation["year"].eq(FORECAST_ORIGIN),
                "occupation_title"
            ].iloc[0]

            for year in FORECAST_YEARS:

                horizon = year - FORECAST_ORIGIN

                selection_horizon = min(horizon, 3)

                model = lookup[
                    (outcome, selection_horizon)
                ]

                predictions = forecast_models(
                    training["year"],
                    training[outcome],
                    horizon
                )

                prediction = predictions[model]

                records.append({
                    "occupation_code": code,
                    "occupation_title": title,
                    "outcome": outcome,
                    "forecast_origin": FORECAST_ORIGIN,
                    "target_year": year,
                    "horizon": horizon,
                    "selection_horizon": selection_horizon,
                    "model": model,
                    "baseline_2025": baseline,
                    "prediction": prediction,
                    "growth_from_2025_pct": (
                        prediction / baseline - 1
                    ) * 100,
                    "training_start": int(
                        training["year"].min()
                    ),
                    "training_end": int(
                        training["year"].max()
                    ),
                    "training_observations": len(training),
                    "beyond_validated_horizon": horizon > 3
                })

    return pd.DataFrame(records)


def main():

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    backtest = pd.read_parquet(
        PROCESSED / "historical_forecast_backtest.parquet"
    )

    selected = select_models(backtest)

    evaluation, metrics = evaluate_selected_models(
        backtest,
        selected
    )

    forecasts = generate_future_forecasts(
        panel,
        selected
    )

    selected.to_csv(
        REPORTS / "forecast_model_selection.csv",
        index=False
    )

    metrics.to_csv(
        REPORTS / "forecast_temporal_validation.csv",
        index=False
    )

    evaluation.to_parquet(
        PROCESSED / "forecast_temporal_evaluation.parquet",
        index=False
    )

    forecasts.to_parquet(
        PROCESSED / "future_occupational_forecasts.parquet",
        index=False
    )

    forecasts.to_csv(
        PROCESSED / "future_occupational_forecasts.csv",
        index=False
    )

    print("\nMODEL SELECTION: DEVELOPMENT PERIOD")

    print(selected[[
        "outcome",
        "horizon",
        "model",
        "observations",
        "mape",
        "mape_skill"
    ]].round(6).to_string(index=False))

    print("\nRETROSPECTIVE TEMPORAL VALIDATION")

    print(metrics[[
        "outcome",
        "horizon",
        "model",
        "observations",
        "mae",
        "rmse",
        "mape",
        "mape_skill",
        "is_selected"
    ]].round(6).to_string(index=False))

    print("\nFUTURE FORECAST SUMMARY")

    print("Forecast records:", len(forecasts))
    print(
        "Occupations:",
        forecasts["occupation_code"].nunique()
    )

    print(
        "Forecast years:",
        sorted(forecasts["target_year"].unique())
    )

    print("\nFORECAST COVERAGE")

    print(
        forecasts.groupby([
            "outcome", "target_year"
        ]).size().to_string()
    )

    print("\nMEDIAN OCCUPATIONAL GROWTH")

    print(
        forecasts.groupby([
            "outcome", "target_year"
        ])["growth_from_2025_pct"]
        .median()
        .round(4)
        .to_string()
    )

    print("\nFuture forecasting completed.")


if __name__ == "__main__":
    main()
