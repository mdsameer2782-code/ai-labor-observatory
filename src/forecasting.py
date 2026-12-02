from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

OUTCOMES = [
    "employment",
    "real_annual_median_wage"
]

MODELS = [
    "naive",
    "compound_growth",
    "log_linear",
    "damped_growth"
]

MIN_HISTORY = 4
DAMPING = 0.8


def forecast_models(years, values, horizon):

    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)

    if len(years) != len(values):
        raise ValueError("Mismatched input lengths")

    if horizon < 1 or int(horizon) != horizon:
        raise ValueError("Invalid forecast horizon")

    valid = (
        np.isfinite(years)
        & np.isfinite(values)
        & (values > 0)
    )

    years = years[valid]
    values = values[valid]

    order = np.argsort(years)
    years = years[order]
    values = values[order]

    if len(values) < MIN_HISTORY:
        return {}

    if np.any(np.diff(years) <= 0):
        raise ValueError("Duplicate historical years")

    elapsed = years[-1] - years[0]

    log_growth = (
        np.log(values[-1]) - np.log(values[0])
    ) / elapsed

    centered_years = years - years[0]

    slope, intercept = np.polyfit(
        centered_years,
        np.log(values),
        deg=1
    )

    damped_horizon = sum(
        DAMPING ** step
        for step in range(1, horizon + 1)
    )

    predictions = {
        "naive": values[-1],

        "compound_growth": np.exp(
            np.log(values[-1])
            + log_growth * horizon
        ),

        "log_linear": np.exp(
            intercept
            + slope * (elapsed + horizon)
        ),

        "damped_growth": np.exp(
            np.log(values[-1])
            + log_growth * damped_horizon
        )
    }

    if not all(
        np.isfinite(value) and value > 0
        for value in predictions.values()
    ):
        raise ValueError("Invalid forecast values")

    return predictions


def historical_backtest(panel):

    records = []

    for code, occupation in panel.groupby(
        "occupation_code"
    ):

        occupation = occupation.sort_values("year")

        for outcome in OUTCOMES:

            series = occupation[[
                "year", outcome
            ]].dropna()

            series = series.loc[
                np.isfinite(series[outcome])
                & series[outcome].gt(0)
            ]

            for origin in range(2018, 2025):

                training = series.loc[
                    series["year"] <= origin
                ]

                if len(training) < MIN_HISTORY:
                    continue

                if training["year"].max() != origin:
                    continue

                for horizon in [1, 2, 3]:

                    target_year = origin + horizon

                    actual = series.loc[
                        series["year"].eq(target_year),
                        outcome
                    ]

                    if len(actual) != 1:
                        continue

                    predictions = forecast_models(
                        training["year"],
                        training[outcome],
                        horizon
                    )

                    observed = float(actual.iloc[0])

                    for model, prediction in predictions.items():

                        error = prediction - observed

                        records.append({
                            "occupation_code": code,
                            "outcome": outcome,
                            "model": model,
                            "forecast_origin": origin,
                            "target_year": target_year,
                            "horizon": horizon,
                            "training_start": int(
                                training["year"].min()
                            ),
                            "training_end": int(
                                training["year"].max()
                            ),
                            "training_observations": len(training),
                            "actual": observed,
                            "prediction": prediction,
                            "error": error,
                            "absolute_error": abs(error),
                            "squared_error": error ** 2,
                            "absolute_percentage_error": (
                                100 * abs(error) / observed
                            ),
                            "absolute_log_error": abs(
                                np.log(prediction)
                                - np.log(observed)
                            )
                        })

    return pd.DataFrame(records)


def evaluate_forecasts(backtest):

    metrics = (
        backtest.groupby([
            "outcome",
            "horizon",
            "model"
        ])
        .agg(
            observations=("actual", "size"),
            mae=("absolute_error", "mean"),
            mse=("squared_error", "mean"),
            mape=("absolute_percentage_error", "mean"),
            median_ape=("absolute_percentage_error", "median"),
            mean_absolute_log_error=("absolute_log_error", "mean"),
            bias=("error", "mean")
        )
        .reset_index()
    )

    metrics["rmse"] = np.sqrt(metrics["mse"])

    benchmark = metrics.loc[
        metrics["model"].eq("naive"),
        ["outcome", "horizon", "mae", "rmse", "mape"]
    ].rename(columns={
        "mae": "benchmark_mae",
        "rmse": "benchmark_rmse",
        "mape": "benchmark_mape"
    })

    metrics = metrics.merge(
        benchmark,
        on=["outcome", "horizon"],
        validate="many_to_one"
    )

    for metric in ["mae", "rmse", "mape"]:

        denominator = metrics[
            f"benchmark_{metric}"
        ].replace(0, np.nan)

        metrics[f"{metric}_skill"] = (
            1 - metrics[metric] / denominator
        )

    return metrics.sort_values([
        "outcome", "horizon", "mape"
    ])


def main():

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    backtest = historical_backtest(panel)

    if backtest.empty:
        raise ValueError("No backtest observations")

    metrics = evaluate_forecasts(backtest)

    backtest.to_parquet(
        PROCESSED / "historical_forecast_backtest.parquet",
        index=False
    )

    metrics.to_csv(
        REPORTS / "forecast_backtest_metrics.csv",
        index=False
    )

    print("\nHISTORICAL FORECASTING SUMMARY")
    print("Forecast records:", len(backtest))
    print("Occupations:", backtest["occupation_code"].nunique())
    print("Models:", backtest["model"].nunique())
    print("Evaluation groups:", len(metrics))

    columns = [
        "outcome",
        "horizon",
        "model",
        "observations",
        "mae",
        "rmse",
        "mape",
        "mape_skill"
    ]

    print("\nBENCHMARK COMPARISON")

    print(
        metrics[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nHistorical backtesting completed.")


if __name__ == "__main__":
    main()
