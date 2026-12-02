from pathlib import Path

import numpy as np
import pandas as pd

from src.probabilistic_forecasting import (
    residual_distribution,
    selected_history,
    EVENTS
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

N_SIMULATIONS = 10000
RANDOM_SEED = 42


def simulate_forecast(
    prediction,
    residuals,
    horizon,
    rng,
    simulations=N_SIMULATIONS
):

    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("Invalid prediction")

    if len(residuals) == 0:
        raise ValueError("Missing residuals")

    if simulations <= 0:
        raise ValueError("Invalid simulation count")

    sampled = rng.choice(
        residuals,
        size=simulations,
        replace=True
    )

    scale = np.sqrt(max(horizon, 3) / 3)

    draws = prediction * np.exp(
        sampled * scale
    )

    if not np.isfinite(draws).all():
        raise ValueError("Nonfinite simulation")

    return draws


def summarize_simulations(draws, baseline):

    quantiles = np.quantile(
        draws,
        [0.025, 0.10, 0.50, 0.90, 0.975]
    )

    result = {
        "simulation_mean": np.mean(draws),
        "simulation_std": np.std(draws, ddof=1),
        "lower_95": quantiles[0],
        "lower_80": quantiles[1],
        "simulation_median": quantiles[2],
        "upper_80": quantiles[3],
        "upper_95": quantiles[4]
    }

    for event, threshold in EVENTS.items():

        boundary = baseline * (1 + threshold)

        if threshold < 0:
            probability = np.mean(draws <= boundary)
        else:
            probability = np.mean(draws >= boundary)

        result[f"mc_prob_{event}"] = probability

        result[f"mc_se_{event}"] = np.sqrt(
            probability * (1 - probability)
            / len(draws)
        )

    return result


def run_simulations(forecasts, history):

    rng = np.random.default_rng(RANDOM_SEED)

    records = []
    cache = {}

    forecasts = forecasts.sort_values([
        "occupation_code",
        "outcome",
        "target_year"
    ])

    for row in forecasts.itertuples(index=False):

        key = (
            row.outcome,
            min(row.horizon, 3)
        )

        if key not in cache:

            cache[key] = residual_distribution(
                history,
                *key
            )

        residuals = cache[key]

        draws = simulate_forecast(
            row.prediction,
            residuals,
            row.horizon,
            rng
        )

        summary = summarize_simulations(
            draws,
            row.baseline_2025
        )

        records.append({
            "occupation_code": row.occupation_code,
            "occupation_title": row.occupation_title,
            "outcome": row.outcome,
            "target_year": row.target_year,
            "horizon": row.horizon,
            "baseline_2025": row.baseline_2025,
            "point_forecast": row.prediction,
            "simulations": N_SIMULATIONS,
            "random_seed": RANDOM_SEED,
            "extrapolated_uncertainty": row.horizon > 3,
            **summary
        })

    return pd.DataFrame(records)


def compare_probabilities(simulations, probabilities):

    keys = [
        "occupation_code",
        "outcome",
        "target_year"
    ]

    merged = simulations.merge(
        probabilities,
        on=keys,
        validate="one_to_one"
    )

    records = []

    for event in EVENTS:

        difference = (
            merged[f"mc_prob_{event}"]
            - merged[f"prob_{event}"]
        )

        records.append({
            "event": event,
            "observations": len(difference),
            "mean_difference": difference.mean(),
            "mean_absolute_difference": difference.abs().mean(),
            "maximum_absolute_difference": difference.abs().max()
        })

    return pd.DataFrame(records)


def main():

    forecasts = pd.read_parquet(
        PROCESSED / "future_occupational_forecasts.parquet"
    )

    probabilities = pd.read_parquet(
        PROCESSED / "probabilistic_forecasts.parquet"
    )

    backtest = pd.read_parquet(
        PROCESSED / "historical_forecast_backtest.parquet"
    )

    selection = pd.read_csv(
        REPORTS / "forecast_model_selection.csv"
    )

    history = selected_history(
        backtest, selection
    )

    simulations = run_simulations(
        forecasts, history
    )

    comparison = compare_probabilities(
        simulations, probabilities
    )

    simulations.to_parquet(
        PROCESSED / "monte_carlo_forecasts.parquet",
        index=False
    )

    comparison.to_csv(
        REPORTS / "monte_carlo_validation.csv",
        index=False
    )

    print("\nMONTE CARLO SIMULATION SUMMARY")

    print("Forecast records:", len(simulations))
    print("Draws per forecast:", N_SIMULATIONS)
    print(
        "Total simulated draws:",
        len(simulations) * N_SIMULATIONS
    )

    print("\nEMPIRICAL VS MONTE CARLO PROBABILITIES")

    print(
        comparison.round(6).to_string(index=False)
    )

    print("\nMonte Carlo simulation completed.")


if __name__ == "__main__":
    main()
