from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting import evaluate_forecasts
from src.probabilistic_forecasting import (
    selected_history,
    EVENTS
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

SELECTION_CUTOFF = 2022


def strict_temporal_validation(backtest, selection):

    evaluation = backtest.loc[
        backtest["forecast_origin"].ge(SELECTION_CUTOFF)
        & backtest["target_year"].gt(SELECTION_CUTOFF)
    ].copy()

    selected = selection[
        ["outcome", "horizon", "model"]
    ].rename(columns={"model": "selected_model"})

    evaluation = evaluation.merge(
        selected,
        on=["outcome", "horizon"],
        validate="many_to_one"
    )

    evaluation = evaluation.loc[
        evaluation["model"].eq(evaluation["selected_model"])
        | evaluation["model"].eq("naive")
    ].copy()

    metrics = evaluate_forecasts(evaluation)

    return evaluation, metrics


def probability_benchmark(evaluation, history, panel):

    baseline = panel.melt(
        id_vars=["occupation_code", "year"],
        value_vars=[
            "employment",
            "real_annual_median_wage"
        ],
        var_name="outcome",
        value_name="baseline"
    ).rename(columns={"year": "forecast_origin"})

    historical = history.merge(
        baseline,
        on=[
            "occupation_code",
            "outcome",
            "forecast_origin"
        ],
        validate="many_to_one"
    )

    historical = historical.loc[
        historical["baseline"].gt(0)
        & historical["actual"].gt(0)
    ].copy()

    evaluation = evaluation.loc[
        evaluation["forecast_origin"].ge(SELECTION_CUTOFF)
    ].copy()

    records = []

    for keys, sample in evaluation.groupby([
        "outcome", "horizon", "forecast_origin", "event"
    ]):

        outcome, horizon, origin, event = keys

        available = historical.loc[
            historical["outcome"].eq(outcome)
            & historical["horizon"].eq(horizon)
            & historical["target_year"].le(origin)
        ]

        if len(available) < 100:
            continue

        threshold = EVENTS[event]

        growth = (
            available["actual"]
            / available["baseline"] - 1
        )

        if threshold < 0:
            hits = growth.le(threshold).sum()
        else:
            hits = growth.ge(threshold).sum()

        benchmark = (
            hits + 1
        ) / (len(available) + 2)

        frame = sample.copy()

        frame["benchmark_probability"] = benchmark

        frame["benchmark_brier"] = (
            benchmark - frame["actual_event"]
        ) ** 2

        frame["benchmark_sample_size"] = len(available)

        records.append(frame)

    if not records:
        raise ValueError("No eligible probability evaluations")

    results = pd.concat(
        records, ignore_index=True
    )

    metrics = results.groupby([
        "outcome", "horizon", "event"
    ]).agg(
        observations=("actual_event", "size"),
        model_brier=("brier_score", "mean"),
        benchmark_brier=("benchmark_brier", "mean"),
        mean_probability=("probability", "mean"),
        observed_frequency=("actual_event", "mean")
    ).reset_index()

    metrics["brier_skill_score"] = (
        1 - metrics["model_brier"]
        / metrics["benchmark_brier"]
    )

    return results, metrics


def main():

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    backtest = pd.read_parquet(
        PROCESSED / "historical_forecast_backtest.parquet"
    )

    selection = pd.read_csv(
        REPORTS / "forecast_model_selection.csv"
    )

    probabilities = pd.read_parquet(
        PROCESSED / "probability_backtest.parquet"
    )

    history = selected_history(backtest, selection)

    temporal, temporal_metrics = strict_temporal_validation(
        backtest, selection
    )

    probability_results, probability_metrics = probability_benchmark(
        probabilities, history, panel
    )

    temporal.to_parquet(
        PROCESSED / "strict_temporal_evaluation.parquet",
        index=False
    )

    temporal_metrics.to_csv(
        REPORTS / "strict_temporal_metrics.csv",
        index=False
    )

    probability_results.to_parquet(
        PROCESSED / "probability_benchmark_evaluation.parquet",
        index=False
    )

    probability_metrics.to_csv(
        REPORTS / "probability_benchmark_metrics.csv",
        index=False
    )

    print("\nSTRICT TEMPORAL VALIDATION")
    print("Forecast records:", len(temporal))
    print("Earliest origin:", temporal["forecast_origin"].min())

    print(temporal_metrics.round(5).to_string(index=False))

    print("\nPROBABILITY BENCHMARK VALIDATION")
    print("Event predictions:", len(probability_results))
    print("Evaluation groups:", len(probability_metrics))

    print(probability_metrics.round(5).to_string(index=False))

    print(
        "\nPositive Brier skill groups:",
        probability_metrics["brier_skill_score"].gt(0).sum()
    )

    print(
        "Negative Brier skill groups:",
        probability_metrics["brier_skill_score"].lt(0).sum()
    )


if __name__ == "__main__":
    main()
