from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

MIN_RESIDUALS = 100

EVENTS = {
    "decline_5pct": -0.05,
    "decline_10pct": -0.10,
    "growth_5pct": 0.05,
    "growth_10pct": 0.10
}


def residual_distribution(history, outcome, horizon):

    sample = history.loc[
        history["outcome"].eq(outcome)
        & history["horizon"].eq(horizon)
    ]

    errors = np.log(
        sample["actual"].to_numpy(dtype=float)
        / sample["prediction"].to_numpy(dtype=float)
    )

    errors = errors[np.isfinite(errors)]

    if len(errors) < MIN_RESIDUALS:
        return np.array([])

    return errors


def predictive_distribution(prediction, errors, horizon):

    if not np.isfinite(prediction) or prediction <= 0:
        raise ValueError("Invalid prediction")

    if len(errors) == 0:
        raise ValueError("Empty residual distribution")

    scale = np.sqrt(max(horizon, 3) / 3)

    return prediction * np.exp(errors * scale)


def summarize_distribution(distribution, baseline):

    quantiles = np.quantile(
        distribution,
        [0.025, 0.10, 0.50, 0.90, 0.975]
    )

    result = dict(zip([
        "lower_95",
        "lower_80",
        "predictive_median",
        "upper_80",
        "upper_95"
    ], quantiles))

    for event, threshold in EVENTS.items():

        boundary = baseline * (1 + threshold)

        if threshold < 0:
            hits = np.sum(distribution <= boundary)
        else:
            hits = np.sum(distribution >= boundary)

        result[f"prob_{event}"] = (
            hits + 1
        ) / (len(distribution) + 2)

    return result


def selected_history(backtest, selection):

    return backtest.merge(
        selection[["outcome", "horizon", "model"]],
        on=["outcome", "horizon", "model"],
        validate="many_to_one"
    )


def generate_probabilistic_forecasts(forecasts, history):

    records = []
    cache = {}

    for row in forecasts.itertuples(index=False):

        horizon = min(row.horizon, 3)
        key = (row.outcome, horizon)

        if key not in cache:

            cache[key] = residual_distribution(
                history, row.outcome, horizon
            )

        errors = cache[key]

        if len(errors) == 0:
            continue

        distribution = predictive_distribution(
            row.prediction, errors, row.horizon
        )

        summary = summarize_distribution(
            distribution, row.baseline_2025
        )

        records.append({
            "occupation_code": row.occupation_code,
            "occupation_title": row.occupation_title,
            "outcome": row.outcome,
            "target_year": row.target_year,
            "horizon": row.horizon,
            "model": row.model,
            "baseline_2025": row.baseline_2025,
            "point_forecast": row.prediction,
            "residual_sample_size": len(errors),
            "extrapolated_uncertainty": row.horizon > 3,
            **summary
        })

    return pd.DataFrame(records)


def retrospective_probability_evaluation(history, panel):

    baseline = panel.melt(
        id_vars=["occupation_code", "year"],
        value_vars=[
            "employment",
            "real_annual_median_wage"
        ],
        var_name="outcome",
        value_name="baseline"
    ).rename(columns={
        "year": "forecast_origin"
    })

    evaluation = history.loc[
        history["target_year"] >= 2023
    ].merge(
        baseline,
        on=[
            "occupation_code",
            "forecast_origin",
            "outcome"
        ],
        validate="many_to_one"
    )

    records = []
    cache = {}

    for row in evaluation.itertuples(index=False):

        if pd.isna(row.baseline) or row.baseline <= 0:
            continue

        key = (
            row.outcome,
            row.horizon,
            row.forecast_origin
        )

        if key not in cache:

            available = history.loc[
                history["target_year"] <= row.forecast_origin
            ]

            cache[key] = residual_distribution(
                available, row.outcome, row.horizon
            )

        errors = cache[key]

        if len(errors) == 0:
            continue

        distribution = predictive_distribution(
            row.prediction, errors, row.horizon
        )

        summary = summarize_distribution(
            distribution, row.baseline
        )

        for event, threshold in EVENTS.items():

            boundary = row.baseline * (1 + threshold)

            if threshold < 0:
                actual_event = int(row.actual <= boundary)
            else:
                actual_event = int(row.actual >= boundary)

            probability = summary[f"prob_{event}"]

            records.append({
                "occupation_code": row.occupation_code,
                "outcome": row.outcome,
                "forecast_origin": row.forecast_origin,
                "target_year": row.target_year,
                "horizon": row.horizon,
                "event": event,
                "probability": probability,
                "actual_event": actual_event,
                "brier_score": (
                    probability - actual_event
                ) ** 2,
                "covered_80": int(
                    summary["lower_80"]
                    <= row.actual
                    <= summary["upper_80"]
                ),
                "covered_95": int(
                    summary["lower_95"]
                    <= row.actual
                    <= summary["upper_95"]
                ),
                "residual_sample_size": len(errors)
            })

    return pd.DataFrame(records)


def evaluate_probabilities(evaluation):

    metrics = evaluation.groupby([
        "outcome", "horizon", "event"
    ]).agg(
        observations=("actual_event", "size"),
        mean_probability=("probability", "mean"),
        observed_frequency=("actual_event", "mean"),
        brier_score=("brier_score", "mean"),
        coverage_80=("covered_80", "mean"),
        coverage_95=("covered_95", "mean")
    ).reset_index()

    metrics["calibration_gap"] = (
        metrics["mean_probability"]
        - metrics["observed_frequency"]
    )

    return metrics


def calibration_table(evaluation):

    df = evaluation.copy()

    df["probability_bin"] = pd.cut(
        df["probability"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True
    )

    return df.groupby([
        "outcome",
        "horizon",
        "event",
        "probability_bin"
    ], observed=True).agg(
        observations=("actual_event", "size"),
        mean_probability=("probability", "mean"),
        observed_frequency=("actual_event", "mean"),
        brier_score=("brier_score", "mean")
    ).reset_index()


def main():

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    backtest = pd.read_parquet(
        PROCESSED / "historical_forecast_backtest.parquet"
    )

    forecasts = pd.read_parquet(
        PROCESSED / "future_occupational_forecasts.parquet"
    )

    selection = pd.read_csv(
        REPORTS / "forecast_model_selection.csv"
    )

    history = selected_history(backtest, selection)

    probabilities = generate_probabilistic_forecasts(
        forecasts, history
    )

    evaluation = retrospective_probability_evaluation(
        history, panel
    )

    if probabilities.empty or evaluation.empty:
        raise ValueError("Missing probability results")

    metrics = evaluate_probabilities(evaluation)
    calibration = calibration_table(evaluation)

    probabilities.to_parquet(
        PROCESSED / "probabilistic_forecasts.parquet",
        index=False
    )

    probabilities.to_csv(
        PROCESSED / "probabilistic_forecasts.csv",
        index=False
    )

    evaluation.to_parquet(
        PROCESSED / "probability_backtest.parquet",
        index=False
    )

    metrics.to_csv(
        REPORTS / "probabilistic_forecast_metrics.csv",
        index=False
    )

    calibration.to_csv(
        REPORTS / "forecast_calibration.csv",
        index=False
    )

    print("\nPROBABILISTIC FORECAST SUMMARY")
    print("Future forecasts:", len(probabilities))
    print("Future event probabilities:", len(probabilities) * len(EVENTS))
    print("Resolved event predictions:", len(evaluation))
    print("Evaluation groups:", len(metrics))
    print("Calibration groups:", len(calibration))

    print("\nPROBABILITY EVALUATION")
    print(metrics.round(4).to_string(index=False))

    print("\nPREDICTION INTERVAL COVERAGE")

    print(
        metrics.groupby([
            "outcome", "horizon"
        ])[["coverage_80", "coverage_95"]]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nProbabilistic forecasting completed.")


if __name__ == "__main__":
    main()
