from pathlib import Path

import numpy as np
import pandas as pd

from linearmodels.panel import PanelOLS
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

EXPOSURES = [
    "ai_exposure_score",
    "language_modeling_exposure_score",
    "image_generation_exposure_score"
]

OUTCOMES = [
    "log_employment",
    "log_real_wage"
]


def prepare_panel(df):

    df = df.copy()

    if df.duplicated(["occupation_code", "year"]).any():
        raise ValueError("Duplicate panel observations")

    df["time_trend"] = df["year"] - 2014

    df["post_2022"] = (
        df["year"] >= 2023
    ).astype(int)

    for source, target in [
        ("employment", "log_employment"),
        ("real_annual_median_wage", "log_real_wage")
    ]:

        values = df[source].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        valid = np.isfinite(values) & (values > 0)

        transformed = np.full(
            values.shape,
            np.nan
        )

        transformed[valid] = np.log(values[valid])

        df[target] = transformed

    for exposure in EXPOSURES:

        reference = df.loc[
            df["year"].eq(2014),
            exposure
        ]

        mean = reference.mean()
        sd = reference.std(ddof=0)

        if not np.isfinite(sd) or sd <= 0:
            raise ValueError("Invalid exposure variance")

        standardized = (
            df[exposure] - mean
        ) / sd

        df[f"{exposure}_trend"] = (
            standardized * df["time_trend"]
        )

        df[f"{exposure}_post"] = (
            standardized * df["post_2022"]
        )

    return df.set_index(
        ["occupation_code", "year"]
    ).sort_index()


def fit_panel_models(panel):

    records = []

    for exposure in EXPOSURES:

        trend = f"{exposure}_trend"
        post = f"{exposure}_post"

        specifications = {
            "P1": [trend],
            "P2": [post],
            "P3": [trend, post]
        }

        for outcome in OUTCOMES:

            sample = panel[
                [outcome, trend, post]
            ].dropna()

            for model_id, predictors in specifications.items():

                model = PanelOLS(
                    dependent=sample[outcome],
                    exog=sample[predictors],
                    entity_effects=True,
                    time_effects=True,
                    drop_absorbed=False
                )

                result = model.fit(
                    cov_type="clustered",
                    cluster_entity=True,
                    debiased=True
                )

                intervals = result.conf_int()

                for predictor in predictors:

                    coefficient = result.params[predictor]

                    records.append({
                        "model": model_id,
                        "exposure": exposure,
                        "outcome": outcome,
                        "term": (
                            "trend"
                            if predictor == trend
                            else "post_2022"
                        ),
                        "observations": int(result.nobs),
                        "occupations": sample.index.get_level_values(0).nunique(),
                        "coefficient": coefficient,
                        "approx_percent_change": (
                            100 * coefficient
                        ),
                        "exact_percent_change": (
                            100 * np.expm1(coefficient)
                        ),
                        "standard_error": result.std_errors[predictor],
                        "p_value": result.pvalues[predictor],
                        "ci_lower": intervals.loc[predictor].iloc[0],
                        "ci_upper": intervals.loc[predictor].iloc[1],
                        "r_squared": result.rsquared,
                        "r_squared_within": result.rsquared_within
                    })

    results = pd.DataFrame(records)

    results["p_value_adjusted"] = (
        results.groupby(
            ["model", "term"]
        )["p_value"].transform(
            lambda values: multipletests(
                values,
                method="holm"
            )[1]
        )
    )

    return results


def main():

    df = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    panel = prepare_panel(df)

    results = fit_panel_models(panel)

    panel.reset_index().to_parquet(
        PROCESSED / "panel_econometric_dataset.parquet",
        index=False
    )

    results.to_csv(
        REPORTS / "panel_regression_results.csv",
        index=False
    )

    print("\nPANEL ECONOMETRIC SUMMARY")

    print("Panel observations:", len(panel))
    print("Occupations:", panel.index.get_level_values(0).nunique())

    print(
        "Models estimated:",
        len(results[[
            "model", "exposure", "outcome"
        ]].drop_duplicates())
    )

    print("Coefficient estimates:", len(results))

    columns = [
        "model",
        "exposure",
        "outcome",
        "term",
        "observations",
        "exact_percent_change",
        "standard_error",
        "p_value_adjusted"
    ]

    print(
        results[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nPanel econometric analysis completed.")


if __name__ == "__main__":
    main()
