from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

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
    "employment_growth_pct",
    "real_wage_growth_pct"
]


def prepare_regression_data(df):

    df = df.copy()

    df["soc_major_group"] = (
        df["occupation_code"].str[:2]
    )

    for variable in [
        "employment_2014",
        "real_wage_2014"
    ]:

        values = df[variable].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        valid = np.isfinite(values) & (values > 0)

        transformed = np.full(
            values.shape,
            np.nan,
            dtype=float
        )

        transformed[valid] = np.log(values[valid])

        df[f"log_{variable}"] = transformed

    for exposure in EXPOSURES:

        sd = df[exposure].std(ddof=0)

        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(
                f"Invalid exposure variance: {exposure}"
            )

        df[f"z_{exposure}"] = (
            df[exposure] - df[exposure].mean()
        ) / sd

    return df


def fit_regressions(df):

    records = []

    for exposure in EXPOSURES:

        predictor = f"z_{exposure}"

        for outcome in OUTCOMES:

            # Use a common sample across specifications.
            required = [
                outcome,
                predictor,
                "log_employment_2014",
                "log_real_wage_2014",
                "soc_major_group"
            ]

            sample = df[required].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            specifications = {
                "M1": predictor,

                "M2": (
                    f"{predictor}"
                    " + log_employment_2014"
                ),

                "M3": (
                    f"{predictor}"
                    " + log_employment_2014"
                    " + log_real_wage_2014"
                ),

                "M4": (
                    f"{predictor}"
                    " + log_employment_2014"
                    " + log_real_wage_2014"
                    " + C(soc_major_group)"
                )
            }

            for model_id, rhs in specifications.items():

                formula = f"{outcome} ~ {rhs}"

                model = smf.ols(
                    formula,
                    data=sample
                ).fit(
                    cov_type="HC3",
                    use_t=True
                )

                ci = model.conf_int().loc[predictor]

                clustered = smf.ols(
                    formula,
                    data=sample
                ).fit(
                    cov_type="cluster",
                    cov_kwds={
                        "groups": sample["soc_major_group"],
                        "use_correction": True
                    },
                    use_t=True
                )

                cluster_ci = (
                    clustered.conf_int().loc[predictor]
                )

                records.append({
                    "model": model_id,
                    "exposure": exposure,
                    "outcome": outcome,
                    "formula": formula,
                    "sample_size": int(model.nobs),
                    "coefficient": model.params[predictor],
                    "robust_se": model.bse[predictor],
                    "p_value": model.pvalues[predictor],
                    "ci_lower": ci.iloc[0],
                    "ci_upper": ci.iloc[1],
                    "clustered_se": clustered.bse[predictor],
                    "clustered_p": clustered.pvalues[predictor],
                    "clustered_ci_lower": cluster_ci.iloc[0],
                    "clustered_ci_upper": cluster_ci.iloc[1],
                    "number_of_clusters": sample[
                        "soc_major_group"
                    ].nunique(),
                    "r_squared": model.rsquared,
                    "adjusted_r_squared": model.rsquared_adj,
                    "aic": model.aic,
                    "bic": model.bic
                })

    result = pd.DataFrame(records)

    for column in ["p_value", "clustered_p"]:

        result[f"{column}_adjusted"] = (
            result.groupby("model")[column]
            .transform(
                lambda values: multipletests(
                    values,
                    method="holm"
                )[1]
            )
        )

    return result


def main():

    df = pd.read_parquet(
        PROCESSED / "statistical_growth_dataset.parquet"
    )

    prepared = prepare_regression_data(df)

    results = fit_regressions(prepared)

    prepared.to_parquet(
        PROCESSED / "econometric_dataset.parquet",
        index=False
    )

    results.to_csv(
        REPORTS / "econometric_regression_results.csv",
        index=False
    )

    print("\nECONOMETRIC MODEL SUMMARY")
    print("Models estimated:", len(results))
    print("Occupations:", len(prepared))
    print(
        "SOC major groups:",
        prepared["soc_major_group"].nunique()
    )

    columns = [
        "model",
        "exposure",
        "outcome",
        "sample_size",
        "coefficient",
        "robust_se",
        "p_value_adjusted",
        "clustered_p_adjusted",
        "r_squared"
    ]

    print(
        results[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nFULLY ADJUSTED MODELS")

    print(
        results.loc[
            results["model"].eq("M4"),
            columns
        ].round(6).to_string(index=False)
    )

    print("\nEconometric analysis completed.")


if __name__ == "__main__":
    main()
