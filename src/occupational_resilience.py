from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"

OUTCOMES = [
    "employment_growth_pct",
    "real_wage_growth_pct"
]

PREFIXES = (
    "skill_",
    "ability_",
    "knowledge_",
    "activity_",
    "context_"
)

MIN_COVERAGE = 0.80
MIN_SAMPLE = 100


def prepare_data(growth, onet):

    features = [
        column for column in onet.columns
        if column.startswith(PREFIXES)
        or column in [
            "onet_job_zone",
            "onet_documented_task_count"
        ]
    ]

    df = growth.merge(
        onet[["occupation_code", *features]],
        on="occupation_code",
        validate="one_to_one"
    )

    df["soc_major_group"] = (
        df["occupation_code"].str[:2]
    )

    for column in [
        "employment_2014",
        "real_wage_2014"
    ]:

        values = df[column].to_numpy(
            dtype=float,
            na_value=np.nan
        )

        valid = np.isfinite(values) & (values > 0)

        logged = np.full(len(values), np.nan)
        logged[valid] = np.log(values[valid])

        df[f"log_{column}"] = logged

    exposure = df["ai_exposure_score"]

    df["z_exposure"] = (
        exposure - exposure.mean()
    ) / exposure.std(ddof=0)

    return df, features


def screen_features(df, features):

    records = []

    for feature in features:

        values = pd.to_numeric(
            df[feature],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        coverage = values.notna().mean()
        unique = values.nunique()

        eligible = (
            coverage >= MIN_COVERAGE
            and unique > 1
        )

        records.append({
            "feature": feature,
            "coverage": coverage,
            "missing": int(values.isna().sum()),
            "unique_values": unique,
            "eligible": eligible
        })

    return pd.DataFrame(records)


def analyze_features(df, screening):

    records = []

    eligible = screening.loc[
        screening["eligible"],
        "feature"
    ]

    for feature in eligible:

        for outcome in OUTCOMES:

            sample = df[[
                feature,
                outcome,
                "z_exposure",
                "log_employment_2014",
                "log_real_wage_2014",
                "soc_major_group"
            ]].copy()

            sample = sample.replace(
                [np.inf, -np.inf],
                np.nan
            ).dropna()

            if len(sample) < MIN_SAMPLE:
                continue

            values = sample[feature].astype(float)

            sd = values.std(ddof=0)

            if not np.isfinite(sd) or sd <= 0:
                continue

            sample["feature_z"] = (
                values - values.mean()
            ) / sd

            correlation = stats.spearmanr(
                values,
                sample[outcome]
            )

            formula = (
                f"{outcome} ~ feature_z"
                " + z_exposure"
                " + log_employment_2014"
                " + log_real_wage_2014"
                " + C(soc_major_group)"
            )

            model = smf.ols(
                formula,
                data=sample
            ).fit(
                cov_type="HC3",
                use_t=True
            )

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

            ci = model.conf_int().loc["feature_z"]

            records.append({
                "feature": feature,
                "outcome": outcome,
                "sample_size": len(sample),
                "spearman_rho": correlation.statistic,
                "spearman_p": correlation.pvalue,
                "coefficient": model.params["feature_z"],
                "robust_se": model.bse["feature_z"],
                "robust_p": model.pvalues["feature_z"],
                "clustered_p": clustered.pvalues["feature_z"],
                "ci_lower": ci.iloc[0],
                "ci_upper": ci.iloc[1],
                "r_squared": model.rsquared,
                "number_of_clusters": sample[
                    "soc_major_group"
                ].nunique()
            })

    results = pd.DataFrame(records)

    if results.empty:
        raise ValueError("No eligible feature models")

    for column in [
        "spearman_p",
        "robust_p",
        "clustered_p"
    ]:

        results[f"{column}_fdr"] = np.nan

        valid = np.isfinite(results[column])

        results.loc[
            valid,
            f"{column}_fdr"
        ] = multipletests(
            results.loc[valid, column],
            method="fdr_bh"
        )[1]

    results["robust_significant"] = (
        results["robust_p_fdr"] < 0.05
    )

    results["clustered_significant"] = (
        results["clustered_p_fdr"] < 0.05
    )

    return results.sort_values(
        ["outcome", "robust_p_fdr"]
    )


def main():

    growth = pd.read_parquet(
        PROCESSED / "statistical_growth_dataset.parquet"
    )

    onet = pd.read_parquet(
        PROCESSED / "onet_research_cross_section.parquet"
    )

    df, features = prepare_data(growth, onet)

    screening = screen_features(df, features)

    results = analyze_features(df, screening)

    screening.to_csv(
        REPORTS / "resilience_feature_screening.csv",
        index=False
    )

    results.to_csv(
        REPORTS / "resilience_feature_results.csv",
        index=False
    )

    print("\nOCCUPATIONAL RESILIENCE SUMMARY")
    print("Occupations:", len(df))
    print("Features identified:", len(features))
    print("Eligible features:", screening["eligible"].sum())
    print("Models estimated:", len(results))

    print("\nSIGNIFICANT FEATURES AFTER FDR CORRECTION")

    print(results.groupby("outcome")[[
        "robust_significant",
        "clustered_significant"
    ]].sum())

    columns = [
        "feature",
        "sample_size",
        "coefficient",
        "spearman_rho",
        "robust_p_fdr",
        "clustered_p_fdr"
    ]

    for outcome in OUTCOMES:

        print("\nTOP FEATURES:", outcome)

        print(
            results.loc[
                results["outcome"].eq(outcome),
                columns
            ].head(10).round(6).to_string(index=False)
        )

    print("\nOccupational resilience analysis completed.")


if __name__ == "__main__":
    main()
