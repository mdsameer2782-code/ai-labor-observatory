from pathlib import Path

import numpy as np
import pandas as pd

from scipy import stats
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


def build_growth_dataset(panel):

    baseline = panel.loc[
        panel["year"] == 2014,
        [
            "occupation_code",
            "employment",
            "real_annual_median_wage"
        ]
    ].rename(columns={
        "employment": "employment_2014",
        "real_annual_median_wage": "real_wage_2014"
    })

    endpoint = panel.loc[
        panel["year"] == 2025,
        [
            "occupation_code",
            "occupation_title",
            "employment",
            "real_annual_median_wage",
            *EXPOSURES
        ]
    ].rename(columns={
        "employment": "employment_2025",
        "real_annual_median_wage": "real_wage_2025"
    })

    df = baseline.merge(
        endpoint,
        on="occupation_code",
        validate="one_to_one"
    )

    for variable, output in [
        ("employment", "employment_growth_pct"),
        ("real_wage", "real_wage_growth_pct")
    ]:

        initial = df[f"{variable}_2014"]
        final = df[f"{variable}_2025"]

        valid = (
            initial.notna()
            & final.notna()
            & initial.gt(0)
            & final.ge(0)
        )

        df[output] = np.nan

        df.loc[valid, output] = (
            final[valid] / initial[valid] - 1
        ) * 100

    return df


def correlation_analysis(df):

    records = []

    for exposure in EXPOSURES:

        for outcome in OUTCOMES:

            sample = df[
                [exposure, outcome]
            ].dropna()

            x = sample[exposure]
            y = sample[outcome]

            pearson = stats.pearsonr(x, y)
            spearman = stats.spearmanr(x, y)

            ci = pearson.confidence_interval(
                confidence_level=0.95
            )

            records.append({
                "exposure": exposure,
                "outcome": outcome,
                "sample_size": len(sample),
                "pearson_r": pearson.statistic,
                "pearson_p": pearson.pvalue,
                "pearson_ci_lower": ci.low,
                "pearson_ci_upper": ci.high,
                "spearman_rho": spearman.statistic,
                "spearman_p": spearman.pvalue
            })

    result = pd.DataFrame(records)

    for method in ["pearson", "spearman"]:

        result[f"{method}_p_adjusted"] = multipletests(
            result[f"{method}_p"],
            method="holm"
        )[1]

    return result


def quartile_analysis(df):

    records = []

    for exposure in EXPOSURES:

        sample = df.copy()

        sample["exposure_quartile"] = pd.qcut(
            sample[exposure],
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"]
        )

        for quartile, group in sample.groupby(
            "exposure_quartile",
            observed=True
        ):

            for outcome in OUTCOMES:

                values = group[outcome].dropna()

                records.append({
                    "exposure": exposure,
                    "quartile": str(quartile),
                    "outcome": outcome,
                    "sample_size": len(values),
                    "mean_growth": values.mean(),
                    "median_growth": values.median(),
                    "standard_deviation": values.std(),
                    "minimum": values.min(),
                    "maximum": values.max()
                })

    return pd.DataFrame(records)


def group_comparisons(df):

    records = []

    for exposure in EXPOSURES:

        sample = df.copy()

        sample["quartile"] = pd.qcut(
            sample[exposure],
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"]
        )

        for outcome in OUTCOMES:

            low = sample.loc[
                sample["quartile"] == "Q1",
                outcome
            ].dropna()

            high = sample.loc[
                sample["quartile"] == "Q4",
                outcome
            ].dropna()

            welch = stats.ttest_ind(
                high,
                low,
                equal_var=False
            )

            mann_whitney = stats.mannwhitneyu(
                high,
                low,
                alternative="two-sided"
            )

            ci = welch.confidence_interval(
                confidence_level=0.95
            )

            records.append({
                "exposure": exposure,
                "outcome": outcome,
                "low_exposure_n": len(low),
                "high_exposure_n": len(high),
                "low_exposure_mean": low.mean(),
                "high_exposure_mean": high.mean(),
                "mean_difference": high.mean() - low.mean(),
                "difference_ci_lower": ci.low,
                "difference_ci_upper": ci.high,
                "welch_t": welch.statistic,
                "welch_p": welch.pvalue,
                "mann_whitney_u": mann_whitney.statistic,
                "mann_whitney_p": mann_whitney.pvalue,
                "rank_biserial": (
                    2 * mann_whitney.statistic
                    / (len(high) * len(low)) - 1
                )
            })

    result = pd.DataFrame(records)

    for method in ["welch", "mann_whitney"]:

        result[f"{method}_p_adjusted"] = multipletests(
            result[f"{method}_p"],
            method="holm"
        )[1]

    return result


def main():

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    growth = build_growth_dataset(panel)

    correlations = correlation_analysis(growth)
    quartiles = quartile_analysis(growth)
    comparisons = group_comparisons(growth)

    growth.to_parquet(
        PROCESSED / "statistical_growth_dataset.parquet",
        index=False
    )

    growth.to_csv(
        PROCESSED / "statistical_growth_dataset.csv",
        index=False
    )

    correlations.to_csv(
        REPORTS / "statistical_correlations.csv",
        index=False
    )

    quartiles.to_csv(
        REPORTS / "statistical_exposure_quartiles.csv",
        index=False
    )

    comparisons.to_csv(
        REPORTS / "statistical_group_comparisons.csv",
        index=False
    )

    print("\nSTATISTICAL SAMPLE")
    print("Occupations:", len(growth))

    for outcome in OUTCOMES:
        print(
            outcome,
            "valid:", growth[outcome].notna().sum()
        )

    print("\nCORRELATION RESULTS")

    print(correlations[[
        "exposure",
        "outcome",
        "sample_size",
        "pearson_r",
        "pearson_p_adjusted",
        "spearman_rho",
        "spearman_p_adjusted"
    ]].round(6).to_string(index=False))

    print("\nHIGH VS LOW EXPOSURE COMPARISONS")

    print(comparisons[[
        "exposure",
        "outcome",
        "low_exposure_mean",
        "high_exposure_mean",
        "mean_difference",
        "welch_p_adjusted",
        "mann_whitney_p_adjusted",
        "rank_biserial"
    ]].round(6).to_string(index=False))

    print("\nStatistical analysis completed.")


if __name__ == "__main__":
    main()
