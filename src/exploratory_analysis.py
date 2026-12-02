from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
REPORTS = ROOT / "reports"
VISUALS = ROOT / "visualizations/eda"

REPORTS.mkdir(parents=True, exist_ok=True)
VISUALS.mkdir(parents=True, exist_ok=True)

SCORES = [
    "ai_exposure_score",
    "language_modeling_exposure_score",
    "image_generation_exposure_score"
]


def save_chart(name):
    plt.tight_layout()
    plt.savefig(
        VISUALS / name,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()


def main():

    panel = pd.read_parquet(
        PROCESSED / "balanced_research_panel.parquet"
    )

    inventory = pd.read_parquet(
        PROCESSED / "integrated_occupational_inventory.parquet"
    )

    occupations = panel[
        panel["year"] == 2025
    ].copy()

    occupations["exposure_quartile"] = pd.qcut(
        occupations["ai_exposure_score"],
        q=4,
        labels=["Q1 Low", "Q2", "Q3", "Q4 High"]
    )

    panel = panel.merge(
        occupations[[
            "occupation_code",
            "exposure_quartile"
        ]],
        on="occupation_code",
        validate="many_to_one"
    )

    variables = [
        "employment",
        "annual_mean_wage",
        "annual_median_wage",
        "real_annual_mean_wage",
        "real_annual_median_wage"
    ] + SCORES

    panel[variables].describe().T.to_csv(
        REPORTS / "eda_descriptive_statistics.csv"
    )

    panel[variables].isna().sum().rename(
        "missing_values"
    ).to_csv(
        REPORTS / "eda_missing_values.csv"
    )

    occupations[SCORES].corr().to_csv(
        REPORTS / "eda_exposure_correlations.csv"
    )

    # 1-3: Exposure distributions

    for index, score in enumerate(SCORES, start=1):

        plt.figure(figsize=(9, 5))

        plt.hist(
            occupations[score],
            bins=30,
            edgecolor="white"
        )

        plt.xlabel(score.replace("_", " ").title())
        plt.ylabel("Number of occupations")
        plt.title("Occupational AI Exposure Distribution")

        save_chart(f"{index:02d}_{score}.png")

    # 4: Employment trend using constant coverage

    complete = panel.groupby(
        "occupation_code"
    )["employment"].transform(
        lambda x: x.notna().all()
    )

    employment_panel = panel[complete].copy()

    annual = employment_panel.groupby(
        "year"
    )["employment"].sum()

    plt.figure(figsize=(10, 5))
    plt.plot(annual.index, annual.values / 1e6, marker="o")
    plt.xlabel("Year")
    plt.ylabel("Employment (millions)")
    plt.title("Employment in Complete-Coverage Sample")

    save_chart("04_employment_trend.png")

    # 5: Nominal versus real wages

    complete_wages = panel.groupby(
        "occupation_code"
    )["annual_median_wage"].transform(
        lambda x: x.notna().all()
    )

    wage_panel = panel[complete_wages]

    wages = wage_panel.groupby("year")[[
        "annual_median_wage",
        "real_annual_median_wage"
    ]].median()

    plt.figure(figsize=(10, 5))

    plt.plot(
        wages.index,
        wages["annual_median_wage"],
        marker="o",
        label="Nominal"
    )

    plt.plot(
        wages.index,
        wages["real_annual_median_wage"],
        marker="o",
        label="Constant 2025 dollars"
    )

    plt.ylabel("Annual wage (USD)")
    plt.title("Median of Occupational Median Wages")
    plt.legend()

    save_chart("05_nominal_real_wages.png")

    # 6: Employment trends by exposure quartile

    groups = employment_panel.groupby(
        ["year", "exposure_quartile"],
        observed=True
    )["employment"].sum().unstack()

    indexed = groups.div(groups.loc[2014]).mul(100)

    indexed.to_csv(
        REPORTS / "eda_employment_exposure_quartiles.csv"
    )

    plt.figure(figsize=(10, 6))

    for column in indexed.columns:
        plt.plot(
            indexed.index,
            indexed[column],
            marker="o",
            label=column
        )

    plt.ylabel("Employment index (2014 = 100)")
    plt.title("Employment Trends by AI Exposure Quartile")
    plt.legend()

    save_chart("06_employment_by_exposure.png")

    # Occupational endpoint growth

    growth = occupations[[
        "occupation_code",
        "occupation_title",
        "employment",
        "real_annual_median_wage"
    ] + SCORES].copy()

    baseline = panel.loc[
        panel["year"] == 2014,
        [
            "occupation_code",
            "employment",
            "real_annual_median_wage"
        ]
    ]

    growth = growth.merge(
        baseline,
        on="occupation_code",
        suffixes=("_2025", "_2014"),
        validate="one_to_one"
    )

    for variable in [
        "employment",
        "real_annual_median_wage"
    ]:

        denominator = growth[f"{variable}_2014"].where(
            growth[f"{variable}_2014"] > 0
        )

        growth[f"{variable}_growth_pct"] = (
            growth[f"{variable}_2025"] / denominator - 1
        ) * 100

    growth.to_csv(
        REPORTS / "eda_occupational_growth.csv",
        index=False
    )

    # 7-8: Exposure versus employment and wage growth

    for number, outcome in [
        (7, "employment_growth_pct"),
        (8, "real_annual_median_wage_growth_pct")
    ]:

        valid = growth.dropna(
            subset=["ai_exposure_score", outcome]
        )

        plt.figure(figsize=(9, 6))

        plt.scatter(
            valid["ai_exposure_score"],
            valid[outcome],
            alpha=0.5
        )

        plt.xlabel("General AI exposure score")
        plt.ylabel(outcome.replace("_", " ").title())
        plt.title("AI Exposure and Occupational Growth")

        save_chart(f"{number:02d}_{outcome}.png")

    # 9: Exposure correlation matrix

    corr = occupations[SCORES].corr()

    plt.figure(figsize=(8, 6))
    plt.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    plt.colorbar(label="Pearson correlation")

    labels = ["General AI", "Language modeling", "Image generation"]

    plt.xticks(range(3), labels, rotation=25)
    plt.yticks(range(3), labels)

    for i in range(3):
        for j in range(3):
            plt.text(
                j, i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    plt.title("AI Exposure Measure Correlations")

    save_chart("09_exposure_correlations.png")

    # 10: Employment-weighted sample coverage

    coverage = inventory.groupby("year").agg(
        total_observations=("occupation_code", "size"),
        reported_employment=("employment", "sum")
    )

    retained = panel.groupby("year").agg(
        balanced_observations=("occupation_code", "size"),
        balanced_employment=("employment", "sum")
    )

    coverage = coverage.join(retained)

    coverage["employment_coverage_pct"] = (
        100 * coverage["balanced_employment"]
        / coverage["reported_employment"]
    )

    coverage.to_csv(
        REPORTS / "eda_sample_coverage.csv"
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        coverage.index,
        coverage["employment_coverage_pct"],
        marker="o"
    )

    plt.ylabel("Reported employment coverage (%)")
    plt.xlabel("Year")
    plt.ylim(0, 100)
    plt.title("Balanced Sample Employment Coverage")

    save_chart("10_sample_coverage.png")

    print("EXPLORATORY DATA ANALYSIS COMPLETE")
    print("Observations:", len(panel))
    print("Occupations:", len(occupations))
    print("Complete employment occupations:",
          employment_panel["occupation_code"].nunique())
    print("Complete wage occupations:",
          wage_panel["occupation_code"].nunique())

    print("\nExposure correlations:")
    print(corr.round(4).to_string())

    print("\nGrowth correlations:")
    print(growth[
        SCORES + [
            "employment_growth_pct",
            "real_annual_median_wage_growth_pct"
        ]
    ].corr().round(4).to_string())

    print("\nSample coverage:")
    print(coverage.round(2).to_string())

    print("\nVisualizations:", len(list(VISUALS.glob("*.png"))))
    print("Output directory:", VISUALS)


if __name__ == "__main__":
    main()
