from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "visualizations/publication"

PNG = OUTPUT / "png"
SVG = OUTPUT / "svg"

BLUE = "#2563EB"
GREEN = "#16836B"
RED = "#C24141"
GRAY = "#64748B"
NAVY = "#172B4D"

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.18,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "svg.fonttype": "none"
})

MANIFEST = []

EXPOSURE_LABELS = {
    "ai_exposure_score": "General AI",
    "language_modeling_exposure_score": "Language modeling",
    "image_generation_exposure_score": "Image generation"
}

SCENARIO_LABELS = {
    "baseline": "Baseline",
    "gradual_adoption": "Gradual adoption",
    "augmentation_led": "Augmentation-led",
    "displacement_led": "Displacement-led"
}

SCENARIO_COLORS = {
    "baseline": GRAY,
    "gradual_adoption": BLUE,
    "augmentation_led": GREEN,
    "displacement_led": RED
}


def read(filename):
    return pd.read_csv(REPORTS / filename)


def label(value):
    return EXPOSURE_LABELS.get(
        value,
        str(value).replace("_", " ").title()
    )


def outcome_label(value):
    if "wage" in value:
        return "Real median wage"
    return "Employment"


def save(fig, name, source, note):

    fig.text(
        0.02, 0.025,
        note,
        fontsize=8,
        color=GRAY,
        wrap=True
    )

    fig.tight_layout(rect=[0, 0.09, 1, 0.98])

    fig.savefig(
        PNG / f"{name}.png",
        bbox_inches="tight",
        dpi=300
    )

    fig.savefig(
        SVG / f"{name}.svg",
        bbox_inches="tight"
    )

    plt.close(fig)

    MANIFEST.append({
        "chart_id": name,
        "source_file": source,
        "png_path": f"png/{name}.png",
        "svg_path": f"svg/{name}.svg",
        "interpretation_note": note
    })

    print("Created:", name)


def coefficient_plot(
    data, estimate, lower, upper,
    labels, title, xlabel
):

    fig, ax = plt.subplots()

    y = np.arange(len(data))

    values = data[estimate].to_numpy()

    errors = np.vstack([
        np.maximum(
            values - data[lower].to_numpy(), 0
        ),
        np.maximum(
            data[upper].to_numpy() - values, 0
        )
    ])

    ax.errorbar(
        values, y,
        xerr=errors,
        fmt="o",
        color=BLUE,
        capsize=4
    )

    ax.axvline(
        0, color=GRAY,
        linestyle="--"
    )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(xlabel)

    return fig


def statistical_charts():

    source = "statistical_correlations.csv"
    df = read(source)

    # 01: Pearson correlations

    labels = [
        f"{label(r.exposure)} | {outcome_label(r.outcome)}"
        for r in df.itertuples()
    ]

    fig = coefficient_plot(
        df,
        "pearson_r",
        "pearson_ci_lower",
        "pearson_ci_upper",
        labels,
        "AI exposure and historical occupational growth",
        "Pearson correlation with 95% confidence interval"
    )

    save(
        fig, "01_exposure_correlations", source,
        "2014-2025 occupational growth. Associations are not causal."
    )

    # 02: Growth across exposure quartiles

    source = "statistical_exposure_quartiles.csv"
    df = read(source)

    df = df[
        df["exposure"].eq("ai_exposure_score")
    ]

    fig, ax = plt.subplots()

    for outcome, group in df.groupby("outcome"):

        group = group.sort_values("quartile")

        ax.plot(
            group["quartile"].astype(str),
            group["mean_growth"],
            marker="o",
            linewidth=2,
            label=outcome_label(outcome)
        )

    ax.axhline(0, color=GRAY, linestyle="--")
    ax.set_title("Growth across general AI exposure quartiles")
    ax.set_xlabel("Exposure quartile: low to high")
    ax.set_ylabel("Mean cumulative growth (%)")
    ax.legend()

    save(
        fig, "02_exposure_quartile_growth", source,
        "Unadjusted occupational averages, not employment-weighted estimates."
    )

    # 03: High versus low exposure differences

    source = "statistical_group_comparisons.csv"
    df = read(source)

    labels = [
        f"{label(r.exposure)} | {outcome_label(r.outcome)}"
        for r in df.itertuples()
    ]

    fig = coefficient_plot(
        df,
        "mean_difference",
        "difference_ci_lower",
        "difference_ci_upper",
        labels,
        "Growth differences: highest versus lowest exposure",
        "Difference in growth (percentage points)"
    )

    save(
        fig, "03_high_low_exposure", source,
        "Unadjusted Q4-Q1 differences with confidence intervals."
    )


def econometric_charts():

    source = "econometric_regression_results.csv"
    df = read(source)

    # 04 and 05: Model specification sensitivity

    for number, outcome in enumerate(
        sorted(df["outcome"].unique()),
        start=4
    ):

        sample = df[
            df["outcome"].eq(outcome)
        ].copy()

        sample = sample.sort_values([
            "exposure", "model"
        ])

        labels = [
            f"{label(r.exposure)} | {r.model}"
            for r in sample.itertuples()
        ]

        fig = coefficient_plot(
            sample,
            "coefficient",
            "ci_lower",
            "ci_upper",
            labels,
            f"{outcome_label(outcome)}: specification sensitivity",
            "Growth coefficient per exposure standard deviation"
        )

        save(
            fig,
            f"{number:02d}_econometric_{outcome_label(outcome).lower().replace(' ', '_')}",
            source,
            "HC3 confidence intervals; adjusted models remain observational."
        )


def panel_charts():

    source = "panel_regression_results.csv"
    df = read(source)

    sample = df[
        df["model"].astype(str).str.startswith("P3")
    ].copy()

    trend = sample[
        sample["term"].str.contains(
            "trend", case=False, na=False
        )
    ].copy()

    post = sample[
        sample["term"].str.contains(
            "post", case=False, na=False
        )
    ].copy()

    for number, data, title in [
        (6, trend, "Exposure-related historical trends"),
        (7, post, "Additional post-2022 level differences")
    ]:

        if data.empty:
            raise ValueError(
                f"No panel estimates for chart {number}"
            )

        labels = [
            f"{label(r.exposure)} | {outcome_label(r.outcome)}"
            for r in data.itertuples()
        ]

        fig = coefficient_plot(
            data,
            "coefficient",
            "ci_lower",
            "ci_upper",
            labels,
            title,
            "Log-outcome coefficient"
        )

        save(
            fig,
            f"{number:02d}_panel_{'trend' if number == 6 else 'post2022'}",
            source,
            "Occupation and year fixed effects. Not a causal treatment effect."
        )


def resilience_charts():

    source = "resilience_feature_results.csv"
    df = read(source)

    # 08: Multiple-testing-adjusted evidence

    fig, ax = plt.subplots()

    for outcome, group in df.groupby("outcome"):

        ax.scatter(
            group["coefficient"],
            -np.log10(
                group["robust_p_fdr"].clip(
                    lower=1e-16
                )
            ),
            alpha=0.55,
            s=25,
            label=outcome_label(outcome)
        )

    ax.axhline(
        -np.log10(0.05),
        color=RED,
        linestyle="--",
        label="FDR threshold: 0.05"
    )

    ax.set_title("Occupational characteristics and resilience")
    ax.set_xlabel("Adjusted regression coefficient")
    ax.set_ylabel("-log10(FDR-adjusted p-value)")
    ax.legend()

    save(
        fig, "08_resilience_evidence", source,
        "Contemporary O*NET features; exploratory associations only."
    )

    # 09: Sensitivity to inference method

    fig, ax = plt.subplots()

    outcomes = sorted(df["outcome"].unique())

    x = np.arange(len(outcomes))

    hc3 = [
        df.loc[
            df["outcome"].eq(o),
            "robust_p_fdr"
        ].lt(0.05).sum()
        for o in outcomes
    ]

    clustered = [
        df.loc[
            df["outcome"].eq(o),
            "clustered_p_fdr"
        ].lt(0.05).sum()
        for o in outcomes
    ]

    ax.bar(
        x - 0.18, hc3, 0.36,
        color=BLUE, label="HC3"
    )

    ax.bar(
        x + 0.18, clustered, 0.36,
        color=GREEN, label="Clustered"
    )

    ax.set_xticks(
        x, [outcome_label(o) for o in outcomes]
    )

    ax.set_ylabel("Features with FDR-adjusted p < 0.05")
    ax.set_title("Resilience findings depend on inference method")
    ax.legend()

    save(
        fig, "09_resilience_inference", source,
        "Statistical significance is sensitive to covariance estimation."
    )


def forecasting_charts():

    source = "strict_temporal_metrics.csv"
    df = read(source)

    employment = df[
        df["outcome"].eq("employment")
    ]

    # 10 and 11: Employment MAPE and RMSE

    for number, metric, ylabel in [
        (10, "mape", "Mean absolute percentage error (%)"),
        (11, "rmse", "Root mean squared error (jobs)")
    ]:

        fig, ax = plt.subplots()

        for model, group in employment.groupby("model"):

            group = group.sort_values("horizon")

            ax.plot(
                group["horizon"],
                group[metric],
                marker="o",
                linewidth=2,
                color=BLUE if model != "naive" else GRAY,
                label=label(model)
            )

        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Forecast horizon (years)")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"Employment forecast performance: {metric.upper()}"
        )
        ax.legend()

        save(
            fig,
            f"{number:02d}_employment_{metric}",
            source,
            "Strict retrospective evaluation; lower errors are better."
        )

    # 12: Wage forecast performance

    wage = df[
        df["outcome"].str.contains("wage")
    ].sort_values("horizon")

    fig, ax = plt.subplots()

    ax.bar(
        wage["horizon"],
        wage["mape"],
        color=BLUE,
        width=0.5
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Forecast horizon (years)")
    ax.set_ylabel("MAPE (%)")
    ax.set_title("Naive real median wage forecast accuracy")

    save(
        fig, "12_wage_forecast_accuracy", source,
        "The naive wage model was selected; no improvement over itself is claimed."
    )


def probability_charts():

    source = "probability_benchmark_metrics.csv"
    df = read(source)

    # 13: Brier skill

    employment = df[
        df["outcome"].eq("employment")
    ].copy()

    employment = employment.sort_values([
        "horizon", "event"
    ])

    labels = [
        f"{r.horizon}y | {r.event.replace('_', ' ')}"
        for r in employment.itertuples()
    ]

    fig, ax = plt.subplots()

    skill = employment["brier_skill_score"]

    ax.barh(
        labels,
        skill,
        color=[
            GREEN if v > 0 else RED
            for v in skill
        ]
    )

    ax.axvline(0, color=GRAY)
    ax.invert_yaxis()
    ax.set_xlabel("Brier skill relative to historical frequency")
    ax.set_title("Employment probability forecast skill")

    save(
        fig, "13_brier_skill", source,
        "Positive values indicate improvement over the historical frequency benchmark."
    )

    # 14: Calibration

    source = "forecast_calibration.csv"
    df = read(source)

    fig, ax = plt.subplots()

    for outcome, group in df.groupby("outcome"):

        ax.scatter(
            group["mean_probability"],
            group["observed_frequency"],
            s=np.sqrt(group["observations"]) * 4,
            alpha=0.55,
            label=outcome_label(outcome)
        )

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color=GRAY,
        label="Perfect calibration"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event frequency")
    ax.set_title("Retrospective probability calibration")
    ax.legend()

    save(
        fig, "14_probability_calibration", source,
        "Each point represents a separate event, horizon and probability bin."
    )

    # 15: Prediction interval coverage

    source = "probabilistic_forecast_metrics.csv"
    df = read(source)

    coverage = df.groupby([
        "outcome", "horizon"
    ])[["coverage_80", "coverage_95"]].mean().reset_index()

    fig, ax = plt.subplots()

    for outcome, group in coverage.groupby("outcome"):

        group = group.sort_values("horizon")

        color = (
            BLUE if outcome == "employment"
            else GREEN
        )

        for level in [80, 95]:

            ax.plot(
                group["horizon"],
                group[f"coverage_{level}"] * 100,
                marker="o",
                color=color,
                linestyle="-" if level == 80 else "--",
                label=f"{outcome_label(outcome)}: {level}%"
            )

    ax.axhline(80, color=GRAY, alpha=0.5)
    ax.axhline(95, color=GRAY, alpha=0.5)

    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Forecast horizon (years)")
    ax.set_ylabel("Observed interval coverage (%)")
    ax.set_title("Prediction interval coverage")
    ax.legend()

    save(
        fig, "15_prediction_interval_coverage", source,
        "Nominal interval coverage is not consistently achieved."
    )


def scenario_charts():

    source = "economic_scenario_summary.csv"
    df = read(source)

    # 16: Employment trajectories

    fig, ax = plt.subplots()

    for scenario, group in df.groupby("scenario"):

        group = group.sort_values("target_year")

        years = [2025] + group["target_year"].tolist()

        values = [
            group["employment_2025"].iloc[0]
        ] + group["scenario_employment"].tolist()

        ax.plot(
            years,
            np.array(values) / 1e6,
            marker="o",
            linewidth=2,
            color=SCENARIO_COLORS[scenario],
            label=SCENARIO_LABELS[scenario]
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("Employment (millions)")
    ax.set_title("Alternative occupational employment scenarios")
    ax.legend()

    save(
        fig, "16_employment_scenarios", source,
        "Conditional scenarios covering 571 selected occupations, not the entire US economy."
    )

    # 17: 2030 scenario impacts

    terminal = df[
        df["target_year"].eq(2030)
    ].sort_values("difference_from_baseline_pct")

    fig, ax = plt.subplots()

    ax.barh(
        terminal["scenario"].map(SCENARIO_LABELS),
        terminal["difference_from_baseline_pct"],
        color=terminal["scenario"].map(SCENARIO_COLORS)
    )

    ax.axvline(0, color=GRAY)
    ax.set_xlabel("Employment difference from baseline (%)")
    ax.set_title("Conditional employment impacts in 2030")

    save(
        fig, "17_scenario_impacts_2030", source,
        "Illustrative assumptions, not probability-weighted forecasts."
    )

    # 18: Exposure quartile impacts

    source = "economic_scenario_quartiles.csv"
    df = read(source)

    df = df[df["target_year"].eq(2030)]

    fig, ax = plt.subplots()

    for scenario, group in df.groupby("scenario"):

        group = group.sort_values("exposure_quartile")

        ax.plot(
            group["exposure_quartile"].astype(str),
            group["difference_from_baseline_pct"],
            marker="o",
            linewidth=2,
            color=SCENARIO_COLORS[scenario],
            label=SCENARIO_LABELS[scenario]
        )

    ax.axhline(0, color=GRAY)
    ax.set_xlabel("AI exposure quartile")
    ax.set_ylabel("Employment impact relative to baseline (%)")
    ax.set_title("Scenario impacts across exposure quartiles")
    ax.legend()

    save(
        fig, "18_scenario_exposure_quartiles", source,
        "Exposure percentiles determine illustrative scenario intensity."
    )


def sensitivity_charts():

    source = "economic_sensitivity_results.csv"
    df = read(source)

    # 19: Distribution of scenario outcomes

    fig, ax = plt.subplots()

    ax.hist(
        df["employment_impact_pct"],
        bins=30,
        color=BLUE,
        edgecolor="white"
    )

    ax.axvline(
        0, color=RED,
        linestyle="--"
    )

    ax.set_xlabel("2030 employment impact relative to baseline (%)")
    ax.set_ylabel("Number of parameter combinations")
    ax.set_title("Employment sensitivity across 625 combinations")

    save(
        fig, "19_sensitivity_distribution", source,
        "The parameter grid is not a probability distribution."
    )

    # 20: Adoption and demand sensitivity

    heatmap = df.pivot_table(
        index="adoption",
        columns="elasticity",
        values="employment_impact_pct",
        aggfunc="median"
    )

    fig, ax = plt.subplots()

    limit = max(
        abs(heatmap.to_numpy()).max(),
        0.01
    )

    image = ax.imshow(
        heatmap.to_numpy(),
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
        origin="lower"
    )

    ax.set_xticks(
        range(len(heatmap.columns)),
        heatmap.columns
    )

    ax.set_yticks(
        range(len(heatmap.index)),
        [
            f"{v:.0%}"
            for v in heatmap.index
        ]
    )

    for i in range(len(heatmap.index)):
        for j in range(len(heatmap.columns)):

            value = heatmap.iloc[i, j]

            ax.text(
                j, i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(value) > limit * 0.65
                    else NAVY
                )
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Median employment impact (%)"
    )

    ax.set_xlabel("Demand elasticity assumption")
    ax.set_ylabel("AI adoption assumption")
    ax.set_title("Employment sensitivity to adoption and demand")

    save(
        fig, "20_sensitivity_heatmap", source,
        "Median across tested productivity and displacement assumptions."
    )


def main():

    PNG.mkdir(parents=True, exist_ok=True)
    SVG.mkdir(parents=True, exist_ok=True)

    MANIFEST.clear()

    statistical_charts()
    econometric_charts()
    panel_charts()
    resilience_charts()
    forecasting_charts()
    probability_charts()
    scenario_charts()
    sensitivity_charts()

    manifest = pd.DataFrame(MANIFEST)

    if len(manifest) != 20:
        raise ValueError("Expected exactly 20 charts")

    manifest.to_csv(
        OUTPUT / "chart_manifest.csv",
        index=False
    )

    print("\nPUBLICATION VISUALIZATION SUMMARY")
    print("Charts:", len(manifest))
    print("PNG files:", len(list(PNG.glob("*.png"))))
    print("SVG files:", len(list(SVG.glob("*.svg"))))
    print("Manifest:", OUTPUT / "chart_manifest.csv")
    print("Visualization generation completed.")


if __name__ == "__main__":
    main()
