from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
REPORTS = ROOT / "reports"
RESEARCH = ROOT / "research"
CHARTS = ROOT / "visualizations/publication/png"

st.set_page_config(
    page_title="AI Labor Observatory",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

EXPOSURES = {
    "General AI": "ai_exposure_score",
    "Language modeling": "language_modeling_exposure_score",
    "Image generation": "image_generation_exposure_score"
}

OUTCOMES = {
    "Employment": "employment",
    "Real median wage": "real_annual_median_wage"
}

COLORS = {
    "baseline": "#64748B",
    "gradual_adoption": "#2563EB",
    "augmentation_led": "#16836B",
    "displacement_led": "#C24141"
}


@st.cache_data
def load_data(filename):
    return pd.read_parquet(DATA / filename)


@st.cache_data
def load_report(filename):
    return pd.read_csv(REPORTS / filename)


def show_chart(fig):

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=30, r=30, t=65, b=30),
        font=dict(size=12),
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


def publication_chart(number):

    matches = sorted(
        CHARTS.glob(f"{number:02d}_*.png")
    )

    if matches:
        st.image(str(matches[0]))


def download_table(df, filename):

    st.download_button(
        "Download data (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )


def overview():

    st.title("AI Labor Observatory")

    st.markdown(
        "### Empirical research and probabilistic forecasting "
        "of AI-related employment transformation"
    )

    st.caption(
        "United States | Historical data: 2014-2025 | "
        "Experimental forecasts: 2026-2030"
    )

    a, b, c, d = st.columns(4)

    a.metric("Occupations", "571")
    b.metric("Panel observations", "6,852")
    c.metric("Future point forecasts", "5,685")
    d.metric("Historical years", "12")

    a, b, c, d = st.columns(4)

    a.metric("Backtest records", "81,820")
    b.metric("Simulation draws", "56.85M")
    c.metric("Economic combinations", "625")
    d.metric("Forecast questions", "20")

    st.divider()

    st.subheader("Principal research findings")

    st.markdown("""
- Unadjusted AI exposure was positively associated with
  employment growth and negatively associated with real
  median wage growth.
- These associations were sensitive to regression controls.
- Damped growth employment forecasts improved MAE and MAPE
  but produced worse RMSE than the naive benchmark.
- Probability forecasts demonstrated modest employment
  forecasting skill but substantial calibration limitations.
- Economic outcomes depend strongly on productivity,
  demand elasticity, adoption and displacement assumptions.
""")

    st.subheader("2030 conditional employment scenarios")

    df = load_report("economic_scenario_summary.csv")
    df = df[df["target_year"].eq(2030)]

    fig = px.bar(
        df,
        x="scenario",
        y="difference_from_baseline_pct",
        color="scenario",
        color_discrete_map=COLORS,
        labels={
            "scenario": "Scenario",
            "difference_from_baseline_pct":
                "Difference from baseline (%)"
        }
    )

    show_chart(fig)

    st.info(
        "This research is observational and experimental. "
        "It does not establish causal AI employment effects "
        "or represent official national forecasts."
    )


def historical_trends():

    st.title("Historical Labor Trends")

    panel = load_data(
        "balanced_research_panel.parquet"
    )

    outcome_name = st.selectbox(
        "Select labor indicator",
        list(OUTCOMES)
    )

    outcome = OUTCOMES[outcome_name]

    occupations = (
        panel[["occupation_code", "occupation_title"]]
        .drop_duplicates("occupation_code")
        .sort_values("occupation_title")
    )

    labels = dict(zip(
        occupations["occupation_code"],
        occupations["occupation_title"]
    ))

    selected = st.multiselect(
        "Select occupations",
        options=list(labels),
        default=list(labels)[:3],
        format_func=lambda code:
            f"{labels[code]} ({code})"
    )

    sample = panel[
        panel["occupation_code"].isin(selected)
    ].sort_values("year")

    if sample.empty:
        st.warning("Select at least one occupation.")
        return

    fig = px.line(
        sample,
        x="year",
        y=outcome,
        color="occupation_title",
        markers=True,
        labels={
            "year": "Year",
            outcome: outcome_name,
            "occupation_title": "Occupation"
        },
        title=f"Historical {outcome_name.lower()}"
    )

    show_chart(fig)

    st.caption(
        "Real wages are expressed in constant May 2025 dollars. "
        "OEWS historical comparisons have methodological limitations."
    )

    st.dataframe(
        sample[[
            "occupation_code",
            "occupation_title",
            "year",
            outcome
        ]],
        width="stretch",
        hide_index=True
    )

    download_table(
        sample,
        "historical_occupational_data.csv"
    )


def exposure_analysis():

    st.title("AI Exposure Analysis")

    df = load_data(
        "statistical_growth_dataset.parquet"
    )

    exposure_name = st.selectbox(
        "Exposure measure",
        list(EXPOSURES)
    )

    exposure = EXPOSURES[exposure_name]

    outcome = st.radio(
        "Historical outcome",
        [
            "employment_growth_pct",
            "real_wage_growth_pct"
        ],
        format_func=lambda x:
            "Employment growth"
            if x.startswith("employment")
            else "Real median wage growth",
        horizontal=True
    )

    sample = df.dropna(
        subset=[exposure, outcome]
    )

    fig = px.scatter(
        sample,
        x=exposure,
        y=outcome,
        hover_name="occupation_title",
        hover_data=["occupation_code"],
        opacity=0.65,
        labels={
            exposure: exposure_name,
            outcome: "Cumulative growth (%)"
        },
        title="AI exposure and occupational growth"
    )

    # Linear least-squares trendline without statsmodels.
    x = sample[exposure].to_numpy(dtype=float)
    y = sample[outcome].to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) >= 2 and np.unique(x).size >= 2:

        slope, intercept = np.polyfit(x, y, 1)

        x_line = np.linspace(x.min(), x.max(), 100)
        y_line = slope * x_line + intercept

        fig.add_trace(go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name="OLS trendline",
            line=dict(
                color="#DC2626",
                width=2
            ),
            hovertemplate=(
                "Exposure: %{x:.3f}<br>"
                "Fitted growth: %{y:.2f}%"
                "<extra>OLS trendline</extra>"
            )
        ))

    show_chart(fig)

    correlations = load_report(
        "statistical_correlations.csv"
    )

    correlations = correlations[
        correlations["exposure"].eq(exposure)
        & correlations["outcome"].eq(outcome)
    ]

    if not correlations.empty:

        row = correlations.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "Pearson correlation",
            f"{row['pearson_r']:.3f}"
        )

        b.metric(
            "Spearman correlation",
            f"{row['spearman_rho']:.3f}"
        )

        c.metric(
            "Observations",
            int(row["sample_size"])
        )

    st.warning(
        "Exposure scores measure potential technological "
        "exposure, not actual adoption or displacement."
    )

    publication_chart(2)


def econometric_evidence():

    st.title("Econometric Evidence")

    tabs = st.tabs([
        "Cross-sectional models",
        "Panel models",
        "Occupational resilience"
    ])

    with tabs[0]:

        df = load_report(
            "econometric_regression_results.csv"
        )

        outcome = st.selectbox(
            "Regression outcome",
            sorted(df["outcome"].unique())
        )

        inference = st.radio(
            "Confidence interval method",
            ["HC3", "Clustered"],
            horizontal=True
        )

        sample = df[
            df["outcome"].eq(outcome)
        ].copy()

        if inference == "HC3":
            lower, upper = "ci_lower", "ci_upper"
        else:
            lower = "clustered_ci_lower"
            upper = "clustered_ci_upper"

        sample["error_plus"] = (
            sample[upper] - sample["coefficient"]
        ).clip(lower=0)

        sample["error_minus"] = (
            sample["coefficient"] - sample[lower]
        ).clip(lower=0)

        fig = px.scatter(
            sample,
            x="coefficient",
            y="model",
            color="exposure",
            error_x="error_plus",
            error_x_minus="error_minus",
            title="Regression specification sensitivity"
        )

        fig.add_vline(
            x=0,
            line_dash="dash"
        )

        show_chart(fig)

        st.dataframe(
            sample,
            width="stretch",
            hide_index=True
        )

        download_table(
            sample,
            "econometric_results.csv"
        )

    with tabs[1]:

        publication_chart(6)
        publication_chart(7)

        df = load_report(
            "panel_regression_results.csv"
        )

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

    with tabs[2]:

        publication_chart(8)
        publication_chart(9)

        df = load_report(
            "resilience_feature_results.csv"
        )

        st.dataframe(
            df.sort_values("robust_p_fdr"),
            width="stretch",
            hide_index=True
        )

    st.caption(
        "Regression estimates are observational. "
        "Statistical significance does not establish causality."
    )


def occupational_forecasting():

    st.title("Occupational Forecasting")

    df = load_data(
        "probabilistic_forecasts.parquet"
    )

    panel = load_data(
        "balanced_research_panel.parquet"
    )

    occupations = (
        df[["occupation_code", "occupation_title"]]
        .drop_duplicates("occupation_code")
        .sort_values("occupation_title")
    )

    labels = dict(zip(
        occupations["occupation_code"],
        occupations["occupation_title"]
    ))

    occupation = st.selectbox(
        "Occupation",
        options=list(labels),
        format_func=lambda code:
            f"{labels[code]} ({code})"
    )

    available = df.loc[
        df["occupation_code"].eq(occupation),
        "outcome"
    ].unique()

    outcome = st.selectbox(
        "Forecast outcome",
        available,
        format_func=lambda x:
            "Employment"
            if x == "employment"
            else "Real median wage"
    )

    sample = df[
        df["occupation_code"].eq(occupation)
        & df["outcome"].eq(outcome)
    ].sort_values("target_year")

    historical = panel[
        panel["occupation_code"].eq(occupation)
    ].sort_values("year")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historical["year"],
        y=historical[outcome],
        mode="lines+markers",
        name="Historical",
        line=dict(color="#172B4D")
    ))

    for level, color in [
        (95, "rgba(37,99,235,0.10)"),
        (80, "rgba(37,99,235,0.20)")
    ]:

        fig.add_trace(go.Scatter(
            x=sample["target_year"],
            y=sample[f"upper_{level}"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip"
        ))

        fig.add_trace(go.Scatter(
            x=sample["target_year"],
            y=sample[f"lower_{level}"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=color,
            name=f"{level}% prediction interval"
        ))

    fig.add_trace(go.Scatter(
        x=sample["target_year"],
        y=sample["point_forecast"],
        mode="lines+markers",
        line=dict(
            color="#2563EB",
            dash="dash"
        ),
        name="Point forecast"
    ))

    fig.add_vline(
        x=2025,
        line_dash="dot"
    )

    fig.update_layout(
        title=labels[occupation],
        xaxis_title="Year",
        yaxis_title=(
            "Employment"
            if outcome == "employment"
            else "Real median annual wage (USD)"
        )
    )

    show_chart(fig)

    year = st.selectbox(
        "Probability forecast year",
        sample["target_year"].tolist()
    )

    row = sample[
        sample["target_year"].eq(year)
    ].iloc[0]

    a, b, c, d = st.columns(4)

    a.metric(
        "Decline of at least 5%",
        f"{row['prob_decline_5pct']:.1%}"
    )

    b.metric(
        "Decline of at least 10%",
        f"{row['prob_decline_10pct']:.1%}"
    )

    c.metric(
        "Growth of at least 5%",
        f"{row['prob_growth_5pct']:.1%}"
    )

    d.metric(
        "Growth of at least 10%",
        f"{row['prob_growth_10pct']:.1%}"
    )

    st.caption(
        "Events are measured relative to the 2025 baseline. "
        "Threshold events overlap and are not mutually exclusive."
    )

    st.warning(
        "Experimental probabilities are not consistently calibrated. "
        "Forecast horizons beyond three years are unvalidated."
    )

    download_table(
        sample,
        "occupation_forecasts.csv"
    )


def forecast_evaluation():

    st.title("Forecast Evaluation")

    tabs = st.tabs([
        "Point forecast accuracy",
        "Probability skill",
        "Calibration and coverage"
    ])

    with tabs[0]:

        df = load_report(
            "strict_temporal_metrics.csv"
        )

        outcome = st.selectbox(
            "Evaluation outcome",
            df["outcome"].unique()
        )

        metric = st.selectbox(
            "Error metric",
            ["mape", "mae", "rmse"]
        )

        sample = df[
            df["outcome"].eq(outcome)
        ]

        fig = px.line(
            sample.sort_values("horizon"),
            x="horizon",
            y=metric,
            color="model",
            markers=True,
            title="Retrospective forecasting performance"
        )

        show_chart(fig)

        st.dataframe(
            sample,
            width="stretch",
            hide_index=True
        )

    with tabs[1]:

        df = load_report(
            "probability_benchmark_metrics.csv"
        )

        publication_chart(13)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

    with tabs[2]:

        publication_chart(14)
        publication_chart(15)

    st.info(
        "Retrospective evaluation is not independent "
        "prospective validation. Historical release-date "
        "availability and sample selection remain limitations."
    )


def economic_scenarios():

    st.title("Economic Scenario Analysis")

    df = load_report(
        "economic_scenario_summary.csv"
    )

    fig = px.line(
        df.sort_values("target_year"),
        x="target_year",
        y="scenario_employment",
        color="scenario",
        color_discrete_map=COLORS,
        markers=True,
        labels={
            "target_year": "Year",
            "scenario_employment": "Employment",
            "scenario": "Scenario"
        },
        title="Conditional employment trajectories"
    )

    show_chart(fig)

    st.subheader("Interactive sensitivity analysis")

    sensitivity = load_report(
        "economic_sensitivity_results.csv"
    )

    a, b = st.columns(2)

    with a:

        adoption = st.select_slider(
            "AI adoption assumption",
            options=sorted(
                sensitivity["adoption"].unique()
            ),
            value=0.5,
            format_func=lambda x: f"{x:.0%}"
        )

        productivity = st.select_slider(
            "Productivity gain",
            options=sorted(
                sensitivity["productivity"].unique()
            ),
            value=0.2,
            format_func=lambda x: f"{x:.0%}"
        )

    with b:

        elasticity = st.select_slider(
            "Demand elasticity",
            options=sorted(
                sensitivity["elasticity"].unique()
            ),
            value=1.0
        )

        displacement = st.select_slider(
            "Additional displacement",
            options=sorted(
                sensitivity["displacement"].unique()
            ),
            value=0.1,
            format_func=lambda x: f"{x:.0%}"
        )

    sample = sensitivity[
        np.isclose(
            sensitivity["adoption"], adoption
        )
        & np.isclose(
            sensitivity["productivity"], productivity
        )
        & np.isclose(
            sensitivity["elasticity"], elasticity
        )
        & np.isclose(
            sensitivity["displacement"], displacement
        )
    ]

    if not sample.empty:

        row = sample.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "2030 scenario employment",
            f"{row['scenario_employment']/1e6:.2f}M"
        )

        b.metric(
            "Impact relative to baseline",
            f"{row['employment_impact_pct']:+.2f}%"
        )

        c.metric(
            "Employment difference",
            f"{row['employment_difference']:+,.0f}"
        )

    publication_chart(20)

    st.warning(
        "All scenarios use illustrative assumptions. "
        "The parameter grid is not a probability distribution. "
        "Results cover 571 selected occupations only."
    )

    download_table(
        sensitivity,
        "economic_sensitivity_results.csv"
    )


def methodology():

    st.title("Research Methodology")

    for filename, title in [
        ("research_protocol.md", "Research protocol"),
        ("research_questions.md", "Research questions"),
        ("hypotheses.md", "Hypotheses"),
        ("part2_findings.md", "Research findings"),
        ("methodology_limitations.md", "Limitations"),
        ("literature_synthesis.md", "Literature synthesis")
    ]:

        path = RESEARCH / filename

        if path.exists():

            with st.expander(title):

                st.markdown(
                    path.read_text(
                        encoding="utf-8-sig"
                    )
                )

    st.subheader("Data source registry")

    registry = pd.read_csv(
        ROOT / "data/source_registry.csv"
    )

    st.dataframe(
        registry,
        width="stretch",
        hide_index=True
    )

    st.subheader("Experimental forecast register")

    register = pd.read_csv(
        ROOT / "forecasts/forecast_register.csv"
    )

    st.dataframe(
        register,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Forecasts remain unresolved until their specified "
        "resolution conditions are satisfied."
    )


PAGES = {
    "Research Overview": overview,
    "Historical Labor Trends": historical_trends,
    "AI Exposure Analysis": exposure_analysis,
    "Econometric Evidence": econometric_evidence,
    "Occupational Forecasting": occupational_forecasting,
    "Forecast Evaluation": forecast_evaluation,
    "Economic Scenarios": economic_scenarios,
    "Research Methodology": methodology
}


def main():

    with st.sidebar:

        st.title("AI Labor Observatory")

        st.caption(
            "Independent empirical research project"
        )

        page = st.radio(
            "Research navigation",
            list(PAGES)
        )

        st.divider()

        st.markdown(
            "**Research scope**\n\n"
            "United States\n\n"
            "2014-2025 historical data\n\n"
            "2026-2030 experimental forecasts"
        )

        st.caption(
            "Research prototype. "
            "Not an official economic forecasting service."
        )

    PAGES[page]()


if __name__ == "__main__":
    main()
