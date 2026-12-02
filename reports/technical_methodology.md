# AI Labor Observatory
# Technical Methodology and Model Documentation

Author: Mohammad Sameer
Date: December 2026
Version: 1.0

## 1. Research Architecture

The research pipeline consists of:

1. Raw data acquisition and checksum verification.
2. Occupational data cleaning and classification screening.
3. AI exposure integration.
4. Inflation adjustment and balanced panel construction.
5. Exploratory and statistical analysis.
6. Cross-sectional and panel econometrics.
7. Occupational resilience analysis.
8. Historical forecasting and model selection.
9. Probabilistic forecasting and Monte Carlo simulation.
10. Economic scenario and sensitivity analysis.
11. Visualization, reporting and dashboard presentation.

## 2. Data Architecture

Historical period: 2014-2025.
Forecast period: 2026-2030.
Primary geography: United States.

Integrated inventory: 9,808 observations.
Screened research panel: 6,907 observations.
Balanced research panel: 6,852 observations.
Balanced occupations: 571.

The analytical unit is an occupation-year identified
by its six-digit Standard Occupational Classification code.

Occupational classification screening uses conservative
crosswalk and title matching rules.

Matching does not guarantee historical occupational
equivalence.

## 3. Data Transformation

### 3.1 Inflation Adjustment

RealWage(i,t) = NominalWage(i,t) * CPI(2025) / CPI(t)

Where:

- i identifies the occupation.
- t identifies the observation year.
- CPI(t) is the May CPI-U observation.
- CPI(2025) = 321.465.

All real wages are expressed in constant May 2025 dollars.

### 3.2 Cumulative Growth

Growth(i) = 100 * [Y(i,2025) / Y(i,2014) - 1]

The calculation requires a positive baseline and a
valid nonnegative endpoint.

Missing observations are not automatically imputed.

### 3.3 Exposure Standardization

Z(i) = [Exposure(i) - MeanExposure] / SDExposure

Exposure measures include:

- General occupational AI exposure.
- Language modeling exposure.
- Image generation exposure.

Exposure measures are analyzed separately because
of substantial correlation between them.

## 4. Statistical Analysis

### 4.1 Pearson Correlation

r = Cov(X,Y) / [SD(X) * SD(Y)]

Pearson correlation measures linear association.

### 4.2 Spearman Correlation

Spearman correlation measures Pearson correlation
between ranked observations.

It captures monotonic relationships without requiring
a linear functional relationship.

### 4.3 Exposure Quartiles

Occupations are divided into four exposure groups.

The principal comparison is:

Difference = MeanGrowth(Q4) - MeanGrowth(Q1)

Welch's t-test evaluates differences in group means.

The Mann-Whitney U test evaluates rank-based
distributional differences.

Holm correction controls multiple testing within
the defined statistical test families.

## 5. Cross-Sectional Econometrics

### 5.1 Model M1

Growth(i) = alpha + beta * Z(i) + error(i)

### 5.2 Model M2

Growth(i) = alpha + beta * Z(i)
          + gamma * log(Employment(i,2014))
          + error(i)

### 5.3 Model M3

Growth(i) = alpha + beta * Z(i)
          + gamma * log(Employment(i,2014))
          + delta * log(RealWage(i,2014))
          + error(i)

### 5.4 Model M4

Growth(i) = alpha + beta * Z(i)
          + gamma * log(Employment(i,2014))
          + delta * log(RealWage(i,2014))
          + SOCGroupEffects(i)
          + error(i)

The models use ordinary least squares.

HC3 covariance estimation addresses heteroskedasticity.

Clustered covariance estimation groups observations
by occupational major group.

The regression coefficient beta represents the
associated difference in cumulative growth, measured
in percentage points per exposure standard deviation.

The models are observational and do not identify
causal AI effects.

Baseline wage controls may introduce mathematical
coupling when wage growth is the dependent variable.

Inference using 22 occupational clusters requires
additional caution.

## 6. Panel Econometrics

Define:

Trend(t) = t - 2014

Post(t) = 1 if t >= 2023, otherwise 0.

### 6.1 Model P1

log(Y(i,t)) = OccupationFE(i) + YearFE(t)
            + beta * Z(i) * Trend(t)
            + error(i,t)

### 6.2 Model P2

log(Y(i,t)) = OccupationFE(i) + YearFE(t)
            + theta * Z(i) * Post(t)
            + error(i,t)

### 6.3 Model P3

log(Y(i,t)) = OccupationFE(i) + YearFE(t)
            + beta * Z(i) * Trend(t)
            + theta * Z(i) * Post(t)
            + error(i,t)

Occupation fixed effects absorb time-invariant
occupational characteristics.

Year fixed effects absorb common annual variation.

Time-invariant exposure main effects cannot be
separately identified with occupation fixed effects.

Standard errors are clustered by occupation.

Exact percentage transformation:

PercentageChange = 100 * [exp(coefficient) - 1]

The post-2022 interaction represents an additional
level association, not a post-2022 slope change.

These specifications do not constitute a causal
difference-in-differences research design.

## 7. Occupational Resilience

O*NET occupational features are screened using:

- Minimum feature coverage of 80%.
- Nonconstant feature values.
- Minimum regression sample of 100 observations.

Eligible features are standardized.

The regression specification includes:

- Standardized occupational feature.
- General AI exposure.
- Baseline log employment.
- Baseline log real wage.
- Occupational major-group effects.

217 eligible features are evaluated across two
outcomes, producing 434 regression models.

Benjamini-Hochberg false discovery rate correction
is applied to feature-outcome tests.

Contemporary O*NET characteristics are used as
cross-sectional measurements, not historical values.

The analysis is exploratory and does not establish
causal resilience mechanisms.

## 8. Point Forecasting Models

Four forecasting models are evaluated.

### 8.1 Naive Forecast

Forecast(T+h) = Y(T)

The latest observed value is carried forward.

### 8.2 Compound Growth

g = [log(Y(T)) - log(Y(first))] / elapsedYears

Forecast(T+h) = Y(T) * exp(g*h)

### 8.3 Log-Linear Forecast

log(Y(t)) = a + b*t + error(t)

Forecast(T+h) = exp(a + b*(T+h))

Time is measured consistently relative to the
first training observation.

### 8.4 Damped Growth

Damping factor = 0.8

Forecast(T+h) =
    Y(T) * exp(g * Sum[0.8^j, j=1,...,h])

Damping reduces the influence of historical growth
as the forecast horizon increases.

All models require at least four valid positive
historical observations.

## 9. Historical Backtesting

Forecast origins: 2018-2024.
Evaluated horizons: one, two and three years.

Training observations are restricted to years
at or before the forecast origin.

Future target observations are excluded from
model fitting.

Model selection uses historical targets through 2022.

The stricter retrospective evaluation uses:

- Forecast origin >= 2022.
- Target year > 2022.

Model selection minimizes development-period MAPE.

Employment model: damped growth.
Real median wage model: naive.

The balanced sample was constructed retrospectively,
and historical publication-date availability was
not independently verified.

Consequently, this evaluation is not a pristine
prospective holdout experiment.

## 10. Forecast Evaluation Metrics

Forecast error:

e = Prediction - Actual

Mean Absolute Error:

MAE = Mean(|e|)

Root Mean Squared Error:

RMSE = sqrt(Mean(e^2))

Mean Absolute Percentage Error:

MAPE = 100 * Mean(|e / Actual|)

Benchmark skill:

Skill = 1 - ModelError / BenchmarkError

Positive skill indicates improvement relative to
the benchmark for the specified error metric.

Employment damped growth improves MAE and MAPE,
but performs worse on RMSE in stricter evaluation.

## 11. Probabilistic Forecasting

Historical log residuals are defined as:

r = log(Actual / PointForecast)

An empirical predictive distribution is constructed:

SimulatedOutcome = PointForecast * exp(r)

Residuals are pooled by outcome and forecast horizon.

At least 100 valid residual observations are required.

For horizons exceeding three years:

ResidualScale = sqrt(h / 3)

This extrapolation is an uncertainty assumption,
not an empirically validated long-horizon model.

Prediction intervals use empirical quantiles:

80% interval: 10th and 90th percentiles.
95% interval: 2.5th and 97.5th percentiles.

Threshold events include:

- Decline of at least 5%.
- Decline of at least 10%.
- Growth of at least 5%.
- Growth of at least 10%.

Smoothed probability:

p = (EventCount + 1) / (ResidualCount + 2)

Future events are measured relative to the 2025
baseline. Retrospective events use their respective
forecast-origin baselines.

## 12. Probability Evaluation

Brier score:

BS = Mean((p - y)^2)

Where:

- p is the forecast probability.
- y is the resolved binary outcome.

Brier skill score:

BSS = 1 - ModelBS / BenchmarkBS

The benchmark uses historical event frequencies
available through the relevant forecast origin,
with probability smoothing.

Calibration compares predicted probabilities
against observed event frequencies.

Only resolved historical events contribute to
probability evaluation.

The 20 future registered questions remain unresolved
until their specified resolution criteria are met.

## 13. Monte Carlo Simulation

Simulation draws per forecast: 10,000.
Random seed: 42.
Future forecast records: 5,685.

Total marginal draws:

5,685 * 10,000 = 56,850,000.

Historical log residuals are sampled with replacement.

Simulation outputs include:

- Predictive means and medians.
- Standard deviations.
- Empirical prediction intervals.
- Threshold-event probabilities.
- Monte Carlo standard errors.

Approximate probability simulation error:

MCSE = sqrt(p * (1-p) / N)

Monte Carlo sampling approximates the assumed
predictive distribution.

It does not improve model calibration by itself.

Cross-occupation dependence is not modeled.

## 14. Economic Scenario Model

Define:

a = adoption intensity.
e = occupational exposure percentile.
p = productivity assumption.
eta = demand elasticity.
d = additional displacement assumption.

Productivity multiplier:

P = 1 + a*e*p

Demand multiplier:

D = P^eta

Employment multiplier:

M = (D/P) * (1 - a*e*d)

Equivalent formulation:

M = P^(eta-1) * (1 - a*e*d)

Scenario employment:

ScenarioEmployment = BaselineForecast * M

Relative employment impact:

Impact = 100 * (ScenarioEmployment /
                BaselineForecast - 1)

Adoption increases linearly from the 2025 baseline
toward the specified 2030 scenario assumption.

Exposure percentiles are not actual adoption rates.

## 15. Scenario Assumptions

Baseline:
Adoption = 0
Productivity = 0
Demand elasticity = 0
Displacement = 0

Gradual adoption:
Adoption = 0.25
Productivity = 0.10
Demand elasticity = 0.8
Displacement = 0.02

Augmentation-led:
Adoption = 0.60
Productivity = 0.25
Demand elasticity = 1.5
Displacement = 0.03

Displacement-led:
Adoption = 0.80
Productivity = 0.30
Demand elasticity = 0.5
Displacement = 0.15

These parameters are illustrative assumptions rather
than estimated structural economic parameters.

## 16. Sensitivity Analysis

Adoption grid:
0, 0.25, 0.50, 0.75, 1.00

Productivity grid:
0, 0.10, 0.20, 0.30, 0.40

Demand elasticity grid:
0, 0.50, 1.00, 1.50, 2.00

Displacement grid:
0, 0.05, 0.10, 0.15, 0.20

Total parameter combinations:

5 * 5 * 5 * 5 = 625

Each combination is evaluated across the 571
occupations in the 2030 employment forecast sample.

The grid is not assigned probability weights.

Sensitivity outcomes must not be interpreted
as a probability distribution.

## 17. Software Validation

The project uses Python 3.11 and includes:

- pandas and NumPy for data processing.
- SciPy for statistical analysis.
- statsmodels for cross-sectional econometrics.
- linearmodels for panel econometrics.
- Matplotlib and Plotly for visualization.
- Streamlit for dashboard presentation.
- ReportLab for PDF generation.
- pypdf for PDF inspection.
- pytest for automated testing.

The latest confirmed test suite contains
252 passing tests.

Automated validation covers data integrity,
model implementation, forecasting, economic
scenarios, visualization and dashboard execution.

Passing tests do not establish scientific validity.

## 18. Reproducibility

The project maintains:

- Raw dataset checksums.
- Source registries.
- Data dictionaries.
- Dataset provenance.
- Dependency version records.
- Deterministic simulation seeds.
- Historical evaluation outputs.
- Forecast resolution criteria.
- Publication visualization manifests.

Reproduction requires access to the original
datasets and compatible software dependencies.

## 19. Scientific Limitations

The research cannot establish causal AI effects.

Additional limitations include:

- Historical occupational comparability.
- Retrospective sample selection.
- Incomplete literature verification.
- Missing age-specific employment data.
- Unavailable external projection benchmarks.
- Limited probability calibration.
- Unvalidated four-year and five-year forecasts.
- Illustrative economic scenario assumptions.
- Potential overlap between productivity and
  displacement mechanisms.
- Absence of cross-occupation simulation dependence.

## 20. Research Status

This project is an independent research prototype.

It provides an integrated framework for empirical
labor market research and experimental forecasting.

The results are not peer reviewed, official economic
projections or investment recommendations.
