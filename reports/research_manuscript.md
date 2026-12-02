# AI Labor Observatory

## Empirical Analysis and Probabilistic Forecasting of AI-Driven Employment Transformation

**Author:** Mohammad Sameer

**Research type:** Independent empirical research

**Date:** December 2026

## Abstract

This study investigates associations between occupational
artificial intelligence exposure, employment growth and
real wage growth in the United States.

The research integrates occupational employment and wage
statistics, AI exposure measures, occupational characteristics
and inflation data. The balanced analytical sample contains
571 occupations and 6,852 occupation-year observations
covering 2014-2025.

The methodology combines descriptive statistics,
cross-sectional regression, panel fixed-effects estimation,
historical forecasting, probabilistic evaluation, Monte Carlo
simulation and economic sensitivity analysis.

Unadjusted results indicate positive associations between
AI exposure and employment growth and negative associations
with real median wage growth. These associations weaken
under additional regression controls.

Damped growth employment forecasts outperform naive
benchmarks on mean absolute error and mean absolute
percentage error, but not root mean squared error.

Probability forecasts demonstrate modest predictive skill
for employment events, while calibration remains limited.

Conditional economic scenarios illustrate substantial
variation in possible employment outcomes through 2030.

The findings emphasize uncertainty, model sensitivity
and the distinction between technological exposure,
actual adoption and causal employment effects.

**Keywords:** Artificial intelligence, labor economics,
occupational exposure, econometrics, probabilistic
forecasting, employment, wage growth.

## 1. Introduction

Artificial intelligence may transform labor markets through
task automation, worker augmentation, productivity growth
and changes in demand for occupational skills.

However, technological exposure does not necessarily
translate into job displacement. Employment outcomes depend
on organizational adoption, economic demand, institutional
conditions and the creation of new tasks.

This research investigates historical occupational
associations and develops experimental forecasting models
for employment and real wages.

The primary objective is to evaluate evidence rather than
assume that AI exposure necessarily increases or decreases
employment.

## 2. Research Questions

The study investigates:

1. Associations between AI exposure and employment growth.
2. Differences in real wage growth across exposure levels.
3. Potential differences in early-career employment.
4. Occupational characteristics associated with resilience.
5. Historical forecasting accuracy.
6. Improvements over simple forecasting benchmarks.
7. Employment sensitivity to alternative economic assumptions.
8. Probabilities of future occupational employment and
   wage events.

Early-career employment remains an open research question
because suitable age-specific occupational data were
not collected.

## 3. Literature Review

The preliminary literature review contains 25 registered
publications, including research on occupational AI
exposure, technological displacement, productivity,
wage inequality and forecasting evaluation.

Felten, Raj and Seamans (2021) provide occupational AI
exposure measures that support comparative analysis
across occupations.

Acemoglu and Restrepo examine technological displacement
and the relationship between automation and new tasks.

Research on generative AI productivity indicates that
performance effects can vary across workers, tasks and
organizational settings.

Forecasting literature emphasizes proper scoring rules,
calibration and evaluation against appropriate benchmarks.

Eighteen substantive abstracts were reviewed.
Seven publications require further content verification.
This review is preliminary rather than systematic,
and full-text verification remains incomplete.

## 4. Data and Sample Construction

The principal data sources include:

- BLS Occupational Employment and Wage Statistics.
- Occupational AI Exposure datasets.
- Language modeling and image generation exposure scores.
- BLS occupational classification crosswalks.
- Consumer Price Index for All Urban Consumers.
- O*NET occupational characteristics.
- World Bank international labor indicators.

The integrated occupational inventory contains 9,808
observations.

Conservative occupational classification and exposure
matching retain 6,907 observations across 586 occupations.

The balanced analytical panel contains 571 occupations
observed over 12 years, producing 6,852 observations.

Real wages are expressed in constant May 2025 dollars.

Missing observations are retained as missing rather than
automatically imputed.

International labor indicators provide contextual
comparisons and are not pooled into the primary US
occupational regressions.

## 5. Research Methodology

### 5.1 Statistical Analysis

Pearson and Spearman correlations evaluate associations
between exposure scores and cumulative occupational growth.

Exposure quartile comparisons examine differences between
the highest and lowest exposure groups.

Multiple-testing adjustments reduce the risk of interpreting
chance associations as substantive evidence.

### 5.2 Cross-Sectional Econometrics

Ordinary least squares regression estimates associations
between standardized exposure scores and employment or
real wage growth.

Specifications progressively introduce baseline employment,
baseline real wages and occupational major-group controls.

HC3 and occupational-group clustered covariance estimates
evaluate sensitivity to statistical inference methods.

### 5.3 Panel Econometrics

Occupation and year fixed effects account for
time-invariant occupational differences and common
annual variation.

Time-invariant exposure scores are interacted with time
trends and post-2022 indicators.

These models identify differential associations rather
than causal treatment effects.

### 5.4 Occupational Resilience

O*NET occupational characteristics are screened for
coverage and variation.

A total of 217 eligible characteristics are evaluated
through 434 feature-outcome regressions.

False discovery rate correction addresses multiple
hypothesis testing.

### 5.5 Forecasting

Four forecasting approaches are evaluated:

- Naive forecasting.
- Compound growth.
- Log-linear forecasting.
- Damped growth.

Historical backtesting uses observations through each
forecast origin.

Model selection uses historical targets through 2022.
Stricter retrospective evaluation restricts forecast
origins to 2022 or later and targets to after 2022.

Historical data release dates were not independently
verified, and retrospective sample selection remains
a limitation.

### 5.6 Probabilistic Forecasting

Historical log forecast errors provide empirical
predictive distributions.

Forecast events include employment and wage increases
or decreases of at least 5% and 10%.

Probability evaluation uses Brier scores, calibration
comparisons and historical event-frequency benchmarks.

### 5.7 Monte Carlo Simulation

Each future occupation-outcome-year forecast is evaluated
using 10,000 marginal simulation draws.

The simulation produces empirical prediction intervals
and threshold-event probabilities.

The model does not estimate a joint distribution of
employment across occupations.

## 6. Empirical Results

General AI exposure has an unadjusted Pearson correlation
of approximately 0.146 with employment growth and -0.400
with real median wage growth.

The highest general AI exposure quartile experienced
mean employment growth approximately 18.66 percentage
points greater than the lowest quartile.

The corresponding real wage growth difference was
approximately -11.72 percentage points.

However, fully adjusted cross-sectional models do not
retain statistically significant exposure coefficients
after multiple-testing correction.

Panel estimates indicate exposure-related historical
trend differences. Additional post-2022 level differences
are not statistically significant after accounting for
exposure-specific trends and multiple testing.

Occupational resilience results are sensitive to the
covariance estimator. No characteristics remain significant
under HC3 inference after false discovery rate correction.

These findings do not establish causal AI employment
or wage effects.

## 7. Forecasting Results

The historical forecasting dataset contains 81,820
model forecast records.

The stricter retrospective evaluation produces the
following employment forecasting results:

| Horizon | Damped growth MAPE | Naive MAPE |
|---|---:|---:|
| One year | 6.41% | 6.75% |
| Two years | 9.47% | 10.27% |
| Three years | 11.60% | 12.88% |

Damped growth improves employment MAPE by approximately
5.06%, 7.76% and 9.93% relative to the naive benchmark.

Employment MAE also improves, while RMSE deteriorates
across all three horizons.

The naive model is selected for real median wage forecasts.

Its retrospective MAPE is approximately 2.82%, 4.02%
and 4.73% across the three evaluated horizons.

The future forecasting dataset contains 5,685 point
forecasts covering 2026-2030.

Forecast horizons beyond three years remain unvalidated.

## 8. Probabilistic Forecasting Results

The probability benchmark evaluation contains 24
outcome-horizon-event groups.

Ten groups outperform historical event-frequency
benchmarks, two underperform and twelve match them.

All positive and negative skill differences occur
among employment events.

Wage probability forecasts provide no improvement over
the historical event-frequency benchmark.

Several event categories exhibit substantial differences
between predicted probabilities and observed frequencies.

Monte Carlo analysis generates 56,850,000 marginal draws
across 5,685 future forecast records.

Twenty experimental forecast questions are registered
across ten occupations for resolution using May 2028 data.

The forecasts remain unresolved and are locally
timestamped rather than independently publicly registered.

## 9. Economic Scenario Analysis

The economic model evaluates employment sensitivity
to adoption, productivity, demand elasticity and
additional displacement assumptions.

The baseline forecast estimates approximately 100.35
million jobs in 2030 across the selected occupations.

| Scenario | Employment | Difference from baseline |
|---|---:|---:|
| Baseline | 100.35 million | 0.00% |
| Gradual adoption | 99.84 million | -0.50% |
| Augmentation-led | 103.11 million | +2.75% |
| Displacement-led | 89.22 million | -11.09% |

These estimates describe conditional outcomes under
illustrative assumptions.

They are not official national employment projections
or estimates of causal AI effects.

## 10. Sensitivity Analysis

The economic sensitivity analysis evaluates 625
parameter combinations across 571 occupations.

Of these combinations:

- 104 produce positive employment impacts.
- 360 produce negative employment impacts.
- 161 produce neutral employment impacts.

The minimum employment impact is -24.11% relative
to the baseline.

The median impact is -1.27%, and the maximum is +20.25%.

The parameter grid is not a probability distribution.
The proportion of negative combinations must not be
interpreted as the probability of future job losses.

## 11. Discussion

The empirical results demonstrate the importance of
distinguishing unadjusted associations from controlled
econometric evidence.

Forecasting results also illustrate why model performance
should be evaluated using multiple error metrics.

A model that improves average percentage errors may still
produce larger errors for some occupations.

The economic scenarios demonstrate that productivity
improvements alone do not determine employment outcomes.
Demand responses and displacement assumptions can
substantially alter conditional results.

## 12. Limitations

The principal limitations include:

- Observational research cannot establish causality.
- AI exposure does not directly measure adoption.
- Historical OEWS estimates have comparability limitations.
- Conservative SOC screening does not guarantee equivalence.
- Balanced sample selection may introduce retrospective bias.
- The sample does not represent the entire US labor market.
- Contemporary O*NET features are not historical measurements.
- Early-career employment analysis remains incomplete.
- External BLS projection benchmarking remains unavailable.
- Full-text literature verification remains incomplete.
- Historical data publication dates were not verified.
- Probability forecasts are not consistently calibrated.
- Four-year and five-year forecast horizons are unvalidated.
- Economic scenario parameters are illustrative.
- Productivity and displacement assumptions may overlap.
- Monte Carlo simulations do not model cross-occupation
  dependence.

## 13. Conclusion

This research develops an integrated framework for
occupational labor market analysis, statistical evaluation,
experimental forecasting and economic sensitivity analysis.

The findings provide evidence of historical associations
between AI exposure and labor outcomes, but these
associations are sensitive to model specification.

Employment forecasting demonstrates improvements over
naive benchmarks on selected error metrics, while
probabilistic calibration requires further development.

Future research should incorporate verified historical
data vintages, external projection benchmarks, age-specific
employment information and prospective forecast evaluation.

## 14. Reproducibility

The project includes Python research modules, source
registries, data dictionaries, forecast evaluation
outputs, 30 analytical charts and an interactive
Streamlit dashboard.

At manuscript preparation, the automated test suite
contains 252 passing tests.

Software validation supports reproducibility and
implementation reliability but does not establish
scientific validity.

## 15. References

The preliminary bibliography is maintained in
research/references.bib.

Publication metadata, source links and content
verification status are maintained in
research/literature_review.csv.

The final formatted report should distinguish reviewed
evidence from publications registered for further review.
