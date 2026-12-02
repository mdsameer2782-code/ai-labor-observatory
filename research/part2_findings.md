# Part 2: Empirical Research and Forecasting Findings

## Research Scope

- Historical period: 2014-2025.
- Forecast period: 2026-2030.
- Balanced research sample: 571 US occupations.
- Balanced panel observations: 6,852.
- Automated validation: 229 passing tests.

## Statistical Findings

General occupational AI exposure was positively associated
with employment growth and negatively associated with real
median wage growth in unadjusted analysis.

These associations were substantially weakened or became
statistically insignificant after controlling for baseline
characteristics and occupational major groups.

The results do not establish causal effects of AI.

## Panel Econometrics

Occupation and year fixed-effects models identified
exposure-related differences in historical employment and
wage trends.

After accounting for exposure-specific trends, additional
post-2022 level differences were not statistically
significant after multiple-testing correction.

## Occupational Resilience

217 occupational characteristics were eligible for analysis.

434 feature-outcome regressions were evaluated.

No features remained significant under HC3 inference
after false discovery rate correction.

Some employment associations remained significant under
clustered inference, but findings were sensitive to the
choice of covariance estimator.

Evidence for occupational resilience remains inconclusive.

## Historical Forecasting

The damped growth employment model achieved:

| Horizon | Model MAPE | Naive MAPE |
|---|---:|---:|
| 1 year | 6.40980% | 6.75150% |
| 2 years | 9.46937% | 10.26581% |
| 3 years | 11.59957% | 12.87835% |

Employment forecasts improved MAE and MAPE but produced
worse RMSE than the naive benchmark.

The naive model was selected for real median wages.

Forecast horizons beyond three years remain unvalidated.

## Probabilistic Forecasting

- Evaluation groups: 24.
- Positive Brier skill: 10 groups.
- Negative Brier skill: 2 groups.
- Zero Brier skill: 12 groups.

Employment probabilities demonstrated modest predictive
skill in several event categories.

Wage probabilities did not improve on historical
event-frequency benchmarks.

Calibration limitations remain substantial.

## Monte Carlo Simulation

- Forecast records: 5,685.
- Simulations per forecast: 10,000.
- Total marginal simulation draws: 56,850,000.

Simulations represent marginal occupational uncertainty,
not a joint model of national employment.

## Forecast Register

20 experimental probabilistic questions were registered
across 10 occupations for resolution using May 2028 data.

All forecasts remain open and unresolved.

The register is locally timestamped and has not yet been
independently publicly registered.

## Economic Scenario Analysis

2030 employment across the selected occupations:

| Scenario | Employment | Impact versus baseline |
|---|---:|---:|
| Baseline | 100.35 million | 0.00% |
| Gradual adoption | 99.84 million | -0.50% |
| Augmentation-led | 103.11 million | +2.75% |
| Displacement-led | 89.22 million | -11.09% |

These are conditional scenarios based on illustrative
economic assumptions, not causal estimates.

## Sensitivity Analysis

- Parameter combinations: 625.
- Positive scenarios: 104.
- Negative scenarios: 360.
- Neutral scenarios: 161.
- Minimum employment impact: -24.1140%.
- Median employment impact: -1.2656%.
- Maximum employment impact: +20.2495%.

Parameter combinations are not assigned probabilities.

## Hypothesis Assessment

H1: Evidence of unadjusted employment associations;
adjusted results are sensitive to specification.

H2: Evidence of unadjusted wage associations;
adjusted results are sensitive to specification.

H3: Untested because early-career employment data
were unavailable.

H4: Partially supported. Employment forecasting improved
MAE and MAPE but not RMSE. Wage forecasting did not
improve on the naive benchmark.

H5: Inconclusive. Occupational resilience findings
were sensitive to inference methodology.

## Remaining Limitations

- Occupational AI exposure does not measure actual adoption.
- Observational associations do not establish causality.
- OEWS historical estimates have comparability limitations.
- Conservative SOC screening does not guarantee equivalence.
- Retrospective sample selection may introduce bias.
- Historical publication-date availability was not verified.
- O*NET characteristics are contemporary cross-sectional data.
- External BLS projection benchmarking remains incomplete.
- Early-career employment analysis remains incomplete.
- Literature verification remains preliminary.
- Probability forecasts are not consistently well calibrated.
- Economic assumptions are illustrative and may overlap.
- Aggregate results cover selected occupations only.
- Passing software tests do not establish scientific validity.

## Completion Status

Core Part 2 computational work is complete.

The project is ready for visualization, dashboard development,
research reporting and publication preparation.
