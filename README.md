# AI Labor Observatory

### Empirical Analysis and Probabilistic Forecasting of AI-Driven Employment Transformation

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/Tests-262%20Passed-brightgreen)
![Research](https://img.shields.io/badge/Research-Independent-blue)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Validated-brightgreen)

## Overview

AI Labor Observatory is an independent empirical research
project investigating the relationship between occupational
artificial intelligence exposure, employment, real wages
and future labor market outcomes.

The project integrates public labor market datasets,
statistical analysis, econometric modeling, probabilistic
forecasting and economic scenario analysis into a
documented analytical research framework.

The objective is not to predict inevitable AI-driven job
losses, but to investigate historical associations,
evaluate forecasting performance and quantify uncertainty
under alternative economic assumptions.

## Research Publications

| Publication | Description |
|---|---|
| [Research Report](reports/AI_Labor_Observatory_Research_Report.pdf) | 20-page empirical research report |
| [Policy Brief](reports/AI_Labor_Observatory_Policy_Brief.pdf) | Two-page summary for policymakers |
| [Technical Methodology](reports/AI_Labor_Observatory_Technical_Methodology.pdf) | 11-page mathematical and methodological documentation |
| [Research Findings](research/part2_findings.md) | Detailed empirical and forecasting findings |
| [Literature Review](research/literature_review.csv) | Structured registry of 25 publications |
| [Research Limitations](research/methodology_limitations.md) | Scientific and methodological limitations |

## Research Scale

| Research component | Coverage |
|---|---:|
| Historical period | 2014-2025 |
| Experimental forecast period | 2026-2030 |
| Integrated occupational observations | 9,808 |
| Screened research observations | 6,907 |
| Balanced panel observations | 6,852 |
| Balanced occupations | 571 |
| Literature registry | 25 publications |
| Cross-sectional econometric models | 24 |
| Panel econometric models | 18 |
| Occupational feature regressions | 434 |
| Historical forecast records | 81,820 |
| Future point forecasts | 5,685 |
| Future event probabilities | 22,740 |
| Monte Carlo draws | 56,850,000 |
| Registered forecasting questions | 20 |
| Economic sensitivity combinations | 625 |
| Analytical visualizations | 30 |
| Interactive dashboard pages | 8 |
| Automated tests passed | 262 |

## Research Questions

1. How is occupational AI exposure associated with
   employment growth and decline?

2. Do occupations with different AI exposure levels
   experience different real wage growth?

3. Can occupational characteristics help explain
   differences in employment resilience?

4. Can historical forecasting models outperform
   simple benchmark forecasts?

5. How sensitive are future employment outcomes to
   productivity, demand, adoption and displacement?

6. Can probabilistic forecasting quantify uncertainty
   around occupational labor market outcomes?

The original early-career employment question remains
untested because age-specific occupational data were
not available in the analytical dataset.

## Data Sources

| Source | Research application |
|---|---|
| [BLS OEWS](https://www.bls.gov/oes/) | Occupational employment and wages |
| [AIOE Dataset](https://github.com/AIOE-Data/AIOE) | Occupational AI exposure |
| [O*NET](https://www.onetcenter.org/database.html) | Occupational skills, abilities and work characteristics |
| [BLS SOC](https://www.bls.gov/soc/2018/) | Occupational classification screening |
| [FRED CPI-U](https://fred.stlouisfed.org/series/CPIAUCNS) | Inflation adjustment |
| [World Bank](https://data.worldbank.org/) | International labor market context |

The primary empirical analysis focuses on the United
States. International indicators provide contextual
comparisons rather than equivalent occupational
forecasting models.

Source provenance and data definitions are documented in:

- [Source Registry](data/source_registry.csv)
- [Research Variable Dictionary](data/research_variable_dictionary.csv)
- [Bibliography](research/references.bib)

## Research Methodology

### Data Engineering

- Public dataset acquisition and checksum verification.
- Occupational classification screening.
- Missing-value and suppression-marker handling.
- Inflation-adjusted wage construction.
- Balanced occupational panel construction.
- Occupational AI exposure integration.
- O*NET occupational feature extraction.

### Statistical Analysis

- Pearson and Spearman correlations.
- Exposure quartile comparisons.
- Welch's t-tests.
- Mann-Whitney U tests.
- Confidence intervals and effect sizes.
- Holm multiple-testing correction.

### Econometric Analysis

- Ordinary least squares regression.
- HC3 heteroskedasticity-robust covariance.
- Occupational major-group clustered standard errors.
- Occupation and year fixed effects.
- Exposure-specific temporal interactions.
- Benjamini-Hochberg false discovery rate correction.

### Forecasting

Four historical forecasting models are evaluated:

- Naive forecasting.
- Compound growth forecasting.
- Log-linear forecasting.
- Damped growth forecasting.

Models are evaluated using historical forecast origins
and one-, two- and three-year forecast horizons.

Evaluation metrics include MAE, RMSE, MAPE and
benchmark-relative skill.

### Probabilistic Forecasting

- Empirical residual distributions.
- Threshold-event probabilities.
- 80% and 95% prediction intervals.
- Brier scores and benchmark-relative skill.
- Probability calibration analysis.
- Monte Carlo simulation with deterministic random seeds.

### Economic Modeling

Conditional employment scenarios examine alternative
assumptions about:

- AI adoption intensity.
- Productivity improvements.
- Demand elasticity.
- Additional labor displacement.

A 625-combination parameter grid evaluates sensitivity
to these assumptions.

## Key Research Findings

### 1. AI Exposure and Occupational Growth

Unadjusted general AI exposure correlations:

| Outcome | Pearson correlation |
|---|---:|
| Employment growth | +0.1464 |
| Real median wage growth | -0.4001 |

These associations are sensitive to statistical controls.

Fully adjusted cross-sectional models do not provide
statistically significant exposure coefficients after
multiple-testing correction.

![Exposure analysis](visualizations/publication/png/01_exposure_correlations.png)

### 2. Panel Econometric Evidence

Occupation and year fixed-effects models identify
historical exposure-related employment and wage trends.

However, additional post-2022 level associations are
not statistically significant after controlling for
exposure-specific trends and multiple testing.

These results do not establish causal AI effects.

![Panel results](visualizations/publication/png/06_panel_trend.png)

### 3. Historical Forecasting Performance

Stricter retrospective employment forecast evaluation:

| Horizon | Naive MAPE | Damped growth MAPE | Relative improvement |
|---|---:|---:|---:|
| 1 year | 6.75% | 6.41% | 5.06% |
| 2 years | 10.27% | 9.47% | 7.76% |
| 3 years | 12.88% | 11.60% | 9.93% |

Damped growth improves MAE and MAPE but performs worse
on RMSE in this evaluation.

The naive model remains the selected real median wage
forecasting model.

![Forecast performance](visualizations/publication/png/10_employment_mape.png)

### 4. Probability Forecasting

Across 24 benchmark evaluation groups:

- 10 demonstrate positive Brier skill.
- 2 demonstrate negative Brier skill.
- 12 match the historical-frequency benchmark.

Calibration remains imperfect, particularly for
longer-horizon employment events.

![Probability evaluation](visualizations/publication/png/13_brier_skill.png)

### 5. Conditional Economic Scenarios

Illustrative employment outcomes for 2030:

| Scenario | Employment | Relative to baseline |
|---|---:|---:|
| Baseline | 100.35 million | 0.00% |
| Gradual adoption | 99.84 million | -0.50% |
| Augmentation-led | 103.11 million | +2.75% |
| Displacement-led | 89.22 million | -11.09% |

These totals represent 571 selected occupations,
not the entire United States labor market.

![Economic scenarios](visualizations/publication/png/16_employment_scenarios.png)

### 6. Sensitivity Analysis

Across 625 economic parameter combinations:

- Minimum relative employment impact: -24.11%.
- Median relative employment impact: -1.27%.
- Maximum relative employment impact: +20.25%.

The range demonstrates sensitivity to economic
assumptions rather than a statistical prediction interval.

![Sensitivity analysis](visualizations/publication/png/20_sensitivity_heatmap.png)

## Interactive Research Dashboard

The Streamlit dashboard contains eight research modules:

1. Research Overview
2. Historical Labor Trends
3. AI Exposure Analysis
4. Econometric Evidence
5. Occupational Forecasting
6. Forecast Evaluation
7. Economic Scenarios
8. Research Methodology

Features include interactive occupational comparisons,
forecast intervals, probability estimates, economic
scenario controls and downloadable analytical tables.

## Project Structure

```text
ai-labor-observatory/
|
|-- .streamlit/
|-- dashboard/
|   |-- app.py
|
|-- data/
|   |-- raw/
|   |-- interim/
|   |-- processed/
|   |-- source_registry.csv
|   |-- data_dictionary.csv
|   |-- research_variable_dictionary.csv
|
|-- forecasts/
|   |-- forecast_register.csv
|   |-- resolution_criteria.md
|   |-- update_log.csv
|
|-- research/
|   |-- research_protocol.md
|   |-- research_questions.md
|   |-- hypotheses.md
|   |-- literature_review.csv
|   |-- references.bib
|   |-- methodology_limitations.md
|   |-- part2_findings.md
|
|-- reports/
|-- src/
|-- tests/
|-- visualizations/
|   |-- eda/
|   |-- publication/
|
|-- requirements.txt
|-- requirements-lock.txt
|-- reproduce.ps1
|-- README.md
```

## Installation

Python 3.11 is the validated development environment.

From the project directory on Windows PowerShell:

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements-lock.txt

python -m pip check
```

## Running the Dashboard

The dashboard requires the prepared research datasets
and analytical report files.

```powershell
python -m streamlit run dashboard/app.py
```

Local address:

http://localhost:8501

## Reproducibility

Validate an existing prepared research workspace:

```powershell
powershell -NoProfile -File .\reproduce.ps1 -ValidateOnly
```

Regenerate analytical outputs from prepared datasets:

```powershell
powershell -NoProfile -File .\reproduce.ps1
```

Run automated tests:

```powershell
python -m pytest -q
```

Latest confirmed validation:

```text
262 passed in 40.56s
47/47 required artifacts passed
16/16 research integrity checks passed
No broken requirements found
```

Raw and processed datasets are excluded from version
control. A fresh repository clone therefore requires
dataset acquisition and preparation before the
dashboard, reproduction pipeline and complete tests
can run successfully.

The reproduction script does not yet automate every
raw-data acquisition and preparation step.

The original forecast register is preserved during
analytical reproduction.

## Forecast Registration

Twenty probabilistic forecasting questions are
recorded in the local forecast register.

Each question specifies its target event, probability,
baseline, resolution criteria and source.

Future forecasts remain unresolved. No realized
forecast accuracy is claimed for these questions.

- [Forecast Register](forecasts/forecast_register.csv)
- [Resolution Criteria](forecasts/resolution_criteria.md)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data engineering | pandas, NumPy, PyArrow |
| Statistical analysis | SciPy |
| Econometrics | statsmodels, linearmodels |
| Visualization | Matplotlib, Plotly |
| Dashboard | Streamlit |
| Publication | ReportLab, pypdf |
| Testing | pytest |
| Reproducibility | PowerShell, SHA-256, dependency locking |

## Scientific Limitations

- Occupational AI exposure does not measure actual adoption.
- Observational associations do not establish causality.
- Occupational classifications may change over time.
- The balanced sample covers a subset of US employment.
- Early-career employment effects remain untested.
- Literature verification is incomplete: 18 substantive
  abstracts reviewed and seven entries require further
  content verification.
- The literature registry is not a systematic review.
- Historical evaluation uses a retrospectively selected sample.
- Forecast probability calibration remains limited.
- Four-year and five-year forecast horizons are unvalidated.
- Economic scenario parameters are illustrative assumptions.
- Monte Carlo simulations do not model joint occupational risk.
- External official employment projection benchmarks
  were not collected due to source access restrictions.

## Author

**Mohammad Sameer**

Independent research project focusing on AI, labor
economics, empirical analysis and probabilistic forecasting.

## Suggested Citation

Sameer, M. (2026). AI Labor Observatory: Empirical Analysis
and Probabilistic Forecasting of AI-Driven Employment
Transformation. Independent research project.

## Disclaimer

This project is an independent research prototype and
has not undergone academic peer review.

Its findings are not official employment projections,
causal estimates of AI displacement or investment advice.

Automated software validation does not establish
scientific validity.

## Detailed Reproducibility Guide

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for raw
data requirements, preparation steps and limitations.
