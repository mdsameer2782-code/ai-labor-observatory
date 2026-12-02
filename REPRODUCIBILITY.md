# Reproducibility Guide

## Validated Environment

- Windows
- Python 3.11.0
- Locked Python dependencies
- 262 passing automated tests

## Required Raw Data

| Dataset | Expected location |
|---|---|
| BLS OEWS 2014-2020 | data/raw/historical/oews_YYYY.zip |
| BLS OEWS 2021-2025 | data/raw/oews_YYYY.zip |
| AIOE repository | data/raw/ai_exposure/AIOE/ |
| SOC crosswalk | data/raw/crosswalk/soc_2010_to_2018.xlsx |
| CPI-U | data/raw/economic/cpi_u.csv |
| O*NET 30.0 | data/raw/onet/db_30_0_excel.zip |
| World Bank indicators | data/raw/worldbank/ |

Consult data/source_registry.csv and the provenance
reports for source URLs and dataset documentation.

## AIOE Source Version

Repository:

https://github.com/AIOE-Data/AIOE

Recorded source commit:

adca5fc2cd0e9a659ff05278b7fa7a53f4f324c1

## Data Preparation Sequence

After obtaining the required raw datasets:

1. python -m src.inspect_datasets
2. python -m src.data_processing
3. python -m src.occupation_audit
4. python -m src.panel_builder
5. python -m src.inspect_historical
6. python -m src.historical_processing
7. python -m src.inspect_ai_exposure
8. python -m src.inspect_generative_ai
9. python -m src.build_conservative_exposure
10. python -m src.classification_audit
11. python -m src.build_research_dataset
12. python -m src.onet_processing

The conservative exposure builder requires the
documented exposure-title conflict audit.

International contextual indicators are collected
separately using src.international_data.

## Analytical Reproduction

From an existing prepared workspace:

powershell -NoProfile -File .\reproduce.ps1

## Validation Only

powershell -NoProfile -File .\reproduce.ps1 -ValidateOnly

## Forecast Preservation

Do not overwrite the original forecast register.

Future probability revisions must be recorded separately
in forecasts/update_log.csv.

## Reproducibility Limitations

- A complete fresh-clone rebuild has not been tested.
- Some raw data acquisition steps require manual downloads.
- External data sources may revise historical observations.
- Literature screening includes manual review.
- Official BLS employment projection archives were not
  collected because of source access restrictions.
- Raw and processed datasets are excluded from Git.
- Software tests do not establish scientific validity.
- Exact reproduction requires the original data vintages
  and compatible software dependencies.

## Research Integrity

Historical associations are not causal estimates.

Economic scenarios are conditional illustrations,
not official projections or probability distributions.

Future registered forecasts remain unresolved.
