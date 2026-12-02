# Forecast Resolution Protocol

## Primary source

US Bureau of Labor Statistics, May 2028 national OEWS
estimates, using detailed occupations across all industries
and ownership categories.

## Baseline

The frozen May 2025 baseline values recorded in
forecast_register.csv must not be changed retrospectively.

## Employment events

Resolve YES if May 2028 employment is greater than or
equal to 105% of the registered baseline employment.

Otherwise resolve NO.

## Real wage events

Use the May 2028 annual median wage estimate.

Convert nominal wages into May 2025 dollars using:

Real wage = Nominal wage * May 2025 CPI / May 2028 CPI

CPI series: CPIAUCNS, US CPI-U, not seasonally adjusted.

Resolve YES if the resulting real annual median wage is
less than or equal to 95% of the registered baseline.

Otherwise resolve NO.

## Occupational classification

The occupation must remain substantively comparable
to its registered SOC code and title.

If a classification change prevents defensible comparison,
mark the forecast VOID.

## Missing data

Suppressed, missing or non-comparable estimates must not
be interpreted as zero.

If no valid observation is available by December 31, 2030,
mark the forecast VOID.

## Publication vintage

Use the first valid published May 2028 estimate.
Record its publication date, retrieval date and source.

## Forecast updates

Never overwrite the original probability.

Record subsequent probability updates separately with
timestamps, reasons and supporting evidence.

## Scoring

For resolved binary events:

Brier score = (forecast probability - actual outcome)^2

YES = 1
NO = 0

Do not score open or void forecasts.

## Limitations

These probabilities are experimental model estimates,
not independently calibrated expert forecasts.

Historical evaluation shows substantial calibration
errors, particularly for longer-horizon employment events.

The questions are selected across the exposure distribution
and are not a representative random occupational sample.
