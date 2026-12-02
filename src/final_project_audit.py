from pathlib import Path
import hashlib
import json
import platform
import sys

import pandas as pd

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = {
    "Research documentation": [
        "research/research_protocol.md",
        "research/research_questions.md",
        "research/hypotheses.md",
        "research/literature_review.csv",
        "research/references.bib",
        "research/literature_synthesis.md",
        "research/methodology_limitations.md",
        "research/part1_readiness.md",
        "research/part2_findings.md"
    ],
    "Research datasets": [
        "data/processed/research_panel.parquet",
        "data/processed/balanced_research_panel.parquet",
        "data/processed/ai_exposure_scores.parquet",
        "data/processed/onet_research_cross_section.parquet",
        "data/processed/international_labor_indicators.parquet",
        "data/processed/statistical_growth_dataset.parquet",
        "data/processed/econometric_dataset.parquet",
        "data/processed/panel_econometric_dataset.parquet",
        "data/processed/historical_forecast_backtest.parquet",
        "data/processed/future_occupational_forecasts.parquet",
        "data/processed/probabilistic_forecasts.parquet",
        "data/processed/monte_carlo_forecasts.parquet",
        "data/processed/economic_scenario_forecasts.parquet"
    ],
    "Analytical results": [
        "reports/statistical_correlations.csv",
        "reports/econometric_regression_results.csv",
        "reports/panel_regression_results.csv",
        "reports/resilience_feature_results.csv",
        "reports/forecast_backtest_metrics.csv",
        "reports/strict_temporal_metrics.csv",
        "reports/probability_benchmark_metrics.csv",
        "reports/forecast_calibration.csv",
        "reports/economic_scenario_summary.csv",
        "reports/economic_sensitivity_results.csv"
    ],
    "Research publications": [
        "reports/research_manuscript.md",
        "reports/technical_methodology.md",
        "reports/AI_Labor_Observatory_Research_Report.pdf",
        "reports/AI_Labor_Observatory_Policy_Brief.pdf",
        "reports/AI_Labor_Observatory_Technical_Methodology.pdf"
    ],
    "Forecast registration": [
        "forecasts/forecast_register.csv",
        "forecasts/resolution_criteria.md",
        "forecasts/update_log.csv"
    ],
    "Reproducibility": [
        "requirements.txt",
        "requirements-lock.txt",
        "data/source_registry.csv",
        "data/research_variable_dictionary.csv",
        "visualizations/publication/chart_manifest.csv",
        "dashboard/app.py",
        ".streamlit/config.toml"
    ]
}


def checksum(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    records = []

    for category, paths in REQUIRED.items():

        print(f"\n{category.upper()}")

        for relative in paths:

            path = ROOT / relative

            valid = (
                path.is_file()
                and path.stat().st_size > 0
            )

            records.append({
                "category": category,
                "file": relative,
                "status": "PASS" if valid else "FAIL",
                "size_bytes": (
                    path.stat().st_size if valid else 0
                ),
                "sha256": (
                    checksum(path) if valid else ""
                )
            })

            print(
                f"{'PASS' if valid else 'FAIL'}: {relative}"
            )

    audit = pd.DataFrame(records)

    audit.to_csv(
        ROOT / "reports/final_project_audit.csv",
        index=False
    )

    failures = audit[
        audit["status"].eq("FAIL")
    ]

    assert failures.empty, failures["file"].tolist()

    panel = pd.read_parquet(
        ROOT / "data/processed/balanced_research_panel.parquet"
    )

    forecasts = pd.read_parquet(
        ROOT / "data/processed/future_occupational_forecasts.parquet"
    )

    backtests = pd.read_parquet(
        ROOT / "data/processed/historical_forecast_backtest.parquet"
    )

    sensitivity = pd.read_csv(
        ROOT / "reports/economic_sensitivity_results.csv"
    )

    register = pd.read_csv(
        ROOT / "forecasts/forecast_register.csv"
    )

    literature = pd.read_csv(
        ROOT / "research/literature_review.csv"
    )

    png_count = len(list(
        (ROOT / "visualizations/publication/png").glob("*.png")
    ))

    svg_count = len(list(
        (ROOT / "visualizations/publication/svg").glob("*.svg")
    ))

    checks = {
        "Balanced occupations":
            panel["occupation_code"].nunique() == 571,
        "Balanced observations":
            len(panel) == 6852,
        "Historical years":
            set(panel["year"]) == set(range(2014, 2026)),
        "Unique occupation-year records":
            not panel.duplicated(
                ["occupation_code", "year"]
            ).any(),
        "Point forecasts":
            len(forecasts) == 5685,
        "Historical backtests":
            len(backtests) == 81820,
        "Sensitivity combinations":
            len(sensitivity) == 625,
        "Registered forecasts":
            len(register) == 20,
        "Unique forecast identifiers":
            register["forecast_id"].is_unique,
        "Valid forecast probabilities":
            register["probability"].between(0, 1).all(),
        "Literature entries":
            len(literature) == 25,
        "Publication PNG files":
            png_count == 20,
        "Publication SVG files":
            svg_count == 20
    }

    publications = {
        "Research report":
            "AI_Labor_Observatory_Research_Report.pdf",
        "Policy brief":
            "AI_Labor_Observatory_Policy_Brief.pdf",
        "Technical methodology":
            "AI_Labor_Observatory_Technical_Methodology.pdf"
    }

    page_counts = {}

    for name, filename in publications.items():

        reader = PdfReader(
            ROOT / "reports" / filename
        )

        page_counts[name] = len(reader.pages)

    checks["Research report pagination"] = (
        page_counts["Research report"] >= 15
    )

    checks["Policy brief pagination"] = (
        page_counts["Policy brief"] == 2
    )

    checks["Technical report pagination"] = (
        page_counts["Technical methodology"] >= 5
    )

    print("\nRESEARCH INTEGRITY CHECKS")

    for name, passed in checks.items():

        print(
            f"{'PASS' if passed else 'FAIL'}: {name}"
        )

    summary = {
        "python_version": platform.python_version(),
        "operating_system": platform.system(),
        "required_files": len(audit),
        "files_passed": int(
            audit["status"].eq("PASS").sum()
        ),
        "integrity_checks": len(checks),
        "integrity_checks_passed": int(
            sum(checks.values())
        ),
        "publication_pages": page_counts,
        "status": (
            "PASS" if all(checks.values())
            else "FAIL"
        )
    }

    (ROOT / "reports/final_validation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL VALIDATION SUMMARY")
    print(json.dumps(summary, indent=2))

    assert all(checks.values()), "Integrity checks failed"


if __name__ == "__main__":
    main()
