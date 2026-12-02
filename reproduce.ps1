param(
    [switch]$ValidateOnly
)

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

function Run-Python {
    param([string[]]$Arguments)

    & python @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed: $Arguments"
    }
}

Write-Host "AI LABOR OBSERVATORY" -ForegroundColor Cyan
Write-Host "Reproducibility pipeline"

Run-Python -Arguments @("-m", "pip", "check")

if (-not $ValidateOnly) {

    $modules = @(
        "src.exploratory_analysis",
        "src.statistical_analysis",
        "src.economic_models",
        "src.panel_econometrics",
        "src.occupational_resilience",
        "src.forecasting",
        "src.future_forecasting",
        "src.probabilistic_forecasting",
        "src.monte_carlo",
        "src.economic_scenarios",
        "src.forecast_robustness",
        "src.scenario_sensitivity",
        "src.publication_visualizations",
        "src.generate_research_report",
        "src.generate_policy_brief",
        "src.generate_technical_report"
    )

    foreach ($module in $modules) {

        Write-Host "`nRunning $module" -ForegroundColor Cyan

        Run-Python -Arguments @("-m", $module)
    }
}

Run-Python -Arguments @("-m", "final_project_audit".Insert(0, "src."))
Run-Python -Arguments @("-m", "pytest", "-q")

Write-Host "`nVALIDATION COMPLETED" -ForegroundColor Green
