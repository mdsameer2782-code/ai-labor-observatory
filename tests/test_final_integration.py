from pathlib import Path
import json

import pandas as pd
import pytest

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "filename,minimum,maximum",
    [
        ("AI_Labor_Observatory_Research_Report.pdf", 15, None),
        ("AI_Labor_Observatory_Policy_Brief.pdf", 2, 2),
        ("AI_Labor_Observatory_Technical_Methodology.pdf", 5, None)
    ]
)
def test_publication_integrity(filename, minimum, maximum):

    path = ROOT / "reports" / filename

    assert path.is_file()
    assert path.stat().st_size > 1000

    reader = PdfReader(path)

    assert len(reader.pages) >= minimum

    if maximum is not None:
        assert len(reader.pages) <= maximum


def test_final_audit():

    audit = pd.read_csv(
        ROOT / "reports/final_project_audit.csv"
    )

    assert not audit.empty
    assert audit["status"].eq("PASS").all()
    assert audit["file"].is_unique
    assert audit["sha256"].str.len().eq(64).all()


def test_validation_summary():

    summary = json.loads(
        (ROOT / "reports/final_validation_summary.json")
        .read_text(encoding="utf-8")
    )

    assert summary["status"] == "PASS"

    assert (
        summary["required_files"]
        == summary["files_passed"]
    )

    assert (
        summary["integrity_checks"]
        == summary["integrity_checks_passed"]
    )


def test_reproduction_script():

    path = ROOT / "reproduce.ps1"

    assert path.is_file()

    text = path.read_text(encoding="utf-8-sig")

    assert "ValidateOnly" in text
    assert "src.forecast_register" not in text


def test_unresolved_forecasts():

    register = pd.read_csv(
        ROOT / "forecasts/forecast_register.csv"
    )

    assert len(register) == 20
    assert register["status"].eq("open").all()
    assert register["actual_outcome"].isna().all()
    assert register["brier_score"].isna().all()


def test_sensitivity_grid():

    df = pd.read_csv(
        ROOT / "reports/economic_sensitivity_results.csv"
    )

    assert len(df) == 625

    assert not df.duplicated([
        "adoption",
        "productivity",
        "elasticity",
        "displacement"
    ]).any()


def test_literature_registry():

    df = pd.read_csv(
        ROOT / "research/literature_review.csv"
    )

    assert len(df) == 25
    assert df["study_id"].is_unique
    assert df["verification_status"].notna().all()


def test_dependency_records():

    requirements = (
        ROOT / "requirements.txt"
    ).read_text(encoding="utf-8-sig")

    lock = (
        ROOT / "requirements-lock.txt"
    ).read_text(encoding="utf-8-sig")

    assert "pypdf" in requirements.lower()
    assert "pypdf==" in lock.lower()
