from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard/app.py"

PAGES = [
    "Research Overview",
    "Historical Labor Trends",
    "AI Exposure Analysis",
    "Econometric Evidence",
    "Occupational Forecasting",
    "Forecast Evaluation",
    "Economic Scenarios",
    "Research Methodology"
]


@pytest.mark.parametrize("page", PAGES)
def test_dashboard_page(page):

    app = AppTest.from_file(
        str(APP),
        default_timeout=120
    ).run()

    assert len(app.exception) == 0

    navigation = next(
        widget for widget in app.sidebar.radio
        if widget.label == "Research navigation"
    )

    navigation.set_value(page).run()

    assert len(app.exception) == 0
    assert len(app.title) > 0


def test_no_deprecated_width_argument():

    content = APP.read_text(encoding="utf-8-sig")

    assert "use_container_width" not in content


def test_dashboard_configuration():

    config = ROOT / ".streamlit/config.toml"

    assert config.is_file()


def test_dashboard_file():

    assert APP.is_file()
    assert APP.stat().st_size > 1000
