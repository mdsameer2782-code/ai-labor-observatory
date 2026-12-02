from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import pytest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "visualizations/publication"


@pytest.fixture(scope="module")
def manifest():

    return pd.read_csv(
        OUTPUT / "chart_manifest.csv"
    )


def test_chart_count(manifest):

    assert len(manifest) == 20


def test_unique_chart_ids(manifest):

    assert manifest["chart_id"].is_unique


def test_png_count():

    assert len(
        list((OUTPUT / "png").glob("*.png"))
    ) == 20


def test_svg_count():

    assert len(
        list((OUTPUT / "svg").glob("*.svg"))
    ) == 20


def test_png_paths(manifest):

    for path in manifest["png_path"]:

        assert (OUTPUT / path).is_file()


def test_svg_paths(manifest):

    for path in manifest["svg_path"]:

        assert (OUTPUT / path).is_file()


def test_png_integrity(manifest):

    for path in manifest["png_path"]:

        with Image.open(OUTPUT / path) as image:

            image.verify()


def test_png_resolution(manifest):

    for path in manifest["png_path"]:

        with Image.open(OUTPUT / path) as image:

            assert image.width >= 2000
            assert image.height >= 1000


def test_svg_integrity(manifest):

    for path in manifest["svg_path"]:

        root = ET.parse(OUTPUT / path).getroot()

        assert root.tag.endswith("svg")


def test_source_provenance(manifest):

    for filename in manifest["source_file"]:

        assert (
            ROOT / "reports" / filename
        ).is_file()


def test_interpretation_notes(manifest):

    assert manifest[
        "interpretation_note"
    ].notna().all()

    assert manifest[
        "interpretation_note"
    ].str.len().gt(20).all()


def test_nonempty_exports(manifest):

    for column in ["png_path", "svg_path"]:

        for path in manifest[column]:

            assert (
                OUTPUT / path
            ).stat().st_size > 1000
