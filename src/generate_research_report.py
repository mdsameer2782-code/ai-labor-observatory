from pathlib import Path
from xml.sax.saxutils import escape
import re

import pandas as pd

from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Image,
    Table,
    TableStyle,
    KeepTogether
)

ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
RESEARCH = ROOT / "research"
CHARTS = ROOT / "visualizations/publication/png"

MANUSCRIPT = REPORTS / "research_manuscript.md"
OUTPUT = REPORTS / "AI_Labor_Observatory_Research_Report.pdf"

NAVY = colors.HexColor("#172B4D")
BLUE = colors.HexColor("#2563EB")
GRAY = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#F1F5F9")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ResearchTitle",
    fontName="Helvetica-Bold",
    fontSize=30,
    leading=36,
    textColor=NAVY,
    alignment=TA_CENTER,
    spaceAfter=18
))

styles.add(ParagraphStyle(
    name="ResearchSubtitle",
    fontName="Helvetica",
    fontSize=17,
    leading=23,
    textColor=BLUE,
    alignment=TA_CENTER,
    spaceAfter=18
))

styles.add(ParagraphStyle(
    name="ResearchHeading",
    fontName="Helvetica-Bold",
    fontSize=19,
    leading=24,
    textColor=NAVY,
    spaceAfter=12
))

styles.add(ParagraphStyle(
    name="ResearchSubheading",
    fontName="Helvetica-Bold",
    fontSize=12,
    leading=16,
    textColor=NAVY,
    spaceBefore=10,
    spaceAfter=7
))

styles.add(ParagraphStyle(
    name="ResearchBody",
    fontName="Helvetica",
    fontSize=10,
    leading=14,
    alignment=TA_LEFT,
    spaceAfter=8
))

styles.add(ParagraphStyle(
    name="ResearchCaption",
    fontName="Helvetica",
    fontSize=8,
    leading=11,
    textColor=GRAY,
    spaceAfter=8
))

styles.add(ParagraphStyle(
    name="ResearchReference",
    fontName="Helvetica",
    fontSize=8,
    leading=11,
    spaceAfter=7
))

styles.add(ParagraphStyle(
    name="ResearchCentered",
    parent=styles["ResearchBody"],
    alignment=TA_CENTER
))


def paragraph(text, style="ResearchBody"):

    text = escape(str(text))

    text = re.sub(
        r"\*\*(.*?)\*\*",
        r"<b>\1</b>",
        text
    )

    return Paragraph(text, styles[style])


def parse_manuscript():

    text = MANUSCRIPT.read_text(
        encoding="utf-8-sig"
    )

    sections = {}

    current = None

    for line in text.splitlines():

        if line.startswith("## "):

            current = line[3:].strip()
            sections[current] = []

        elif current is not None:

            sections[current].append(line)

    return {
        key: "\n".join(value).strip()
        for key, value in sections.items()
    }


def research_table(rows):

    columns = len(rows[0])

    table = Table(
        [
            [
                paragraph(cell, "ResearchCaption")
                for cell in row
            ]
            for row in rows
        ],
        colWidths=[174 * mm / columns] * columns,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, 0), (-1, 0), 1, BLUE)
    ]))

    return table


def add_markdown(story, text):

    blocks = re.split(r"\n\s*\n", text.strip())

    for block in blocks:

        block = block.strip()

        if not block:
            continue

        lines = block.splitlines()

        if block.startswith("|"):

            rows = []

            for line in lines:

                if not line.startswith("|"):
                    continue

                cells = [
                    cell.strip()
                    for cell in line.strip("|").split("|")
                ]

                if all(
                    re.fullmatch(r"[-: ]+", cell)
                    for cell in cells
                ):
                    continue

                rows.append(cells)

            if rows:

                story.append(research_table(rows))
                story.append(Spacer(1, 4 * mm))

        elif block.startswith("### "):

            story.append(paragraph(
                lines[0][4:],
                "ResearchSubheading"
            ))

            remaining = " ".join(lines[1:])

            if remaining:
                story.append(paragraph(remaining))

        elif block.startswith("- "):

            items = re.split(r"\n(?=- )", block)

            for item in items:

                story.append(paragraph(
                    "- " + " ".join(
                        item[2:].splitlines()
                    )
                ))

        elif re.match(r"^\d+\.\s", block):

            items = re.split(
                r"\n(?=\d+\.\s)",
                block
            )

            for item in items:

                story.append(paragraph(
                    " ".join(item.splitlines())
                ))

        else:

            story.append(paragraph(
                " ".join(lines)
            ))


def add_section(story, sections, key):

    if key not in sections:
        raise KeyError(
            f"Missing manuscript section: {key}"
        )

    story.append(paragraph(
        key, "ResearchHeading"
    ))

    add_markdown(story, sections[key])


def add_figure(story, number, caption,
               max_height=82 * mm):

    matches = sorted(
        CHARTS.glob(f"{number:02d}_*.png")
    )

    if len(matches) != 1:
        raise ValueError(
            f"Expected one chart for {number}"
        )

    path = matches[0]

    with PILImage.open(path) as image:

        width, height = image.size

    scale = min(
        170 * mm / width,
        max_height / height
    )

    figure = Image(
        str(path),
        width=width * scale,
        height=height * scale
    )

    figure.hAlign = "CENTER"

    story.append(KeepTogether([
        Spacer(1, 2 * mm),
        figure,
        paragraph(
            f"Figure {number}. {caption}",
            "ResearchCaption"
        )
    ]))


def page_header_footer(canvas, doc):

    canvas.saveState()

    width, height = A4

    if doc.page > 1:

        canvas.setStrokeColor(LIGHT)

        canvas.line(
            18 * mm,
            height - 15 * mm,
            width - 18 * mm,
            height - 15 * mm
        )

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GRAY)

        canvas.drawString(
            18 * mm,
            height - 12 * mm,
            "AI LABOR OBSERVATORY | RESEARCH REPORT"
        )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)

    canvas.drawString(
        18 * mm,
        12 * mm,
        "Independent research | December 2026"
    )

    canvas.drawRightString(
        width - 18 * mm,
        12 * mm,
        str(doc.page)
    )

    canvas.restoreState()


def add_references(story):

    df = pd.read_csv(
        RESEARCH / "literature_review.csv"
    ).fillna("")

    required = {
        "study_id", "title", "authors",
        "year", "source_url",
        "verification_status"
    }

    if not required.issubset(df.columns):

        raise ValueError(
            "Literature registry schema mismatch"
        )

    story.append(paragraph(
        "References and Verification Status",
        "ResearchHeading"
    ))

    story.append(paragraph(
        "Preliminary bibliography. Registration does "
        "not imply full-text verification or endorsement."
    ))

    for row in df.itertuples():

        year = str(row.year)

        if year.endswith(".0"):
            year = year[:-2]

        reference = (
            f"[{row.study_id}] {row.authors} "
            f"({year}). {row.title}."
        )

        story.append(paragraph(
            reference,
            "ResearchReference"
        ))

        url = escape(str(row.source_url))

        if url.startswith(("https://", "http://")):

            story.append(Paragraph(
                f'<link href="{url}" color="#2563EB">'
                'Publication source</link>',
                styles["ResearchReference"]
            ))

        story.append(paragraph(
            f"Verification: {row.verification_status}",
            "ResearchCaption"
        ))


def build_report():

    sections = parse_manuscript()

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title="AI Labor Observatory",
        author="Mohammad Sameer",
        subject=(
            "Occupational AI exposure, employment, "
            "wages and probabilistic forecasting"
        )
    )

    story = []

    # Cover

    story.append(Spacer(1, 38 * mm))

    story.append(paragraph(
        "AI LABOR OBSERVATORY",
        "ResearchTitle"
    ))

    story.append(paragraph(
        "Empirical Analysis and Probabilistic "
        "Forecasting of AI-Driven Employment "
        "Transformation",
        "ResearchSubtitle"
    ))

    story.append(Spacer(1, 14 * mm))

    story.append(paragraph(
        "Mohammad Sameer",
        "ResearchCentered"
    ))

    story.append(paragraph(
        "Independent Empirical Research",
        "ResearchCentered"
    ))

    story.append(paragraph(
        "December 2026",
        "ResearchCentered"
    ))

    story.append(Spacer(1, 15 * mm))

    story.append(research_table([
        ["Research dimension", "Scope"],
        ["Historical period", "2014-2025"],
        ["Forecast period", "2026-2030"],
        ["Balanced occupational sample", "571"],
        ["Occupation-year observations", "6,852"],
        ["Geographic scope", "United States"]
    ]))

    story.append(Spacer(1, 8 * mm))

    story.append(paragraph(
        "Independent research prototype. "
        "Not peer reviewed or an official forecast.",
        "ResearchCentered"
    ))

    story.append(PageBreak())

    # Abstract and contents

    add_section(story, sections, "Abstract")

    story.append(paragraph(
        "Contents", "ResearchHeading"
    ))

    contents = [
        "Introduction and research questions",
        "Literature review",
        "Data and sample construction",
        "Research methodology",
        "Empirical results",
        "Panel econometric evidence",
        "Forecasting results",
        "Probabilistic forecasting",
        "Economic scenarios",
        "Sensitivity analysis",
        "Discussion and limitations",
        "Conclusion and reproducibility",
        "References and verification status"
    ]

    for number, item in enumerate(
        contents, start=1
    ):

        story.append(paragraph(
            f"{number:02d}. {item}"
        ))

    story.append(PageBreak())

    # Introduction

    add_section(
        story, sections, "1. Introduction"
    )

    add_section(
        story, sections, "2. Research Questions"
    )

    add_figure(
        story, 1,
        "Historical exposure-growth correlations."
    )

    story.append(PageBreak())

    # Literature and data

    add_section(
        story, sections, "3. Literature Review"
    )

    add_section(
        story, sections,
        "4. Data and Sample Construction"
    )

    story.append(PageBreak())

    # Methods

    add_section(
        story, sections, "5. Research Methodology"
    )

    story.append(PageBreak())

    # Empirical evidence

    add_section(
        story, sections, "6. Empirical Results"
    )

    add_figure(
        story, 2,
        "Unadjusted growth across exposure quartiles."
    )

    story.append(PageBreak())

    # Econometric evidence

    story.append(paragraph(
        "Econometric Specification Sensitivity",
        "ResearchHeading"
    ))

    add_figure(
        story, 4,
        "Employment regression specifications.",
        max_height=100 * mm
    )

    add_figure(
        story, 5,
        "Real wage regression specifications.",
        max_height=100 * mm
    )

    story.append(PageBreak())

    # Panel evidence

    story.append(paragraph(
        "Longitudinal Econometric Evidence",
        "ResearchHeading"
    ))

    add_figure(
        story, 6,
        "Exposure-related historical trends."
    )

    add_figure(
        story, 7,
        "Additional post-2022 level differences."
    )

    story.append(PageBreak())

    # Forecasting

    add_section(
        story, sections, "7. Forecasting Results"
    )

    add_figure(
        story, 10,
        "Employment forecast MAPE comparison."
    )

    story.append(PageBreak())

    # Probability evaluation

    add_section(
        story, sections,
        "8. Probabilistic Forecasting Results"
    )

    add_figure(
        story, 13,
        "Employment probability skill relative "
        "to historical event frequencies."
    )

    story.append(PageBreak())

    # Calibration

    story.append(paragraph(
        "Forecast Calibration and Uncertainty",
        "ResearchHeading"
    ))

    add_figure(
        story, 14,
        "Retrospective probability calibration."
    )

    add_figure(
        story, 15,
        "Observed prediction interval coverage."
    )

    story.append(PageBreak())

    # Economic scenarios

    add_section(
        story, sections,
        "9. Economic Scenario Analysis"
    )

    add_figure(
        story, 16,
        "Conditional employment trajectories "
        "for selected occupations."
    )

    story.append(PageBreak())

    # Sensitivity

    add_section(
        story, sections,
        "10. Sensitivity Analysis"
    )

    add_figure(
        story, 20,
        "Sensitivity to adoption and "
        "demand elasticity assumptions."
    )

    story.append(PageBreak())

    # Discussion and limitations

    add_section(
        story, sections, "11. Discussion"
    )

    add_section(
        story, sections, "12. Limitations"
    )

    story.append(PageBreak())

    # Conclusion

    add_section(
        story, sections, "13. Conclusion"
    )

    add_section(
        story, sections, "14. Reproducibility"
    )

    story.append(PageBreak())

    # Bibliography

    add_references(story)

    doc.build(
        story,
        onFirstPage=page_header_footer,
        onLaterPages=page_header_footer
    )

    print("\nRESEARCH REPORT GENERATED")
    print("File:", OUTPUT)
    print("Size:", round(
        OUTPUT.stat().st_size / 1024 / 1024, 2
    ), "MB")
    print("Embedded analytical figures: 12")
    print("Bibliography entries:", len(pd.read_csv(
        RESEARCH / "literature_review.csv"
    )))


if __name__ == "__main__":
    build_report()
