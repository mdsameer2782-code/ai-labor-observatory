from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/AI_Labor_Observatory_Policy_Brief.pdf"

NAVY = colors.HexColor("#172B4D")
BLUE = colors.HexColor("#2563EB")
GRAY = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#F1F5F9")

styles = {
    "title": ParagraphStyle(
        "BriefTitle",
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=29,
        textColor=NAVY,
        spaceAfter=10
    ),
    "subtitle": ParagraphStyle(
        "BriefSubtitle",
        fontName="Helvetica",
        fontSize=11,
        leading=15,
        textColor=GRAY,
        spaceAfter=12
    ),
    "heading": ParagraphStyle(
        "BriefHeading",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=6
    ),
    "body": ParagraphStyle(
        "BriefBody",
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        spaceAfter=7
    ),
    "small": ParagraphStyle(
        "BriefSmall",
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=GRAY,
        spaceAfter=5
    ),
    "table": ParagraphStyle(
        "BriefTable",
        fontName="Helvetica",
        fontSize=9,
        leading=12
    )
}


def p(text, style="body"):

    return Paragraph(text, styles[style])


def footer(canvas, doc):

    canvas.saveState()

    width, height = A4

    canvas.setStrokeColor(LIGHT)

    canvas.line(
        18 * mm, 17 * mm,
        width - 18 * mm, 17 * mm
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)

    canvas.drawString(
        18 * mm, 12 * mm,
        "AI Labor Observatory | Independent research"
    )

    canvas.drawRightString(
        width - 18 * mm, 12 * mm,
        f"{doc.page} / 2"
    )

    canvas.restoreState()


def build_policy_brief():

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
        title="AI Labor Observatory - Policy Brief",
        author="Mohammad Sameer"
    )

    story = []

    # PAGE 1

    story.append(p(
        "AI LABOR OBSERVATORY | POLICY BRIEF",
        "small"
    ))

    story.append(p(
        "Artificial Intelligence and the Future of Employment",
        "title"
    ))

    story.append(p(
        "Evidence, uncertainty and policy implications "
        "for the United States through 2030",
        "subtitle"
    ))

    story.append(p(
        "Mohammad Sameer | December 2026",
        "small"
    ))

    story.append(p("Executive Summary", "heading"))

    story.append(p(
        "Artificial intelligence exposure does not "
        "necessarily translate into employment losses. "
        "This research finds that historical occupational "
        "associations are sensitive to statistical controls, "
        "while future employment outcomes depend strongly "
        "on economic demand, productivity and displacement."
    ))

    story.append(p("Research at a Glance", "heading"))

    rows = [
        ["Research dimension", "Coverage"],
        ["Historical period", "2014-2025"],
        ["Occupations", "571"],
        ["Occupation-year observations", "6,852"],
        ["Experimental forecast period", "2026-2030"],
        ["Economic parameter combinations", "625"]
    ]

    table = Table(
        [[p(cell, "table") for cell in row]
         for row in rows],
        colWidths=[92 * mm, 80 * mm]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 1, BLUE)
    ]))

    story.append(table)

    story.append(p("Three Principal Findings", "heading"))

    story.append(p(
        "<b>1. Exposure is not displacement.</b> "
        "Unadjusted AI exposure was positively associated "
        "with employment growth and negatively associated "
        "with real wage growth. Fully adjusted cross-sectional "
        "results were statistically inconclusive."
    ))

    story.append(p(
        "<b>2. Forecasting remains uncertain.</b> "
        "Employment forecasting improved average percentage "
        "errors by approximately 5-10% relative to naive "
        "benchmarks, but produced worse RMSE. Probability "
        "calibration remains limited."
    ))

    story.append(p(
        "<b>3. Economic conditions matter.</b> "
        "Productivity gains, demand responses and additional "
        "displacement can produce substantially different "
        "conditional employment outcomes."
    ))

    story.append(PageBreak())

    # PAGE 2

    story.append(p(
        "AI LABOR OBSERVATORY | POLICY IMPLICATIONS",
        "small"
    ))

    story.append(p(
        "Preparing for Uncertain Labor Market Outcomes",
        "title"
    ))

    story.append(p(
        "Conditional Employment Scenarios for 2030",
        "heading"
    ))

    rows = [
        ["Scenario", "Employment", "Impact"],
        ["Baseline", "100.35M", "0.00%"],
        ["Gradual adoption", "99.84M", "-0.50%"],
        ["Augmentation-led", "103.11M", "+2.75%"],
        ["Displacement-led", "89.22M", "-11.09%"]
    ]

    table = Table(
        [[p(cell, "table") for cell in row]
         for row in rows],
        colWidths=[78 * mm, 47 * mm, 47 * mm]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 1, BLUE)
    ]))

    story.append(table)

    story.append(Spacer(1, 3 * mm))

    story.append(p(
        "Employment totals cover 571 selected occupations. "
        "Impacts are relative to the baseline. Scenarios "
        "are illustrative, not official national projections.",
        "small"
    ))

    story.append(p(
        "Across 625 economic parameter combinations, "
        "employment impacts range from -24.11% to +20.25%. "
        "This range reflects assumption sensitivity, not "
        "a statistical prediction interval."
    ))

    story.append(p("Policy Recommendations", "heading"))

    story.append(p(
        "<b>Monitor actual adoption:</b> Combine occupational "
        "exposure measures with employer-level technology "
        "adoption and workforce data."
    ))

    story.append(p(
        "<b>Support workforce adaptation:</b> Evaluate "
        "reskilling and worker augmentation programs before "
        "assuming exposure necessarily implies displacement."
    ))

    story.append(p(
        "<b>Strengthen early-career monitoring:</b> Collect "
        "age-specific occupational employment data to assess "
        "potential changes in entry-level opportunities."
    ))

    story.append(p(
        "<b>Institutionalize forecast evaluation:</b> "
        "Publish transparent assumptions, benchmark forecasts "
        "and update probability estimates as evidence emerges."
    ))

    story.append(p("Evidence Limitations", "heading"))

    story.append(p(
        "The study is observational and cannot establish "
        "causality. Historical occupational comparability, "
        "sample selection, incomplete literature verification "
        "and forecast calibration remain limitations. "
        "Forecasts beyond three years are unvalidated."
    ))

    story.append(p(
        "<b>Data sources:</b> BLS OEWS, occupational AI "
        "exposure datasets, O*NET and CPI-U. Detailed "
        "methods and source references are provided in "
        "the accompanying research report.",
        "small"
    ))

    story.append(p(
        "Independent research prototype. Not peer reviewed.",
        "small"
    ))

    doc.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer
    )

    print("POLICY BRIEF GENERATED")
    print("File:", OUTPUT)
    print("Size (KB):", round(
        OUTPUT.stat().st_size / 1024, 2
    ))


if __name__ == "__main__":
    build_policy_brief()
