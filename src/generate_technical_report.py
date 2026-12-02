from pathlib import Path
import re

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Spacer,
    PageBreak
)

from src.generate_research_report import (
    paragraph,
    add_markdown,
    page_header_footer
)

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "reports/technical_methodology.md"

OUTPUT = (
    ROOT / "reports/"
    "AI_Labor_Observatory_Technical_Methodology.pdf"
)


def build_technical_report():

    text = SOURCE.read_text(
        encoding="utf-8-sig"
    )

    sections = re.split(
        r"(?m)^## ",
        text
    )[1:]

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title="AI Labor Observatory - Technical Methodology",
        author="Mohammad Sameer"
    )

    story = [
        Spacer(1, 45 * mm),
        paragraph(
            "AI LABOR OBSERVATORY",
            "ResearchTitle"
        ),
        paragraph(
            "Technical Methodology and Model Documentation",
            "ResearchSubtitle"
        ),
        Spacer(1, 12 * mm),
        paragraph(
            "Mohammad Sameer",
            "ResearchCentered"
        ),
        paragraph(
            "December 2026 | Version 1.0",
            "ResearchCentered"
        ),
        Spacer(1, 10 * mm),
        paragraph(
            "Statistical methods, econometric specifications, "
            "forecasting algorithms, uncertainty estimation "
            "and reproducibility.",
            "ResearchCentered"
        ),
        PageBreak()
    ]

    for section in sections:

        lines = section.strip().splitlines()

        heading = lines[0]

        body = "\n".join(lines[1:])

        story.append(paragraph(
            heading,
            "ResearchHeading"
        ))

        add_markdown(story, body)

        story.append(Spacer(1, 4 * mm))

    doc.build(
        story,
        onFirstPage=page_header_footer,
        onLaterPages=page_header_footer
    )

    print("TECHNICAL REPORT GENERATED")
    print("Sections:", len(sections))
    print("File:", OUTPUT)
    print("Size (KB):", round(
        OUTPUT.stat().st_size / 1024, 2
    ))


if __name__ == "__main__":
    build_technical_report()
