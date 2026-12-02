from pathlib import Path
from urllib.parse import unquote
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
REPORTS = ROOT / "reports"

session = requests.Session()
session.headers.update({
    "User-Agent": "AI-Labor-Observatory/1.0"
})


def crossref_abstract(doi):

    response = session.get(
        f"https://api.crossref.org/works/{doi}",
        timeout=30
    )

    response.raise_for_status()
    item = response.json()["message"]

    abstract = item.get("abstract", "")

    return BeautifulSoup(
        abstract, "html.parser"
    ).get_text(" ", strip=True)


def openalex_abstract(doi):

    response = session.get(
        f"https://api.openalex.org/works/https://doi.org/{doi}",
        timeout=30
    )

    response.raise_for_status()
    item = response.json()

    index = item.get("abstract_inverted_index")

    if not index:
        return ""

    positions = {}

    for word, indexes in index.items():
        for position in indexes:
            positions[position] = word

    return " ".join(
        positions[i] for i in sorted(positions)
    )


def main():

    literature = pd.read_csv(
        RESEARCH / "literature_review.csv"
    ).fillna("")

    records = []

    for _, row in literature.iterrows():

        study_id = row["study_id"]
        url = row["source_url"]
        abstract = ""
        provider = ""
        errors = []

        if "doi.org/" in url:

            doi = unquote(url.split("doi.org/", 1)[1])

            for name, function in [
                ("Crossref", crossref_abstract),
                ("OpenAlex", openalex_abstract)
            ]:

                try:
                    abstract = function(doi)

                    if abstract:
                        provider = name
                        break

                except Exception as error:
                    errors.append(f"{name}: {error}")

        status = (
            "Abstract retrieved; review pending"
            if abstract
            else "Manual content review required"
        )

        records.append({
            "study_id": study_id,
            "title": row["title"],
            "source_url": url,
            "abstract_provider": provider,
            "abstract": abstract,
            "word_count": len(abstract.split()),
            "status": status,
            "errors": " | ".join(errors)
        })

        print(
            study_id,
            status,
            len(abstract.split()),
            "words"
        )

        time.sleep(0.5)

    result = pd.DataFrame(records)

    result.to_csv(
        REPORTS / "literature_abstracts.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nLITERATURE CONTENT INVENTORY")
    print(result["status"].value_counts())


if __name__ == "__main__":
    main()
