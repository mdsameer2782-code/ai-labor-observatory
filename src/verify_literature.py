from pathlib import Path
from difflib import SequenceMatcher
import re
import time
import json

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
REPORTS = ROOT / "reports"

URL = "https://api.crossref.org/works"

session = requests.Session()
session.headers.update({
    "User-Agent": "AI-Labor-Observatory/1.0"
})


def normalize(text):
    return re.sub(
        r"[^a-z0-9]+", " ", str(text).lower()
    ).strip()


def similarity(a, b):
    return SequenceMatcher(
        None, normalize(a), normalize(b)
    ).ratio()


def search_publication(title, authors, year):

    response = session.get(
        URL,
        params={
            "query.bibliographic": f"{title} {authors} {year}",
            "rows": 5
        },
        timeout=45
    )

    response.raise_for_status()

    items = response.json()["message"]["items"]

    candidates = []

    for item in items:

        candidate_title = item.get("title", [""])[0]

        score = similarity(title, candidate_title)

        family_names = [
            author.get("family", "")
            for author in item.get("author", [])
        ]

        first_author = normalize(authors).split()[0]

        author_match = any(
            first_author == normalize(name)
            for name in family_names
        )

        published = item.get(
            "published", {}
        ).get("date-parts", [[None]])[0][0]

        year_match = (
            published is not None
            and abs(int(year) - int(published)) <= 1
        )

        candidates.append({
            "title": candidate_title,
            "authors": "; ".join(family_names),
            "year": published,
            "doi": item.get("DOI", ""),
            "publication": "; ".join(
                item.get("container-title", [])
            ),
            "type": item.get("type", ""),
            "title_similarity": round(score, 4),
            "author_match": author_match,
            "year_match": year_match
        })

    candidates.sort(
        key=lambda x: (
            x["author_match"],
            x["year_match"],
            x["title_similarity"]
        ),
        reverse=True
    )

    return candidates


def main():

    literature = pd.read_csv(
        RESEARCH / "literature_review.csv"
    ).fillna("")

    results = []
    raw_results = {}

    for _, row in literature.iterrows():

        study_id = row["study_id"]

        try:

            candidates = search_publication(
                row["title"],
                row["authors"],
                row["year"]
            )

            raw_results[study_id] = candidates

            if not candidates:

                results.append({
                    "study_id": study_id,
                    "status": "No candidate found"
                })

                print(study_id, "No candidate found")
                continue

            best = candidates[0]

            strong_match = (
                best["title_similarity"] >= 0.85
                and best["author_match"]
                and best["year_match"]
                and bool(best["doi"])
            )

            status = (
                "Strong metadata candidate"
                if strong_match
                else "Manual verification required"
            )

            results.append({
                "study_id": study_id,
                "registered_title": row["title"],
                **best,
                "source_url": (
                    "https://doi.org/" + best["doi"]
                    if best["doi"] else ""
                ),
                "status": status
            })

            print(
                study_id,
                status,
                best["title_similarity"]
            )

        except Exception as error:

            results.append({
                "study_id": study_id,
                "status": "Retrieval failed",
                "error": str(error)
            })

            print(study_id, "Retrieval failed", error)

        time.sleep(0.5)

    REPORTS.mkdir(exist_ok=True)

    audit = pd.DataFrame(results)

    audit.to_csv(
        REPORTS / "literature_metadata_audit.csv",
        index=False
    )

    with open(
        REPORTS / "literature_crossref_candidates.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            raw_results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nLITERATURE METADATA AUDIT")
    print("Registered publications:", len(literature))
    print(audit["status"].value_counts().to_string())

    print("\nCandidates requiring review:")

    pending = audit[
        audit["status"] != "Strong metadata candidate"
    ]

    print(
        pending[["study_id", "status"]].to_string(
            index=False
        )
    )

    print("\nMetadata audit saved successfully.")


if __name__ == "__main__":
    main()
