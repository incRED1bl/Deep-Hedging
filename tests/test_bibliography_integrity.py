"""Integrity checks for docs/research/bibliography.md, report citations, and code provenance."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BIBLIOGRAPHY_PATH = REPO_ROOT / "docs" / "research" / "bibliography.md"
REPORT_DIR = REPO_ROOT / "docs" / "report"

CARD_HEADING_RE = re.compile(r"^### \[B(\d+)\]\s+(.+)$", re.MULTILINE)
MARKDOWN_LINK_RE = re.compile(r"(?<!\!)\[[^\]]+\]\(([^)\s]+)\)")
DOI_OR_ARXIV_RE = re.compile(r"https?://(?:doi\.org|arxiv\.org)/[^\s)]+")
IDENTIFIER_URL_RE = re.compile(
    r"https?://(?:doi\.org|arxiv\.org|jstor\.org|www\.jstor\.org)/[^\s)]+"
)
YEAR_RE = re.compile(r"\((\d{4})\)")


def _parse_cards(text: str) -> dict[int, str]:
    """Split bibliography.md into numbered source card bodies keyed by B-number."""
    matches = list(CARD_HEADING_RE.finditer(text))
    cards: dict[int, str] = {}
    for index, match in enumerate(matches):
        card_num = int(match.group(1))
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_end = text.find("\n## ", match.end())
        if section_end != -1 and section_end < end:
            end = section_end
        cards[card_num] = text[start:end]
    return cards


def test_bibliography_has_sequential_cards_and_identifiers() -> None:
    """Verify [B1]..[B21] exist sequentially and at least 20 have DOI or arXiv links."""
    text = BIBLIOGRAPHY_PATH.read_text(encoding="utf-8")
    cards = _parse_cards(text)

    expected_numbers = list(range(1, 22))
    assert sorted(cards) == expected_numbers

    cards_with_doi_or_arxiv = sum(1 for body in cards.values() if DOI_OR_ARXIV_RE.search(body))
    assert cards_with_doi_or_arxiv >= 20


def test_bibliography_local_markdown_links_resolve() -> None:
    """Verify all relative local markdown links in bibliography.md point to existing files."""
    text = BIBLIOGRAPHY_PATH.read_text(encoding="utf-8")
    base_dir = BIBLIOGRAPHY_PATH.parent

    for target in MARKDOWN_LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "#")):
            continue
        path_part = target.split("#", 1)[0]
        resolved = (base_dir / path_part).resolve()
        assert resolved.exists(), f"Broken local link in bibliography.md: {target}"


def test_all_sources_cited_inline_in_report_drafts() -> None:
    """Verify every [B1]..[B21] source is cited inline in at least one docs/report/*.md file."""
    text = BIBLIOGRAPHY_PATH.read_text(encoding="utf-8")
    cards = _parse_cards(text)
    report_texts = [path.read_text(encoding="utf-8") for path in sorted(REPORT_DIR.glob("*.md"))]
    assert report_texts, "Expected at least one report draft in docs/report/*.md"
    combined_report = "\n".join(report_texts)

    for card_num, body in sorted(cards.items()):
        heading_line = body.splitlines()[0]
        first_author = re.split(r"[,(]", heading_line.split("]", 1)[1].strip(), maxsplit=1)[
            0
        ].strip()
        year_match = YEAR_RE.search(heading_line)
        assert year_match is not None, f"Missing publication year in heading for [B{card_num}]"
        year = year_match.group(1)

        urls = IDENTIFIER_URL_RE.findall(body)
        has_url_citation = any(url in combined_report for url in urls)
        has_author_year_citation = first_author in combined_report and year in combined_report
        assert has_url_citation or has_author_year_citation, (
            f"Source [B{card_num}] ({first_author}, {year}) is not cited inline in docs/report/*.md"
        )


def test_key_algorithm_modules_cite_primary_sources() -> None:
    """Verify primary source attributions are present in key algorithm modules."""
    expected_markers: dict[Path, tuple[str, ...]] = {
        REPO_ROOT / "src" / "finmath" / "finance" / "black_scholes.py": (
            "Black & Scholes",
            "10.1086/260062",
        ),
        REPO_ROOT / "src" / "finmath" / "strategies" / "classical" / "__init__.py": (
            "arXiv:1505.02546v1",
            "arXiv:2103.01775v1",
        ),
        REPO_ROOT / "src" / "finmath" / "statistics" / "distributions.py": (
            "DLMF 8.17.22",
            "Numerical Recipes",
        ),
    }

    for module_path, markers in expected_markers.items():
        content = module_path.read_text(encoding="utf-8")
        for marker in markers:
            assert marker in content, f"Missing primary source marker {marker!r} in {module_path}"
