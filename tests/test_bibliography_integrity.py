"""Integrity checks for docs/research/bibliography.md, report citations, and code provenance."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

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
REF_DEF_RE = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+).*$")
REF_LINK_FULL_OR_COLLAPSED_RE = re.compile(r"(?<!\!)\[([^\]]+)\]\[([^\]]*)\]")
REF_LINK_SHORTCUT_RE = re.compile(r"(?<!\!)(?<!\])\[([^\[\]]+)\](?!\[|\()")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
AUTHOR_YEAR_MAX_DISTANCE = 60


def _extract_card_numbers(text: str) -> list[int]:
    """Return B-numbers in heading order as they appear in bibliography text."""
    return [int(match.group(1)) for match in CARD_HEADING_RE.finditer(text)]


def _parse_cards(text: str) -> dict[int, str]:
    """Split bibliography.md into numbered source card bodies keyed by B-number."""
    matches = list(CARD_HEADING_RE.finditer(text))
    card_numbers = _extract_card_numbers(text)
    expected_numbers = list(range(1, 22))
    assert card_numbers == expected_numbers, (
        f"Expected sequential [B1]..[B21] headings, got {card_numbers}"
    )

    cards: dict[int, str] = {}
    for index, match in enumerate(matches):
        card_num = card_numbers[index]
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
    assert list(cards) == expected_numbers

    cards_with_doi_or_arxiv = sum(1 for body in cards.values() if DOI_OR_ARXIV_RE.search(body))
    assert cards_with_doi_or_arxiv >= 20


def test_duplicate_card_heading_fails() -> None:
    """Duplicating a [B1] heading must fail sequential card validation."""
    text = BIBLIOGRAPHY_PATH.read_text(encoding="utf-8")
    duplicate_heading = "### [B1] Bühler, Gonon, Teichmann, Wood (2018) — Deep Hedging"
    assert duplicate_heading in text
    mutated = text.replace(duplicate_heading, f"{duplicate_heading}\n{duplicate_heading}", 1)

    with pytest.raises(AssertionError, match=r"sequential"):
        _parse_cards(mutated)


def test_reordered_card_headings_fail() -> None:
    """Swapping [B2] before [B1] must fail sequential card validation."""
    text = BIBLIOGRAPHY_PATH.read_text(encoding="utf-8")
    b1_heading = "### [B1] Bühler, Gonon, Teichmann, Wood (2018) — Deep Hedging"
    b2_heading = "### [B2] Imaki, Imajo, Ito, Minami, Nakagawa (2021) — No-Transaction Band Network"
    assert b1_heading in text
    assert b2_heading in text
    mutated = (
        text.replace(b1_heading, "__SWAP_B1__", 1)
        .replace(b2_heading, b1_heading, 1)
        .replace("__SWAP_B1__", b2_heading, 1)
    )

    with pytest.raises(AssertionError, match=r"sequential"):
        _parse_cards(mutated)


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


def _split_prose_and_ref_defs(report_text: str) -> tuple[str, dict[str, str]]:
    """Separate markdown prose from reference-link definitions (case-insensitive labels)."""
    stripped_text = HTML_COMMENT_RE.sub("", report_text)
    prose_lines: list[str] = []
    ref_defs: dict[str, str] = {}
    for line in stripped_text.splitlines():
        match = REF_DEF_RE.match(line)
        if match is not None:
            label = match.group(1).strip().casefold()
            target = match.group(2).strip("<>")
            ref_defs.setdefault(label, target)
        else:
            prose_lines.append(line)
    return "\n".join(prose_lines), ref_defs


def _extract_referenced_urls(prose: str, ref_defs: dict[str, str]) -> set[str]:
    """Return all resolved target URLs from reference links present in prose."""
    labels: set[str] = set()
    for text, label in REF_LINK_FULL_OR_COLLAPSED_RE.findall(prose):
        resolved = (label or text).strip().casefold()
        if resolved:
            labels.add(resolved)
    for label in REF_LINK_SHORTCUT_RE.findall(prose):
        resolved = label.strip().casefold()
        if resolved:
            labels.add(resolved)
    return {ref_defs[label] for label in labels if label in ref_defs}


def _has_nearby_author_year(prose: str, first_author: str, year: str) -> bool:
    """Return True if first_author and year appear near each other in the same paragraph."""
    for match in re.finditer(re.escape(first_author), prose):
        start = max(0, match.start() - AUTHOR_YEAR_MAX_DISTANCE)
        end = min(len(prose), match.end() + AUTHOR_YEAR_MAX_DISTANCE)
        for year_match in re.finditer(re.escape(year), prose[start:end]):
            abs_start = start + year_match.start()
            abs_end = start + year_match.end()
            between_start = min(match.start(), abs_start)
            between_end = max(match.end(), abs_end)
            if "\n\n" not in prose[between_start:between_end]:
                return True
    return False


def _report_cites_card(
    prose: str, ref_defs: dict[str, str], body: str, first_author: str, year: str
) -> bool:
    """Check whether a single report's prose body cites the given bibliography card."""
    urls = IDENTIFIER_URL_RE.findall(body)
    if any(url in prose for url in urls):
        return True

    resolved_urls = _extract_referenced_urls(prose, ref_defs)
    if any(
        resolved_url == url or resolved_url.split("#", 1)[0] == url
        for resolved_url in resolved_urls
        for url in urls
    ):
        return True

    return _has_nearby_author_year(prose, first_author, year)


def _assert_all_sources_cited_in_reports(
    cards: dict[int, str], report_texts: dict[str, str]
) -> None:
    """Assert every bibliography card is cited in at least one report's prose body."""
    parsed_reports = {
        name: _split_prose_and_ref_defs(content) for name, content in report_texts.items()
    }

    for card_num, body in sorted(cards.items()):
        heading_line = body.splitlines()[0]
        first_author = re.split(r"[,(]", heading_line.split("]", 1)[1].strip(), maxsplit=1)[
            0
        ].strip()
        year_match = YEAR_RE.search(heading_line)
        assert year_match is not None, f"Missing publication year in heading for [B{card_num}]"
        year = year_match.group(1)

        is_cited = any(
            _report_cites_card(prose, ref_defs, body, first_author, year)
            for prose, ref_defs in parsed_reports.values()
        )
        assert is_cited, (
            f"Source [B{card_num}] ({first_author}, {year}) is not cited inline in docs/report/*.md"
        )


def test_all_sources_cited_inline_in_report_drafts() -> None:
    """Check the four source chapters independently of the assembled study."""
    cards = _parse_cards(BIBLIOGRAPHY_PATH.read_text(encoding="utf-8"))
    chapters = ("data-and-calibration", "market-simulator", "models-and-statistics", "deep-hedging")
    report_texts = {
        name: (REPORT_DIR / f"{name}.md").read_text(encoding="utf-8") for name in chapters
    }
    _assert_all_sources_cited_in_reports(cards, report_texts)


def test_study_cites_every_card_and_links_the_matching_source() -> None:
    """Require both in-text citations and a linked reference for every cited work."""
    cards = _parse_cards(BIBLIOGRAPHY_PATH.read_text(encoding="utf-8"))
    study, _ = _split_prose_and_ref_defs((REPORT_DIR / "study.md").read_text(encoding="utf-8"))
    body, _, sources = study.partition("\n## Источники\n")
    groups = re.findall(r"\[(B\d+(?:, B\d+)*)\]", body)
    cited = {int(label[1:]) for group in groups for label in group.split(", ")}
    assert cited == set(cards)
    references = re.findall(r"^- \[B(\d+)\] (.+)$", sources, re.MULTILINE)
    assert [int(number) for number, _ in references] == list(cards)
    for number, reference in references:
        links = set(MARKDOWN_LINK_RE.findall(reference))
        assert links.intersection(MARKDOWN_LINK_RE.findall(cards[int(number)])), reference


@pytest.mark.parametrize("replacement", ["источник", "<!-- [Cao et al. (2021)][cao] -->"])
def test_unused_or_commented_reference_does_not_count(replacement: str) -> None:
    """Another chapter citing Cao must not mask a missing citation in the DL chapter."""
    cards = _parse_cards(BIBLIOGRAPHY_PATH.read_text(encoding="utf-8"))
    chapter = REPORT_DIR / "deep-hedging.md"
    original = chapter.read_text(encoding="utf-8")
    _assert_all_sources_cited_in_reports({15: cards[15]}, {chapter.name: original})
    mutated = original.replace("[Cao et al. (2021)][cao]", replacement)
    assert "[cao]: https://doi.org/10.3905/jfds.2020.1.052" in mutated
    with pytest.raises(AssertionError, match=r"\[B15\]"):
        _assert_all_sources_cited_in_reports({15: cards[15]}, {chapter.name: mutated})


def test_distant_author_and_year_without_link_does_not_count_as_citation() -> None:
    """Having first_author and year in unrelated distant paragraphs must fail."""
    cards = {
        11: "### [B11] Cao, Chen, Hull, Poulos (2021)\nhttps://arxiv.org/abs/2103.16409\n",
    }
    report_texts = {
        "draft.md": (
            "Cao appears in an unrelated introductory paragraph.\n\n"
            + ("Filler text. " * 20)
            + "\n\nAnd 2021 appears in a completely different section.\n"
        )
    }

    with pytest.raises(AssertionError, match=r"\[B11\]"):
        _assert_all_sources_cited_in_reports(cards, report_texts)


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
