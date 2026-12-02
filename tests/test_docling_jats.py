"""Unit tests for the Granite-Docling DocTags/DocLang → ADR 0003 JATS XML serializer."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from text_fetch.corpus import CorpusFileError
from text_fetch.docling_jats import (
    docling_pages_to_jats,
    linearize_table,
    parse_docling_page,
    parse_otsl_table,
)
from text_fetch.pmc import JATSValidator, ValidationStatus


def test_physics_paper_equations_abstract_and_multipage_jats() -> None:
    page1 = """<doctag>
      <page_header><loc_10><loc_5><loc_500><loc_20>Physical Review Preprint</page_header>
      <title><loc_40><loc_30><loc_460><loc_60>Relativistic Scattering Near Threshold</title>
      <section_header_level_1><loc_40><loc_80><loc_180><loc_95>Abstract</section_header_level_1>
      <text><loc_40><loc_100><loc_460><loc_160>We derive the scattering amplitude for energies where <inline><formula>E &lt; E_0</formula></inline> and compare with $m_e c^2$ corrections.</text>
      <section_header_level_1><loc_40><loc_180><loc_260><loc_195>1. Formulation</section_header_level_1>
      <text><loc_40><loc_200><loc_460><loc_240>The invariant dispersion relation for momentum $p$ with $a < b$ satisfies:</text>
      <formula><loc_80><loc_250><loc_420><loc_280>E^2 = (pc)^2 + (m_0 c^2)^2</formula>
      <page_footer><loc_240><loc_490><loc_260><loc_505>1</page_footer>
    </doctag><end_of_utterance>"""

    page2 = """<doclang>
      <section_header_level_2>1.1 Limiting Case for R&amp;D</section_header_level_2>
      <text>For non-relativistic velocities \\(v \\ll c\\), the range is $10-$20 and ($100)/($200), costs $50 and saves $20 per run while keeping <formula>\\gamma \\approx 1</formula>.</text>
      <formula>$$\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}$$</formula>
    </doclang>"""

    xml_bytes = docling_pages_to_jats(
        [page1, page2],
        Path("physics/scattering.pdf"),
        metadata_title="Ignored Metadata Title",
    )
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID

    root = ET.fromstring(xml_bytes)
    assert (
        root.findtext(
            ".//article-id[@pub-id-type='publisher-id'][@specific-use='corpus-source']"
        )
        == "physics/scattering.pdf"
    )
    assert root.findtext(".//article-title") == "Relativistic Scattering Near Threshold"
    assert root.find(".//abstract[@abstract-type='excerpt']") is None
    abstract_text = root.findtext(".//abstract/p") or ""
    assert "scattering amplitude" in abstract_text
    assert "$E < E_0$" in abstract_text
    assert "&lt;" not in abstract_text
    assert "$m_e c^2$" in abstract_text

    # Physical page sections preserved
    pages = root.findall("./body/sec[@sec-type='page']")
    assert [p.get("id") for p in pages] == ["page-1", "page-2"]
    assert [p.findtext("label") for p in pages] == ["1", "2"]

    # Page furniture excluded from body; XML entities decoded once (not double-escaped)
    body_text = " ".join(root.find("body").itertext())  # type: ignore[union-attr]
    assert "Physical Review Preprint" not in body_text
    assert "1.1 Limiting Case for R&D" in body_text
    assert "&amp;amp;" not in xml_bytes.decode("utf-8")

    # Inline and display equations follow ADR 0003 exact tags & delimiters
    inline_tex = [el.text for el in root.findall(".//inline-formula/tex-math")]
    assert "$E < E_0$" in inline_tex
    assert "$m_e c^2$" in inline_tex
    assert "$p$" in inline_tex
    assert "$a < b$" in inline_tex
    assert r"$v \ll c$" in inline_tex
    assert r"$\gamma \approx 1$" in inline_tex
    # Currency values/ranges must NOT be misparsed as inline math
    assert not any(
        any(tok in (t or "") for tok in ("10", "20", "50", "100", "200"))
        for t in inline_tex
    )
    assert "range is $10-$20 and ($100)/($200), costs $50 and saves $20" in body_text

    disp_tex = [el.text for el in root.findall(".//disp-formula/tex-math")]
    assert disp_tex == [
        "$$E^2 = (pc)^2 + (m_0 c^2)^2$$",
        r"$$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$$",
    ]


def test_otsl_table_spans_headers_captions_and_inline_math() -> None:
    page = """<doctag>
      <section_header_level_1>Safety Thresholds</section_header_level_1>
      <caption>Table 1: Exposure limits by facility class.</caption>
      <otsl><loc_20><loc_100><loc_480><loc_320>
        <ched/>Class<ched/>Limit<lcel/><nl/>
        <ucel/><ched/>Annual<ched/>Peak<nl/>
        <rhed/>Class A<fcel/>5 mSv<fcel/>$10^{-3}$ Sv<nl/>
        <rhed/>Class B<fcel/>1 mSv<ecel/><nl/>
      </otsl>
      <otsl>
        <ched>Metric<ched>Score<nl>
        <fcel>Recall<fcel>0.98<nl>
      </otsl>
      <caption>Table 2: Post-table caption attached automatically.</caption>
    </doctag>"""

    xml_bytes = docling_pages_to_jats([page], Path("policy/safety.pdf"))
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID

    root = ET.fromstring(xml_bytes)
    wraps = root.findall(".//table-wrap")
    assert len(wraps) == 2
    assert [w.get("id") for w in wraps] == ["table-1", "table-2"]

    # Table 1: caption, multi-row thead with colspan/rowspan, rhed as <th>, inline math
    assert (
        wraps[0].findtext("caption/p") == "Table 1: Exposure limits by facility class."
    )
    thead_rows = wraps[0].findall("table/thead/tr")
    assert len(thead_rows) == 2
    row0_cells = thead_rows[0].findall("th")
    assert len(row0_cells) == 2
    assert row0_cells[0].text == "Class"
    assert row0_cells[0].get("rowspan") == "2"
    assert row0_cells[1].text == "Limit"
    assert row0_cells[1].get("colspan") == "2"
    assert [el.text for el in thead_rows[1].findall("th")] == ["Annual", "Peak"]

    tbody_rows = wraps[0].findall("table/tbody/tr")
    assert len(tbody_rows) == 2
    assert tbody_rows[0].findtext("th") == "Class A"
    assert tbody_rows[0].findtext("td/inline-formula/tex-math") == "$10^{-3}$"

    # Table 2: open-tag OTSL (<ched>, <fcel>, <nl>) and trailing caption
    assert (
        wraps[1].findtext("caption/p")
        == "Table 2: Post-table caption attached automatically."
    )
    assert [el.text for el in wraps[1].findall("table/thead/tr/th")] == [
        "Metric",
        "Score",
    ]
    assert [el.text for el in wraps[1].findall("table/tbody/tr/td")] == [
        "Recall",
        "0.98",
    ]


def test_otsl_2d_span_and_linearization() -> None:
    table, caption = parse_otsl_table(
        "<caption>Embedded caption</caption>"
        "<ched/>Group<lcel/><ched/>Value<nl/>"
        "<ucel/><xcel/><fcel/>42<nl/>"
    )
    assert caption == "Embedded caption"
    # Row 0's rowspan crosses into body row 1, so both stay together in tbody
    assert len(table.header_rows) == 0
    assert len(table.body_rows) == 2
    assert table.body_rows[0][0].colspan == 2
    assert table.body_rows[0][0].rowspan == 2
    assert table.body_rows[0][0].is_header is True
    assert table.body_rows[1][0].plain_text == "42"
    lines = linearize_table(table)
    assert any("Group" in line and "Value" in line for line in lines)


def test_policy_document_without_abstract_uses_excerpt_fallback_and_blank_page() -> (
    None
):
    page1 = """<doctag>
      <section_header_level_1>Facility Access Directive 402</section_header_level_1>
      <unordered_list>
        <list_item>All visitors must display a temporary badge at checkpoints.</list_item>
        <list_item>Escort ratios shall not exceed four visitors per cleared host.</list_item>
      </unordered_list>
    </doctag>"""
    page2 = "<doctag></doctag>"
    page3 = """<doctag>
      <otsl>
        <ched/>Zone<ched/>Badge Required<nl/>
        <fcel/>Limited Area<fcel/>Yes<nl/>
      </otsl>
    </doctag>"""

    xml_bytes = docling_pages_to_jats(
        [page1, page2, page3],
        Path("directives/dir-402.pdf"),
    )
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID

    root = ET.fromstring(xml_bytes)
    assert root.findtext(".//article-title") == "Facility Access Directive 402"
    excerpt = root.find(".//abstract[@abstract-type='excerpt']/p")
    assert excerpt is not None
    assert "temporary badge" in (excerpt.text or "")

    # Blank physical page 2 preserved between pages 1 and 3
    pages = root.findall("./body/sec[@sec-type='page']")
    assert [p.get("id") for p in pages] == ["page-1", "page-2", "page-3"]
    assert [p.findtext("label") for p in pages] == ["1", "2", "3"]
    assert list(pages[1]) == [pages[1].find("label")]


def test_table_only_policy_document_still_produces_valid_jats_excerpt() -> None:
    page = """<doctag>
      <caption>Table 1: Authorized storage limits.</caption>
      <otsl>
        <ched/>Material<ched/>Limit (kg)<nl/>
        <fcel/>Sample A<fcel/>12.5<nl/>
      </otsl>
    </doctag>"""

    xml_bytes = docling_pages_to_jats([page], Path("tables/limits.pdf"))
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID
    root = ET.fromstring(xml_bytes)
    assert root.findtext(".//article-title") == "limits"
    excerpt = root.findtext(".//abstract[@abstract-type='excerpt']/p") or ""
    assert "Authorized storage limits" in excerpt


def test_malformed_doctags_xml_forbidden_chars_and_empty_document() -> None:
    # Truncated/unclosed tag + control characters + raw '<' inside formula
    raw = (
        "<doctag><text>Measurement\x00 check for $x < 5$.</text>"
        "<formula>\\[a < b & c > d\\]"
    )
    parsed = parse_docling_page(raw, page_number=1)
    assert len(parsed.blocks) == 2

    xml_bytes = docling_pages_to_jats([raw], Path("raw.pdf"))
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID
    root = ET.fromstring(xml_bytes)
    assert root.findtext(".//disp-formula/tex-math") == "$$a < b & c > d$$"
    assert "\x00" not in xml_bytes.decode("utf-8")

    # Completely empty pages raise CorpusFileError("skipped", "no extractable text")
    with pytest.raises(CorpusFileError) as exc_info:
        docling_pages_to_jats(
            ["<doctag><page_footer>1</page_footer></doctag>"], Path("empty.pdf")
        )
    assert exc_info.value.status == "skipped"
    assert exc_info.value.reason == "no extractable text"


def test_unclosed_block_tags_do_not_swallow_following_blocks() -> None:
    raw = (
        "<doctag>"
        "<title>Study of <formula>H_2O</formula>"
        "<section_header_level_1>Introduction</section_header_level_1>"
        "<text>First paragraph with missing closer."
        "<text>Second paragraph preserved cleanly.</text>"
        "</doctag>"
    )
    xml_bytes = docling_pages_to_jats([raw], Path("unclosed.pdf"))
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID
    root = ET.fromstring(xml_bytes)
    assert root.findtext(".//article-title") == "Study of $H_2O$"
    assert root.findtext(".//body//sec/title") == "Introduction"
    paragraphs = ["".join(p.itertext()) for p in root.findall(".//body//sec/p")]
    assert paragraphs == [
        "Study of $H_2O$",
        "First paragraph with missing closer.",
        "Second paragraph preserved cleanly.",
    ]


def test_otsl_covered_only_spanned_row_and_caption_association_edge_cases() -> None:
    # Covered-only spanned row in header stays inside <thead> as an empty <tr/>
    # so rowspan="2" does not bleed into <tbody>.
    page = """<doctag>
      <caption>Figure 1: Reactor schematic.</caption>
      <picture></picture>
      <otsl>
        <ched/>Group<lcel/><nl/>
        <ucel/><xcel/><nl/>
        <fcel/>A<fcel/>B<nl/>
      </otsl>
      <caption>Table 2: Second table caption.</caption>
      <otsl>
        <ched/>K<ched/>V<nl/>
        <fcel/>x<fcel/>1<nl/>
      </otsl>
      <chart>
        <caption>Chart 1: Data</caption>
        <otsl><ched/>T<ched/>Y<nl/><fcel/>0<fcel/>5<nl/></otsl>
      </chart>
    </doctag>"""
    xml_bytes = docling_pages_to_jats([page], Path("tables.pdf"))
    assert JATSValidator().validate(xml_bytes).status == ValidationStatus.VALID
    root = ET.fromstring(xml_bytes)
    wraps = root.findall(".//table-wrap")
    assert len(wraps) == 3

    # Table 1 did NOT steal Figure 1's caption or Table 2's caption
    assert wraps[0].find("caption") is None
    thead_rows = wraps[0].findall("table/thead/tr")
    assert len(thead_rows) == 2
    assert thead_rows[0].find("th").get("rowspan") == "2"  # type: ignore[union-attr]
    assert list(thead_rows[1]) == []
    assert [td.text for td in wraps[0].findall("table/tbody/tr/td")] == ["A", "B"]

    # Table 2 got its own preceding caption
    assert wraps[1].findtext("caption/p") == "Table 2: Second table caption."
    # Chart OTSL table was extracted with its caption
    assert wraps[2].findtext("caption/p") == "Chart 1: Data"
    assert [td.text for td in wraps[2].findall("table/tbody/tr/td")] == ["0", "5"]
