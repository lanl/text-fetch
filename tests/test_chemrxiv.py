"""Tests for ChemRxiv client."""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from text_fetch.chemrxiv import (
    CHEMRXIV_CATEGORIES,
    ChemrxivArticle,
    ChemrxivClient,
    get_category_id,
    get_category_ids,
)


class TestChemrxivArticle:
    """Tests for ChemrxivArticle dataclass."""

    @pytest.mark.parametrize("suffix", ["2024-abc123", "2024-item_abc"])
    def test_id_short(self, suffix: str) -> None:
        """Short ID removes prefix."""
        article = ChemrxivArticle(
            item_id=f"item_{suffix}",
            doi="10.26434/chemrxiv-2024-abc123",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            subjects=[],
            published_date=datetime.now(),
        )
        assert article.id_short == suffix

    def test_id_short_no_prefix(self) -> None:
        """Short ID handles missing prefix."""
        article = ChemrxivArticle(
            item_id="2024-abc123",
            doi="10.26434/chemrxiv-2024-abc123",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            subjects=[],
            published_date=datetime.now(),
        )
        assert article.id_short == "2024-abc123"


WORKS = ChemrxivClient.BASE_URL + ChemrxivClient.WORKS
DOI = "10.26434/chemrxiv.15002900/v1"
PDF = "https://chemrxiv.org/doi/pdf/" + DOI


def work(doi=DOI):
    return {
        "DOI": doi,
        "posted": {"date-parts": [[2026, 5, 8]]},
        "title": ["Diffraction"],
        "author": [{"given": "A", "family": "B"}],
        "abstract": "<jats:p>Study of <jats:italic>crystals</jats:italic>.</jats:p>",
        "link": [{"URL": PDF, "content-type": "unspecified"}],
    }


def page(items, total=None, cursor=None):
    return {
        "message": {
            "items": items,
            "total-results": len(items) if total is None else total,
            "next-cursor": cursor,
        }
    }


class TestChemrxivClient:
    def test_search_bounds_and_metadata(self, requests_mock):
        search = requests_mock.get(WORKS, json=page([work()]))
        articles, total = ChemrxivClient().search(
            "diffraction", date_from="2026-05-08", date_to="2026-05-08", limit=8
        )
        assert search.last_request.qs["filter"] == [
            "type:posted-content,from-posted-date:2026-05-08,until-posted-date:2026-05-08"
        ]
        assert search.last_request.qs["query.bibliographic"] == ["diffraction"]
        assert search.last_request.qs["rows"] == ["8"]
        assert total == 1
        article = articles[0]
        assert article.id_short == "15002900/v1"
        assert article.doi == DOI
        assert article.published_date.date().isoformat() == "2026-05-08"
        assert article.title == "Diffraction"
        assert article.abstract == "Study of crystals."
        assert article.authors == ["A B"]
        assert article.pdf_url == PDF

    @pytest.mark.parametrize(
        ("value", "suffix"),
        [
            (DOI, "15002900/v1"),
            ("https://doi.org/" + DOI, "15002900/v1"),
            (
                "https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15002900%2Fv1?download=yes",
                "15002900/v1",
            ),
            ("10.26434/chemrxiv-2025-7s39f/v2", "2025-7s39f/v2"),
            ("10.26434/chemrxiv.7808351.v1", "7808351.v1"),
            ("item_2024-abc123", "2024-abc123"),
            ("2024-abc123", "2024-abc123"),
            (
                "https://chemrxiv.org/engage/chemrxiv/article/item_2024-abc123",
                "2024-abc123",
            ),
        ],
    )
    def test_lookup_exact_doi(self, requests_mock, value, suffix):
        doi = "10.26434/chemrxiv" + ("-" if "-" in suffix else ".") + suffix
        endpoint = requests_mock.get(
            f"{ChemrxivClient.BASE_URL}/works/{doi}", json={"message": work(doi)}
        )
        article = ChemrxivClient().get_by_id(value)
        assert article.item_id == f"item_{suffix}"
        assert article.doi == doi
        assert endpoint.call_count == 1

    @pytest.mark.parametrize(
        "item",
        [
            "https://other.example/10.26434/chemrxiv-2024-example",
            "https://chemrxiv.org/engage/chemrxiv/article-details/64ef4365dd1a73847fd40536",
        ],
    )
    def test_unresolvable_item_reports_how_to_use_doi(
        self, requests_mock, tmp_path, caplog, item
    ):
        from text_fetch.chemrxiv import fetch_chemrxiv

        stats = fetch_chemrxiv(item_ids=[item], output_dir=tmp_path)
        assert stats["errors"] == 1
        assert requests_mock.call_count == 0
        assert "ChemRxiv" in caplog.text

    def test_category_filters_are_rejected_before_search(self, requests_mock):
        client = ChemrxivClient()
        with pytest.raises(ValueError, match="category filters"):
            client.search(category_ids=[17])
        with pytest.raises(requests.RequestException, match="category filters"):
            list(client.iter_search(category_ids=[17]))
        assert requests_mock.call_count == 0

    def test_missing_work_returns_none(self, requests_mock):
        requests_mock.get(f"{ChemrxivClient.BASE_URL}/works/{DOI}", status_code=404)
        assert ChemrxivClient().get_by_id(DOI) is None

    def test_lookup_checks_returned_doi(self, requests_mock):
        requests_mock.get(
            f"{ChemrxivClient.BASE_URL}/works/{DOI}",
            json={"message": work(DOI[:-1] + "2")},
        )
        with pytest.raises(requests.RequestException, match="different DOI"):
            ChemrxivClient().get_by_doi(DOI)

    def test_api_error_preserves_page_and_iter_contracts(
        self, requests_mock, no_rate_limit
    ):
        requests_mock.get(WORKS, status_code=500)
        client = ChemrxivClient()
        assert client.search() == ([], 0)
        with pytest.raises(requests.HTTPError):
            list(client.iter_search())

    def test_empty_search(self, requests_mock):
        requests_mock.get(WORKS, json=page([]))
        assert list(ChemrxivClient().iter_search()) == []

    def test_invalid_posted_date_is_reported(self, requests_mock):
        requests_mock.get(
            WORKS, json=page([{**work(), "posted": {"date-parts": [[2026]]}}])
        )
        with pytest.raises(requests.RequestException, match="posting date"):
            list(ChemrxivClient().iter_search())


class TestCategories:
    """Tests for category helpers."""

    def test_get_category_id_found(self) -> None:
        """Category ID lookup works."""
        cat_id = get_category_id("organic_chemistry")
        assert cat_id is not None
        assert cat_id == 17

    def test_get_category_id_not_found(self) -> None:
        """Unknown category returns None."""
        assert get_category_id("unknown_category") is None

    def test_get_category_id_normalized_spaces(self) -> None:
        """Category names with spaces are normalized."""
        assert get_category_id("organic chemistry") == get_category_id(
            "organic_chemistry"
        )

    def test_get_category_id_normalized_hyphens(self) -> None:
        """Category names with hyphens are normalized."""
        assert get_category_id("organic-chemistry") == get_category_id(
            "organic_chemistry"
        )

    def test_get_category_id_case_insensitive(self) -> None:
        """Category names are case-insensitive."""
        assert get_category_id("Organic_Chemistry") == get_category_id(
            "organic_chemistry"
        )

    def test_get_category_ids_filters_none(self) -> None:
        """get_category_ids filters out unknown categories."""
        result = get_category_ids(
            [
                "organic_chemistry",
                "unknown",
                "catalysis",
            ]
        )
        assert len(result) == 2
        assert 17 in result  # organic_chemistry
        assert 4 in result  # catalysis

    def test_get_category_ids_empty_input(self) -> None:
        """get_category_ids handles empty list."""
        result = get_category_ids([])
        assert result == []

    def test_chemrxiv_categories_not_empty(self) -> None:
        """CHEMRXIV_CATEGORIES has entries."""
        assert len(CHEMRXIV_CATEGORIES) >= 20

    def test_chemrxiv_categories_has_expected_keys(self) -> None:
        """CHEMRXIV_CATEGORIES has expected categories."""
        expected = [
            "organic_chemistry",
            "inorganic_chemistry",
            "biochemistry",
            "catalysis",
            "computational_chemistry",
        ]
        for cat in expected:
            assert cat in CHEMRXIV_CATEGORIES


class TestIterSearch:
    @pytest.mark.parametrize(("limit", "expected"), [(0, 53), (1, 1), (51, 51)])
    def test_cursor_paging_counts_works_returned(
        self, requests_mock, no_rate_limit, limit, expected
    ):
        works = [work(f"10.26434/chemrxiv-2024-{n}") for n in range(53)]
        # Crossref's opaque cursor can stay unchanged across successive pages.
        works.insert(1, {"DOI": "10.26434/other-content"})
        offset = 0

        def reply(request, context):
            nonlocal offset
            assert request.qs["cursor"] == (["*"] if offset == 0 else ["token"])
            size = min(int(request.qs["rows"][0]), 26)
            chunk = works[offset : offset + size]
            offset += len(chunk)
            return page(chunk, len(works), "token")

        requests_mock.get(WORKS, json=reply)
        hits = list(ChemrxivClient().iter_search(max_results=limit))
        assert [h.id_short for h in hits] == [f"2024-{n}" for n in range(expected)]

    @pytest.mark.parametrize(
        ("second", "error"),
        [(page([], 2), "ended"), (page([work()], 2, "next"), "repeated")],
    )
    def test_broken_cursor_fails(self, requests_mock, no_rate_limit, second, error):
        requests_mock.get(
            WORKS, [{"json": page([work()], 2, "next")}, {"json": second}]
        )
        with pytest.raises(requests.RequestException, match=error):
            list(ChemrxivClient().iter_search())


class TestPdfDownload:
    def test_uses_deposited_pdf_first(self, requests_mock):
        article = ChemrxivClient._parse_item(work())
        requests_mock.get(PDF, content=b"%PDF-1.4 test")
        assert ChemrxivClient().download_pdf(article) == b"%PDF-1.4 test"
        assert requests_mock.call_count == 1

    @pytest.mark.parametrize(
        ("index_doi", "page_doi", "has_file", "expected"),
        [
            (DOI, DOI, True, True),
            (DOI.upper(), DOI.upper(), True, True),
            (DOI, DOI[:-1] + "2", True, False),
            (DOI, DOI, False, False),
            ("10.1000/journal", DOI, True, False),
        ],
    )
    def test_fallback_checks_work_version_and_file(
        self, requests_mock, no_rate_limit, index_doi, page_doi, has_file, expected
    ):
        article = ChemrxivClient._parse_item(work())
        requests_mock.get(PDF, text="<html>Publisher login page</html>")
        landing = "https://repository.example/record/"
        pdf = landing + "preprint.pdf"
        requests_mock.get(
            "https://api.openalex.org/works/https://doi.org/" + DOI,
            json={
                "doi": "https://doi.org/" + index_doi,
                "locations": [
                    {
                        "source": {"type": "repository"},
                        "is_oa": True,
                        "landing_page_url": landing,
                        "pdf_url": pdf,
                    }
                ],
            },
        )
        link = '<a href="preprint.pdf">Read PDF</a>' if has_file else ""
        requests_mock.get(
            landing,
            text=f'<html><meta name="DC.identifier" content="{page_doi}">{link}</html>',
        )
        mirror = requests_mock.get(pdf, content=b"%PDF-1.7 mirror")
        result = ChemrxivClient().download_pdf(article)
        assert result == (b"%PDF-1.7 mirror" if expected else None)
        assert mirror.called == expected


def test_bounded_cli_search_saves_the_pdf_as_jats(
    requests_mock, no_rate_limit, monkeypatch, tmp_path
):
    from click.testing import CliRunner

    from text_fetch.cli import cli
    from text_fetch.grobid import GROBIDClient

    requests_mock.get(WORKS, json=page([work()]))
    requests_mock.get(PDF, content=b"%PDF-1.4 sample")
    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: True)

    def convert(self, data, stylesheet):
        assert data == b"%PDF-1.4 sample"
        return "<article><front><article-meta><title-group><article-title>X-ray microscopy</article-title></title-group></article-meta></front></article>"

    monkeypatch.setattr(GROBIDClient, "pdf_to_jats", convert)
    result = CliRunner().invoke(
        cli,
        [
            "chemrxiv",
            "fetch",
            "--term",
            "X-ray",
            "--date-from",
            "2026-05-08",
            "--date-to",
            "2026-05-08",
            "--out",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "PDFs downloaded: 1" in result.output
    assert (
        "X-ray microscopy"
        in (tmp_path / "valid" / "chemrxiv_15002900_v1.xml").read_text()
    )


def test_unified_query_keeps_author_and_rejects_unavailable_category():
    from text_fetch.query import SearchConfig, SourceOptions

    config = SearchConfig(
        author="A B",
        keywords=["diffraction"],
        source_options={"chemrxiv": SourceOptions(extra_keywords=["oxide"])},
    )
    assert config.to_chemrxiv_params()["term"] == "diffraction oxide A B"
    config.source_options["chemrxiv"].categories = ["unknown"]
    with pytest.raises(ValueError, match="category filters"):
        config.to_chemrxiv_params()


class TestFetchChemrxivUpdate:
    """The update date of a ChemRxiv workspace (#21, #22)."""

    @patch("text_fetch.chemrxiv.ChemrxivClient")
    def test_update_keeps_a_later_requested_start_date(
        self, mock_client_class: MagicMock, tmp_path: Path, set_update_date
    ) -> None:
        """The update starts at the later of the two dates."""
        from text_fetch.chemrxiv import fetch_chemrxiv
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        set_update_date(
            ws,
            "chemrxiv",
            "2025-06-01",
            {
                "term": "x",
                "category_ids": [],
                "date_from": "2026-01-01",
                "date_to": None,
            },
        )
        client = mock_client_class.return_value
        client.iter_search.return_value = iter([])

        fetch_chemrxiv(term="x", date_from="2026-01-01", workspace=ws, update=True)

        assert client.iter_search.call_args.kwargs["date_from"] == "2026-01-01"

    @patch("text_fetch.chemrxiv.ChemrxivClient")
    def test_item_list_leaves_the_update_date_alone(
        self, mock_client_class: MagicMock, tmp_path: Path
    ) -> None:
        """A list of item IDs isn't a search, so it sets no update date."""
        from text_fetch.chemrxiv import fetch_chemrxiv
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        mock_client_class.return_value.get_by_id.return_value = None

        fetch_chemrxiv(item_ids=["abc"], workspace=ws)

        assert Workspace.load(ws.path).get_source_record("chemrxiv") is None

    def test_queries_share_neither_the_date_nor_the_limit(
        self, tmp_path, requests_mock, no_rate_limit, set_update_date
    ):
        from text_fetch.chemrxiv import fetch_chemrxiv
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        set_update_date(
            ws,
            "chemrxiv",
            "2025-06-10",
            {"term": "alpha", "category_ids": [], "date_from": None, "date_to": None},
        )
        items = [work(), work(doi="10.26434/chemrxiv-2026-abcde")]
        for item in items:
            ws.add_file("<article/>", item["DOI"], "chemrxiv", "s", True)
        search = requests_mock.get(WORKS, json=page(items))
        requests_mock.get("http://grobid.test/api/isalive", text="true")
        options = dict(
            workspace=ws, update=True, grobid_url="http://grobid.test", max_results=1
        )
        for term in ("alpha", "beta"):
            stats = fetch_chemrxiv(term=term, **options)
            assert stats["articles_found"] == 1
            assert stats["errors"] == 0
        sent = [r.qs["filter"][0] for r in search.request_history]
        assert "from-posted-date:2025-06-03" in sent[0]
        assert "from-posted-date:" not in sent[1]
        assert ws.get_last_fetch_date("chemrxiv") == "2025-06-10"
