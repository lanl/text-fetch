"""Tests for arXiv client."""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest
import requests
from text_fetch.arxiv import ArxivArticle, ArxivClient, build_query


class TestBuildQuery:
    """Tests for query builder."""

    def test_author_only(self):
        """Author-only query."""
        q = build_query(author="hlavacek ws")
        assert 'au:"hlavacek ws"' in q

    def test_categories_only(self):
        """Category-only query."""
        q = build_query(categories=["q-bio.MN", "cs.AI"])
        assert "cat:q-bio.MN" in q
        assert "cat:cs.AI" in q
        assert " OR " in q

    def test_all_keywords(self):
        """Keywords search anywhere."""
        q = build_query(all_keywords=["systems biology", "modeling"])
        assert 'all:"systems biology"' in q
        assert 'all:"modeling"' in q

    def test_title_keywords(self):
        """Keywords search in title."""
        q = build_query(title_keywords=["neural network"])
        assert 'ti:"neural network"' in q

    def test_abstract_keywords(self):
        """Keywords search in abstract."""
        q = build_query(abstract_keywords=["machine learning"])
        assert 'abs:"machine learning"' in q

    def test_combined(self):
        """Combined query."""
        q = build_query(
            author="hlavacek",
            categories=["q-bio.MN"],
            all_keywords=["rule-based"],
        )
        assert "au:" in q
        assert "cat:" in q
        assert "all:" in q
        assert " AND " in q

    def test_empty_query(self):
        """Empty query returns empty string."""
        q = build_query()
        assert q == ""


class TestArxivArticle:
    """Tests for ArxivArticle dataclass."""

    def test_id_for_url_removes_version(self):
        """Version suffix removed for URL."""
        article = ArxivArticle(
            arxiv_id="2301.12345v2",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            published=datetime.now(),
        )
        assert article.id_for_url == "2301.12345"

    def test_id_for_url_no_version(self):
        """ID without version stays the same."""
        article = ArxivArticle(
            arxiv_id="2301.12345",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            published=datetime.now(),
        )
        assert article.id_for_url == "2301.12345"

    def test_old_style_id(self):
        """Old-style arXiv ID (hep-th/...)."""
        article = ArxivArticle(
            arxiv_id="hep-th/9901001v1",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            published=datetime.now(),
        )
        assert article.id_for_url == "hep-th/9901001"


class TestArxivClient:
    """Tests for ArxivClient."""

    @pytest.mark.parametrize(
        ("limit", "expected_calls"),
        [(0, [(1, 2), (3, 2), (5, 2)]), (1, [(1, 1)]), (3, [(1, 2), (3, 1)])],
    )
    def test_pages_from_start_to_limit(
        self, requests_mock, monkeypatch, limit, expected_calls
    ):
        client = ArxivClient()
        monkeypatch.setattr(client, "PAGE_SIZE", 2)
        monkeypatch.setattr(client.limiter, "wait", lambda: None)
        calls = []

        def feed(request, context):
            start = int(request.qs["start"][0])
            size = int(request.qs["max_results"][0])
            calls.append((start, size))
            entries = "".join(
                f"<entry><id>https://arxiv.org/abs/{i}</id></entry>"
                for i in range(start, min(start + size, 6))
            )
            return (
                '<feed xmlns="http://www.w3.org/2005/Atom" '
                'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
                f"<o:totalResults>6</o:totalResults>{entries}</feed>"
            )

        requests_mock.get(client.BASE_URL, text=feed)
        articles = client.search("cat:cs.AI", max_results=limit, start=1)
        assert [a.arxiv_id for a in articles] == [
            str(i) for i in range(1, 1 + (limit or 5))
        ]
        assert calls == expected_calls

    def test_window_limit_warns_and_malformed_entry_consumes_offset(
        self, requests_mock, monkeypatch, caplog
    ):
        client = ArxivClient()
        monkeypatch.setattr(client.limiter, "wait", lambda: None)
        monkeypatch.setattr(client, "PAGE_SIZE", 2)
        feed = (
            '<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
            "<o:totalResults>215721</o:totalResults>"
        )
        page = requests_mock.get(
            client.BASE_URL,
            [
                {"text": feed + "<entry/><entry><id>two</id></entry></feed>"},
                {"text": feed + "<entry><id>three</id></entry></feed>"},
            ],
        )
        assert [a.arxiv_id for a in client.search("all:optics", 0, start=9997)] == [
            "two",
            "three",
        ]
        assert [(r.qs["start"], r.qs["max_results"]) for r in page.request_history] == [
            (["9997"], ["2"]),
            (["9999"], ["1"]),
        ]
        assert "Narrow the query" in caplog.text

    @pytest.mark.parametrize(
        ("arxiv_id", "pdf_id"),
        [
            ("2301.12345v12", "2301.12345v12"),
            ("hep-th/9901001v1", "hep-th/9901001v1"),
            ("solv-int/9901001v2", "solv-int/9901001v2"),
            ("solv-int/9901001", "solv-int/9901001"),
        ],
    )
    def test_search_preserves_archive_name_in_pdf_url(
        self, requests_mock, arxiv_id, pdf_id
    ):
        requests_mock.get(
            ArxivClient.BASE_URL,
            text=f'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            f"<id>http://arxiv.org/abs/{arxiv_id}</id></entry></feed>",
        )
        [article] = ArxivClient().search(f"id:{arxiv_id}")
        assert article.arxiv_id == arxiv_id
        assert article.pdf_url == f"https://arxiv.org/pdf/{pdf_id}.pdf"

    def test_search_success(self, requests_mock):
        """search returns parsed articles."""
        # Sample arXiv Atom response
        atom_response = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2301.12345v1</id>
    <title>Test Article Title</title>
    <summary>This is the abstract.</summary>
    <author><name>John Doe</name></author>
    <author><name>Jane Smith</name></author>
    <published>2023-01-15T00:00:00Z</published>
    <updated>2023-01-16T00:00:00Z</updated>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
    <category term="cs.LG"/>
  </entry>
</feed>"""
        requests_mock.get(
            ArxivClient.BASE_URL,
            text=atom_response,
        )
        client = ArxivClient()
        articles = client.search('au:"Doe"')

        assert len(articles) == 1
        article = articles[0]
        assert article.arxiv_id == "2301.12345v1"
        assert article.title == "Test Article Title"
        assert article.abstract == "This is the abstract."
        assert article.authors == ["John Doe", "Jane Smith"]
        assert "cs.AI" in article.categories
        assert article.pdf_url == "https://arxiv.org/pdf/2301.12345v1.pdf"

    def test_search_empty_results(self, requests_mock):
        """search handles empty results."""
        atom_response = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
</feed>"""
        requests_mock.get(
            ArxivClient.BASE_URL,
            text=atom_response,
        )
        client = ArxivClient()
        articles = client.search('au:"nonexistent"')
        assert articles == []

    def test_search_retries_same_page_and_honors_retry_after(self, requests_mock):
        feed = '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/2301.12345</id></entry></feed>'
        page = requests_mock.get(
            ArxivClient.BASE_URL,
            [
                {
                    "status_code": 503,
                    "headers": {"Retry-After": "Tue, 01 Dec 2026 00:00:45 GMT"},
                },
                {"status_code": 429, "headers": {"Retry-After": "17"}},
                {"status_code": 500, "headers": {"Retry-After": "invalid"}},
                {"text": feed},
            ],
        )
        client = ArxivClient()
        with (
            patch.object(client.limiter, "wait") as wait,
            patch("time.sleep") as sleep,
            patch("text_fetch.common.datetime") as clock,
        ):
            clock.now.return_value = datetime(2026, 12, 1, tzinfo=UTC)
            articles = client.search("cat:cs.AI", max_results=5, start=20)

        assert [a.arxiv_id for a in articles] == ["2301.12345"]
        assert [call.args[0] for call in sleep.call_args_list] == [45, 17, 12]
        assert wait.call_count == page.call_count == 4
        assert all(r.url == page.request_history[0].url for r in page.request_history)

    @pytest.mark.parametrize(("status", "attempts"), [(400, 1), (500, 4), (429, 4)])
    def test_search_raises_on_terminal_http_error(
        self, requests_mock, status, attempts
    ):
        page = requests_mock.get(ArxivClient.BASE_URL, status_code=status)
        client = ArxivClient()
        with (
            patch.object(client.limiter, "wait"),
            patch("time.sleep") as sleep,
            pytest.raises(requests.HTTPError) as exc,
        ):
            client.search('au:"Doe"')
        assert exc.value.response.status_code == status
        assert page.call_count == attempts
        assert [call.args[0] for call in sleep.call_args_list] == [3, 6, 12][
            : attempts - 1
        ]

    def test_search_connection_error(self, requests_mock):
        """search handles connection error."""
        requests_mock.get(
            ArxivClient.BASE_URL,
            exc=requests.exceptions.ConnectionError,
        )
        client = ArxivClient()
        with pytest.raises(requests.ConnectionError):
            client.search('au:"Doe"')

    def test_search_does_not_retry_early_for_excessive_retry_after(self, requests_mock):
        page = requests_mock.get(
            ArxivClient.BASE_URL, status_code=503, headers={"Retry-After": "9" * 40}
        )
        with patch("time.sleep") as sleep, pytest.raises(requests.HTTPError) as exc:
            ArxivClient().search("cat:cs.AI")
        assert exc.value.response.status_code == 503
        assert page.call_count == 1
        sleep.assert_not_called()

    def test_download_pdf_success(self, requests_mock):
        """download_pdf returns PDF bytes."""
        pdf_content = b"%PDF-1.4 fake pdf content"
        requests_mock.get(
            "https://arxiv.org/pdf/2301.12345.pdf",
            content=pdf_content,
        )
        article = ArxivArticle(
            arxiv_id="2301.12345v1",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            published=datetime.now(),
            pdf_url="https://arxiv.org/pdf/2301.12345.pdf",
        )
        client = ArxivClient()
        result = client.download_pdf(article)
        assert result == pdf_content

    def test_download_pdf_failure(self, requests_mock):
        """download_pdf returns None on error."""
        requests_mock.get(
            "https://arxiv.org/pdf/2301.12345.pdf",
            status_code=404,
        )
        article = ArxivArticle(
            arxiv_id="2301.12345v1",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            published=datetime.now(),
            pdf_url="https://arxiv.org/pdf/2301.12345.pdf",
        )
        client = ArxivClient()
        result = client.download_pdf(article)
        assert result is None

    def test_download_pdf_no_url(self):
        """download_pdf returns None when no URL."""
        article = ArxivArticle(
            arxiv_id="2301.12345v1",
            title="Test",
            authors=[],
            abstract="",
            categories=[],
            published=datetime.now(),
            pdf_url=None,
        )
        client = ArxivClient()
        result = client.download_pdf(article)
        assert result is None

    def test_rate_limiter_initialized(self):
        """Client has rate limiter configured."""
        client = ArxivClient()
        assert client.limiter is not None
        # arXiv wants 3 second delay, so 1/3 requests per second
        assert client.limiter.min_interval >= 3.0


class TestFetchArxivUpdate:
    """--update asks for the papers posted since the last complete fetch."""

    def test_update_sends_a_date_range_the_api_accepts(
        self, tmp_path, requests_mock, no_rate_limit, set_update_date
    ):
        """The API rejects an open range, ``[20250601 TO *]``, with HTTP 500 (#21)."""
        from urllib.parse import parse_qs, urlsplit

        from text_fetch.arxiv import fetch_arxiv
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        set_update_date(ws, "arxiv", "2025-06-01", {"query": "cat:q-bio.MN"})
        requests_mock.get("http://grobid.test/api/isalive", text="true")
        search = requests_mock.get(
            ArxivClient.BASE_URL, text='<feed xmlns="http://www.w3.org/2005/Atom"/>'
        )

        stats = fetch_arxiv(
            query="cat:q-bio.MN",
            workspace=ws,
            grobid_url="http://grobid.test",
            update=True,
        )

        sent = parse_qs(urlsplit(search.last_request.url).query)["search_query"]
        assert sent == [
            "(cat:q-bio.MN) AND submittedDate:[202505250000 TO 300012312359]"
        ]
        assert stats["errors"] == 0

    def test_overlap_skips_doi_less_work_by_versioned_identifier(
        self, tmp_path, requests_mock, no_rate_limit
    ):
        from text_fetch.arxiv import fetch_arxiv
        from text_fetch.preprint_files import preprint_filename
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        article_id = "hep-th/9901001v1"
        filename = preprint_filename(ws.path, "arxiv", article_id, ws)
        ws.add_file("<article/>", None, "arxiv", "s", False, filename)
        requests_mock.get("http://grobid.test/api/isalive", text="true")
        requests_mock.get(
            ArxivClient.BASE_URL,
            text=f'<feed xmlns="http://www.w3.org/2005/Atom">'
            f"<entry><id>https://arxiv.org/abs/{article_id}</id></entry></feed>",
        )
        stats = fetch_arxiv(
            query="q", workspace=ws, grobid_url="http://grobid.test", update=True
        )
        assert stats["skipped"] == 1
        assert stats["errors"] == stats["pdfs_downloaded"] == 0
        assert requests_mock.call_count == 2

    def test_malformed_workspace_hit_does_not_set_update_date(
        self, tmp_path, requests_mock, no_rate_limit
    ):
        from text_fetch.arxiv import fetch_arxiv
        from text_fetch.workspace import Workspace

        ws = Workspace.init(tmp_path / "ws")
        requests_mock.get("http://grobid.test/api/isalive", text="true")
        requests_mock.get(
            ArxivClient.BASE_URL,
            text='<feed xmlns="http://www.w3.org/2005/Atom">' "<entry/></feed>",
        )
        stats = fetch_arxiv(
            query="q", workspace=ws, grobid_url="http://grobid.test", update=True
        )
        assert stats["errors"] == 1
        assert ws.get_last_fetch_date("arxiv") is None
