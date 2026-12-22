"""Metadata-only discovery and exact, repeatable paper selection."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import requests
from click.testing import CliRunner

from text_fetch.arxiv import ArxivClient
from text_fetch.biorxiv import BiorxivClient
from text_fetch.candidates import (
    Candidate,
    read_candidates,
    write_candidates,
)
from text_fetch.cli import cli
from text_fetch.europepmc import EuropePMCClient
from text_fetch.ncbi import NCBIClient
from text_fetch.workspace import Workspace

SEARCH = f"{EuropePMCClient.BASE_URL}/search"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch, no_rate_limit):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in (
        "TEXT_FETCH_OFFLINE",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "NCBI_EMAIL",
    ):
        monkeypatch.delenv(name, raising=False)


def fetch(*args, success=True):
    result = CliRunner().invoke(cli, ["fetch", "--out", "output", "--json", *args])
    if success:
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)
    assert result.exit_code != 0
    return json.loads(result.stderr.strip().splitlines()[-1])


def config(source):
    Path("search.json").write_text(
        json.dumps({"sources": [source], "keywords": ["batteries"]})
    )


def hit(n):
    return {
        "id": str(n),
        "source": "MED",
        "pmid": str(n),
        "pmcid": f"PMC{n}",
        "title": f"T{n}",
        "abstractText": f"Measurements {n}",
        "pubYear": "2021",
        "isOpenAccess": "Y",
        "journalInfo": {"journal": {"title": "Energy"}},
        "pubTypeList": {"pubType": ["Journal Article"]},
    }


def test_discovery_pages_past_samples_then_fetches_only_chosen_row(requests_mock):
    config("europepmc")
    requests_mock.get(
        SEARCH,
        [
            {
                "json": {
                    "hitCount": 19,
                    "resultList": {"result": [hit(i) for i in range(1, 11)]},
                    "nextCursorMark": "second",
                }
            },
            {
                "json": {
                    "hitCount": 19,
                    "resultList": {"result": [hit(i) for i in range(11, 20)]},
                }
            },
        ],
    )
    preview = fetch(
        "--config-file",
        "search.json",
        "--dry-run",
        "--candidates",
        "all.jsonl",
        "--candidate-limit",
        "12",
        "--max-papers",
        "1",
        "--workspace",
        "unused",
    )
    assert preview["selected"] == 1
    assert (preview["count"], preview["truncated_sources"]) == (12, ["europepmc"])
    assert not Path("unused").exists() and not Path("output").exists()
    assert [r.qs["cursorMark".lower()] for r in requests_mock.request_history] == [
        ["*"],
        ["second"],
    ]
    assert all(r.qs["resulttype"] == ["core"] for r in requests_mock.request_history)
    rows, _ = read_candidates(Path("all.jsonl"))
    chosen = rows[-1]
    assert (
        chosen.id,
        chosen.abstract,
        chosen.year,
        chosen.journal,
        chosen.publication_types,
        chosen.open_access,
    ) == ("PMC12", "Measurements 12", 2021, "Energy", ["Journal Article"], True)
    write_candidates(Path("chosen.jsonl"), [chosen])
    full_text = requests_mock.get(
        f"{NCBIClient.BASE_URL}/efetch.fcgi",
        text="<article><body><p>Measurement</p></body></article>",
    )
    saved = fetch(
        "--from-candidates",
        "chosen.jsonl",
        "--email",
        "me@example.org",
        "--workspace",
        "papers",
    )
    assert full_text.call_count == 1
    assert full_text.last_request.qs["id"] == ["12"]
    assert full_text.last_request.qs["db"] == ["pmc"]
    assert saved["totals"]["fetched"] == 1
    assert not saved["sources"]["europepmc"]["truncated"]
    ws = Workspace.load("papers")
    assert ws.has_file("PMC12.xml")
    record = ws.get_searches()[0].config
    assert record["ids"] == {"europepmc": ["PMC12"]}
    assert (
        record["sha256"]
        == hashlib.sha256(Path("chosen.jsonl").read_bytes()).hexdigest()
    )
    assert record["from_candidates"] == str(Path("chosen.jsonl").resolve())


def test_pubmed_metadata_contains_abstract_and_types_without_fulltext(requests_mock):
    config("pmc")
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json={"esearchresult": {"count": "1", "idlist": ["3"]}},
    )
    req = requests_mock.get(
        f"{NCBIClient.BASE_URL}/efetch.fcgi",
        text="""
        <PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>3</PMID><Article>
          <ArticleTitle>A <i>cell</i></ArticleTitle><Journal><Title>Energy</Title>
          <JournalIssue><PubDate><Year>2020</Year><Month>May</Month></PubDate></JournalIssue></Journal>
          <Abstract><AbstractText>First.</AbstractText><AbstractText>Second.</AbstractText></Abstract>
          <PublicationTypeList><PublicationType>Review</PublicationType></PublicationTypeList>
        </Article></MedlineCitation><PubmedData><ArticleIdList>
          <ArticleId IdType="pmc">PMC30</ArticleId><ArticleId IdType="doi">10.1/test</ArticleId>
        </ArticleIdList><ReferenceList><Reference><ArticleIdList>
            <ArticleId IdType="doi">10.1/cited</ArticleId><ArticleId IdType="pmc">PMC999</ArticleId>
          </ArticleIdList></Reference></ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>""",
    )
    fetch(
        "--config-file",
        "search.json",
        "--email",
        "a@example.org",
        "--dry-run",
        "--candidates",
        "rows",
    )
    assert req.last_request.qs["db"] == ["pubmed"]
    row = json.loads(Path("rows").read_text())
    assert (row["id"], row["pmid"], row["pmcid"], row["doi"]) == (
        "3",
        "3",
        "PMC30",
        "10.1/test",
    )
    assert (row["title"], row["abstract"], row["year"], row["publication_types"]) == (
        "A cell",
        "First.\nSecond.",
        2020,
        ["Review"],
    )


def test_expansion_counts_distinct_direct_seeds_at_cap_and_hydrates_abstract(
    requests_mock,
):
    config("europepmc")
    requests_mock.get(
        SEARCH,
        [
            {"json": {"hitCount": 2, "resultList": {"result": [hit(1), hit(2)]}}},
            {"json": {"hitCount": 1, "resultList": {"result": [hit(3)]}}},
        ],
    )
    for seed in ("1", "2"):
        for direction, key in (("references", "reference"), ("citations", "citation")):
            ids = [3, 4] if seed == "2" else [3]
            requests_mock.get(
                f"{EuropePMCClient.BASE_URL}/MED/{seed}/{direction}",
                json={
                    "hitCount": len(ids),
                    key + "List": {key: [{"id": str(i), "source": "MED"} for i in ids]},
                },
            )
    result = fetch(
        "--config-file",
        "search.json",
        "--dry-run",
        "--candidates",
        "rows",
        "--expand",
        "--max-papers",
        "2",
        "--max-expansion",
        "1",
        "--rank-by-seed-links",
    )
    assert result["count"] == 4
    assert result["selected"] == 3
    rows, _ = read_candidates(Path("rows"))
    assert [r.id for r in rows] == ["PMC3", "MED/4", "PMC1", "PMC2"]
    assert [r.id for r in rows if r.selected] == ["PMC3", "PMC1", "PMC2"]
    assert (rows[0].abstract, rows[0].seed_links, rows[0].score, rows[0].model) == (
        "Measurements 3",
        2,
        2,
        "direct-seed-links",
    )


def test_local_ranking_offline_never_fetches_metadata_or_fulltext(requests_mock):
    path = Path("input")
    write_candidates(
        path, [Candidate("pmc", "1", seed_links=1), Candidate("pmc", "2", seed_links=4)]
    )
    result = fetch(
        "--from-candidates",
        str(path),
        "--candidates",
        "ordered",
        "--dry-run",
        "--offline",
        "--rank-by-seed-links",
    )
    rows, _ = read_candidates(Path("ordered"))
    assert result["count"] == 2 and [r.id for r in rows] == ["2", "1"]
    assert not requests_mock.called
    assert (
        fetch("--from-candidates", str(path), "--offline", success=False)["error"][
            "code"
        ]
        == "offline_mode"
    )


def test_invalid_and_empty_selection_never_fall_back_to_search(requests_mock):
    path = Path("chosen")
    path.write_text('{"source":"europepmc","id":"PMC1"}\n{"source":"arxiv","id":"?"}\n')
    assert (
        "arXiv"
        in fetch("--from-candidates", str(path), "--workspace", "ws", success=False)[
            "error"
        ]["message"]
    )
    assert not Path("ws").exists() and not requests_mock.called
    path.write_text("")
    assert fetch("--from-candidates", str(path))["totals"]["fetched"] == 0
    assert not requests_mock.called


def test_failed_metadata_page_leaves_previous_export_intact(requests_mock):
    config("europepmc")
    requests_mock.get(SEARCH, json={"hitCount": 2, "resultList": {"result": [hit(1)]}})
    Path("rows").write_text("previous")
    fetch(
        "--config-file",
        "search.json",
        "--dry-run",
        "--candidates",
        "rows",
        success=False,
    )
    assert Path("rows").read_text() == "previous"


def test_versioned_arxiv_selection_requests_only_its_exact_pdf(requests_mock):
    item = "2301.12345v2"
    requests_mock.get(
        ArxivClient.BASE_URL,
        text=f"""
        <feed xmlns="http://www.w3.org/2005/Atom"><entry><id>https://arxiv.org/abs/{item}</id>
        <title>Title</title><published>2023-01-01T00:00:00Z</published></entry></feed>""",
    )
    (article,) = ArxivClient().get_by_ids([item])
    assert requests_mock.last_request.qs["id_list"] == [item]
    assert article.pdf_url == f"https://arxiv.org/pdf/{item}.pdf"
    with pytest.raises(ValueError, match="did not return"):
        ArxivClient().get_by_ids(["2301.12345v1"])


def test_preprint_explicit_doi_cannot_substitute_a_different_paper(requests_mock):
    requests_mock.get(
        "https://api.biorxiv.org/details/biorxiv/10.1101/one/na",
        json={
            "messages": [{"status": "ok", "count": 1}],
            "collection": [{"doi": "10.1101/two"}],
        },
    )
    with pytest.raises(requests.RequestException, match="different DOI or server"):
        BiorxivClient().get_by_dois(["10.1101/one"])


@pytest.mark.parametrize(
    ("source", "value", "target", "key"),
    [
        ("pmc", "3", "pmc.fetch_pmc", "pmids"),
        ("europepmc", "PMC3", "europepmc.fetch_europepmc", "pmcids"),
        ("arxiv", "hep-th/9901001v1", "arxiv.fetch_arxiv", "arxiv_ids"),
        ("chemrxiv", "item_2024-abc", "chemrxiv.fetch_chemrxiv", "item_ids"),
        ("biorxiv", "10.1101/series/supp:1", "biorxiv.fetch_biorxiv", "dois"),
        ("medrxiv", "10.1101/2020.01.01.33", "biorxiv.fetch_medrxiv", "dois"),
        ("osti", "3000", "osti.fetch_osti", "osti_ids"),
    ],
)
def test_exact_id_dispatch_for_each_source(source, value, target, key):
    path = Path("chosen")
    path.write_text(json.dumps(asdict(Candidate(source, value))) + "\n")
    with patch(
        "text_fetch." + target, return_value={"articles_found": 1, "valid": 1}
    ) as run:
        assert (
            fetch("--from-candidates", str(path), "--email", "a@example.org")["totals"][
                "fetched"
            ]
            == 1
        )
    assert run.call_args.kwargs[key] == [value]
    assert "query" not in run.call_args.kwargs


def test_missing_explicit_pubmed_fulltext_is_reported(requests_mock):
    path = Path("chosen")
    write_candidates(path, [Candidate("pmc", "4")])
    mapping = requests_mock.get(
        NCBIClient.ID_CONVERTER_URL, json={"records": [{"pmid": "4"}]}
    )
    result = fetch(
        "--from-candidates", str(path), "--email", "a@example.org", success=False
    )
    assert result["error"]["code"] == "error"
    assert mapping.call_count


def test_topic_ranking_applies_download_budget_after_scoring(requests_mock):
    config("europepmc")
    requests_mock.get(
        SEARCH,
        json={"hitCount": 3, "resultList": {"result": [hit(i) for i in (1, 2, 3)]}},
    )
    with patch(
        "text_fetch.candidates._specter_scores",
        return_value=[(0.0, "abc"), (0.82, "abc"), (0.4, "abc")],
    ) as scores:
        result = fetch(
            "--config-file",
            "search.json",
            "--dry-run",
            "--candidates",
            "ranked",
            "--rank-by",
            "electrochemistry",
            "--max-papers",
            "1",
        )
    assert scores.call_args.args[1] == "electrochemistry"
    rows, _ = read_candidates(Path("ranked"))
    assert [(r.id, r.selected, r.score) for r in rows] == [
        ("PMC2", True, 0.82),
        ("PMC3", False, 0.4),
        ("PMC1", False, 0.0),
    ]
    assert all(
        r.model == "allenai/specter2_base" and r.model_revision == "abc" for r in rows
    )
    assert result["selected"] == 1


def test_book_record_and_missing_pubmed_metadata(requests_mock):
    records = requests_mock.get(
        f"{NCBIClient.BASE_URL}/efetch.fcgi",
        text="""
      <PubmedArticleSet><PubmedBookArticle><BookDocument><PMID>8</PMID><ArticleTitle>Storage</ArticleTitle>
      <Book><BookTitle>Energy</BookTitle><PubDate><Year>2019</Year></PubDate></Book>
      </BookDocument></PubmedBookArticle></PubmedArticleSet>""",
    )
    from text_fetch.candidates import _pubmed_candidate
    from text_fetch.ncbi import NCBIRequestError

    with NCBIClient(email="a@example.org") as client:
        (record,) = client.pubmed_records(["8"])
        row = _pubmed_candidate(record)
        assert (row.id, row.year, row.title, row.journal) == (
            "8",
            2019,
            "Storage",
            "Energy",
        )
        with pytest.raises(NCBIRequestError, match="PMID 9"):
            list(client.pubmed_records(["8", "9"]))
    assert records.call_count == 2


def test_exact_preprint_selection_matches_latest_discovery_version(requests_mock):
    doi = "10.1101/2023.01.23.45"
    requests_mock.get(
        f"https://api.biorxiv.org/details/biorxiv/{doi}/na",
        json={
            "messages": [{"status": "ok"}],
            "collection": [
                {"doi": doi, "version": str(v), "date": "2023-01-23"} for v in (1, 2)
            ],
        },
    )
    (article,) = BiorxivClient().get_by_dois([doi])
    assert article.version == 2


@pytest.mark.parametrize(
    ("source", "method", "attrs", "expected"),
    [
        (
            "arxiv",
            "arxiv.ArxivClient.search",
            {"arxiv_id": "2402.00001v2"},
            ("2402.00001v2", "Preprint"),
        ),
        (
            "biorxiv",
            "biorxiv.BiorxivClient.search_europepmc",
            {},
            ("10.1101/12345", "Preprint"),
        ),
        (
            "medrxiv",
            "biorxiv.BiorxivClient.search_europepmc",
            {},
            ("10.1101/12345", "Preprint"),
        ),
        (
            "chemrxiv",
            "chemrxiv.ChemrxivClient.iter_search",
            {"item_id": "item_2024-abc"},
            ("item_2024-abc", "Preprint"),
        ),
        (
            "osti",
            "osti.OstiClient.iter_search",
            {
                "osti_id": "77",
                "product_type": "Technical Report",
                "publication_date": "2022-05-20",
                "journal_name": None,
                "fulltext_url": "https://example.org/pdf",
            },
            ("77", "Technical Report"),
        ),
    ],
)
def test_source_metadata_is_available_in_candidate_file(
    source, method, attrs, expected
):
    from datetime import datetime
    from types import SimpleNamespace

    date = datetime(2022, 5, 20)
    paper = SimpleNamespace(
        title="Paper",
        abstract="Detailed measurement.",
        doi="10.1101/12345",
        published=date,
        date=date,
        published_date=date,
        **attrs,
    )
    config(source)
    with patch("text_fetch." + method, return_value=[paper]):
        fetch("--config-file", "search.json", "--dry-run", "--candidates", "rows")
    rows, _ = read_candidates(Path("rows"))
    assert [(r.id, r.publication_types, r.year, r.abstract) for r in rows] == [
        (expected[0], [expected[1]], 2022, "Detailed measurement.")
    ]


def test_author_decisions_precede_candidate_budget_and_expansion(requests_mock):
    search = Path("search.json")
    search.write_text(
        json.dumps(
            {
                "sources": ["europepmc"],
                "author": "Wang J",
                "author_disambiguation": {"accept": ["pmid:2"]},
            }
        )
    )
    requests_mock.get(
        SEARCH,
        [
            {"json": {"hitCount": 2, "resultList": {"result": [hit(1), hit(2)]}}},
            {"json": {"hitCount": 1, "resultList": {"result": [hit(3)]}}},
        ],
    )
    links = requests_mock.get(
        f"{EuropePMCClient.BASE_URL}/MED/2/references",
        json={
            "hitCount": 1,
            "referenceList": {"reference": [{"id": "3", "source": "MED"}]},
        },
    )
    fetch(
        "--config-file",
        str(search),
        "--dry-run",
        "--expand-references",
        "--candidates",
        "rows",
        "--workspace",
        "new-workspace",
    )
    assert links.call_count == 1
    assert not Path("new-workspace").exists()
    rows, _ = read_candidates(Path("rows"))
    assert [(r.id, r.selected) for r in rows] == [
        ("PMC1", False),
        ("PMC2", True),
        ("PMC3", True),
    ]
    assert rows[1].author_match["evidence"] == {"override": "accept"}
    assert not rows[0].author_match["accepted"]


def test_exact_arxiv_versions_have_distinct_pdfs_files_and_resume_keys(
    requests_mock, monkeypatch
):
    from text_fetch.grobid import GROBIDClient

    versions = ["2301.12345v1", "2301.12345v2"]
    rows = Path("chosen")
    write_candidates(rows, [Candidate("arxiv", v) for v in versions])
    err = fetch("--from-candidates", str(rows), "--workspace", "ws", success=False)
    assert "Choose one arXiv version" in err["error"]["message"]
    assert not Path("ws").exists() and not requests_mock.called

    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: True)
    monkeypatch.setattr(
        GROBIDClient,
        "pdf_to_jats",
        lambda self, data, _: f"<article><body><p>{data.decode()}</p></body></article>",
    )
    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        + "".join(
            f"<entry><id>https://arxiv.org/abs/{v}</id></entry>"
            for v in reversed(versions)
        )
        + "</feed>"
    )
    requests_mock.get(ArxivClient.BASE_URL, text=feed)
    first = requests_mock.get(
        f"https://arxiv.org/pdf/{versions[0]}.pdf", content=b"version-one"
    )
    second = requests_mock.get(
        f"https://arxiv.org/pdf/{versions[1]}.pdf",
        [{"status_code": 404}, {"content": b"version-two"}],
    )
    fetch("--from-candidates", str(rows), success=False)
    fetch("--from-candidates", str(rows), "--resume")
    assert (first.call_count, second.call_count) == (1, 2)
    for v, content in zip(versions, ("version-one", "version-two"), strict=True):
        (file,) = Path("output/arxiv").glob(f"*/arxiv_{v}.xml")
        assert content in file.read_text()
