"""Author selection through source metadata, JSON previews and workspace replay."""

import json
import xml.etree.ElementTree as ET

import pytest
from click.testing import CliRunner

from text_fetch.authors import (
    Author,
    AuthorMatcher,
    AuthorPaper,
    AuthorPolicy,
    normalize_orcid,
)
from text_fetch.cli import cli
from text_fetch.europepmc import EuropePMCClient
from text_fetch.ncbi import NCBIClient, NCBIRequestError
from text_fetch.osti import OstiClient
from text_fetch.query import SearchConfig, SearchConfigError

ORCID = "0000-0002-1825-0097"
OTHER = "0000-0001-5109-3700"


def invoke(*args):
    result = CliRunner().invoke(cli, [*map(str, args), "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "value", [ORCID, ORCID.replace("-", ""), f"https://orcid.org/{ORCID}"]
)
def test_orcid_queries(value):
    config = SearchConfig.from_dict({"orcid": value})
    assert (
        config.to_pubmed_query()
        == config.to_pubmed_query_by_category()
        == f'"{ORCID}"[auid]'
    )
    assert f'AUTHORID:"{ORCID}"' in config.to_europepmc_query()
    assert config.to_dict() == {"orcid": ORCID}
    assert normalize_orcid("0000-0002-1694-233x") == "0000-0002-1694-233X"


@pytest.mark.parametrize("value", [True, "junk", ORCID[:-1] + "8"])
def test_invalid_identifier(value):
    with pytest.raises(SearchConfigError, match="ORCID"):
        SearchConfig.from_dict({"orcid": value})


@pytest.mark.parametrize("source", ["pmc", "europepmc"])
def test_direct_orcid_option(tmp_path, source, requests_mock, no_rate_limit):
    if source == "pmc":
        endpoint = NCBIClient.BASE_URL.rstrip("/") + "/esearch.fcgi"
        requests_mock.get(
            endpoint, json={"esearchresult": {"idlist": [], "count": "0"}}
        )
    else:
        endpoint = EuropePMCClient.BASE_URL.rstrip("/") + "/search"
        requests_mock.get(endpoint, json={"hitCount": 0, "resultList": {"result": []}})
    invoke(
        source,
        "fetch",
        "--orcid",
        ORCID,
        "--out",
        tmp_path,
        "--email",
        "a@example.com",
        "--dry-run",
    )
    term = requests_mock.last_request.qs["term" if source == "pmc" else "query"][0]
    assert (f'"{ORCID}"[auid]' if source == "pmc" else f'authorid:"{ORCID}"') in term


def test_metadata_belongs_to_its_author(requests_mock, no_rate_limit):
    xml = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>4</PMID>
    <Article><ArticleTitle>Measuring <i>particles</i></ArticleTitle><AuthorList>
    <Author><LastName>Wang</LastName><Initials>J</Initials><AffiliationInfo>
    <Affiliation>Example Lab</Affiliation></AffiliationInfo>
    <Identifier Source="ORCID">https://orcid.org/0000-0002-1825-0097</Identifier>
    </Author></AuthorList></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    requests_mock.get(NCBIClient.BASE_URL.rstrip("/") + "/efetch.fcgi", text=xml)
    with NCBIClient("a@example.com") as client:
        paper = AuthorPaper.from_pubmed(next(client.pubmed_records(["4"])))
        assert paper.id == "pmid:4" and paper.title == "Measuring particles"
        assert paper.authors == [Author("Wang", "J", ORCID, ("Example Lab",))]
        with pytest.raises(NCBIRequestError, match="missing PMID 6"):
            list(client.pubmed_records(["6"]))
    record = OstiClient.parse_record(
        {
            "osti_id": "2",
            "authors": [
                "Wang, Jane [Example Lab] (ORCID:0000000218250097)",
                "Black, A [Other Lab]",
            ],
        }
    )
    assert record.authors == ["Wang, Jane", "Black, A"]
    assert AuthorPaper.from_osti(record).authors == [
        Author("Wang", "Jane", ORCID, ("Example Lab",)),
        Author("Black", "A", "", ("Other Lab",)),
    ]


def test_matched_authors_conflicts_and_overrides():
    policy = AuthorPolicy(
        affiliations=["Example Lab"],
        topics=["nanoparticles"],
        accept=["pmid:4"],
        reject=["pmid:1"],
    )
    matcher = AuthorMatcher("wang j", ORCID, policy, "pmc")
    papers = [
        AuthorPaper("pmid:1", "", "", [Author("Wang", "Jane", ORCID)]),
        AuthorPaper(
            "pmid:2",
            "",
            "nanoparticles",
            [Author("Wang", "Jane"), Author("Black", "A", "", ("Example Lab",))],
        ),
        AuthorPaper(
            "pmid:3", "", "", [Author("Wang", "John", OTHER, ("Example Lab",))]
        ),
        AuthorPaper("pmid:4", "", "", []),
        AuthorPaper(
            "pmid:5", "", "", [Author("Wang", "Jane", "", ("An Example Lab",))]
        ),
    ]
    rows = matcher.decide(papers, {})
    assert [r["accepted"] for r in rows] == [False, False, False, True, True]
    assert rows[1]["score"] == 1
    assert rows[2]["evidence"] == {"conflicting_orcids": [OTHER]}
    assert rows[3]["evidence"] == {"override": "accept"}
    assert rows[4]["evidence"]["affiliations"] == ["An Example Lab"]


def epmc_paper(number, given, *, anchor=False, coauthor=None):
    author = {"lastName": "Wang", "firstName": given}
    if anchor:
        author["authorId"] = {"type": "ORCID", "value": ORCID}
        author["authorAffiliationDetailsList"] = {
            "authorAffiliation": [{"affiliation": "Example Lab"}]
        }
    names = [author]
    if coauthor:
        names.append({"lastName": "Black", "firstName": coauthor})
    return dict(
        id=str(number),
        source="MED",
        pmid=str(number),
        pmcid=f"PMC{number}",
        title="Measurements",
        authorList={"author": names},
    )


def test_workspace_replays_identity_decisions(tmp_path, requests_mock, no_rate_limit):
    config = tmp_path / "search.json"
    config.write_text(
        json.dumps(
            {
                "sources": ["europepmc"],
                "author": "wang j",
                "orcid": ORCID,
                "author_disambiguation": {},
                "max_results_per_source": 20,
            }
        )
    )
    corpus = tmp_path / "corpus"
    records = [
        epmc_paper(1, "Jane", anchor=True, coauthor="Alice"),
        epmc_paper(2, "John"),
        epmc_paper(3, "Jane", coauthor="Alice"),
    ]

    def search(request, context):
        return {"hitCount": len(records), "resultList": {"result": records}}

    requests_mock.get(EuropePMCClient.BASE_URL.rstrip("/") + "/search", json=search)
    downloads = []

    def article(request, context):
        number = request.qs["id"][0]
        downloads.append(number)
        return f'<article><front><article-meta><article-id pub-id-type="pmc">{number}</article-id></article-meta></front><body><p>Body.</p></body></article>'

    requests_mock.get(NCBIClient.BASE_URL.rstrip("/") + "/efetch.fcgi", text=article)
    args = [
        "fetch",
        "--config-file",
        config,
        "--workspace",
        corpus,
        "--out",
        tmp_path,
        "--email",
        "a@example.com",
    ]
    preview = invoke(*args, "--dry-run")["sources"]["europepmc"]
    assert downloads == []
    assert (preview["matched"], preview["selected"]) == (3, 2)
    assert [
        (r["id"], r["score"], r["accepted"]) for r in preview["author_matches"]
    ] == [("pmid:1", 5, True), ("pmid:2", 0, False), ("pmid:3", 2, True)]
    assert preview["author_matches"][2]["evidence"]["coauthors"] == ["black a"]
    state_dir = corpus / ".text-fetch/author-decisions"
    assert not state_dir.exists()
    fetched = invoke(*args)["sources"]["europepmc"]
    assert fetched["selected"] == 2
    assert len(downloads) == 2
    saved = next(state_dir.glob("*.json"))
    assert json.loads(saved.read_text())["decisions"]["pmid:2"]["accepted"] is False
    config.unlink()
    records[:] = [
        epmc_paper(2, "John", coauthor="Alice"),
        epmc_paper(4, "Jane", coauthor="Alice"),
    ]
    invoke("workspace", "update", corpus, "--email", "a@example.com")
    state = json.loads(saved.read_text())
    assert state["decisions"]["pmid:2"]["accepted"] is False
    assert state["decisions"]["pmid:4"]["accepted"] is True
    assert len(downloads) == 3


def test_pmc_disambiguation_filters_before_full_text(tmp_path, monkeypatch):
    config = tmp_path / "search.json"
    config.write_text(
        json.dumps(
            {
                "author": "wang j",
                "author_disambiguation": {"accept": ["pmid:2"]},
                "max_results_per_source": 10,
            }
        )
    )
    monkeypatch.setattr(NCBIClient, "search_pubmed", lambda *args: (["1", "2"], 2))

    def records(self, pmids):
        for pmid in pmids:
            yield ET.fromstring(
                f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID></MedlineCitation></PubmedArticle>"
            )

    monkeypatch.setattr(NCBIClient, "pubmed_records", records)
    ids = []

    def resolve(self, pmids):
        ids.extend(pmids)
        return {}

    monkeypatch.setattr(NCBIClient, "get_pmcids", resolve)
    args = [
        "pmc",
        "fetch",
        "--config-file",
        config,
        "--email",
        "a@example.com",
        "--out",
        tmp_path,
    ]
    preview = invoke(*args, "--dry-run")["sources"]["pmc"]
    assert len(preview["author_matches"]) == 2
    assert preview["selected"] == 1 and ids == []
    invoke(*args)
    assert ids == ["2"]


def test_conflicting_namesake_cannot_supply_affiliation():
    matcher = AuthorMatcher(
        "wang j", ORCID, AuthorPolicy(affiliations=["Example Lab"]), "pmc"
    )
    namesakes = [
        Author("Wang", "Jane"),
        Author("Wang", "John", OTHER, ("Example Lab",)),
    ]
    (row,) = matcher.decide([AuthorPaper("pmid:1", "Measurements", "", namesakes)], {})
    assert row["score"] == 0 and row["accepted"] is False
    assert "affiliations" not in row["evidence"]


def test_multisource_preview_and_fetch_with_different_author_metadata(
    tmp_path, requests_mock, no_rate_limit
):
    config = tmp_path / "search.json"
    config.write_text(
        json.dumps(
            {
                "sources": ["pmc", "europepmc"],
                "author": "wang j",
                "orcid": ORCID,
                "author_disambiguation": {"reject": ["pmid:2"]},
                "max_results_per_source": 10,
            }
        )
    )
    corpus = tmp_path / "corpus"
    requests_mock.get(
        NCBIClient.BASE_URL + "/esearch.fcgi",
        json={"esearchresult": {"idlist": ["1", "2"], "count": "2"}},
    )
    records = [epmc_paper(1, "Jane", anchor=True), epmc_paper(2, "Jane", anchor=True)]
    requests_mock.get(
        EuropePMCClient.BASE_URL.rstrip("/") + "/search",
        json={"hitCount": 2, "resultList": {"result": records}},
    )
    downloads = []

    def efetch(request, context):
        if request.qs["db"] == ["pubmed"]:
            # The same publications lack the author identifier in this source.
            return (
                "<PubmedArticleSet>"
                + "".join(
                    f"<PubmedArticle><MedlineCitation><PMID>{n}</PMID><Article><AuthorList><Author><LastName>Wang</LastName><Initials>J</Initials></Author></AuthorList></Article></MedlineCitation></PubmedArticle>"
                    for n in (1, 2)
                )
                + "</PubmedArticleSet>"
            )
        downloads.extend(request.qs["id"])
        return '<article><front><article-meta><article-id pub-id-type="pmc">1</article-id></article-meta></front><body><p>Measurements.</p></body></article>'

    requests_mock.get(NCBIClient.BASE_URL + "/efetch.fcgi", text=efetch)
    args = [
        "fetch",
        "--config-file",
        config,
        "--email",
        "a@example.com",
        "--out",
        tmp_path,
        "--workspace",
        corpus,
    ]
    preview = invoke(*args, "--dry-run")["sources"]
    assert downloads == []
    fetch = invoke(*args)["sources"]
    for source, expected in [("pmc", [False, False]), ("europepmc", [True, False])]:
        assert preview[source]["author_matches"] == fetch[source]["author_matches"]
        assert [r["accepted"] for r in fetch[source]["author_matches"]] == expected
    assert len(downloads) == 1
    replay = invoke(*args, "--update", "--dry-run")["sources"]
    assert replay["pmc"]["author_matches"] == preview["pmc"]["author_matches"]
    assert (
        replay["europepmc"]["author_matches"] == preview["europepmc"]["author_matches"]
    )
