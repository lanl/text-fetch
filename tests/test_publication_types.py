"""Publication-type selection through the search, download and update entry points."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from click.testing import CliRunner

from text_fetch.cli import cli
from text_fetch.europepmc import fetch_europepmc
from text_fetch.ncbi import NCBIClient
from text_fetch.pmc import fetch_pmc
from text_fetch.publication_types import TypeSelection, jats_labels, type_metadata
from text_fetch.query import SearchConfig, SearchConfigError
from text_fetch.workspace import Workspace

JATS = """<article article-type="research-article"><front><article-meta>
<article-categories><subj-group><subject>Perspective</subject><subject>Physics</subject>
</subj-group></article-categories></article-meta></front><body><p>Text</p></body></article>"""
EUROPE = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def test_source_labels_and_retraction_notices():
    metadata = type_metadata(
        {
            "jats": jats_labels(JATS),
            "pmc": ["Retraction of Publication", "Journal Article"],
        }
    )
    assert metadata["publication_types"] == [
        "journal-article",
        "perspective",
        "research-article",
        "retraction",
    ]
    assert not metadata["retracted"]
    assert metadata["source_types"]["jats"] == ["research-article", "Perspective"]


def test_type_config_roundtrip():
    config = SearchConfig.from_dict(
        {
            "keywords": ["optics"],
            "include_types": ["Meta-Analysis"],
            "exclude_types": ["Published Erratum", "correction"],
            "prefer_types": ["case reports"],
        }
    )
    assert SearchConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["exclude_types"] == ["erratum"]
    with pytest.raises(SearchConfigError, match="list"):
        SearchConfig.from_dict({"exclude_types": "review"})


@pytest.mark.parametrize("source", ["pmc", "europepmc"])
def test_cli_preview_counts_full_search_and_flags_retractions(
    source, tmp_path, requests_mock, no_rate_limit
):
    query_key = "term" if source == "pmc" else "query"
    include = (
        '"journal article"[pt]' if source == "pmc" else 'PUB_TYPE:"journal article"'
    )
    exclude = '"review"[pt]' if source == "pmc" else 'PUB_TYPE:"review"'
    original = "optics OR lenses"

    def search(request, context):
        query = parse_qs(urlsplit(request.url).query)[query_key][0]
        assert original in query
        if exclude in query:
            assert include in query and ") NOT (" in query
            count = 5
        elif include in query:
            assert query.startswith("(" + original + ") AND ")
            count = 7
        else:
            count = 11
        if source == "pmc":
            return {"esearchresult": {"idlist": ["1"], "count": str(count)}}
        record = {
            "id": "1",
            "pmid": "1",
            "pmcid": "PMC1",
            "source": "MED",
            "pubTypeList": {"pubType": ["Retracted Publication"]},
        }
        return {"hitCount": count, "resultList": {"result": [record]}}

    requests_mock.get(
        EUROPE if source == "europepmc" else f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json=search,
    )
    if source == "pmc":
        requests_mock.get(
            f"{NCBIClient.BASE_URL}/esummary.fcgi",
            json={"result": {"1": {"pubtype": ["Retracted Publication"]}}},
        )
    result = CliRunner().invoke(
        cli,
        [
            source,
            "fetch",
            "--query",
            original,
            "--include-type",
            "journal article",
            "--exclude-type",
            "review",
            "--email",
            "test@example.org",
            "--max-results",
            "1",
            "--dry-run",
            "--json",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    preview = json.loads(result.stdout)["sources"][source]
    assert (preview["matched"], preview["selected"]) == (5, 1)
    assert preview["type_filters_removed"] == {"include_types": 4, "exclude:review": 2}
    paper = preview["samples"][0]
    assert paper["publication_types"] == ["retracted"]
    assert paper["source_types"][source] == ["Retracted Publication"]
    assert paper["retracted"] is True
    assert not (tmp_path / "out").exists()


def test_fetch_prefers_types_before_cap_and_update_refreshes_excluded_paper(
    tmp_path, requests_mock, no_rate_limit
):
    queries = []
    labels = ["Review"]

    def search(request, context):
        query = parse_qs(urlsplit(request.url).query)["query"][0]
        queries.append(query)
        if "PMCID:" in query:
            hits = [2]
        elif "FT_CDATE:" in query or ' NOT (PUB_TYPE:"Retracted Publication")' in query:
            hits = []
        elif ' AND (PUB_TYPE:"review")' in query:
            hits = [2]
        else:
            hits = [1]
        return {
            "hitCount": len(hits),
            "resultList": {
                "result": [
                    {
                        "id": str(i),
                        "pmcid": f"PMC{i}",
                        "pubTypeList": {"pubType": list(labels)},
                    }
                    for i in hits
                ]
            },
        }

    requests_mock.get(EUROPE, json=search)
    xml = requests_mock.get(f"{NCBIClient.BASE_URL}/efetch.fcgi", text=JATS)
    ws = Workspace.init(tmp_path / "ws")
    fetched = fetch_europepmc(
        query="optics",
        types=TypeSelection(prefer=("review",)),
        max_results=1,
        email="a@b.org",
        workspace=ws,
    )
    assert fetched["fetched"] == 1
    path = "incomplete/PMC2.xml"
    article = Workspace.load(ws.path).manifest.articles[path]
    assert article["publication_types"] == ["perspective", "research-article", "review"]
    assert article["source_types"]["europepmc"] == ["Review"]
    labels.append("Retracted Publication")
    updated = fetch_europepmc(
        query="optics",
        types=TypeSelection(exclude=("retracted",)),
        update=True,
        email="a@b.org",
        workspace=ws,
    )
    assert updated["errors"] == updated["fetched"] == 0
    assert Workspace.load(ws.path).manifest.articles[path]["retracted"]
    assert xml.call_count == 1


def test_pubmed_workspace_metadata_without_doi(tmp_path, requests_mock, no_rate_limit):
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json={"esearchresult": {"idlist": ["7"], "count": "1"}},
    )
    requests_mock.get(
        NCBIClient.ID_CONVERTER_URL, json={"records": [{"pmid": 7, "pmcid": "PMC7"}]}
    )
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esummary.fcgi",
        json={"result": {"7": {"pubtype": ["Retracted Publication"]}}},
    )
    requests_mock.get(f"{NCBIClient.BASE_URL}/efetch.fcgi", text=JATS)
    ws = Workspace.init(tmp_path / "ws")
    result = fetch_pmc(query="optics", email="a@b.org", workspace=ws)
    assert result["fetched"] == 1
    paper = json.loads((ws.meta_dir / "workspace.json").read_text())["articles"][
        "incomplete/PMC7.xml"
    ]
    assert paper == type_metadata(
        {"jats": ["research-article", "Perspective"], "pmc": ["Retracted Publication"]}
    )


def test_refresh_does_not_resurrect_metadata_after_clear(tmp_path):
    ws = Workspace.init(tmp_path / "ws")
    ws.add_file(JATS, None, "pmc", "s", False, "PMC1.xml")
    ws.clear()
    ws.refresh_types("incomplete/PMC1.xml", "pmc", ["Retracted Publication"])
    assert Workspace.load(ws.path).manifest.articles == {}


def test_update_rechecks_a_legacy_pmc_paper_outside_search(
    tmp_path, requests_mock, no_rate_limit
):
    ws = Workspace.init(tmp_path / "ws")
    (ws.valid_dir / "PMC8.xml").write_text(JATS)
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json={"esearchresult": {"count": "0", "idlist": []}},
    )
    requests_mock.get(
        NCBIClient.ID_CONVERTER_URL, json={"records": [{"pmcid": "PMC8", "pmid": 8}]}
    )
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esummary.fcgi",
        json={"result": {"8": {"pubtype": ["Retracted Publication"]}}},
    )
    result = fetch_pmc(query="optics", email="a@b.org", workspace=ws, update=True)
    assert result["fetched"] == result["errors"] == 0
    metadata = Workspace.load(ws.path).manifest.articles["valid/PMC8.xml"]
    assert metadata["retracted"]
    assert metadata["source_types"]["jats"] == ["research-article", "Perspective"]


def test_converted_osti_report_keeps_source_type_without_inferred_research(tmp_path):
    ws = Workspace.init(tmp_path / "ws")
    ws.add_file(
        '<article article-type="research-article"/>',
        None,
        "osti",
        "s",
        False,
        "report.xml",
        publication_types=["Technical Report"],
    )
    metadata = Workspace.load(ws.path).manifest.articles["incomplete/report.xml"]
    assert metadata["publication_types"] == ["technical-report"]


def test_workspace_update_replays_direct_type_filters(
    tmp_path, requests_mock, no_rate_limit
):
    calls = []

    def search(request, _):
        calls.append(parse_qs(urlsplit(request.url).query)["query"][0])
        return {"hitCount": 0, "resultList": {"result": []}}

    requests_mock.get(EUROPE, json=search)
    ws = tmp_path / "workspace"
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "europepmc",
            "fetch",
            "--query",
            "optics",
            "--exclude-type",
            "review",
            "--prefer-type",
            "meta-analysis",
            "--workspace",
            str(ws),
            "--out",
            str(ws),
            "--email",
            "a@b.org",
        ],
    )
    assert result.exit_code == 0, result.output
    assert Workspace.load(ws).get_searches()[0].config["prefer_types"] == [
        "meta-analysis"
    ]
    calls.clear()
    replay = runner.invoke(cli, ["workspace", "update", str(ws), "--email", "a@b.org"])
    assert replay.exit_code == 0, replay.output
    assert len(calls) == 2
    assert all('NOT (PUB_TYPE:"review")' in query for query in calls)
    assert 'AND (PUB_TYPE:"meta-analysis")' in calls[0]
    assert 'NOT (PUB_TYPE:"meta-analysis")' in calls[1]


@pytest.mark.parametrize(
    "policy,expected",
    [
        (TypeSelection(exclude=("review",)), "2"),
        (TypeSelection(prefer=("editorial",)), "3"),
    ],
)
def test_linked_papers_get_type_selection_before_expansion_limit(
    policy, expected, requests_mock, no_rate_limit
):
    from text_fetch.europepmc import EuropePMCClient, expand_papers

    client = EuropePMCClient()
    seed = client._parse_article({"id": "9", "source": "MED", "pmcid": "PMC9"})
    base = EUROPE.removesuffix("/search")
    requests_mock.get(
        base + "/MED/9/references",
        json={
            "hitCount": 3,
            "referenceList": {
                "reference": [{"id": k, "source": "MED"} for k in ["1", "2", "3"]]
            },
        },
    )
    requests_mock.get(
        EUROPE,
        json={
            "hitCount": 3,
            "resultList": {
                "result": [
                    {
                        "id": k,
                        "source": "MED",
                        "pmid": k,
                        "pmcid": f"PMC{k}",
                        "pubTypeList": {"pubType": [v]},
                    }
                    for k, v in [
                        ("1", "Review"),
                        ("2", "Journal Article"),
                        ("3", "Editorial"),
                    ]
                ]
            },
        },
    )
    result = expand_papers(
        client, [seed], expand_references=True, max_expansion=1, types=policy
    )
    assert [paper["id"] for paper in result.all_papers] == [expected]
    assert result.expansion_stats["total_unique"] == 1
    assert result.expansion_stats["truncated_by_max"] == (1 if policy.exclude else 2)


@pytest.mark.parametrize(
    "summary",
    [
        {},
        {"8": {"error": "record unavailable"}},
        {"8": {"title": "Returned without type metadata"}},
    ],
)
def test_incomplete_summary_preserves_warning_and_update_date(
    tmp_path, requests_mock, no_rate_limit, summary
):
    ws = Workspace.init(tmp_path / "ws")
    ws.add_file(
        JATS,
        None,
        "pmc",
        "s",
        False,
        "PMC8.xml",
        publication_types=["Retracted Publication"],
    )
    original = ws.manifest.articles["incomplete/PMC8.xml"]
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json={"esearchresult": {"idlist": [], "count": "0"}},
    )
    requests_mock.get(
        NCBIClient.ID_CONVERTER_URL, json={"records": [{"pmid": 8, "pmcid": "PMC8"}]}
    )
    requests_mock.get(f"{NCBIClient.BASE_URL}/esummary.fcgi", json={"result": summary})
    result = fetch_pmc(query="optics", email="a@b.org", workspace=ws, update=True)
    assert result["errors"] == 1 and "ESummary" in result["search_error"]
    restored = Workspace.load(ws.path)
    assert restored.manifest.articles["incomplete/PMC8.xml"] == original
    assert restored.get_last_fetch_date("pmc") is None


def test_candidate_and_author_previews_keep_type_preference_before_budgets(
    tmp_path, requests_mock, no_rate_limit, monkeypatch
):
    """The source filter, semantic ordering and author decision compose on the CLI."""
    records = {
        1: ["Review"],
        2: ["Editorial"],
        3: ["Journal Article"],
        4: ["Editorial", "Retracted Publication"],
    }

    def search(request, context):
        params = parse_qs(urlsplit(request.url).query)
        query = params["query"][0]
        if "PMCID:" in query:
            assert "PMC4" in query
            ids = [4]
        else:
            assert 'AUTH:"Wang J"' in query and "HAS_FT:Y" in query
            ids = list(records)
            if ' NOT (PUB_TYPE:"review")' in query:
                ids.remove(1)
            if ' AND (PUB_TYPE:"editorial")' in query:
                ids = [n for n in ids if "Editorial" in records[n]]
            elif ' NOT (PUB_TYPE:"editorial")' in query:
                ids = [n for n in ids if "Editorial" not in records[n]]
        return {
            "hitCount": len(ids),
            "resultList": {
                "result": [
                    {
                        "id": str(n),
                        "pmid": str(n),
                        "pmcid": f"PMC{n}",
                        "source": "MED",
                        "title": str(n),
                        "pubTypeList": {"pubType": records[n]},
                    }
                    for n in ids[: int(params["pageSize"][0])]
                ]
            },
        }

    requests_mock.get(EUROPE, json=search)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "sources": ["europepmc"],
                "author": "Wang J",
                "author_disambiguation": {
                    "accept": ["pmid:3", "pmid:4"],
                    "reject": ["pmid:2"],
                },
                "exclude_types": ["review"],
                "prefer_types": ["editorial"],
            }
        )
    )
    ws = tmp_path / "workspace"

    def run(*args):
        output = CliRunner().invoke(
            cli,
            [
                "fetch",
                "--out",
                str(tmp_path / "out"),
                "--workspace",
                str(ws),
                "--email",
                "a@example.org",
                "--json",
                *args,
            ],
        )
        assert output.exit_code == 0, output.output
        return json.loads(output.stdout)

    search_args = ["--config-file", str(config), "--dry-run"]
    preview = run(*search_args, "--max-papers", "2")["sources"]["europepmc"]
    assert (preview["matched"], preview["selected"]) == (3, 1)
    assert preview["type_filters_removed"] == {"exclude:review": 1}
    assert [row["id"] for row in preview["author_matches"]] == ["pmid:2", "pmid:4"]
    assert preview["samples"][0]["retracted"]
    assert preview["samples"][0]["publication_types"] == ["editorial", "retracted"]
    path = tmp_path / "candidates.jsonl"
    monkeypatch.setattr(
        "text_fetch.candidates._specter_scores",
        lambda rows, topic: [(float(r.id == "PMC3"), "test") for r in rows],
    )
    result = run(
        *search_args,
        "--max-papers",
        "1",
        "--candidate-limit",
        "3",
        "--candidates",
        str(path),
        "--rank-by",
        "optics",
    )
    assert result["type_filters_removed"] == {"europepmc": {"exclude:review": 1}}
    assert (result["count"], result["selected"]) == (3, 1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["id"], r["selected"]) for r in rows] == [
        ("PMC2", False),
        ("PMC4", True),
        ("PMC3", False),
    ]
    assert rows[0]["author_match"]["evidence"]["override"] == "reject"
    assert rows[1]["publication_types"] == ["Editorial", "Retracted Publication"]
    assert rows[1]["normalized_types"] == ["editorial", "retracted"]
    assert rows[1]["retracted"] is True
    assert rows[2]["score"] > rows[1]["score"]
    selected = tmp_path / "chosen.jsonl"
    selected.write_text(json.dumps(rows[1]) + "\n")
    download = requests_mock.get(f"{NCBIClient.BASE_URL}/efetch.fcgi", text=JATS)
    replay = run("--from-candidates", str(selected))
    assert replay["totals"]["fetched"] == download.call_count == 1
    metadata = Workspace.load(ws).manifest.articles["incomplete/PMC4.xml"]
    assert metadata["source_types"]["europepmc"] == records[4]
    assert metadata["retracted"] is True


def test_explicit_pubmed_type_selection_precedes_paper_cap(
    tmp_path, requests_mock, no_rate_limit
):
    summary = requests_mock.get(
        f"{NCBIClient.BASE_URL}/esummary.fcgi",
        json={
            "result": {
                "1": {"pubtype": ["Review"]},
                "2": {"pubtype": ["Journal Article"]},
                "3": {"pubtype": ["Editorial"]},
            }
        },
    )
    mapping = requests_mock.get(
        NCBIClient.ID_CONVERTER_URL, json={"records": [{"pmid": 3, "pmcid": "PMC3"}]}
    )
    requests_mock.get(f"{NCBIClient.BASE_URL}/efetch.fcgi", text=JATS)
    ws = Workspace.init(tmp_path / "ws")
    fetched = fetch_pmc(
        pmids=["1", "2", "3"],
        email="a@b.org",
        workspace=ws,
        types=TypeSelection(exclude=("review",), prefer=("editorial",)),
        max_results=1,
    )
    assert fetched["type_filters_removed"] == {"exclude:review": 1}
    assert fetched["fetched"] == summary.call_count == 1
    assert mapping.last_request.qs["ids"] == ["3"]
    assert ws.manifest.articles["incomplete/PMC3.xml"]["source_types"]["pmc"] == [
        "Editorial"
    ]


@pytest.mark.parametrize("invalid", [None, "Review", [123]])
def test_invalid_candidate_labels_report_input_line(tmp_path, invalid):
    from text_fetch.candidates import read_candidates

    file = tmp_path / "candidates"
    file.write_text(
        json.dumps({"id": "PMC1", "source": "europepmc", "publication_types": invalid})
    )
    with pytest.raises(
        ValueError, match="line 1: expected a list of publication type names"
    ):
        read_candidates(file)


def test_type_and_date_filters_preserve_distinct_seed_links(
    requests_mock, no_rate_limit
):
    from text_fetch.europepmc import EuropePMCClient, expand_papers
    from text_fetch.query import DateRange

    client = EuropePMCClient()
    seeds = [
        client._parse_article({"id": n, "source": "MED", "pmcid": "PMC" + n})
        for n in ["91", "92"]
    ]
    refs = [
        [
            {"id": "1", "source": "MED", "year": "2015"},
            {"id": "2", "source": "MED", "year": "2020"},
            {"id": "3", "source": "MED", "year": "2020"},
        ],
        [{"id": "PMC3", "source": "PMC", "year": "2020"}],
    ]
    for seed, links in zip(seeds, refs, strict=True):
        requests_mock.get(
            EUROPE.removesuffix("/search") + f"/MED/{seed.id}/references",
            json={"hitCount": len(links), "referenceList": {"reference": links}},
        )
    payload = [
        {
            "id": n,
            "pmid": n,
            "pmcid": "PMC" + n,
            "source": "MED",
            "pubTypeList": {"pubType": [label]},
        }
        for n, label in [("2", "Review"), ("3", "Editorial")]
    ]
    requests_mock.get(EUROPE, json={"hitCount": 2, "resultList": {"result": payload}})
    result = expand_papers(
        client,
        seeds,
        expand_references=True,
        max_expansion=1,
        collect_seed_links=True,
        types=TypeSelection(exclude=("review",)),
        expansion_date_range=DateRange(start="2020/01/01", end="2020/12/31"),
    )
    assert [(r["pmcid"], r["seed_links"]) for r in result.all_papers] == [("PMC3", 2)]
    assert result.expansion_stats["type_filters_removed"] == {"exclude:review": 1}
    assert result.expansion_stats["excluded_by_date"] == 1


@pytest.mark.parametrize(
    "partial",
    [{}, {"pubTypeList": {"pubType": []}}, {"pubTypeList": {"pubType": [123]}}],
)
def test_epmc_update_retains_previous_labels_until_metadata_is_available(
    tmp_path, requests_mock, no_rate_limit, partial
):
    ws = Workspace.init(tmp_path / "ws")
    ws.add_file(
        JATS,
        None,
        "europepmc",
        "s",
        False,
        "PMC8.xml",
        publication_types=["Retracted Publication"],
    )
    fields = dict(partial)

    def search(request, context):
        query = parse_qs(urlsplit(request.url).query)["query"][0]
        records = [{"id": "8", "pmcid": "PMC8", **fields}] if "PMCID:" in query else []
        return {"hitCount": len(records), "resultList": {"result": records}}

    requests_mock.get(EUROPE, json=search)
    params = dict(query="optics", email="a@b.org", workspace=ws, update=True)
    result = fetch_europepmc(**params)
    assert result["errors"] == 1 and "incomplete" in result["search_error"]
    saved = Workspace.load(ws.path)
    assert saved.get_last_fetch_date("europepmc") is None
    metadata = saved.manifest.articles["incomplete/PMC8.xml"]
    assert metadata["retracted"] and metadata["source_types"]["europepmc"] == [
        "Retracted Publication"
    ]
    fields.update(pubType="Journal Article; Editorial")
    finished = fetch_europepmc(**params)
    assert finished["errors"] == 0
    saved = Workspace.load(ws.path)
    assert saved.get_last_fetch_date("europepmc")
    metadata = saved.manifest.articles["incomplete/PMC8.xml"]
    assert metadata["source_types"]["europepmc"] == ["Journal Article", "Editorial"]
    assert not metadata["retracted"]


def test_retried_expansion_seed_uses_current_publication_type(
    requests_mock, no_rate_limit
):
    from text_fetch.fetch import _build_expansion_plan

    config = SearchConfig.from_dict(
        {"keywords": ["optics"], "exclude_types": ["retracted"]}
    )

    def search(request, context):
        query = parse_qs(urlsplit(request.url).query)["query"][0]
        records = []
        if "PMCID:" in query:
            for n, label in [("8", "Retracted Publication"), ("9", "Editorial")]:
                records.append(
                    {
                        "id": n,
                        "source": "MED",
                        "pmid": n,
                        "pmcid": "PMC" + n,
                        "pubTypeList": {"pubType": [label]},
                    }
                )
        return {"hitCount": len(records), "resultList": {"result": records}}

    requests_mock.get(EUROPE, json=search)
    links = requests_mock.get(
        EUROPE.removesuffix("/search") + "/MED/9/references",
        json={"hitCount": 0, "referenceList": {"reference": []}},
    )
    plan = _build_expansion_plan(
        config,
        "optics",
        dict(
            max_results=1,
            depth=1,
            expand_references=True,
            expand_citations=False,
            max_expansion=1,
        ),
        False,
        None,
        retry_pmcids=["PMC8", "PMC9"],
    )
    assert plan.seed_pmcids == ["PMC9"] and links.call_count == 1
    assert plan.stats["retry_seeds"] == [] and plan.stats["retried_seeds"] == [
        "PMC8",
        "PMC9",
    ]
