"""Fetch preprints into plain directories and persistent workspaces."""

import os
import tarfile
from pathlib import Path

import pytest
from requests_mock import Mocker

from text_fetch.arxiv import ArxivClient, fetch_arxiv
from text_fetch.biorxiv import BiorxivClient, fetch_biorxiv, fetch_medrxiv
from text_fetch.chemrxiv import ChemrxivClient, fetch_chemrxiv
from text_fetch.common import RateLimiter
from text_fetch.grobid import GROBIDClient
from text_fetch.pmc import JATSValidator, ValidationStatus, save_preprint_article
from text_fetch.workspace import Workspace

JATS = (
    "<article><front><article-meta><title-group><article-title>Example preprint</article-title>"
    "</title-group></article-meta></front><body><p>Short passage.</p></body></article>"
)


@pytest.fixture(params=["plain", "workspace"])
def workspace(
    request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Workspace | None:
    monkeypatch.setattr(RateLimiter, "wait", lambda self: None)
    return Workspace.init(tmp_path) if request.param == "workspace" else None


@pytest.fixture
def grobid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GROBIDClient, "is_available", lambda self: True)
    monkeypatch.setattr(GROBIDClient, "pdf_to_jats", lambda self, pdf, xslt: JATS)


def test_duplicate_preprint_still_returns_validation(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file(JATS, "10.1234/manual", "pmc", "search_001", True)
    result = save_preprint_article(
        JATS,
        source="arxiv",
        identifier="2201.00001",
        doi="10.1234/manual",
        output_dir=ws.path,
        validator=JATSValidator(),
        workspace=ws,
        search_id="search_002",
    )
    assert result.status == ValidationStatus.VALID
    assert result.duplicate_skipped
    assert len(list(ws.valid_dir.glob("*.xml"))) == 1


def test_arxiv_fetch_saves_versioned_archive_id(
    workspace, grobid, tmp_path: Path, requests_mock: Mocker
) -> None:
    requests_mock.get(
        ArxivClient.BASE_URL,
        text='<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        "<id>http://arxiv.org/abs/solv-int/9901001v2</id></entry></feed>",
    )
    requests_mock.get("https://arxiv.org/pdf/solv-int/9901001v2.pdf", content=b"PDF")
    stats = fetch_arxiv(
        query="id:solv-int/9901001", output_dir=tmp_path, workspace=workspace
    )

    assert stats["errors"] == 0
    assert (tmp_path / "valid/arxiv_solv-int_9901001v2.xml").read_text() == JATS


def test_chemrxiv_fetch_saves_item_id(
    workspace, grobid, tmp_path: Path, requests_mock: Mocker
) -> None:
    item_id = "item_2024-abc123"
    pdf = "https://example.org/preprint.pdf"
    requests_mock.get(
        f"{ChemrxivClient.BASE_URL}/works/10.26434/chemrxiv-2024-abc123",
        json={
            "message": {
                "DOI": "10.26434/chemrxiv-2024-abc123",
                "posted": {"date-parts": [[2024, 1, 1]]},
                "link": [{"content-type": "application/pdf", "URL": pdf}],
            }
        },
    )
    requests_mock.get(pdf, content=b"%PDF-1.4\n")
    stats = fetch_chemrxiv(item_ids=[item_id], output_dir=tmp_path, workspace=workspace)

    assert stats["errors"] == 0
    assert (tmp_path / "valid/chemrxiv_2024-abc123.xml").read_text() == JATS


@pytest.mark.parametrize(
    ("server", "fetch"), [("biorxiv", fetch_biorxiv), ("medrxiv", fetch_medrxiv)]
)
def test_doi_prefixes_produce_flat_indexed_files(
    server, fetch, workspace, tmp_path: Path, requests_mock: Mocker
) -> None:
    papers = {
        "10.1101/2024.01.15.123456": "2024.01.15.123456",
        "10.64898/2026.08.28.747819": "2026.08.28.747819",
        "10.12345/series/supp:1": "series_supp_1",
    }
    for doi in papers:
        jats_url = f"https://example.org/{doi}.xml"
        requests_mock.get(
            f"{BiorxivClient.BASE_URL}/details/{server}/{doi}/na",
            json={"collection": [{"doi": doi, "jatsxml": jats_url}]},
        )
        requests_mock.get(jats_url, text=JATS.replace("Example preprint", doi))

    stats = fetch(dois=list(papers), output_dir=tmp_path, workspace=workspace)
    assert stats["errors"] == 0
    assert stats["valid"] == len(papers)
    for doi, short_id in papers.items():
        relative = Path("valid", f"{server}_{short_id}.xml")
        assert (tmp_path / relative).read_text() == JATS.replace(
            "Example preprint", doi
        )
        if workspace:
            entry = Workspace.load(tmp_path).doi_index.get(doi)
            assert entry and Path(entry["file"]) == relative

    if workspace:
        archive = tmp_path / "papers.tar.gz"
        workspace.build_tarball(archive)
        with tarfile.open(archive) as tar:
            assert set(tar.getnames()) == {
                f"valid/{server}_{short_id}.xml" for short_id in papers.values()
            }


@pytest.mark.parametrize("include_incomplete", [False, True])
def test_build_includes_legacy_doi_paths_in_place(
    tmp_path: Path, include_incomplete: bool
) -> None:
    ws = Workspace.init(tmp_path)
    paths = {
        "10.64898/2026.08.28.747819": Path(
            "valid/biorxiv_10.64898/2026.08.28.747819.xml"
        ),
        "10.1101/series/supp-1": Path("valid/biorxiv_series/supp-1.xml"),
        "10.64898/2026.08.29.747820": Path(
            "incomplete/medrxiv_10.64898/2026.08.29.747820.xml"
        ),
    }
    for doi, path in paths.items():
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_text(JATS.replace("Example preprint", doi))
        ws.doi_index.add(doi, str(path), path.parts[1].split("_")[0], "search_001")
    # User-created subdirectories aren't part of the old preprint layout.
    for name in ("scratch", "biorxiv_notes"):
        (ws.valid_dir / name).mkdir()
        (ws.valid_dir / name / "draft.xml").write_text("<draft/>")

    ws = Workspace.load(tmp_path)
    stats = ws.get_statistics()
    assert (stats["total_valid"], stats["total_incomplete"]) == (2, 1)
    archive = tmp_path / "papers.tar.gz"
    ws.build_tarball(archive, include_incomplete=include_incomplete)
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {
            path.as_posix()
            for path in paths.values()
            if include_incomplete or path.parts[0] == "valid"
        }
        for doi, path in paths.items():
            assert (tmp_path / path).read_text() == JATS.replace(
                "Example preprint", doi
            )
            if path.as_posix() in tar.getnames():
                member = tar.extractfile(path.as_posix())
                assert member and member.read().decode() == JATS.replace(
                    "Example preprint", doi
                )


@pytest.mark.parametrize(
    "dois",
    [
        ("10.1101/2026.08.28.747819", "10.64898/2026.08.28.747819"),
        ("10.64898/series/supp:1", "10.64898/series_supp_1"),
    ],
    ids=["different-registrants", "flattened-punctuation"],
)
def test_conflicting_dois_keep_both_papers_across_fetches(
    dois, workspace, tmp_path: Path, requests_mock: Mocker
) -> None:
    for number, doi in enumerate(dois):
        url = f"https://example.org/paper{number}.xml"
        requests_mock.get(
            f"{BiorxivClient.BASE_URL}/details/biorxiv/{doi}/na",
            json={"collection": [{"doi": doi, "jatsxml": url}]},
        )
        requests_mock.get(url, text=JATS.replace("Example preprint", f"Paper {number}"))

    for doi in [*dois, *reversed(dois)]:
        ws = Workspace.load(tmp_path) if workspace else None
        stats = fetch_biorxiv(dois=[doi], output_dir=tmp_path, workspace=ws)
        assert stats["errors"] == 0
    files = list((tmp_path / "valid").glob("*.xml"))
    assert len(files) == 2
    assert {p.read_text() for p in files} == {
        JATS.replace("Example preprint", f"Paper {i}") for i in range(2)
    }
    if workspace:
        index = Workspace.load(tmp_path).doi_index
        for number, doi in enumerate(dois):
            entry = index.get(doi)
            assert entry and (tmp_path / entry["file"]).read_text() == JATS.replace(
                "Example preprint", f"Paper {number}"
            )


@pytest.mark.skipif(
    os.name == "nt", reason="Old filenames containing a colon were POSIX-only"
)
def test_refetch_reuses_existing_plain_filename(
    tmp_path: Path, requests_mock: Mocker, monkeypatch
) -> None:
    monkeypatch.setattr(RateLimiter, "wait", lambda self: None)
    doi = "10.1101/2024.01.15.123456"
    url = "https://example.org/preprint.xml"
    requests_mock.get(
        f"{BiorxivClient.BASE_URL}/details/biorxiv/{doi}/na",
        json={"collection": [{"doi": doi, "jatsxml": url}]},
    )
    requests_mock.get(url, text=JATS)
    path = tmp_path / "valid" / "PMCbiorxiv:2024.01.15.123456.xml"
    path.parent.mkdir()
    path.write_text("<article><article-title>Earlier version</article-title></article>")
    stats = fetch_biorxiv(dois=[doi], output_dir=tmp_path)
    assert stats["errors"] == 0
    assert list(path.parent.glob("*.xml")) == [path]
    assert path.read_text() == JATS


@pytest.mark.parametrize("source", ["arxiv", "chemrxiv", "biorxiv", "medrxiv"])
def test_failed_preprint_is_retried_on_resume(
    source, workspace, grobid, tmp_path: Path, requests_mock: Mocker
) -> None:
    """One of two downloads fails; --resume downloads only that one (#19).

    The first run keeps its checkpoint because a paper failed. The resumed
    run finishes the fetch and removes it.
    """
    if source == "arxiv":
        requests_mock.get(
            ArxivClient.BASE_URL,
            text='<feed xmlns="http://www.w3.org/2005/Atom">'
            "<entry><id>http://arxiv.org/abs/2401.00001v1</id></entry>"
            "<entry><id>http://arxiv.org/abs/2401.00002v1</id></entry></feed>",
        )
        good = requests_mock.get("https://arxiv.org/pdf/2401.00001v1.pdf", content=b"P")
        bad = "https://arxiv.org/pdf/2401.00002v1.pdf"
        requests_mock.get(bad, status_code=404)

        def run(resume: bool) -> dict:
            return fetch_arxiv(
                query="cat:q-bio.MN",
                output_dir=tmp_path,
                workspace=workspace,
                resume=resume,
            )

        def fix() -> None:
            requests_mock.get(bad, content=b"P")

    elif source == "chemrxiv":
        dois = ["10.26434/chemrxiv-2024-a", "10.26434/chemrxiv-2024-b"]
        for doi in dois:
            pdf = f"https://example.org/{doi}.pdf"
            requests_mock.get(
                f"{ChemrxivClient.BASE_URL}/works/{doi}",
                json={
                    "message": {
                        "DOI": doi,
                        "posted": {"date-parts": [[2024, 1, 1]]},
                        "link": [{"URL": pdf, "content-type": "application/pdf"}],
                    }
                },
            )
        good = requests_mock.get(
            f"https://example.org/{dois[0]}.pdf", content=b"%PDF-1.4"
        )
        bad = f"https://example.org/{dois[1]}.pdf"
        requests_mock.get(bad, status_code=404)
        requests_mock.get(
            f"https://api.openalex.org/works/https://doi.org/{dois[1]}", status_code=404
        )

        def run(resume: bool) -> dict:
            return fetch_chemrxiv(
                item_ids=dois,
                output_dir=tmp_path,
                workspace=workspace,
                resume=resume,
            )

        def fix() -> None:
            requests_mock.get(bad, content=b"%PDF-1.4")

    else:
        dois = ["10.1101/2024.01.15.000001", "10.1101/2024.01.15.000002"]
        for doi in dois:
            requests_mock.get(
                f"{BiorxivClient.BASE_URL}/details/{source}/{doi}/na",
                json={
                    "collection": [
                        {
                            "doi": doi,
                            "version": "1",
                            "jatsxml": f"https://example.org/{doi}.xml",
                        }
                    ]
                },
            )
        good = requests_mock.get(f"https://example.org/{dois[0]}.xml", text=JATS)
        bad = f"https://example.org/{dois[1]}.xml"
        requests_mock.get(bad, status_code=404)
        requests_mock.get(
            f"https://www.{source}.org/content/{dois[1]}v1.full.pdf", status_code=404
        )
        fetch = fetch_biorxiv if source == "biorxiv" else fetch_medrxiv

        def run(resume: bool) -> dict:
            return fetch(
                dois=dois, output_dir=tmp_path, workspace=workspace, resume=resume
            )

        def fix() -> None:
            requests_mock.get(bad, text=JATS)

    first = run(resume=False)
    checkpoints = list(tmp_path.glob(".text-fetch/checkpoint*.json"))
    fix()
    second = run(resume=True)

    assert first["errors"] == 1
    assert len(checkpoints) == 1
    assert second["errors"] == 0
    assert second["resumed_from"] == 1
    assert good.call_count == 1
    assert sum(r.url == bad for r in requests_mock.request_history) == 2
    assert not list(tmp_path.glob(".text-fetch/checkpoint*.json"))
