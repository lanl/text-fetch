"""Regression tests for interrupted workspace saves and recovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from threading import Barrier

import pytest
from click.testing import CliRunner
from text_fetch.cli import cli
from text_fetch.common import RateLimiter
from text_fetch.ncbi import NCBIClient
from text_fetch.pmc import fetch_pmc
from text_fetch.workspace import DOIIndex, Workspace, WorkspaceError


def _run_interrupted_writer(script: str, workspace: Path, *args: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", script, str(workspace), *args],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 73, result.stderr


@pytest.mark.parametrize(
    "contents",
    [b'{"10.1234/old":', b'{"doi":"\xff"}', b"[]", b'{"10.1234/old": null}'],
    ids=["truncated", "invalid-utf8", "not-a-mapping", "invalid-record"],
)
def test_damaged_index_refuses_to_load(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "doi_index.json"
    path.write_bytes(contents)

    with pytest.raises(WorkspaceError) as error:
        DOIIndex(path)

    assert str(path) in str(error.value)
    assert "backup" in str(error.value)
    assert path.read_bytes() == contents


def test_unreadable_index_refuses_to_load(tmp_path: Path) -> None:
    path = tmp_path / "doi_index.json"
    path.mkdir()  # Opening a directory as a file fails on every platform.
    with pytest.raises(WorkspaceError) as error:
        DOIIndex(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("operation", ["add", "remove", "clear"])
def test_failed_replace_preserves_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    path = tmp_path / "doi_index.json"
    index = DOIIndex(path)
    index.add("10.1234/old", "valid/old.xml", "pmc", "search_001")
    old_bytes = path.read_bytes()
    old_entry = index.get("10.1234/old")

    def fail_replace(src, dst):
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="replacement failed"):
            if operation == "add":
                index.add("10.1234/new", "valid/new.xml", "pmc", "search_002")
            elif operation == "remove":
                index.remove("10.1234/old")
            else:
                index.clear()

    assert list(index) == ["10.1234/old"]
    assert index.get("10.1234/old") == old_entry
    assert path.read_bytes() == old_bytes
    assert list(tmp_path.iterdir()) == [path]
    index.add("10.1234/new", "valid/new.xml", "pmc", "search_002")
    assert set(DOIIndex(path)) == {"10.1234/new", "10.1234/old"}


@pytest.mark.parametrize("filename", ["doi_index.json", "workspace.json"])
def test_process_exit_during_json_write(tmp_path: Path, filename: str) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file("<article/>", "10.1234/old", "pmc", "search_001", True)
    original = (ws.meta_dir / filename).read_bytes()
    # Exit after bytes reach the OS, without running Python cleanup handlers.
    writer = dedent("""
        import json
        import os
        import sys
        from text_fetch.workspace import Workspace

        def interrupted_dump(data, stream, **kwargs):
            stream.write('{"partial"')
            stream.flush()
            os._exit(73)

        ws = Workspace.load(sys.argv[1])
        json.dump = interrupted_dump
        if sys.argv[2] == "doi_index.json":
            ws.doi_index.remove("10.1234/old")
        else:
            ws.record_duplicate_skip("10.1234/old")
    """)
    _run_interrupted_writer(writer, tmp_path, filename)
    assert (ws.meta_dir / filename).read_bytes() == original

    reopened = Workspace.load(tmp_path)
    assert reopened.has_doi("10.1234/old")
    assert reopened.manifest.statistics["duplicates_skipped"] == 0
    reopened.add_file("<article/>", "10.1234/new", "pmc", "search_002", True)
    assert set(Workspace.load(tmp_path).doi_index) == {"10.1234/old", "10.1234/new"}


def test_failed_manifest_save_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = Workspace.init(tmp_path)
    ws.update_source_record("pmc", 2)
    original = ws.manifest.to_dict()

    def fail_replace(src, dst):
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="replacement failed"):
            ws.update_source_record("pmc", 1)

    assert ws.manifest.to_dict() == original
    ws.update_source_record("pmc", 1)
    assert Workspace.load(tmp_path).manifest.source_records["pmc"].papers_fetched == 3


def test_first_lookup_sees_additions_since_workspace_opened(tmp_path: Path) -> None:
    first = Workspace.init(tmp_path)
    first.add_file("<article/>", "10.1234/seed", "pmc", "search_001", True)
    second = Workspace.load(tmp_path)

    first.add_file("<article/>", "10.1234/first", "pmc", "search_001", True)
    second.add_file("<article/>", "10.1234/second", "pmc", "search_002", True)

    assert set(Workspace.load(tmp_path).doi_index) == {
        "10.1234/seed",
        "10.1234/first",
        "10.1234/second",
    }


@pytest.mark.parametrize(
    "halt", ["during-batch", "during-flush", "after-manifest", "during-direct-add"]
)
def test_interrupted_article_writes_can_resume(tmp_path: Path, halt: str) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file("<article/>", "10.1234/seed", "pmc", "search_001", True, "seed.xml")
    writer = dedent("""
        import os
        import sys
        from contextlib import nullcontext
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        halt = sys.argv[2]
        real_replace = os.replace

        def stop_at_manifest(src, dst):
            if Path(dst) == ws.meta_dir / ws.MANIFEST_FILE:
                if halt == "after-manifest":
                    real_replace(src, dst)
                os._exit(73)
            return real_replace(src, dst)

        if halt != "during-batch":
            os.replace = stop_at_manifest
        with ws.batch_articles() if halt != "during-direct-add" else nullcontext():
            ws.add_file("<article/>", "10.1234/new", "pmc", "search_001", True, "new.xml")
            if halt == "during-batch":
                ws.add_file("<article/>", None, "pmc", "search_001", False, "empty.xml")
                ws.record_duplicate_skip("10.1234/seed")
                os._exit(73)
    """)
    _run_interrupted_writer(writer, ws.path, halt)

    reopened = Workspace.load(tmp_path)
    if halt == "during-batch":
        # These calls returned successfully before the process exited.
        assert reopened.has_doi("10.1234/new")
        assert reopened.manifest.statistics["total_incomplete"] == 1
        assert reopened.manifest.statistics["duplicates_skipped"] == 1
        assert (reopened.incomplete_dir / "empty.xml").read_text() == "<article/>"
    reopened.add_file("<article/>", "10.1234/new", "pmc", "search_001", True, "new.xml")
    restart = Workspace.load(tmp_path)
    assert set(restart.doi_index) == {"10.1234/seed", "10.1234/new"}
    assert restart.manifest.statistics["unique_dois"] == 2
    assert restart.manifest.statistics["total_valid"] == 2
    assert {p.name for p in restart.valid_dir.iterdir()} == {"seed.xml", "new.xml"}


@pytest.mark.parametrize("by_path", [False, True], ids=["workspace", "index-path"])
def test_direct_index_removal_survives_interrupted_batch(
    tmp_path: Path, by_path: bool
) -> None:
    ws = Workspace.init(tmp_path)
    writer = dedent("""
        import os
        import sys
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        with ws.batch_articles():
            for name in ("keep", "remove"):
                ws.add_file("<article/>", f"10.1234/{name}", "pmc", "search_001", True)
            os._exit(73)
    """)
    _run_interrupted_writer(writer, ws.path)
    reopened = Workspace.load(tmp_path)
    index = (
        DOIIndex(reopened.meta_dir / reopened.DOI_INDEX_FILE)
        if by_path
        else reopened.doi_index
    )
    assert index.contains("10.1234/remove")
    assert index.remove("10.1234/remove")
    assert set(Workspace.load(tmp_path).doi_index) == {"10.1234/keep"}


def test_corrupt_pending_metadata_stops_workspace_writes(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path)
    journal = ws.meta_dir / "pending-articles.json"
    journal.write_bytes(b"{}")
    with pytest.raises(WorkspaceError, match="pending article changes"):
        ws.add_file("<article/>", "10.1234/new", "pmc", "search_001", True)
    assert journal.read_bytes() == b"{}"
    assert not list(ws.valid_dir.iterdir())


def test_held_index_sees_its_mutations_after_a_competing_save(tmp_path: Path) -> None:
    first = Workspace.init(tmp_path)
    first.add_file("<article/>", "10.1234/seed", "pmc", "search_001", True)
    index = first.doi_index
    second = Workspace.load(tmp_path)
    second.add_file("<article/>", "10.1234/rival", "pmc", "search_002", True)

    index.add("10.1234/mine", "valid/mine.xml", "pmc", "search_001")
    assert index.contains("10.1234/mine")
    assert index.remove("10.1234/seed")
    assert not index.contains("10.1234/seed")
    expected = {"10.1234/mine", "10.1234/rival"}
    assert set(index) == expected
    assert set(Workspace.load(tmp_path).doi_index) == expected


def test_open_reader_sees_pending_changes_and_clear(tmp_path: Path) -> None:
    writer = Workspace.init(tmp_path)
    reader = Workspace.load(tmp_path)
    doi = "10.1234/mirror"
    with writer.batch_articles():
        writer.add_file("<article/>", doi, "pmc", "search_001", True)
        writer.record_duplicate_skip(doi)
        assert reader.has_doi(doi)
        assert reader.get_statistics()["duplicates_skipped"] == 1

    writer.update_source_record("pmc", 1, searched_at="2025-07-21T12:00:00+00:00")
    assert reader.get_last_fetch_date("pmc") == "2025-07-21"
    writer.clear()
    assert not reader.has_doi(doi)
    assert reader.get_last_fetch_date("pmc") is None


def test_competing_batches_save_unique_articles_once(tmp_path: Path) -> None:
    Workspace.init(tmp_path)
    start = Barrier(2)

    def fetch(source):
        ws = Workspace.load(tmp_path)
        start.wait(timeout=10)
        with ws.batch_articles():
            for suffix in (source, "shared"):
                ws.add_file(
                    "<article/>", f"10.1234/{suffix}", source, "search_001", True
                )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, ("pmc", "europepmc")))

    ws = Workspace.load(tmp_path)
    assert set(ws.doi_index) == {"10.1234/pmc", "10.1234/europepmc", "10.1234/shared"}
    assert ws.manifest.statistics["total_valid"] == 3
    assert ws.manifest.statistics["duplicates_skipped"] == 1
    assert len(list(ws.valid_dir.glob("*.xml"))) == 3


def _serve_pmc_articles(requests_mock, monkeypatch, ids: list[str]) -> None:
    monkeypatch.setattr(RateLimiter, "wait", lambda self: None)
    requests_mock.get(
        f"{NCBIClient.BASE_URL}/esearch.fcgi",
        json={"esearchresult": {"count": str(len(ids)), "idlist": ids}},
    )
    requests_mock.get(
        NCBIClient.ID_CONVERTER_URL,
        json={"records": [{"pmid": i, "pmcid": f"PMC{i}"} for i in ids]},
    )

    def jats(request, context):
        pmcid = request.qs["id"][0]
        return (
            f'<article><front><article-meta><article-id pub-id-type="doi">10.1234/{pmcid}'
            "</article-id><title-group><article-title>Optics</article-title></title-group>"
            "</article-meta></front><body><p>Light.</p></body></article>"
        )

    requests_mock.get(f"{NCBIClient.BASE_URL}/efetch.fcgi", text=jats)


@pytest.mark.parametrize("after_rename", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("overwrite", [False, True], ids=["new", "replace"])
def test_pmc_recovers_article_renames(
    tmp_path, requests_mock, monkeypatch, after_rename, overwrite
):
    ws = Workspace.init(tmp_path)
    if overwrite:
        ws.add_file("<old/>", "10.1234/old", "pmc", "s", True, "PMC1.xml")
    writer = dedent("""
        import os, sys
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        replace = os.replace
        def stop_at_rename(src, dst):
            if Path(dst) == ws.valid_dir / "PMC1.xml":
                if sys.argv[2] == "after":
                    replace(src, dst)
                os._exit(73)
            return replace(src, dst)

        os.replace = stop_at_rename
        ws.add_file("<article/>", "10.1234/1", "pmc", "s", True, "PMC1.xml")
    """)
    _run_interrupted_writer(writer, ws.path, "after" if after_rename else "before")

    # An already-open workspace can use the PMC filename shortcut on --update.
    _serve_pmc_articles(requests_mock, monkeypatch, ["1"])
    stats = fetch_pmc(
        query="optics", email="test@example.org", workspace=ws, update=True, resume=True
    )
    assert (stats["skipped"], stats["fetched"], stats["errors"]) == (1, 0, 0)
    restored = Workspace.load(tmp_path)
    assert (restored.valid_dir / "PMC1.xml").read_text() == "<article/>"
    assert set(restored.doi_index) == {"10.1234/1"}
    assert (
        restored.manifest.statistics["total_valid"]
        == restored.manifest.statistics["unique_dois"]
        == 1
    )
    assert restored.add_file("<rival/>", "10.1234/1", "europepmc", "s", True) is None
    assert list(restored.valid_dir.glob("*.xml")) == [restored.valid_dir / "PMC1.xml"]


def test_interrupted_pdf_reclassification_finishes_cleanup(tmp_path):
    ws = Workspace.init(tmp_path)
    ws.add_file("<old/>", "10.1234/scan", "pdf", "s", False, "scan.jats.xml")
    writer = dedent("""
        import os, sys
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        replace = os.replace
        def stop_after_upgrade(src, dst):
            replace(src, dst)
            if Path(dst) == ws.valid_dir / "scan.jats.xml":
                os._exit(73)

        os.replace = stop_after_upgrade
        ws.add_file("<enhanced/>", "10.1234/scan", "pdf", "s", True, "scan.jats.xml", pdf_sha1="abc")
    """)
    _run_interrupted_writer(writer, ws.path)
    restored = Workspace.load(tmp_path)
    assert not restored.incomplete_dir.joinpath("scan.jats.xml").exists()
    assert restored.valid_dir.joinpath("scan.jats.xml").read_text() == "<enhanced/>"
    assert restored.manifest.statistics["total_incomplete"] == 0
    assert restored.manifest.statistics["total_valid"] == 1
    assert Path(restored.doi_index.get("10.1234/scan")["file"]) == Path(
        "valid/scan.jats.xml"
    )


def _workspace_with_earlier_pdf_article(path: Path) -> Workspace:
    ws = Workspace.init(path)
    ws.add_file("<pmc/>", "10.1234/pmc", "pmc", "s", True, "PMC1.xml")
    ws.add_file(
        "<old/>", "10.1234/old", "pdf", "s", True, "abc.jats.xml", pdf_sha1="abc"
    )
    return ws


@pytest.mark.parametrize("halt", ["after-intent", "after-unlink"])
def test_interrupted_removal_of_earlier_pdf_article_finishes(tmp_path, halt):
    ws = _workspace_with_earlier_pdf_article(tmp_path)
    writer = dedent("""
        import os, sys
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        replace, unlink = os.replace, Path.unlink
        def stop_after_intent(src, dst):
            replace(src, dst)
            if Path(dst).name == "publishing-article.json":
                os._exit(73)
        def stop_after_unlink(self, missing_ok=False):
            unlink(self, missing_ok=missing_ok)
            if self.name == "abc.jats.xml":
                os._exit(73)
        if sys.argv[2] == "after-intent":
            os.replace = stop_after_intent
        else:
            Path.unlink = stop_after_unlink
        ws.remove_earlier_pdf_articles("10.1234/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml")
    """)
    _run_interrupted_writer(writer, ws.path, halt)
    assert (ws.valid_dir / "abc.jats.xml").exists() == (halt == "after-intent")
    intent = json.loads(ws._publication_path.read_text())
    assert intent["removed"] is True
    # Versions that predate removals require this field, so they refuse the
    # record instead of replaying it as a publication of the file.
    assert "reclassified" not in intent
    restored = Workspace.load(tmp_path)
    assert not (restored.valid_dir / "abc.jats.xml").exists()
    assert set(restored.doi_index) == {"10.1234/pmc"}
    assert restored.manifest.statistics["total_valid"] == 1
    assert restored.manifest.statistics["unique_dois"] == 1
    assert not restored._publication_path.exists()


def test_unpublished_removal_keeps_the_earlier_pdf_article(tmp_path, monkeypatch):
    ws = _workspace_with_earlier_pdf_article(tmp_path)
    replace = os.replace

    def fail_before_intent(src, dst):
        if Path(dst).name == "publishing-article.json":
            raise OSError("disk full")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_before_intent)
    with pytest.raises(OSError, match="disk full"):
        ws.remove_earlier_pdf_articles(
            "10.1234/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml"
        )
    monkeypatch.setattr(os, "replace", replace)
    assert (ws.valid_dir / "abc.jats.xml").read_text() == "<old/>"
    restored = Workspace.load(tmp_path)
    assert set(restored.doi_index) == {"10.1234/pmc", "10.1234/old"}
    assert restored.manifest.statistics["total_valid"] == 2


def _refuse_unlink(monkeypatch, name: str) -> None:
    """Refuse to delete `name`, as for a locked file or a read-only folder."""
    unlink = Path.unlink

    def refuse(self, missing_ok=False):
        if self.name == name:
            raise PermissionError(1, "Operation not permitted", str(self))
        return unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)


def _assert_earlier_article_kept(ws: Workspace) -> None:
    assert (ws.valid_dir / "abc.jats.xml").read_text() == "<old/>"
    assert not ws._publication_path.exists()
    assert set(ws.doi_index) == {"10.1234/pmc", "10.1234/old"}
    assert ws.manifest.statistics["total_valid"] == 2
    assert ws.manifest.statistics["unique_dois"] == 2


def test_undeletable_earlier_pdf_article_is_kept(tmp_path, monkeypatch):
    """The removal is dropped, and the workspace keeps working and opens."""
    ws = _workspace_with_earlier_pdf_article(tmp_path)
    _refuse_unlink(monkeypatch, "abc.jats.xml")
    with pytest.raises(PermissionError):
        ws.remove_earlier_pdf_articles(
            "10.1234/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml"
        )
    _assert_earlier_article_kept(ws)
    ws.add_file("<new/>", "10.1234/new", "pmc", "s", True, "PMC2.xml")
    restored = Workspace.load(tmp_path)
    assert set(restored.doi_index) == {"10.1234/pmc", "10.1234/old", "10.1234/new"}
    assert restored.manifest.statistics["total_valid"] == 3


def test_removal_that_deleted_its_article_but_reported_an_error_finishes(
    tmp_path, monkeypatch
):
    """The article is gone despite the error, so the removal can't be dropped."""
    ws = _workspace_with_earlier_pdf_article(tmp_path)
    unlink = Path.unlink

    def deleted_but_failed(self, missing_ok=False):
        unlink(self, missing_ok=missing_ok)
        if self.name == "abc.jats.xml":
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(Path, "unlink", deleted_but_failed)
    with pytest.raises(OSError, match="Input/output"):
        ws.remove_earlier_pdf_articles(
            "10.1234/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml"
        )
    monkeypatch.undo()
    restored = Workspace.load(tmp_path)
    assert not (restored.valid_dir / "abc.jats.xml").exists()
    assert set(restored.doi_index) == {"10.1234/pmc"}
    assert restored.manifest.statistics["total_valid"] == 1


def test_interrupted_removal_of_an_undeletable_article_is_dropped_on_open(
    tmp_path, monkeypatch
):
    """A stopped removal whose article can't be deleted now doesn't block opening."""
    ws = _workspace_with_earlier_pdf_article(tmp_path)
    writer = dedent("""
        import os, sys
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        replace = os.replace
        def stop_after_intent(src, dst):
            replace(src, dst)
            if Path(dst).name == "publishing-article.json":
                os._exit(73)
        os.replace = stop_after_intent
        ws.remove_earlier_pdf_articles("10.1234/pmc", "abc.jats.xml", ws.valid_dir / "PMC1.xml")
    """)
    _run_interrupted_writer(writer, ws.path, "after-intent")
    assert ws._publication_path.exists()
    _refuse_unlink(monkeypatch, "abc.jats.xml")
    _assert_earlier_article_kept(Workspace.load(tmp_path))
    monkeypatch.undo()
    _assert_earlier_article_kept(Workspace.load(tmp_path))


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_invalid_removal_intent_stops_workspace_writes(tmp_path, value):
    ws = _workspace_with_earlier_pdf_article(tmp_path)
    (ws.meta_dir / "publishing-article.json").write_text(
        json.dumps(
            {
                "count": 1,
                "dois": {},
                "statistics": {},
                "updated": "2026-01-01T00:00:00+00:00",
                "article": "valid/abc.jats.xml",
                "reclassified": False,
                "removed": value,
            }
        )
    )
    with pytest.raises(WorkspaceError, match="Invalid article publication"):
        Workspace.load(tmp_path)
    assert (ws.valid_dir / "abc.jats.xml").is_file()


def test_unpublished_intent_preserves_existing_article(tmp_path, monkeypatch):
    ws = Workspace.init(tmp_path)
    ws.add_file("<original/>", "10.1234/old", "pmc", "s", True, "PMC1.xml")
    replace = os.replace

    def fail_before_intent(src, dst):
        if Path(dst).name == "publishing-article.json":
            raise OSError("disk full")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_before_intent)
    with pytest.raises(OSError, match="disk full"):
        ws.add_file("<replacement/>", "10.1234/new", "pmc", "s", True, "PMC1.xml")
    assert list(ws.valid_dir.iterdir()) == [ws.valid_dir / "PMC1.xml"]
    assert (ws.valid_dir / "PMC1.xml").read_text() == "<original/>"
    restored = Workspace.load(tmp_path)
    assert set(restored.doi_index) == {"10.1234/old"}
    assert restored.manifest.statistics["total_valid"] == 1


def test_case_variant_overwrites_keep_one_doi_on_insensitive_volumes(tmp_path):
    ws = Workspace.init(tmp_path)
    one = ws.add_file("<first/>", "10.1/first", "pmc", "s", True, "Paper.xml")
    if not one.with_name("paper.xml").is_file():
        pytest.skip("case-sensitive volume")
    for name, suffix in [("paper.xml", "second"), ("PAPER.xml", "third")]:
        ws.add_file(f"<{suffix}/>", f"10.1/{suffix}", "pmc", "s", True, name)
        assert set(Workspace.load(tmp_path).doi_index) == {f"10.1/{suffix}"}
    assert ws.manifest.statistics["total_valid"] == 1


def test_other_hard_link_keeps_its_own_doi(tmp_path):
    ws = Workspace.init(tmp_path)
    path = ws.add_file("<original/>", "10.1/one", "pmc", "s", True, "one.xml")
    linked = ws.valid_dir / "two.xml"
    os.link(path, linked)
    ws.doi_index.add("10.1/two", "valid/two.xml", "pmc", "s")
    ws.add_file("<replacement/>", "10.1/three", "pmc", "s", True, "one.xml")
    assert set(ws.doi_index) == {"10.1/two", "10.1/three"}
    assert linked.read_text() == "<original/>"


def test_article_cannot_use_the_reserved_staging_name(tmp_path):
    ws = Workspace.init(tmp_path)
    with pytest.raises(WorkspaceError, match="Reserved"):
        ws.add_file(
            "<article/>", "10.1/one", "pmc", "s", True, ".TEXT-FETCH-ARTICLE.STAGE"
        )
    assert not list(ws.valid_dir.iterdir())


def test_pmc_fetch_publishes_snapshots_in_batches(tmp_path, requests_mock, monkeypatch):
    ws = Workspace.init(tmp_path)
    monkeypatch.setattr(Workspace, "BATCH_SIZE", 3)
    ids = [str(i) for i in range(1, 8)]
    _serve_pmc_articles(requests_mock, monkeypatch, ids)
    writes = Counter()
    real_replace = os.replace

    def count_snapshots(src, dst):
        target = Path(dst)
        if target.parent == ws.meta_dir:
            writes[target.name] += 1
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", count_snapshots)
    result = fetch_pmc(query="optics", email="test@example.org", workspace=ws)
    assert (result["fetched"], result["valid"], result["errors"]) == (7, 7, 0)
    # Two full batches, a final partial batch, and a source-date manifest update.
    assert writes[ws.DOI_INDEX_FILE] == 3
    assert 3 <= writes[ws.MANIFEST_FILE] <= 4
    index = json.loads((ws.meta_dir / ws.DOI_INDEX_FILE).read_bytes())
    assert set(index) == {f"10.1234/{i}" for i in ids}
    assert {p.name for p in ws.valid_dir.glob("*.xml")} == {f"PMC{i}.xml" for i in ids}
    manifest = json.loads((ws.meta_dir / ws.MANIFEST_FILE).read_bytes())
    assert manifest["statistics"]["total_valid"] == 7


def test_pmc_fetch_reports_duplicate_inserted_after_lookup(
    tmp_path, requests_mock, monkeypatch
):
    ws = Workspace.init(tmp_path)
    rival = Workspace.load(tmp_path)
    _serve_pmc_articles(requests_mock, monkeypatch, ["1"])
    add_file = ws.add_file

    def save_after_competing_writer(*args, **kwargs):
        # The DOI precheck passed. Another fetch saves the same article before
        # this fetch can acquire the workspace writer lock.
        assert rival.add_file(*args, **kwargs) is not None
        return add_file(*args, **kwargs)

    monkeypatch.setattr(ws, "add_file", save_after_competing_writer)
    result = fetch_pmc(query="optics", email="test@example.org", workspace=ws)
    assert (result["fetched"], result["valid"], result["duplicates_skipped"]) == (
        0,
        0,
        1,
    )
    assert result["errors"] == 0
    assert (ws.valid_dir / "PMC1.xml").is_file()
    assert Workspace.load(tmp_path).manifest.statistics["total_valid"] == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
def test_read_only_workspace_can_still_be_inspected(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file("<article/>", "10.1234/example", "pmc", "search_001", True)
    files = [p for p in ws.meta_dir.iterdir() if p.is_file()]
    for path in files:
        path.chmod(0o444)
    ws.meta_dir.chmod(0o555)
    try:
        if os.access(ws.meta_dir, os.W_OK):
            pytest.skip("current account can write read-only directories")
        reader = Workspace.load(tmp_path)
        assert reader.has_doi("10.1234/example")
        assert reader.get_statistics()["total_valid"] == 1
    finally:
        ws.meta_dir.chmod(0o755)
        for path in files:
            path.chmod(0o644)


@pytest.mark.parametrize("filename", ["doi_index.json", "workspace.json"])
def test_read_only_metadata_is_preserved(tmp_path: Path, filename: str) -> None:
    ws = Workspace.init(tmp_path)
    ws.add_file("<article/>", "10.1234/old", "pmc", "search_001", True)
    path = ws.meta_dir / filename
    original = path.read_bytes()
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("current account can write read-only files")
        with pytest.raises(PermissionError):
            if filename == "doi_index.json":
                ws.doi_index.remove("10.1234/old")
            else:
                ws.record_duplicate_skip("10.1234/old")
        assert path.read_bytes() == original
    finally:
        path.chmod(0o644)


def test_corrupt_index_stops_fetch_until_restored(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path / "corpus")
    ws.add_file("<article/>", "10.1234/old", "pmc", "search_001", True)
    path = ws.meta_dir / "doi_index.json"
    backup = path.read_bytes()
    original_manifest = (ws.meta_dir / "workspace.json").read_bytes()
    path.write_bytes(b'{"10.1234/old":')
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "pdf",
            "batch",
            "--dir",
            str(pdfs),
            "--out",
            str(tmp_path / "output"),
            "--workspace",
            str(ws.path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert str(path) in result.output
    assert "backup" in result.output
    assert path.read_bytes() == b'{"10.1234/old":'
    assert (ws.meta_dir / "workspace.json").read_bytes() == original_manifest

    path.write_bytes(backup)
    result = runner.invoke(cli, ["workspace", "status", str(ws.path)])
    assert result.exit_code == 0, result.output
    assert "Unique DOIs: 1" in result.output
