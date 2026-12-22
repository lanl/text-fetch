"""Regression tests for interrupted workspace saves and recovery."""

from __future__ import annotations

import builtins
import errno
import json
import os
import stat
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
        f"{NCBIClient.BASE_URL}/esummary.fcgi",
        json={"result": {uid: {"pubtype": ["Journal Article"]} for uid in ids}},
    )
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
@pytest.mark.parametrize("displaced", [False, True])
def test_interrupted_removal_of_earlier_pdf_article_finishes(tmp_path, halt, displaced):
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
    if displaced:
        target = ws.valid_dir / "abc.jats.xml"
        target.unlink(missing_ok=True)
        target.mkdir()
        (target / "keep").write_text("saved")
    restored = Workspace.load(tmp_path)
    if displaced:
        (saved,) = restored.meta_dir.glob("displaced-article-*/abc.jats.xml/keep")
        assert saved.read_text() == "saved"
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


def _workspace_with_pdf_article(path: Path, valid: bool) -> Workspace:
    ws = Workspace.init(path)
    ws.add_file("<pmc/>", "10.1234/pmc", "pmc", "s", True, "PMC1.xml")
    ws.add_file(
        "<old/>", "10.1234/scan", "pdf", "s", valid, "scan.jats.xml", pdf_sha1="abc"
    )
    return ws


def _articles(path: Path) -> dict[str, str]:
    """Every file in the article folders, hidden ones included."""
    return {
        p.relative_to(path).as_posix(): p.read_text()
        for folder in ("valid", "incomplete")
        for p in sorted((path / folder).iterdir())
    }


def _entries(path: Path) -> tuple[list[str], bytes]:
    """Everything in the article folders, and the move's record."""
    names = sorted(
        p.relative_to(path).as_posix()
        for folder in ("valid", "incomplete")
        for p in (path / folder).rglob("*")
    )
    return names, (path / ".text-fetch" / "publishing-article.json").read_bytes()


def _assert_consistent(path: Path) -> Workspace:
    """The workspace opens, and its index and counts match its articles."""
    ws = Workspace.load(path)
    assert not ws._publication_path.exists()
    files = {
        p.relative_to(path).as_posix()
        for folder in ("valid", "incomplete")
        for p in (path / folder).glob("*.xml")
    }
    indexed = set()
    for doi in ws.doi_index:
        entry = ws.doi_index.get(doi)
        assert entry is not None
        indexed.add(entry["file"])
    assert indexed == files
    stats = ws.manifest.statistics
    assert stats["total_valid"] == len([f for f in files if f.startswith("valid/")])
    assert stats["total_incomplete"] == len(files) - stats["total_valid"]
    assert stats["unique_dois"] == len(ws.doi_index)
    return ws


_STOP_AFTER_INTENT = dedent("""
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
    ws.add_file("<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc")
""")

_MOVED = {"valid/PMC1.xml": "<pmc/>", "incomplete/scan.jats.xml": "<new/>"}

_OPEN = "import sys; from text_fetch.workspace import Workspace; Workspace.load(sys.argv[1])"

# Moves the article out of valid/ and stops after the rename onto argv[2]
# (or, with argv[3] "unlink", after deleting it).
_STOP_AFTER = dedent("""
    import os, sys
    from pathlib import Path
    from text_fetch.workspace import Workspace

    ws = Workspace.load(sys.argv[1])
    step = sys.argv[3] if len(sys.argv) > 3 else "replace"
    real = getattr(os, step)
    def stop_after(*args, **kwargs):
        real(*args, **kwargs)
        if Path(args[-1]).name == sys.argv[2]:
            os._exit(73)
    setattr(os, step, stop_after)
    ws.add_file("<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc")
""")


# A PDF's rerun changes its article: (saved as valid, now valid, refused path).
REFUSED_CHANGES = {
    # The issue: the article in its old folder is locked.
    "valid-to-incomplete-locked-article": (True, False, "old"),
    "incomplete-to-valid-locked-article": (False, True, "old"),
    # The new folder refuses the new version.
    "valid-to-incomplete-refused-publication": (True, False, "new"),
    "incomplete-to-valid-refused-publication": (False, True, "new"),
    # A new version in the same folder, the article locked (on Windows, a file
    # held open can be opened for writing but not replaced).
    "same-folder-locked-article": (True, True, "new"),
}


@pytest.mark.parametrize("change", REFUSED_CHANGES)
def test_refused_article_change_leaves_the_workspace_as_it_was(
    tmp_path, refuse_paths, change
):
    """The change is an error, nothing changes, and the workspace keeps
    working and opens while the file stays locked (#72)."""
    was_valid, valid, refused = REFUSED_CHANGES[change]
    ws = _workspace_with_pdf_article(tmp_path, was_valid)
    before = _articles(tmp_path)
    old = (ws.valid_dir if was_valid else ws.incomplete_dir) / "scan.jats.xml"
    new = (ws.valid_dir if valid else ws.incomplete_dir) / "scan.jats.xml"
    refuse_paths.add(old if refused == "old" else new)
    with pytest.raises(PermissionError):
        ws.add_file(
            "<new/>", "10.1234/new", "pdf", "s", valid, "scan.jats.xml", pdf_sha1="abc"
        )
    assert _articles(tmp_path) == before
    assert set(ws.doi_index) == {"10.1234/pmc", "10.1234/scan"}
    ws.add_file("<pmc2/>", "10.1234/pmc2", "pmc", "s", True, "PMC2.xml")
    reopened = _assert_consistent(tmp_path)
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan", "10.1234/pmc2"}

    refuse_paths.clear()
    reopened.add_file(
        "<new/>", "10.1234/new", "pdf", "s", valid, "scan.jats.xml", pdf_sha1="abc"
    )
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "valid/PMC2.xml": "<pmc2/>",
        new.relative_to(tmp_path).as_posix(): "<new/>",
    }
    assert set(_assert_consistent(tmp_path).doi_index) == {
        "10.1234/pmc",
        "10.1234/pmc2",
        "10.1234/new",
    }


def test_refused_new_article_keeps_the_rest_of_its_batch(tmp_path, refuse_paths):
    """A folder that refuses a new article's name: that article is an error,
    and the batch's other articles are saved (#72)."""
    ws = Workspace.init(tmp_path)
    ws.add_file("<pmc/>", "10.1234/pmc", "pmc", "s", True, "PMC1.xml")
    refuse_paths.add(ws.valid_dir / "PMC3.xml")
    with ws.batch_articles():
        ws.add_file("<pmc2/>", "10.1234/pmc2", "pmc", "s", True, "PMC2.xml")
        with pytest.raises(PermissionError):
            ws.add_file("<pmc3/>", "10.1234/pmc3", "pmc", "s", True, "PMC3.xml")
        assert not ws.has_doi("10.1234/pmc3")
        ws.add_file("<pmc4/>", "10.1234/pmc4", "pmc", "s", False, "PMC4.xml")
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "valid/PMC2.xml": "<pmc2/>",
        "incomplete/PMC4.xml": "<pmc4/>",
    }
    assert set(_assert_consistent(tmp_path).doi_index) == {
        "10.1234/pmc",
        "10.1234/pmc2",
        "10.1234/pmc4",
    }


# Where a stopped move stopped (the os.replace destination it had just
# published), what the next open can't do, and whether the move finishes.
STOPPED_MOVES = {
    "after-intent": ("publishing-article.json", "old", False),
    "after-set-aside": (".text-fetch-article.old", "new", False),
    "after-publication": ("scan.jats.xml", "set-aside", True),
    # Controls for the steps above: nothing is refused on the next open.
    "after-intent-nothing-refused": ("publishing-article.json", None, True),
    "after-set-aside-nothing-refused": (".text-fetch-article.old", None, True),
}


@pytest.mark.parametrize("stop", STOPPED_MOVES)
def test_stopped_move_then_refused_step_on_open(tmp_path, refuse_paths, stop):
    """A move stopped at any point, then refused on the next open, is undone
    or finished, and the workspace opens (#72)."""
    stop_after, refused, finished = STOPPED_MOVES[stop]
    ws = _workspace_with_pdf_article(tmp_path, True)
    before = _articles(tmp_path)
    _run_interrupted_writer(_STOP_AFTER, ws.path, stop_after)
    assert ws._publication_path.exists()
    set_aside = ws.valid_dir / ".text-fetch-article.old"
    if refused:
        refuse_paths.add(
            {
                "old": ws.valid_dir / "scan.jats.xml",
                "new": ws.incomplete_dir / "scan.jats.xml",
                "set-aside": set_aside,
            }[refused]
        )
    reopened = _assert_consistent(tmp_path)
    moved = {"valid/PMC1.xml": "<pmc/>", "incomplete/scan.jats.xml": "<new/>"}
    if finished:
        # A hidden copy that couldn't be deleted isn't an article.
        left = {".text-fetch-article.old": "<old/>"} if refused else {}
        assert _articles(tmp_path) == moved | {f"valid/{k}": v for k, v in left.items()}
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}
    else:
        assert _articles(tmp_path) == before
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}
    refuse_paths.clear()
    _assert_consistent(tmp_path).add_file(
        "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
    )
    articles = _articles(tmp_path)
    assert {k: v for k, v in articles.items() if k.endswith(".xml")} == moved
    _assert_consistent(tmp_path)


# What the next open meets, and whether the move finishes.
EARLIER_VERSION_OPENS = {
    "unlocked": (None, True),
    "old-copy-locked": ("old", False),
    "new-copy-locked": ("new", True),
    "old-copy-deleted-despite-an-error": ("deleted", True),
}


@pytest.mark.parametrize("meets", EARLIER_VERSION_OPENS)
def test_move_stopped_by_an_earlier_version_is_finished_or_undone(
    tmp_path, refuse_paths, monkeypatch, meets
):
    """Earlier versions published a moved article before deleting its old
    copy. A stop in between is finished on open, or undone while the old
    copy is locked (#72). Controls: unlocked, new-copy-locked, and
    old-copy-deleted-despite-an-error, where the next open finishes it."""
    obstacle, finished = EARLIER_VERSION_OPENS[meets]
    ws = _workspace_with_pdf_article(tmp_path, True)
    before = _articles(tmp_path)
    _run_interrupted_writer(_STOP_AFTER_INTENT, ws.path)
    # What an earlier version did next, before it stopped.
    new = ws.incomplete_dir / "scan.jats.xml"
    new.with_name(".text-fetch-article.stage").replace(new)
    old = ws.valid_dir / "scan.jats.xml"
    if obstacle == "old":
        refuse_paths.add(old)
    elif obstacle == "new":
        refuse_paths.add(new)
    elif obstacle == "deleted":
        unlink = os.unlink

        def deleted_but_failed(path, *args, **kwargs):
            unlink(path, *args, **kwargs)
            if Path(path) == old:
                raise OSError(5, "Input/output error")

        monkeypatch.setattr(os, "unlink", deleted_but_failed)
        with pytest.raises(OSError, match="Input/output"):
            Workspace.load(tmp_path)
        monkeypatch.undo()
    reopened = _assert_consistent(tmp_path)
    if finished:
        assert _articles(tmp_path) == _MOVED
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}
    else:
        assert _articles(tmp_path) == before
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}


def test_earlier_versions_move_with_both_copies_locked_waits(
    tmp_path, refuse_paths, read_only_files
):
    """An earlier version's stopped move whose old copy is locked and whose
    new copy is read-only can't be finished or undone: the open is an error
    while both stay so, and leaves no hidden copy that would block the
    folder. Control: main can't open it either (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    _run_interrupted_writer(_STOP_AFTER_INTENT, ws.path)
    new = ws.incomplete_dir / "scan.jats.xml"
    new.with_name(".text-fetch-article.stage").replace(new)
    refuse_paths.add(ws.valid_dir / "scan.jats.xml")
    read_only_files.add(new)
    with pytest.raises(PermissionError):
        Workspace.load(tmp_path)
    assert [p.name for p in tmp_path.glob("*/.*")] == []
    refuse_paths.clear()
    read_only_files.clear()
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == _MOVED
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


def test_move_that_cannot_put_its_article_back_is_tried_again(tmp_path, monkeypatch):
    """Publishing is refused, and so is putting back the article set aside:
    the move stays journaled and the next open finishes it (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    new = ws.incomplete_dir / "scan.jats.xml"
    set_aside = ws.valid_dir / ".text-fetch-article.old"
    replace = os.replace

    def refuse(src, dst):
        if Path(dst) == new or Path(src) == set_aside:
            raise PermissionError(1, "Operation not permitted", str(src))
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PermissionError):
        ws.add_file(
            "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
        )
    assert ws._publication_path.exists()
    assert set_aside.read_text() == "<old/>"
    with pytest.raises(PermissionError):
        Workspace.load(tmp_path)
    monkeypatch.undo()
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "incomplete/scan.jats.xml": "<new/>",
    }
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


def test_stop_while_undoing_a_refused_move(tmp_path):
    """A stop after the undo deleted the staged version still opens: the
    record is dropped first (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    before = _articles(tmp_path)
    writer = dedent("""
        import os, sys
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        new = ws.incomplete_dir / "scan.jats.xml"
        replace, unlink = os.replace, os.unlink
        def refuse_publication(src, dst):
            if Path(dst) == new:
                raise PermissionError(1, "Operation not permitted", str(src))
            return replace(src, dst)
        def stop_after_stage(path, *args, **kwargs):
            unlink(path, *args, **kwargs)
            if Path(path).name == ".text-fetch-article.stage":
                os._exit(73)
        os.replace, os.unlink = refuse_publication, stop_after_stage
        ws.add_file("<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc")
    """)
    _run_interrupted_writer(writer, ws.path)
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == before
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}


def test_move_published_despite_an_error_is_finished(tmp_path, monkeypatch):
    """The new version was published although the rename reported an error:
    the move can't be undone, so the next open finishes it (#72). Control:
    main finishes it too."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    new = ws.incomplete_dir / "scan.jats.xml"
    replace = os.replace

    def published_but_failed(src, dst):
        replace(src, dst)
        if Path(dst) == new:
            raise OSError(5, "Input/output error")

    monkeypatch.setattr(os, "replace", published_but_failed)
    with pytest.raises(OSError, match="Input/output"):
        ws.add_file(
            "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
        )
    monkeypatch.undo()
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "incomplete/scan.jats.xml": "<new/>",
    }
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


def test_move_never_puts_back_a_leftover_copy(tmp_path, refuse_paths):
    """A hidden copy an earlier move couldn't delete is deleted before the
    next move out of its folder is journaled. Undoing that move can't then
    put the leftover back under the article's name, even if the article
    has since gone missing (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    leftover = ws.valid_dir / ".text-fetch-article.old"
    leftover.write_text("<leftover/>")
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
        ws.add_file("<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc")
    """)
    _run_interrupted_writer(writer, ws.path)
    assert not leftover.exists()
    (ws.valid_dir / "scan.jats.xml").unlink()
    refuse_paths.add(ws.incomplete_dir / "scan.jats.xml")
    Workspace.load(tmp_path)
    assert _articles(tmp_path) == {"valid/PMC1.xml": "<pmc/>"}


def test_set_aside_copy_that_cannot_be_deleted_is_left_hidden(
    tmp_path, monkeypatch, caplog
):
    """The move finishes; the hidden copy isn't an article, and the next move
    out of its folder deletes it before it starts (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    set_aside = ws.valid_dir / ".text-fetch-article.old"
    unlink = os.unlink

    def locked(path, *args, **kwargs):
        if Path(path) == set_aside and os.path.lexists(path):
            raise PermissionError(1, "Operation not permitted", str(path))
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", locked)
    ws.add_file(
        "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
    )
    assert "Cannot delete" in caplog.text
    assert set_aside.read_text() == "<old/>"
    reopened = _assert_consistent(tmp_path)
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}
    monkeypatch.undo()
    ws.add_file(
        "<other/>", "10.1234/other", "pdf", "s", True, "other.jats.xml", pdf_sha1="def"
    )
    ws.add_file(
        "<other2/>",
        "10.1234/other",
        "pdf",
        "s",
        False,
        "other.jats.xml",
        pdf_sha1="def",
    )
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "incomplete/scan.jats.xml": "<new/>",
        "incomplete/other.jats.xml": "<other2/>",
    }
    _assert_consistent(tmp_path)


# Opens a workspace whose valid/scan.jats.xml can't be renamed or deleted,
# and stops after the given number of renames and deletes.
_OPEN_WITH_OLD_COPY_LOCKED = dedent("""
    import os, sys
    from pathlib import Path
    from text_fetch.workspace import Workspace, WorkspaceError

    def key(path):
        return os.path.normcase(os.path.abspath(path))

    old = key(Path(sys.argv[1], "valid", "scan.jats.xml"))
    left = int(sys.argv[2])
    def step(real):
        def run(path, *args, **kwargs):
            global left
            if key(path) == old:
                raise PermissionError(1, "Operation not permitted", str(path))
            result = real(path, *args, **kwargs)
            left -= 1
            if left == 0:
                os._exit(73)
            return result
        return run
    for name in ("replace", "rename", "unlink", "remove"):
        setattr(os, name, step(getattr(os, name)))
    try:
        Workspace.load(sys.argv[1])
    except (OSError, WorkspaceError):
        pass
""")


def test_stop_at_each_step_of_undoing_an_earlier_versions_move(tmp_path, refuse_paths):
    """An earlier version's move stopped between publishing the new version
    and deleting the old copy, which is locked on the next open. That open
    is stopped after each of its renames and deletes in turn; the open after
    it, with the copy still locked, undoes the move, and the move finishes
    once the copy is unlocked (#72)."""
    for steps in range(1, 20):
        path = tmp_path / str(steps)
        ws = _workspace_with_pdf_article(path, True)
        before = _articles(path)
        _run_interrupted_writer(_STOP_AFTER_INTENT, path)
        new = ws.incomplete_dir / "scan.jats.xml"
        new.with_name(".text-fetch-article.stage").replace(new)
        opened = subprocess.run(
            [sys.executable, "-c", _OPEN_WITH_OLD_COPY_LOCKED, str(path), str(steps)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        refuse_paths.add(ws.valid_dir / "scan.jats.xml")
        reopened = _assert_consistent(path)
        # A stop after the undo dropped its record can leave the staged new
        # version, which isn't an article and is replaced by the next one.
        articles = _articles(path)
        articles.pop("incomplete/.text-fetch-article.stage", None)
        assert articles == before, steps
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}
        refuse_paths.clear()
        _assert_consistent(path).add_file(
            "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
        )
        assert _articles(path) == _MOVED
        _assert_consistent(path)
        if opened.returncode != 73:
            break  # The open finished before this step.
    else:
        pytest.fail("the open never finished")


MOVES = {"valid-to-incomplete": True, "incomplete-to-valid": False}


@pytest.mark.parametrize("move", MOVES)
def test_read_only_article_stays_in_its_folder(tmp_path, read_only_files, move):
    """On Windows a read-only file can be renamed but not deleted. Moving such
    an article to the other folder is an error, as replacing it in its folder
    is, and leaves no hidden copy, so other articles still move (#72)."""
    was_valid = MOVES[move]
    ws = _workspace_with_pdf_article(tmp_path, was_valid)
    ws.add_file(
        "<other/>",
        "10.1234/other",
        "pdf",
        "s",
        was_valid,
        "other.jats.xml",
        pdf_sha1="def",
    )
    here, there = ("valid", "incomplete") if was_valid else ("incomplete", "valid")
    before = _articles(tmp_path)
    read_only_files.add(tmp_path / here / "scan.jats.xml")
    with pytest.raises(PermissionError):
        ws.add_file(
            "<new/>",
            "10.1234/new",
            "pdf",
            "s",
            not was_valid,
            "scan.jats.xml",
            pdf_sha1="abc",
        )
    assert _articles(tmp_path) == before
    _assert_consistent(tmp_path).add_file(
        "<other2/>",
        "10.1234/other",
        "pdf",
        "s",
        not was_valid,
        "other.jats.xml",
        pdf_sha1="def",
    )
    other_moved = {k: v for k, v in before.items() if k != f"{here}/other.jats.xml"}
    assert _articles(tmp_path) == other_moved | {f"{there}/other.jats.xml": "<other2/>"}

    read_only_files.clear()
    _assert_consistent(tmp_path).add_file(
        "<new/>",
        "10.1234/new",
        "pdf",
        "s",
        not was_valid,
        "scan.jats.xml",
        pdf_sha1="abc",
    )
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        f"{there}/other.jats.xml": "<other2/>",
        f"{there}/scan.jats.xml": "<new/>",
    }
    _assert_consistent(tmp_path)


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root can write to a read-only file",
)
@pytest.mark.parametrize("move", MOVES)
def test_read_only_article_file_stays_in_its_folder(tmp_path, move):
    """The same with a real read-only file, on every platform (#72)."""
    was_valid = MOVES[move]
    ws = _workspace_with_pdf_article(tmp_path, was_valid)
    here, there = ("valid", "incomplete") if was_valid else ("incomplete", "valid")
    article = tmp_path / here / "scan.jats.xml"
    before = _articles(tmp_path)
    os.chmod(article, stat.S_IREAD)
    try:
        with pytest.raises(PermissionError):
            ws.add_file(
                "<new/>",
                "10.1234/new",
                "pdf",
                "s",
                not was_valid,
                "scan.jats.xml",
                pdf_sha1="abc",
            )
        assert _articles(tmp_path) == before
        _assert_consistent(tmp_path)
    finally:
        os.chmod(article, stat.S_IREAD | stat.S_IWRITE)
    _assert_consistent(tmp_path).add_file(
        "<new/>",
        "10.1234/new",
        "pdf",
        "s",
        not was_valid,
        "scan.jats.xml",
        pdf_sha1="abc",
    )
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        f"{there}/scan.jats.xml": "<new/>",
    }


# Where a move stops, and the copy of its article then marked read-only.
STOPS_BEFORE_PUBLICATION = {
    "after-intent": ("publishing-article.json", "scan.jats.xml"),
    "after-set-aside": (".text-fetch-article.old", ".text-fetch-article.old"),
}


@pytest.mark.parametrize("stop", STOPS_BEFORE_PUBLICATION)
def test_stopped_move_of_an_article_made_read_only_is_undone(
    tmp_path, read_only_files, stop
):
    """A move stopped before publishing, then its article (or the copy set
    aside) marked read-only: the next open undoes the move and leaves no
    hidden copy behind, so later moves out of the folder still work (#72)."""
    stop_after, read_only = STOPS_BEFORE_PUBLICATION[stop]
    ws = _workspace_with_pdf_article(tmp_path, True)
    ws.add_file(
        "<other/>", "10.1234/other", "pdf", "s", True, "other.jats.xml", pdf_sha1="def"
    )
    before = _articles(tmp_path)
    _run_interrupted_writer(_STOP_AFTER, ws.path, stop_after)
    read_only_files.add(ws.valid_dir / read_only)
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == before
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan", "10.1234/other"}
    reopened.add_file(
        "<other2/>",
        "10.1234/other",
        "pdf",
        "s",
        False,
        "other.jats.xml",
        pdf_sha1="def",
    )
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "valid/scan.jats.xml": "<old/>",
        "incomplete/other.jats.xml": "<other2/>",
    }
    _assert_consistent(tmp_path)


def test_undone_move_keeps_the_articles_spelling(tmp_path, refuse_paths):
    """On a case-insensitive volume, an article whose name differs in case
    from the one a refused move uses is put back under its own name (#72)."""
    ws = Workspace.init(tmp_path)
    ws.add_file(
        "<old/>", "10.1234/scan", "pdf", "s", True, "Scan.jats.xml", pdf_sha1="abc"
    )
    if not (tmp_path / "valid" / "scan.jats.xml").exists():
        pytest.skip("case-sensitive volume")
    refuse_paths.add(ws.incomplete_dir / "scan.jats.xml")
    with pytest.raises(PermissionError):
        ws.add_file(
            "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
        )
    assert os.listdir(tmp_path / "valid") == ["Scan.jats.xml"]
    assert _assert_consistent(tmp_path).doi_index.get("10.1234/scan")["file"] == (
        "valid/Scan.jats.xml"
    )


def test_move_of_an_article_linked_out_of_its_folder_is_an_error(tmp_path):
    """An article that is a symbolic link out of its folder can't be moved:
    the move is an error and is undone, so the workspace still opens (#72's
    move path; main journaled it and couldn't open)."""
    ws = _workspace_with_pdf_article(tmp_path / "ws", True)
    outside = tmp_path / "outside.xml"
    article = ws.valid_dir / "scan.jats.xml"
    article.replace(outside)
    try:
        article.symlink_to(outside)
    except OSError:
        pytest.skip("can't create symbolic links here")
    with pytest.raises(WorkspaceError, match="leaves the workspace"):
        ws.add_file(
            "<new/>", "10.1234/new", "pdf", "s", False, "scan.jats.xml", pdf_sha1="abc"
        )
    reopened = Workspace.load(ws.path)
    assert not reopened._publication_path.exists()
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}
    assert sorted(os.listdir(ws.valid_dir)) == ["PMC1.xml", "scan.jats.xml"]
    assert os.listdir(ws.incomplete_dir) == []


@pytest.mark.parametrize("published", [False, True], ids=["staged", "earlier-version"])
def test_stopped_move_of_an_article_linked_out_of_its_folder_is_undone(
    tmp_path, published
):
    """A stopped move whose old copy is a symbolic link out of its folder by
    the next open (linked after the stop, or moved by an earlier version,
    which didn't check) is undone, and the workspace opens. Main couldn't
    open either (#72)."""
    ws = _workspace_with_pdf_article(tmp_path / "ws", True)
    _run_interrupted_writer(_STOP_AFTER_INTENT, ws.path)
    new = ws.incomplete_dir / "scan.jats.xml"
    if published:
        new.with_name(".text-fetch-article.stage").replace(new)
    outside = tmp_path / "outside.xml"
    article = ws.valid_dir / "scan.jats.xml"
    article.replace(outside)
    try:
        article.symlink_to(outside)
    except OSError:
        pytest.skip("can't create symbolic links here")
    reopened = _assert_consistent(ws.path)
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}
    assert _articles(ws.path) == {
        "valid/PMC1.xml": "<pmc/>",
        "valid/scan.jats.xml": "<old/>",
    }
    assert article.is_symlink()


# After a stop, something that isn't an article is put in place of the
# article or of the copy set aside: (stop after, path, replacement, finished).
NOT_AN_ARTICLE_AFTER_A_STOP = {
    "broken-link-at-the-article": (
        "publishing-article.json",
        "scan.jats.xml",
        "link",
        True,
    ),
    "fifo-at-the-article": ("publishing-article.json", "scan.jats.xml", "fifo", True),
    "fifo-at-the-copy-set-aside": (
        ".text-fetch-article.old",
        ".text-fetch-article.old",
        "fifo",
        True,
    ),
    "folder-at-the-article": (
        "publishing-article.json",
        "scan.jats.xml",
        "folder",
        False,
    ),
}


@pytest.mark.parametrize("found", NOT_AN_ARTICLE_AFTER_A_STOP)
def test_stopped_move_finds_something_else_in_place_of_its_article(tmp_path, found):
    """A broken link or a FIFO in place of a stopped move's article (or of
    the copy it set aside) is deleted, and the move finishes, as on main;
    checking the FIFO for write access waited for a reader forever, and the
    broken link was kept indexed. A folder can't be deleted, so the move is
    undone; main can't open the workspace (#72). Controls: the broken link
    and the FIFO in place of the article, which main finishes."""
    stop_after, name, replacement, finished = NOT_AN_ARTICLE_AFTER_A_STOP[found]
    ws = _workspace_with_pdf_article(tmp_path / "ws", True)
    _run_interrupted_writer(_STOP_AFTER, ws.path, stop_after)
    path = ws.valid_dir / name
    path.unlink()
    if replacement == "folder":
        path.mkdir()
    elif replacement == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("no FIFOs here")
        os.mkfifo(path)
    else:
        try:
            path.symlink_to(path.with_name("missing.xml"))
        except OSError:
            pytest.skip("can't create symbolic links here")
    # In a child process, so that an open waiting on the FIFO fails the test.
    opened = subprocess.run(
        [sys.executable, "-c", _OPEN, str(ws.path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert opened.returncode == 0, opened.stderr
    reopened = _assert_consistent(ws.path)
    if finished:
        assert _articles(ws.path) == _MOVED
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}
    else:
        assert sorted(os.listdir(ws.valid_dir)) == ["PMC1.xml", "scan.jats.xml"]
        assert os.listdir(ws.incomplete_dir) == []
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root can list any folder",
)
def test_stopped_move_out_of_a_folder_that_cannot_be_listed_finishes(tmp_path):
    """A move stopped once journaled, whose folder can then be written but
    not listed, finishes on the next open, as on main; looking up the
    article's spelling on disk failed, and the workspace couldn't be opened
    (#72). Control: main finishes it."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    _run_interrupted_writer(_STOP_AFTER_INTENT, ws.path)
    ws.valid_dir.chmod(0o333)
    try:
        Workspace.load(tmp_path)
    finally:
        ws.valid_dir.chmod(0o755)
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == _MOVED
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


def test_stopped_move_whose_old_copy_is_gone_finishes(tmp_path):
    """A move stopped once journaled, whose old copy is then deleted, is
    published on the next open (#72). Control: main publishes it too."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    _run_interrupted_writer(_STOP_AFTER_INTENT, ws.path)
    (ws.valid_dir / "scan.jats.xml").unlink()
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == _MOVED
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


# A move stopped once its article's old path was empty, then something put
# there: (stop after, step, what is put there, whether the open refuses).
FILLED_AFTER_A_STOP = {
    "set-aside-then-a-file": (".text-fetch-article.old", "replace", "file", True),
    "set-aside-then-a-folder": (".text-fetch-article.old", "replace", "folder", True),
    "published-then-a-file": ("scan.jats.xml", "replace", "file", True),
    "published-then-a-folder": ("scan.jats.xml", "replace", "folder", True),
    "set-aside-deleted-then-a-folder": (
        ".text-fetch-article.old",
        "unlink",
        "folder",
        False,
    ),
    "set-aside-deleted-then-a-link-to-the-new-copy": (
        ".text-fetch-article.old",
        "unlink",
        "link",
        False,
    ),
    "set-aside-deleted-then-a-link-to-the-new-copy-that-cannot-be-deleted": (
        ".text-fetch-article.old",
        "unlink",
        "locked-link",
        False,
    ),
}


@pytest.mark.parametrize("filled", FILLED_AFTER_A_STOP)
def test_stopped_move_whose_old_path_is_filled_keeps_every_copy(
    tmp_path, refuse_paths, filled
):
    """After a move sets its article aside or publishes the new version, the
    old path is empty; something put there before the next open isn't the
    article. While the copy set aside exists, the open can't tell which is
    the article, so it's an error that changes nothing until one is removed.
    Once that copy is deleted, the move finishes, deleting a link to the
    new version and leaving a folder or anything it can't delete. The open
    renamed the new version back and deleted it, and the article set aside
    was later deleted as a leftover (#72)."""
    stop_after, step, filling, refused = FILLED_AFTER_A_STOP[filled]
    ws = _workspace_with_pdf_article(tmp_path, True)
    _run_interrupted_writer(_STOP_AFTER, ws.path, stop_after, step)
    old = ws.valid_dir / "scan.jats.xml"
    if filling == "folder":
        old.mkdir()
    elif filling == "file":
        old.write_text("<other/>")
    else:
        try:
            old.symlink_to(ws.incomplete_dir / "scan.jats.xml")
        except OSError:
            pytest.skip("can't create symbolic links here")
        if filling == "locked-link":
            refuse_paths.add(old)
    before = _entries(tmp_path)
    if refused:
        with pytest.raises(WorkspaceError, match="Cannot tell which"):
            Workspace.load(tmp_path)
        assert _entries(tmp_path) == before
        if filling == "folder":
            old.rmdir()
        else:
            old.unlink()
        reopened = _assert_consistent(tmp_path)
        assert _articles(tmp_path) == _MOVED
    else:
        reopened = Workspace.load(tmp_path)
        assert (ws.incomplete_dir / "scan.jats.xml").read_text() == "<new/>"
        left = filling in ("folder", "locked-link")
        expected = ["PMC1.xml", "scan.jats.xml"] if left else ["PMC1.xml"]
        assert sorted(os.listdir(ws.valid_dir)) == expected
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}
    assert reopened.manifest.statistics["total_valid"] == 1


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root can list any folder",
)
def test_article_respelled_in_a_folder_that_cannot_be_listed_is_an_error(tmp_path):
    """On a case-insensitive volume, an article saved again under another
    spelling with a new DOI, in a folder that can be written but not listed:
    the save is an error and changes nothing. Assuming the spelling given
    left the old DOI indexed beside the new one (#72). Control: main
    refuses it too."""
    ws = Workspace.init(tmp_path)
    ws.add_file(
        "<old/>", "10.1234/scan", "pdf", "s", True, "Scan.jats.xml", pdf_sha1="abc"
    )
    if not (tmp_path / "valid" / "scan.jats.xml").exists():
        pytest.skip("case-sensitive volume")
    ws.valid_dir.chmod(0o333)
    try:
        with pytest.raises(PermissionError):
            ws.add_file(
                "<new/>",
                "10.1234/new",
                "pdf",
                "s",
                True,
                "scan.jats.xml",
                pdf_sha1="abc",
            )
    finally:
        ws.valid_dir.chmod(0o755)
    reopened = _assert_consistent(tmp_path)
    assert set(reopened.doi_index) == {"10.1234/scan"}
    assert os.listdir(ws.valid_dir) == ["Scan.jats.xml"]


def _io_error_at(mp: pytest.MonkeyPatch, path: Path) -> None:
    """Make looking up the path an I/O error (a failing disk, a stale network
    file handle) while its folder can still be listed and changed."""
    key = (path.parent.name, path.name)

    def failing(real):
        def look_up(name, *args, **kwargs):
            if not isinstance(name, int):
                found = Path(os.fsdecode(name))
                if (found.parent.name, found.name) == key:
                    raise OSError(errno.EIO, "Input/output error", os.fsdecode(name))
            return real(name, *args, **kwargs)

        return look_up

    mp.setattr(os, "stat", failing(os.stat))
    mp.setattr(os, "lstat", failing(os.lstat))


def _unreadable(
    mp: pytest.MonkeyPatch, path: Path, after: int = 0, times: int | None = None
) -> None:
    """Make every lookup, listing and open of the path an I/O error, after
    the first `after` of them, or only the next `times` of them."""
    key = (path.parent.name, path.name)
    seen = 0

    def failing(real):
        def call(name, *args, **kwargs):
            nonlocal seen
            if not isinstance(name, int):
                found = Path(os.fsdecode(name))
                if (found.parent.name, found.name) == key:
                    seen += 1
                    if seen > after and (times is None or seen <= after + times):
                        raise OSError(errno.EIO, "Input/output error", str(found))
            return real(name, *args, **kwargs)

        return call

    for module, name in [
        (os, "stat"),
        (os, "lstat"),
        (os, "listdir"),
        (os, "scandir"),
        (builtins, "open"),
    ]:
        mp.setattr(module, name, failing(getattr(module, name)))


# Where a stopped move or replacement stopped, whether an earlier version
# published the new version before it stopped, the folder its article was
# saved in, and the path that then gives an I/O error.
IO_ERRORS_AFTER_A_STOP = {
    "journaled-old-copy": (
        "publishing-article.json",
        False,
        True,
        "valid/scan.jats.xml",
    ),
    "set-aside-copy": (
        ".text-fetch-article.old",
        False,
        True,
        "valid/.text-fetch-article.old",
    ),
    "earlier-version-old-copy": (
        "publishing-article.json",
        True,
        True,
        "valid/scan.jats.xml",
    ),
    "earlier-version-new-version": (
        "publishing-article.json",
        True,
        True,
        "incomplete/scan.jats.xml",
    ),
    "journaled-replacement": (
        "publishing-article.json",
        False,
        False,
        "incomplete/.text-fetch-article.stage",
    ),
}


@pytest.mark.parametrize("stop", IO_ERRORS_AFTER_A_STOP)
def test_stopped_change_that_meets_an_io_error_waits_for_it(tmp_path, stop):
    """A file of a stopped move or replacement that can't be looked up isn't
    a missing file. The open reports the error and changes nothing, and the
    next open after the error clears finishes the change. Taking the old
    copy for missing left the article in both folders, and taking the new
    version for missing recorded the new DOI against the old version (#72)."""
    stop_after, earlier_version, was_valid, broken = IO_ERRORS_AFTER_A_STOP[stop]
    ws = _workspace_with_pdf_article(tmp_path, was_valid)
    _run_interrupted_writer(_STOP_AFTER, ws.path, stop_after)
    if earlier_version:
        new = ws.incomplete_dir / "scan.jats.xml"
        new.with_name(".text-fetch-article.stage").replace(new)
    before = _entries(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        _io_error_at(mp, tmp_path / broken)
        with pytest.raises(OSError) as raised:
            Workspace.load(tmp_path)
    assert raised.value.errno == errno.EIO
    assert _entries(tmp_path) == before
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == _MOVED
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


def test_move_that_meets_an_io_error_once_journaled_waits_for_it(tmp_path):
    """A move whose old copy gives an I/O error once the move is journaled
    is an error that keeps the move journaled, and the next open after the
    error clears finishes it. Taking the copy for missing left the article
    in both folders (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    replace = os.replace
    with pytest.MonkeyPatch.context() as mp:

        def journal_then_fail(src, dst):
            replace(src, dst)
            if Path(dst) == ws._publication_path:
                _io_error_at(mp, ws.valid_dir / "scan.jats.xml")

        mp.setattr(os, "replace", journal_then_fail)
        with pytest.raises(OSError) as raised:
            ws.add_file(
                "<new/>",
                "10.1234/new",
                "pdf",
                "s",
                False,
                "scan.jats.xml",
                pdf_sha1="abc",
            )
    assert raised.value.errno == errno.EIO
    assert ws._publication_path.exists()
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        "valid/scan.jats.xml": "<old/>",
        "incomplete/.text-fetch-article.stage": "<new/>",
    }
    reopened = _assert_consistent(tmp_path)
    assert _articles(tmp_path) == _MOVED
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


@pytest.mark.parametrize("valid", [False, True], ids=["move", "same-folder"])
def test_article_change_that_meets_an_io_error_changes_nothing(tmp_path, valid):
    """A PDF's article that gives an I/O error when its rerun is saved: the
    save is an error and changes nothing. Taking the article for missing
    saved the rerun as a second article (#72)."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    before = _articles(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        _io_error_at(mp, ws.valid_dir / "scan.jats.xml")
        with pytest.raises(OSError) as raised:
            ws.add_file(
                "<new/>",
                "10.1234/new",
                "pdf",
                "s",
                valid,
                "scan.jats.xml",
                pdf_sha1="abc",
            )
    assert raised.value.errno == errno.EIO
    assert _articles(tmp_path) == before
    reopened = _assert_consistent(tmp_path)
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan"}
    reopened.add_file(
        "<new/>", "10.1234/new", "pdf", "s", valid, "scan.jats.xml", pdf_sha1="abc"
    )
    folder = "valid" if valid else "incomplete"
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        f"{folder}/scan.jats.xml": "<new/>",
    }
    assert set(_assert_consistent(tmp_path).doi_index) == {
        "10.1234/pmc",
        "10.1234/new",
    }


@pytest.mark.parametrize(
    "case",
    ["same-folder", "move", "new"],
)
def test_change_whose_journal_cannot_be_looked_up_finishes_on_the_next_open(
    tmp_path, case
):
    """An article change that fails once journaled, at a moment the journal
    can't be looked up: the change's new version is kept for the journal,
    and the next open finishes the change. Taking the journal for missing
    deleted the new version, so the open recorded the new DOI against the
    old article, or couldn't open the workspace (#72). Control except on
    Python 3.14, where `Path.exists` returns False on any error."""
    ws = _workspace_with_pdf_article(tmp_path, True)
    name = "new.jats.xml" if case == "new" else "scan.jats.xml"
    with pytest.MonkeyPatch.context() as mp:

        def fail(self, pending):
            _unreadable(mp, self._publication_path)
            raise OSError(errno.EIO, "Input/output error")

        mp.setattr(Workspace, "_finish_publication", fail)
        with pytest.raises(OSError):
            ws.add_file(
                "<new/>",
                "10.1234/new",
                "pdf",
                "s",
                case != "move",
                name,
                pdf_sha1="def" if case == "new" else "abc",
            )
    reopened = _assert_consistent(tmp_path)
    if case == "new":
        assert _articles(tmp_path) == {
            "valid/PMC1.xml": "<pmc/>",
            "valid/new.jats.xml": "<new/>",
            "valid/scan.jats.xml": "<old/>",
        }
        assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/scan", "10.1234/new"}
        return
    folder = "valid" if case == "same-folder" else "incomplete"
    assert _articles(tmp_path) == {
        "valid/PMC1.xml": "<pmc/>",
        f"{folder}/scan.jats.xml": "<new/>",
    }
    assert set(reopened.doi_index) == {"10.1234/pmc", "10.1234/new"}


@pytest.mark.parametrize("valid", [True, False], ids=["same-folder", "move"])
def test_respelled_article_that_meets_an_io_error_changes_nothing(tmp_path, valid):
    """On a case-insensitive volume, an article saved again under another
    spelling, when looking it up by that spelling is an I/O error once: the
    save is an error and changes nothing. Taking the spelling given left the old
    DOI indexed beside the new one, or pointing at a missing file (#72).
    Control except on Python 3.14."""
    ws = Workspace.init(tmp_path)
    ws.add_file(
        "<old/>", "10.1234/scan", "pdf", "s", True, "Scan.jats.xml", pdf_sha1="abc"
    )
    if not (tmp_path / "valid" / "scan.jats.xml").exists():
        pytest.skip("case-sensitive volume")
    before = _articles(tmp_path)
    respell = Workspace._existing_spelling
    with pytest.MonkeyPatch.context() as mp:
        armed = []

        def fail_first_lookup(self, path):
            # The earlier article is in valid/; a move first looks up its target.
            if (
                path.name == "scan.jats.xml"
                and path.parent.name == "valid"
                and not armed
            ):
                armed.append(path)
                _unreadable(mp, path, times=1)
            return respell(self, path)

        mp.setattr(Workspace, "_existing_spelling", fail_first_lookup)
        with pytest.raises(OSError) as raised:
            ws.add_file(
                "<new/>",
                "10.1234/new",
                "pdf",
                "s",
                valid,
                "scan.jats.xml",
                pdf_sha1="abc",
            )
    assert raised.value.errno == errno.EIO
    assert _articles(tmp_path) == before
    assert set(_assert_consistent(tmp_path).doi_index) == {"10.1234/scan"}


def test_manifest_that_meets_an_io_error_is_an_error(tmp_path):
    """A manifest that can't be read isn't a missing manifest: the write that
    needs it is an error and changes nothing. Taking it for missing
    published an empty manifest, with the workspace's name, counts and
    update dates gone (#72). Control except on Python 3.14."""
    ws = Workspace.init(tmp_path, name="corpus")
    ws.add_file("<pmc/>", "10.1234/pmc", "pmc", "s", True, "PMC1.xml")
    manifest = (ws.meta_dir / Workspace.MANIFEST_FILE).read_bytes()
    reader = Workspace.load(tmp_path)
    reader.manifest  # noqa: B018 - load the snapshots
    ws.add_file("<two/>", "10.1234/two", "pmc", "s", True, "PMC2.xml")
    ws.flush()
    manifest = (ws.meta_dir / Workspace.MANIFEST_FILE).read_bytes()
    with pytest.MonkeyPatch.context() as mp:
        # The refresh finds the manifest changed, then can't read it once.
        _unreadable(mp, ws.meta_dir / Workspace.MANIFEST_FILE, after=1, times=1)
        with pytest.raises(OSError) as raised:
            reader.add_file("<three/>", "10.1234/three", "pmc", "s", True, "PMC3.xml")
    assert raised.value.errno == errno.EIO
    assert (ws.meta_dir / Workspace.MANIFEST_FILE).read_bytes() == manifest
    reopened = _assert_consistent(tmp_path)
    assert reopened.manifest.name == "corpus"
    assert reopened.manifest.statistics["total_valid"] == 2


def test_search_records_that_meet_an_io_error_are_an_error(tmp_path):
    """A search folder that can't be listed isn't empty: recording a search
    is an error and changes nothing. Taking it for empty gave the search the
    first ID and overwrote that search's record (#72). Control except on
    Python 3.14."""
    ws = Workspace.init(tmp_path)
    first = ws.record_search({"query": "one"}, "fetch", {"saved": 1})
    record = (ws.meta_dir / Workspace.SEARCHES_DIR / f"{first}.json").read_bytes()
    with pytest.MonkeyPatch.context() as mp:
        _unreadable(mp, ws.meta_dir / Workspace.SEARCHES_DIR)
        with pytest.raises(OSError) as raised:
            ws.record_search({"query": "two"}, "fetch", {"saved": 2})
        with pytest.raises(OSError):
            ws.get_searches()
    assert raised.value.errno == errno.EIO
    searches = ws.meta_dir / Workspace.SEARCHES_DIR
    assert sorted(p.name for p in searches.iterdir()) == [f"{first}.json"]
    assert (searches / f"{first}.json").read_bytes() == record
    assert len(Workspace.load(tmp_path).get_searches()) == 1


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


@pytest.mark.parametrize(
    "name", [".TEXT-FETCH-ARTICLE.STAGE", ".text-fetch-article.old"]
)
def test_article_cannot_use_a_reserved_name(tmp_path, name):
    ws = Workspace.init(tmp_path)
    with pytest.raises(WorkspaceError, match="Reserved"):
        ws.add_file("<article/>", "10.1/one", "pmc", "s", True, name)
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


@pytest.mark.parametrize("entry", ["folder", "fifo", "link"])
@pytest.mark.parametrize("was_valid", [False, True], ids=["replace", "move"])
@pytest.mark.parametrize("stop", ["publishing-article.json", "scan.jats.xml"])
def test_displaced_publication_target_can_be_reopened(tmp_path, entry, was_valid, stop):
    ws = _workspace_with_pdf_article(tmp_path / "workspace", was_valid)
    _run_interrupted_writer(_STOP_AFTER, ws.path, stop)
    target = ws.incomplete_dir / "scan.jats.xml"
    target.unlink(missing_ok=True)
    if entry == "folder":
        target.mkdir()
        (target / "keep").write_text("user data")
    elif entry == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("requires FIFO support")
        os.mkfifo(target)
    else:
        try:
            target.symlink_to(tmp_path / "missing")
        except OSError:
            pytest.skip("symlinks unavailable")
    reopened = Workspace.load(ws.path)
    (saved,) = ws.meta_dir.glob("displaced-article-*/scan.jats.xml")
    assert os.path.lexists(saved)
    if entry == "folder":
        assert (saved / "keep").read_text() == "user data"
    assert not reopened._publication_path.exists()
    if stop == "publishing-article.json":
        assert target.read_text() == "<new/>"
        assert reopened.doi_owner_file("10.1234/new") == target
    else:
        assert not target.exists()
        assert not reopened.has_doi("10.1234/new")
        assert reopened.has_doi("10.1234/scan") is was_valid
    for key in ("total_valid", "total_incomplete", "unique_dois"):
        assert reopened.manifest.statistics[key] == reopened.get_statistics()[key]
    reopened.flush()
    assert set(Workspace.load(ws.path).doi_index) == set(reopened.doi_index)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires FIFO support")
def test_normal_write_preserves_special_entry(tmp_path):
    ws = Workspace.init(tmp_path)
    path = ws.valid_dir / "paper.xml"
    os.mkfifo(path)
    with pytest.raises(WorkspaceError, match="regular workspace article"):
        ws.add_file("<article/>", "10.1/test", "pmc", "s", True, "paper.xml")
    assert path.is_fifo()
    assert not ws._publication_path.exists()
    assert not Workspace.load(ws.path).has_doi("10.1/test")


@pytest.mark.parametrize("stop", ["publishing-article.json", "scan.jats.xml"])
@pytest.mark.parametrize("was_valid", [True, False], ids=["move", "replace"])
def test_displaced_article_metadata_follows_surviving_file(tmp_path, was_valid, stop):
    ws = Workspace.init(tmp_path)
    # Interrupt the second publication of an ongoing batch. Both the previous
    # article labels and the unrelated article are still in the pending batch.
    writer = dedent("""
        import os, sys
        from pathlib import Path
        from text_fetch.workspace import Workspace

        ws = Workspace.load(sys.argv[1])
        with ws.batch_articles():
            ws.add_file("<other/>", None, "pdf", "s", True, "other.xml",
                        publication_types=["Conference"])
            ws.add_file("<old/>", "10.1234/old", "pdf", "s", sys.argv[3] == "valid",
                        "scan.jats.xml", pdf_sha1="abc", publication_types=["Review"])
            real = os.replace
            def stop_after(src, dst):
                real(src, dst)
                if Path(dst).name == sys.argv[2]:
                    os._exit(73)
            os.replace = stop_after
            ws.add_file("<new/>", "10.1234/new", "pdf", "s", False,
                        "scan.jats.xml", pdf_sha1="abc", publication_types=["Editorial"])
    """)
    _run_interrupted_writer(
        writer, ws.path, stop, "valid" if was_valid else "incomplete"
    )
    target = ws.incomplete_dir / "scan.jats.xml"
    target.unlink(missing_ok=True)
    target.mkdir()
    expected = {"valid/other.xml": ["Conference"]}
    if stop == "publishing-article.json":
        expected["incomplete/scan.jats.xml"] = ["Editorial"]
    elif was_valid:
        expected["valid/scan.jats.xml"] = ["Review"]
    for _ in range(2):
        reopened = Workspace.load(ws.path)
        assert {
            name: article["source_types"]["pdf"]
            for name, article in reopened.manifest.articles.items()
        } == expected
        reopened.flush()


def test_recovery_checks_backup_parent_before_restoring(tmp_path):
    ws = _workspace_with_pdf_article(tmp_path / "ws", True)
    _run_interrupted_writer(_STOP_AFTER, ws.path, "scan.jats.xml")
    (ws.incomplete_dir / "scan.jats.xml").unlink()
    previous = tmp_path / "previous-valid"
    ws.valid_dir.rename(previous)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    backup = elsewhere / ".text-fetch-article.old"
    backup.write_text("independent data")
    try:
        ws.valid_dir.symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(WorkspaceError, match="leaves the workspace"):
        Workspace.load(ws.path)
    assert backup.read_text() == "independent data"
    assert not (elsewhere / "scan.jats.xml").exists()
    ws.valid_dir.unlink()
    previous.rename(ws.valid_dir)
    assert Workspace.load(ws.path).has_doi("10.1234/scan")


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "previous-journal"])
def test_lost_move_keeps_original_filename_and_metadata(tmp_path, legacy):
    ws = Workspace.init(tmp_path)
    ws.add_file(
        "<old/>",
        "10.1234/old",
        "pdf",
        "s",
        True,
        "Scan.jats.xml",
        pdf_sha1="abc",
        publication_types=["Review"],
    )
    if not (ws.valid_dir / "scan.jats.xml").exists():
        pytest.skip("case-sensitive volume")
    _run_interrupted_writer(_STOP_AFTER, ws.path, "scan.jats.xml")
    (ws.incomplete_dir / "scan.jats.xml").unlink()
    if legacy:
        journal = json.loads(ws._publication_path.read_text())
        assert journal.pop("previous_article") == "valid/Scan.jats.xml"
        ws._publication_path.write_text(json.dumps(journal))
    reopened = Workspace.load(ws.path)
    assert "Scan.jats.xml" in os.listdir(ws.valid_dir)
    assert reopened.manifest.articles["valid/Scan.jats.xml"]["source_types"]["pdf"] == [
        "Review"
    ]
    reopened.add_file(
        "<next/>",
        "10.1234/next",
        "pdf",
        "s",
        True,
        "scan.jats.xml",
        pdf_sha1="abc",
        publication_types=["Editorial"],
    )
    saved = Workspace.load(ws.path)
    assert list(saved.manifest.articles) == ["valid/Scan.jats.xml"]
    assert saved.manifest.articles["valid/Scan.jats.xml"]["source_types"]["pdf"] == [
        "Editorial"
    ]
    assert set(saved.doi_index) == {"10.1234/next"}


@pytest.mark.parametrize("link_name", ["scan.jats.xml", ".text-fetch-article.old"])
def test_lost_move_does_not_index_a_displaced_old_link(tmp_path, link_name):
    ws = _workspace_with_pdf_article(tmp_path / "ws", True)
    _run_interrupted_writer(_STOP_AFTER, ws.path, "scan.jats.xml")
    (ws.incomplete_dir / "scan.jats.xml").unlink()
    (ws.valid_dir / ".text-fetch-article.old").unlink()
    outside = tmp_path / "other.xml"
    outside.write_text("independent content")
    try:
        (ws.valid_dir / link_name).symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    restored = Workspace.load(ws.path)
    assert set(restored.doi_index) == {"10.1234/pmc"}
    assert set(restored.manifest.articles) == {"valid/PMC1.xml"}
    assert restored.manifest.statistics["total_valid"] == 1
    assert not (ws.valid_dir / "scan.jats.xml").exists()
    (link,) = restored.meta_dir.glob("displaced-article-*/scan.jats.xml")
    assert link.is_symlink()
    assert link.samefile(outside)
    assert outside.read_text() == "independent content"
